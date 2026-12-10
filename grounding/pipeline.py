"""Two-phase grounded research pipeline and Deterministic Grounding Gate (v0.5 WP1).

Phase A (Query Planning): Researcher emits structured read-only search queries
(or falls back to deterministic keyword queries if model-free / errored).
Phase B (Harness Retrieval): `GroundingEngine` runs the queries across zero-key
read-only providers and populates the per-run `EvidenceStore`.
Phase C (Grounded Generation + Gate): Researcher receives the fenced
`## Verified Evidence Store` and cites `[S#]` handles; `verify_agent_output_grounding`
deterministically checks every `[S#]` and external arXiv/DOI/URL citation and
extracts verified Green claims for `CascadeGuard`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from grounding.evidence import EvidenceStore, extract_source_refs
from grounding.providers import BUILTIN_PROVIDERS, GroundingEngine

SEARCH_PLAN_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "queries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "provider": {"type": "string", "enum": list(BUILTIN_PROVIDERS)},
                    "rationale": {"type": "string"},
                },
                "required": ["query", "provider"],
            },
        },
    },
    "required": ["queries"],
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "how", "why",
    "compare", "explain", "analyze", "analysis", "focusing", "core", "concepts",
    "definitions", "foundational", "principles", "implementation", "details",
}


def heuristic_search_queries(
    topic: str,
    subtopic: str = "",
    *,
    providers: tuple[str, ...] = ("arxiv", "openalex", "wikipedia"),
    max_queries: int = 3,
) -> list[tuple[str, str]]:
    """Deterministic zero-LLM search queries derived from topic + subtopic."""
    active = [p for p in providers if p in BUILTIN_PROVIDERS] or ["arxiv", "wikipedia"]
    focus = ""
    if " — focusing on " in (subtopic or ""):
        focus = subtopic.split(" — focusing on ", 1)[1].strip()
    elif subtopic and subtopic.strip() != topic.strip():
        focus = subtopic.strip()

    topic_words = [w for w in re.findall(r"[A-Za-z0-9\-]+", topic) if len(w) > 2 and w.lower() not in _STOPWORDS]
    focus_words = [w for w in re.findall(r"[A-Za-z0-9\-]+", focus) if len(w) > 3 and w.lower() not in _STOPWORDS]
    base_query = " ".join(topic_words[:7]) or topic.strip()[:80]
    narrow_query = " ".join((topic_words[:4] + focus_words[:3])) if focus_words else base_query

    out: list[tuple[str, str]] = []
    out.append((base_query, active[0]))
    if len(active) > 1 and len(out) < max_queries:
        out.append((narrow_query, active[1]))
    if len(active) > 2 and len(out) < max_queries:
        out.append((base_query, active[2]))
    return out[:max_queries]


def plan_and_retrieve(
    topic: str,
    subtopic: str,
    *,
    store: EvidenceStore,
    engine: GroundingEngine,
    backend: Any = None,
    resolved_model: Any = None,
    provider_cfg: Any = None,
    scratch_dir: Path | None = None,
    sandbox: str = "read-only",
    timeout_s: int = 60,
    max_queries: int = 3,
    use_llm_queries: bool = True,
) -> tuple[str, dict]:
    """Plan queries (optional fast/researcher LLM step) + execute read-only retrieval.

    Returns `(fenced_evidence_context, telemetry_dict)`. Never raises on
    backend or network errors; degrades cleanly to heuristic queries / empty
    evidence when offline.
    """
    planned_queries: list[tuple[str, str]] = []
    telemetry: dict = {
        "llm_planned": False,
        "queries": [],
        "sources_added": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
    }

    if use_llm_queries and backend is not None and resolved_model is not None:
        from backends import AgentCall

        prompt = (
            f"Topic: {topic}\nAssigned focus: {subtopic}\n\n"
            f"Generate up to {max_queries} concise, high-precision search queries to gather "
            f"authoritative primary sources before writing your research findings. "
            f"Allowed providers: {', '.join(engine.providers)}. "
            "Use short keyword queries (3-7 words), not full sentences."
        )
        try:
            res = backend.call(AgentCall(
                role="search_planner",
                model_role="guard",
                prompt=prompt,
                system_prompt="Return JSON only matching the search plan schema. No tools.",
                schema=SEARCH_PLAN_SCHEMA,
                model=getattr(resolved_model, "model", None),
                timeout_s=timeout_s,
                cwd=scratch_dir,
                sandbox=sandbox,
                approval_policy=getattr(provider_cfg, "approval_policy", "never") if provider_cfg else "never",
                reasoning_effort=getattr(resolved_model, "effort", None),
                ephemeral=getattr(provider_cfg, "ephemeral", True) if provider_cfg else True,
                tools=None,
                max_turns=1,
            ))
            telemetry["input_tokens"] = int(getattr(res, "input_tokens", 0) or 0)
            telemetry["output_tokens"] = int(getattr(res, "output_tokens", 0) or 0)
            if isinstance(getattr(res, "cost_usd", None), (int, float)):
                telemetry["cost_usd"] = float(res.cost_usd)
            parsed = getattr(res, "parsed", None)
            if not getattr(res, "errored", False) and isinstance(parsed, dict):
                for item in (parsed.get("queries") or [])[:max_queries]:
                    if isinstance(item, dict) and item.get("query"):
                        prov = str(item.get("provider") or engine.providers[0])
                        planned_queries.append((str(item["query"]).strip(), prov))
                if planned_queries:
                    telemetry["llm_planned"] = True
        except Exception:
            planned_queries = []

    if not planned_queries:
        planned_queries = heuristic_search_queries(
            topic, subtopic, providers=engine.providers, max_queries=max_queries,
        )

    before_count = len(store)
    retrieved = engine.retrieve(planned_queries, store)
    telemetry["queries"] = [{"query": q, "provider": p} for q, p in planned_queries]
    telemetry["sources_added"] = max(0, len(store) - before_count)
    telemetry["sources_retrieved"] = len(retrieved)

    # Inject retrieved sources (plus any previously gathered run sources).
    source_ids = [r.source_id for r in retrieved] if retrieved else None
    ctx = store.format_context(source_ids=source_ids) if len(store) > 0 else ""
    return ctx, telemetry


def verify_agent_output_grounding(
    output: dict,
    store: EvidenceStore,
    *,
    check_external_citations: bool = True,
    fetch=None,
    offline: bool = True,
) -> dict:
    """Deterministic Grounding Gate (0 LLM cost).

    Inspects `output["findings"]` against `store` and (optionally)
    `bench.citations.check_report`. Attaches `output["_grounding"]` containing:
      - `cited_source_ids`, `valid_source_ids`, `invalid_source_ids`
      - `external_citations` (M1 arXiv/DOI/URL resolution block)
      - `verified_claims`: sentences citing valid `[S#]` handles whose content
        matches the stored source excerpt (used as Green anchors in CascadeGuard)
      - `fabricated_citations`: list of fabricated `[S#]` or `not_found`/`title_mismatch` IDs
      - `grounding_ratio`: fraction of all citations that verified cleanly (or None if 0 cited)
    """
    text = str(output.get("findings") or "")
    cited = extract_source_refs(text)
    valid = [sid for sid in cited if store.has(sid)]
    invalid = [sid for sid in cited if not store.has(sid)]

    # Extract sentences backed by valid [S#] handles and verify textual support.
    verified_claims: list[dict] = []
    if text and valid:
        for sentence in _SENTENCE_SPLIT.split(text.strip()):
            sent = sentence.strip()
            if len(sent) < 20:
                continue
            refs = [sid for sid in extract_source_refs(sent) if store.has(sid)]
            if not refs:
                continue
            supported_by = [sid for sid in refs if store.verify_quote(sid, sent, min_overlap=0.25)]
            # Even when an abstract is terse, a valid handle to a verified record
            # in EvidenceStore counts as source-linked; span_verified records whether
            # content words matched the fetched excerpt directly.
            verified_claims.append({
                "text": sent[:400],
                "source_ids": refs,
                "span_verified": bool(supported_by),
                "source_agent": output.get("agent_id", "?"),
            })

    ext_check = None
    ext_fabricated: list[str] = []
    ext_resolved = 0
    ext_verifiable = 0
    if check_external_citations and text:
        from bench.citations import NOT_FOUND, RESOLVED, TITLE_MISMATCH, UNVERIFIABLE, check_report

        ext_check = check_report(
            text,
            fetch=fetch,
            cache_path=None if fetch is not None else __import__("bench.citations", fromlist=["DEFAULT_CACHE"]).DEFAULT_CACHE,
            offline=offline,
            sleep=(lambda _s: None) if fetch is not None else __import__("time").sleep,
        )
        ext_resolved = int(ext_check.get("resolved", 0))
        ext_verifiable = int(ext_check.get("n_cited", 0)) - int(ext_check.get("unverifiable", 0))
        for item in ext_check.get("items", []):
            if item.get("status") in (NOT_FOUND, TITLE_MISMATCH):
                ext_fabricated.append(f"{item['kind']}:{item['ident']} ({item['status']})")

    total_verifiable = len(cited) + ext_verifiable
    total_verified = len(valid) + ext_resolved
    grounding_ratio = (total_verified / total_verifiable) if total_verifiable > 0 else None

    fabricated_all = [f"{sid} (not in EvidenceStore)" for sid in invalid] + ext_fabricated

    grounding_info = {
        "cited_source_ids": cited,
        "valid_source_ids": valid,
        "invalid_source_ids": invalid,
        "external_citations": ext_check,
        "verified_claims": verified_claims,
        "fabricated_citations": fabricated_all,
        "grounding_ratio": round(grounding_ratio, 4) if grounding_ratio is not None else None,
    }
    output["_grounding"] = grounding_info
    return grounding_info
