"""Post-Synthesis Faithfulness Gate & Minority-Claim Survival (v0.5 WP3).

Hirsch et al. (EMNLP 2026, arXiv 2608.24306) found that 84.7% of final-report
errors in deep-research agents originate at the orchestrator/synthesis stage.
Meanwhile, Bertalanič / Minority Sentinel (arXiv 2606.29270) showed that
aggregation routinely drops correct minority claims present in earlier drafts.

This deterministic gate runs AFTER synthesis and BEFORE saving the report:
  1. Verifies every `[S#]` handle against the per-run `EvidenceStore`,
     flagging/annotating any fabricated `[S#]` reference.
  2. Runs `bench.citations.check_report` on raw arXiv/DOI/URL citations in
     the synthesized report, flagging `not_found` and `title_mismatch` items.
  3. Checks Minority-Claim Survival: every grounded claim present in any
     researcher draft (including non-winning spans) is checked against the
     synthesized text; any dropped grounded claim is preserved verbatim in a
     dedicated appendix section so the oracle gap cannot silently delete it.
  4. Appends a deterministic `## Verified Sources` bibliography for valid
     cited handles.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from grounding.evidence import EvidenceStore, _content_words, extract_source_refs


@dataclass
class PostAuditReport:
    cited_source_ids: list[str] = field(default_factory=list)
    valid_source_ids: list[str] = field(default_factory=list)
    fabricated_source_ids: list[str] = field(default_factory=list)
    external_citations: dict | None = None
    fabricated_external: list[str] = field(default_factory=list)
    citation_precision: float | None = None
    grounded_claims_checked: int = 0
    grounded_claims_survived: int = 0
    dropped_minority_claims: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    passed: bool = True
    annotated_text: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("annotated_text", None)
        return d


def _claim_survived(claim: dict, final_text: str, final_words: set[str]) -> bool:
    """True when the claim's content words (or source ID + key words) appear in `final_text`."""
    c_words = _content_words(claim.get("text", ""))
    if not c_words:
        return True
    overlap = len(c_words & final_words) / len(c_words)
    if overlap >= 0.5:
        return True
    # Also accept slightly lower lexical overlap if the same verified source handle survived.
    claim_sids = set(claim.get("source_ids") or [])
    if claim_sids and overlap >= 0.35:
        final_sids = set(extract_source_refs(final_text))
        if claim_sids & final_sids:
            return True
    return False


def audit_synthesis(
    final_text: str,
    store: EvidenceStore,
    researcher_outputs: list[dict],
    *,
    check_external_citations: bool = True,
    fetch=None,
    offline: bool = True,
    annotate_fabricated: bool = True,
) -> PostAuditReport:
    """Audit synthesized output for citation faithfulness and minority-claim survival."""
    text = final_text or ""
    cited = extract_source_refs(text)
    valid = [sid for sid in cited if store.has(sid)]
    fabricated_sids = [sid for sid in cited if not store.has(sid)]

    annotated = text
    warnings: list[str] = []

    if fabricated_sids:
        warnings.append(
            f"Synthesis cited {len(fabricated_sids)} handle(s) not in EvidenceStore: "
            + ", ".join(fabricated_sids)
        )
        if annotate_fabricated:
            for sid in fabricated_sids:
                pattern = re.compile(rf"\[{re.escape(sid)}\]")
                annotated = pattern.sub(f"[{sid} — UNVERIFIED: not in Evidence Store]", annotated)

    ext_check = None
    fabricated_ext: list[str] = []
    ext_resolved = 0
    ext_verifiable = 0
    if check_external_citations and text:
        from bench.citations import NOT_FOUND, TITLE_MISMATCH, check_report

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
            st = item.get("status")
            if st in (NOT_FOUND, TITLE_MISMATCH):
                label = f"{item['kind']}:{item['ident']} ({st})"
                fabricated_ext.append(label)
                if annotate_fabricated and item.get("ident") and item["ident"] in annotated:
                    tag = "FABRICATED/NOT FOUND" if st == NOT_FOUND else "TITLE MISMATCH"
                    annotated = annotated.replace(
                        item["ident"],
                        f"{item['ident']} [UNVERIFIED CITATION: {tag}]",
                        1,
                    )
        if fabricated_ext:
            warnings.append(
                f"Synthesis contains {len(fabricated_ext)} unverified external citation(s): "
                + ", ".join(fabricated_ext[:5])
            )

    # Minority-claim survival check across every non-errored researcher draft.
    final_words = _content_words(text)
    seen_claim_keys: set[str] = set()
    checked = 0
    survived = 0
    dropped: list[dict] = []

    for out in researcher_outputs or []:
        if out.get("_error") or out.get("_blocked"):
            continue
        grounding = out.get("_grounding") or {}
        for claim in grounding.get("verified_claims") or []:
            c_text = (claim.get("text") or "").strip()
            if not c_text:
                continue
            ckey = " ".join(sorted(_content_words(c_text)))
            if not ckey or ckey in seen_claim_keys:
                continue
            seen_claim_keys.add(ckey)
            checked += 1
            if _claim_survived(claim, text, final_words):
                survived += 1
            else:
                dropped.append({
                    "source_agent": claim.get("source_agent") or out.get("agent_id", "?"),
                    "source_ids": list(claim.get("source_ids") or []),
                    "span_verified": bool(claim.get("span_verified", False)),
                    "text": c_text,
                })

    if dropped:
        warnings.append(
            f"{len(dropped)} grounded researcher claim(s) were omitted by synthesis and preserved in the appendix."
        )

    total_verifiable = len(cited) + ext_verifiable
    total_verified = len(valid) + ext_resolved
    precision = (total_verified / total_verifiable) if total_verifiable > 0 else None
    passed = not fabricated_sids and not fabricated_ext

    return PostAuditReport(
        cited_source_ids=cited,
        valid_source_ids=valid,
        fabricated_source_ids=fabricated_sids,
        external_citations=ext_check,
        fabricated_external=fabricated_ext,
        citation_precision=round(precision, 4) if precision is not None else None,
        grounded_claims_checked=checked,
        grounded_claims_survived=survived,
        dropped_minority_claims=dropped,
        warnings=warnings,
        passed=passed,
        annotated_text=annotated,
    )


def format_post_audit_appendix(report: PostAuditReport, store: EvidenceStore) -> str:
    """Format preserved grounded minority claims, audit warnings, and verified bibliography."""
    sections: list[str] = []

    if report.dropped_minority_claims:
        lines = ["## Preserved Grounded Minority Findings", ""]
        lines.append(
            "*The following source-backed claims appeared in researcher drafts but were "
            "omitted from the synthesized body; preserved automatically to prevent oracle-gap loss:*"
        )
        lines.append("")
        for item in report.dropped_minority_claims[:12]:
            refs = " ".join(f"[{sid}]" for sid in item.get("source_ids", []))
            agent = item.get("source_agent", "?")
            lines.append(f"- **({agent})** {item['text']} {refs}".rstrip())
        lines.append("")
        sections.append("\n".join(lines))

    if report.warnings:
        lines = ["## Post-Synthesis Faithfulness Audit", ""]
        status_word = "PASS" if report.passed else "WARNINGS FLAGGED"
        prec = f"{report.citation_precision:.0%}" if report.citation_precision is not None else "n/a"
        lines.append(
            f"**Status:** {status_word} | **Citation precision:** {prec} | "
            f"**Grounded claims survived:** {report.grounded_claims_survived}/{report.grounded_claims_checked}"
        )
        lines.append("")
        for w in report.warnings:
            lines.append(f"- {w}")
        lines.append("")
        sections.append("\n".join(lines))

    bib = store.format_bibliography(
        cited_only=set(report.valid_source_ids) if report.valid_source_ids else None
    )
    if bib:
        sections.append(bib)

    return "\n".join(sections).strip()
