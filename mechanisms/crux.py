"""Crux isolation, pivotal-vote routing, and tri-state verdicts (v0.5 WP2).

Implements three mutually reinforcing 2026 mechanisms:
  1. **Collaborative Disagreement Resolution / Crux Isolation**
     (Jiang et al., ICML 2026, arXiv 2607.01251): instead of open-ended
     debate rounds where agents argue past each other, isolate the specific
     disputed claims ("cruxes") and resolve them with targeted evidence.
  2. **Pivotal-Vote Routing** (Shu, arXiv 2608.06940): route expensive
     re-retrieval / verification ONLY to one-vote-split or disputed items
     rather than re-blasting the entire swarm.
  3. **Judge / Retrieve / Abstain Tri-State Verdict** (Badshah et al.,
     COLM 2026, arXiv 2608.17994): replace binary `ready / needs_work` with
     `accept | retrieve_and_rejudge | abstain`, plus pure-stdlib exact
     Clopper-Pearson upper bounds on false-discovery rate.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal

TriStateVerdict = Literal["accept", "retrieve_and_rejudge", "abstain"]
CruxKind = Literal["fabricated_citation", "pivotal_split", "contradiction", "gap"]

_PRIORITY: dict[str, int] = {
    "fabricated_citation": 0,
    "pivotal_split": 1,
    "contradiction": 2,
    "gap": 3,
}
_WORD_RE = re.compile(r"[A-Za-z0-9\-]+")
_STOP = {
    "the", "and", "for", "with", "from", "that", "this", "what", "when", "where",
    "there", "their", "about", "should", "could", "would", "needs", "more", "some",
    "research", "report", "findings", "section", "claim", "claims", "evidence",
}


@dataclass(slots=True)
class CruxItem:
    crux_id: str
    kind: CruxKind
    description: str
    source_agents: list[str] = field(default_factory=list)
    is_pivotal: bool = False
    vote_margin: int | None = None
    suggested_query: str = ""
    verdict: TriStateVerdict = "retrieve_and_rejudge"
    resolution: str = ""


# ---------------------------------------------------------------------------
# Pure-stdlib exact Clopper-Pearson upper bound (for FDR calibration)
# ---------------------------------------------------------------------------


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Exact P(Binomial(n, p) <= k) using log-space terms for numerical stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        log_term = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(log_term)
    return min(1.0, total)


def clopper_pearson_upper(k_errors: int, n: int, *, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper bound on error rate p.

    Returns 1.0 when n <= 0 or k_errors >= n.
    """
    if n <= 0 or k_errors >= n:
        return 1.0
    k = max(0, int(k_errors))
    # Solve P(Binomial(n, p) <= k) = alpha for p in (0, 1) via bisection.
    # P(X <= k) is strictly decreasing in p.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 6)


# ---------------------------------------------------------------------------
# Tri-state verdict (Badshah COLM 2026)
# ---------------------------------------------------------------------------


def tri_state_decision(
    score: float,
    confidence: float,
    *,
    grounding_ratio: float | None = None,
    has_fabricated_citations: bool = False,
    accept_threshold: float = 7.5,
    abstain_threshold: float = 4.5,
    min_confidence: float = 0.65,
) -> TriStateVerdict:
    """Map quality + confidence + grounding onto `accept | retrieve_and_rejudge | abstain`."""
    if has_fabricated_citations:
        return "retrieve_and_rejudge" if score >= abstain_threshold else "abstain"
    if score < abstain_threshold:
        return "abstain"
    if grounding_ratio is not None and grounding_ratio < 0.5:
        return "retrieve_and_rejudge"
    if score >= accept_threshold and confidence >= min_confidence:
        return "accept"
    return "retrieve_and_rejudge"


# ---------------------------------------------------------------------------
# Crux extraction & pivotal-item routing
# ---------------------------------------------------------------------------


def _query_from_text(text: str, topic: str = "") -> str:
    words = [w for w in _WORD_RE.findall(text or "") if len(w) > 3 and w.lower() not in _STOP]
    topic_words = [w for w in _WORD_RE.findall(topic or "") if len(w) > 3 and w.lower() not in _STOP]
    combined: list[str] = []
    for w in topic_words[:3] + words[:5]:
        if w.lower() not in {x.lower() for x in combined}:
            combined.append(w)
    return " ".join(combined[:7])


def extract_cruxes(
    round_outputs: list[dict],
    *,
    topic: str = "",
    max_cruxes: int = 6,
) -> list[CruxItem]:
    """Extract disputed claims, pivotal vote splits, and fabricated citations."""
    cruxes: list[CruxItem] = []
    seen_keys: set[str] = set()

    def _add(kind: CruxKind, desc: str, agents: list[str], *, pivotal: bool = False,
             margin: int | None = None) -> None:
        clean = " ".join((desc or "").split()).strip()
        if len(clean) < 10:
            return
        sig = " ".join(sorted(w.lower() for w in _WORD_RE.findall(clean) if len(w) > 3))[:80]
        if not sig or sig in seen_keys:
            return
        seen_keys.add(sig)
        cruxes.append(CruxItem(
            crux_id=f"C{len(cruxes) + 1}",
            kind=kind,
            description=clean[:300],
            source_agents=list(agents),
            is_pivotal=pivotal,
            vote_margin=margin,
            suggested_query=_query_from_text(clean, topic),
            verdict="retrieve_and_rejudge",
        ))

    # 1. Fabricated citations from deterministic grounding gate (highest priority).
    for o in round_outputs:
        if o.get("_error"):
            continue
        aid = str(o.get("agent_id", "?"))
        g = o.get("_grounding") or {}
        for fab in g.get("fabricated_citations") or []:
            _add("fabricated_citation", f"Verify or replace unverified citation: {fab}", [aid], pivotal=True)

    # 2. Pivotal vote splits across evaluators (margin <= 1; Shu 2608.06940).
    evaluators = [
        o for o in round_outputs
        if not o.get("_error")
        and o.get("role") in ("critic", "fact_checker", "quality_judge")
        and o.get("quality_vote") in ("ready", "needs_work")
    ]
    ready_voters = [o for o in evaluators if o.get("quality_vote") == "ready"]
    nw_voters = [o for o in evaluators if o.get("quality_vote") == "needs_work"]
    margin = abs(len(ready_voters) - len(nw_voters)) if evaluators else None
    is_pivotal_round = bool(ready_voters and nw_voters and margin is not None and margin <= 1)

    for ev in nw_voters:
        aid = str(ev.get("agent_id", "?"))
        dissent = (ev.get("dissent") or "").strip()
        notes = (ev.get("quality_notes") or "").strip()
        if dissent:
            _add(
                "pivotal_split" if is_pivotal_round else "contradiction",
                dissent,
                [aid],
                pivotal=is_pivotal_round,
                margin=margin,
            )
        elif notes:
            _add(
                "pivotal_split" if is_pivotal_round else "gap",
                notes,
                [aid],
                pivotal=is_pivotal_round,
                margin=margin,
            )
        for gap in (ev.get("gaps_identified") or [])[:2]:
            if isinstance(gap, str) and gap.strip():
                _add("gap", gap, [aid], pivotal=is_pivotal_round, margin=margin)

    # 3. Any explicit researcher dissent even when evaluators agreed.
    for o in round_outputs:
        if o.get("_error") or o.get("role") != "researcher":
            continue
        d = (o.get("dissent") or "").strip()
        if d:
            _add("contradiction", d, [str(o.get("agent_id", "?"))], pivotal=False)

    cruxes.sort(key=lambda c: (_PRIORITY.get(c.kind, 9), not c.is_pivotal, c.crux_id))
    return cruxes[:max_cruxes]


def select_pivotal_cruxes(cruxes: list[CruxItem], *, max_items: int = 3) -> list[CruxItem]:
    """Select the highest-leverage cruxes to receive targeted retrieval & re-research."""
    if not cruxes:
        return []
    ranked = sorted(cruxes, key=lambda c: (not c.is_pivotal, _PRIORITY.get(c.kind, 9), c.crux_id))
    return ranked[:max_items]


def format_crux_task(topic: str, cruxes: list[CruxItem]) -> str:
    """Build a focused Round 2+ task prompt targeting only the isolated cruxes."""
    lines = [
        f"Targeted Crux Resolution for: {topic}",
        "",
        "Do NOT rewrite unrelated sections from scratch. Focus strictly on resolving the "
        "disputed points and verification gaps below using verified `[S#]` sources from the "
        "Evidence Store. If evidence genuinely does not settle a crux, state both sides and "
        "abstain rather than guessing.",
        "",
        "### Active Cruxes to Resolve",
    ]
    for c in cruxes:
        tag = "PIVOTAL" if c.is_pivotal else c.kind.upper()
        lines.append(f"- **[{c.crux_id} | {tag}]** {c.description}")
    return "\n".join(lines)


def format_crux_section(cruxes: list[CruxItem]) -> str:
    """Render unresolved or abstained cruxes for the final markdown document."""
    unresolved = [c for c in cruxes if c.verdict != "accept"]
    if not unresolved:
        return ""
    lines = ["## Unresolved Cruxes & Abstentions", ""]
    for c in unresolved:
        agents = ", ".join(c.source_agents) if c.source_agents else "evaluator"
        lines.append(
            f"- **[{c.crux_id} | {c.kind} | verdict: `{c.verdict}`]** "
            f"{c.description} *(raised by {agents})*"
        )
        if c.resolution:
            lines.append(f"  - Resolution note: {c.resolution}")
    lines.append("")
    return "\n".join(lines)
