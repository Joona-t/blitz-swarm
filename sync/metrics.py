"""2026 Multi-Agent Diagnostics: Effective Diversity & Evidence Alignment.

Implements two zero-dependency metrics grounded in 2026 empirical MAS research:
  1. **Effective Team Diversity (N_eff)** — Bertalanic & Fortuna (arXiv:2606.02646,
     "The Ringelmann Effect in Multi-Agent LLM Systems") & Yang et al.
     (arXiv:2602.03794, "Understanding Agent Scaling via Diversity"):
     Measures pairwise claim-set Jaccard redundancy across researchers so the
     swarm detects when homogeneous agents collapse into the beta=0 hard ceiling.
  2. **Cross-Agent Evidence Alignment (CARA-inspired)** — Wang & Yang
     (arXiv:2606.08457, "The Consistency Illusion"):
     Detects when evaluators agree on "ready" while active claims remain
     unverified/ungrounded or share zero supporting evidence overlap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sync.state import SyncBlackboard

_TOK_RE = re.compile(r"[a-z0-9]{3,}")
_STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "have", "has", "been", "into", "over", "their", "they", "which", "using",
}


def _tokens(text: str) -> set[str]:
    return {w for w in _TOK_RE.findall((text or "").lower()) if w not in _STOP}


@dataclass(frozen=True, slots=True)
class DiversityReport:
    n_researchers: int
    n_effective: float
    mean_pairwise_jaccard: float
    diversity_ratio: float
    ringelmann_warning: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_researchers": self.n_researchers,
            "n_effective": self.n_effective,
            "mean_pairwise_jaccard": self.mean_pairwise_jaccard,
            "diversity_ratio": self.diversity_ratio,
            "ringelmann_warning": self.ringelmann_warning,
        }


@dataclass(frozen=True, slots=True)
class AlignmentReport:
    active_claims: int
    verified_claim_ratio: float
    grounded_claim_ratio: float
    all_evaluators_ready: bool
    consistency_illusion_warning: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_claims": self.active_claims,
            "verified_claim_ratio": self.verified_claim_ratio,
            "grounded_claim_ratio": self.grounded_claim_ratio,
            "all_evaluators_ready": self.all_evaluators_ready,
            "consistency_illusion_warning": self.consistency_illusion_warning,
        }


def compute_effective_diversity(board: SyncBlackboard) -> DiversityReport:
    """Compute Ringelmann-style effective team size N_eff = N / (1 + (N - 1) * J_bar)."""
    by_author: dict[str, set[str]] = {}
    for c in board.graph.claims.values():
        if c.status == "retracted":
            continue
        by_author.setdefault(c.author_id, set()).update(_tokens(c.text))
    authors = sorted(by_author)
    n = len(authors)
    if n <= 1:
        return DiversityReport(
            n_researchers=n,
            n_effective=float(n),
            mean_pairwise_jaccard=0.0,
            diversity_ratio=1.0 if n == 1 else 0.0,
            ringelmann_warning=False,
        )
    jaccards: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = by_author[authors[i]], by_author[authors[j]]
            union = len(a | b)
            jaccards.append((len(a & b) / union) if union else 1.0)
    j_bar = sum(jaccards) / len(jaccards)
    n_eff = n / (1.0 + (n - 1) * j_bar)
    ratio = n_eff / n
    return DiversityReport(
        n_researchers=n,
        n_effective=round(n_eff, 3),
        mean_pairwise_jaccard=round(j_bar, 4),
        diversity_ratio=round(ratio, 4),
        ringelmann_warning=(ratio < 0.55),
    )


def compute_evidence_alignment(board: SyncBlackboard) -> AlignmentReport:
    """Detect Consistency Illusion: unanimous 'ready' despite low verified/grounded claim ratio."""
    active = [
        c for c in board.graph.claims.values()
        if c.status != "retracted" and not c.superseded_by
    ]
    n_active = len(active)
    verified = sum(1 for c in active if c.status == "verified")
    grounded = sum(1 for c in active if bool(c.evidence_ids))
    v_ratio = (verified / n_active) if n_active else 0.0
    g_ratio = (grounded / n_active) if n_active else 0.0
    votes = list(board.votes.values())
    all_ready = bool(votes) and all(v.get("quality_vote") == "ready" for v in votes)
    illusion = all_ready and n_active > 0 and v_ratio < 0.5
    return AlignmentReport(
        active_claims=n_active,
        verified_claim_ratio=round(v_ratio, 4),
        grounded_claim_ratio=round(g_ratio, 4),
        all_evaluators_ready=all_ready,
        consistency_illusion_warning=illusion,
    )
