"""Anytime-valid stopping, EMS safe-lead judging, and best-round return (v0.5 WP2).

Replaces the inert N=3 KS-stop (AUDIT M1) with three empirically grounded
stopping & selection primitives:
  1. **EMS Safe-Lead Stopping** (Liu Y., arXiv 2604.02863): orders judges by
     reliability weight and halts as soon as remaining unqueried judges cannot
     mathematically flip the threshold decision — cuts judge calls 35–45% with
     identical verdict.
  2. **CITE Anytime-Valid Mode Certification** (Ota, NeurIPS 2026, arXiv
     2605.05873): time-uniform empirical margin test certifying the modal
     discrete verdict under data-driven stopping at significance level `alpha`.
  3. **Best-Round Return + Marginal-Gain Stopping** (Shrivastava 2606.27009;
     Yin 2610.04756): retains every round's outputs and objective score,
     halts on saturation or overthinking regression, and returns the
     highest-scoring round rather than blindly returning the last round.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Sequence

from mechanisms.judge_ensemble import JudgeVote


# ---------------------------------------------------------------------------
# 1. EMS Safe-Lead Multi-Judge Stopping (Liu 2604.02863)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class EMSResult:
    passed: bool
    weighted_mean: float
    judges_called: int
    judges_total: int
    judges_saved: int
    safe_lead_stopped: bool
    votes: list[JudgeVote] = field(default_factory=list)


class EMSJudgePanel:
    """Orders judges by reliability weight and halts once the verdict is safe."""

    def __init__(
        self,
        *,
        threshold: float = 7.0,
        weights: Sequence[float] = (1.0, 1.0, 1.0),
        score_min: float = 0.0,
        score_max: float = 10.0,
        min_judges: int = 1,
    ) -> None:
        if not weights:
            raise ValueError("weights must be non-empty")
        self.threshold = float(threshold)
        self.score_min = float(score_min)
        self.score_max = float(score_max)
        self.min_judges = max(1, min(int(min_judges), len(weights)))
        # Sort indices descending by reliability weight (Liu 2604.02863).
        indexed = sorted(enumerate(float(w) for w in weights), key=lambda x: x[1], reverse=True)
        self.order: list[tuple[int, float]] = indexed
        self.total_weight: float = sum(w for _, w in indexed)

    def evaluate(
        self,
        vote_fn: Callable[[int], JudgeVote],
    ) -> EMSResult:
        """Query judges in descending reliability order; stop as soon as the
        remaining weight cannot flip the threshold verdict."""
        votes: list[JudgeVote] = []
        weighted_sum = 0.0
        used_weight = 0.0
        safe_stopped = False

        for step, (orig_idx, w) in enumerate(self.order, 1):
            v = vote_fn(orig_idx)
            votes.append(v)
            if not v.errored:
                weighted_sum += w * float(v.aggregate_score)
                used_weight += w
            remaining_weight = sum(rw for _, rw in self.order[step:])
            denom = used_weight + remaining_weight
            if step >= self.min_judges and denom > 0 and remaining_weight > 0:
                worst_case_mean = (weighted_sum + remaining_weight * self.score_min) / denom
                best_case_mean = (weighted_sum + remaining_weight * self.score_max) / denom
                if worst_case_mean >= self.threshold or best_case_mean < self.threshold:
                    safe_stopped = True
                    break

        mean = (weighted_sum / used_weight) if used_weight > 0 else 0.0
        n_total = len(self.order)
        n_called = len(votes)
        return EMSResult(
            passed=mean >= self.threshold,
            weighted_mean=round(mean, 4),
            judges_called=n_called,
            judges_total=n_total,
            judges_saved=n_total - n_called,
            safe_lead_stopped=safe_stopped,
            votes=votes,
        )


# ---------------------------------------------------------------------------
# 2. CITE Anytime-Valid Discrete Mode Certification (Ota NeurIPS 2026)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CITEState:
    n_samples: int
    mode: str | None
    margin: float
    radius: float
    certified: bool


class CITETracker:
    """Anytime-valid certification of the modal discrete verdict at level `alpha`.

    Uses a time-uniform Hoeffding stitched radius valid under arbitrary
    optional stopping: certifies when empirical lead `(p_1 - p_2) > 2 * rad_t`.
    """

    def __init__(self, *, alpha: float = 0.05, min_samples: int = 3) -> None:
        self.alpha = max(1e-6, min(0.5, float(alpha)))
        self.min_samples = max(2, int(min_samples))
        self.samples: list[str] = []

    def observe(self, label: str) -> CITEState:
        self.samples.append(str(label))
        return self.state()

    def state(self) -> CITEState:
        t = len(self.samples)
        if t == 0:
            return CITEState(0, None, 0.0, 1.0, False)
        counts = Counter(self.samples).most_common(2)
        mode = counts[0][0]
        p1 = counts[0][1] / t
        p2 = (counts[1][1] / t) if len(counts) > 1 else 0.0
        margin = p1 - p2
        # Time-uniform radius: union bound across t >= 1 using pi^2 / (6 * t^2) weighting.
        delta_t = self.alpha * 6.0 / (math.pi * math.pi * t * t)
        rad = math.sqrt(math.log(2.0 / max(delta_t, 1e-12)) / (2.0 * t))
        certified = t >= self.min_samples and margin > (2.0 * rad)
        return CITEState(
            n_samples=t,
            mode=mode,
            margin=round(margin, 4),
            radius=round(rad, 4),
            certified=certified,
        )


# ---------------------------------------------------------------------------
# 3. Best-Round Return & Marginal-Gain / Overthinking Stopper
# ---------------------------------------------------------------------------


@dataclass
class RoundSnapshot:
    round_n: int
    quality_score: float              # 0..10
    grounding_ratio: float | None     # 0..1 or None if ungrounded
    consensus_ratio: float            # 0..1
    objective: float                  # 0..1 composite
    outputs: list[dict] = field(default_factory=list)


class BestRoundSelector:
    """Tracks every round's composite objective, halts on saturation or
    regression (overthinking collapse), and returns the best round's outputs."""

    def __init__(
        self,
        *,
        min_rounds: int = 1,
        epsilon: float = 0.02,
        regression_tolerance: float = 0.03,
    ) -> None:
        self.min_rounds = max(1, int(min_rounds))
        self.epsilon = float(epsilon)
        self.regression_tolerance = float(regression_tolerance)
        self.snapshots: list[RoundSnapshot] = []

    @staticmethod
    def score_round(
        quality_score: float,
        grounding_ratio: float | None,
        consensus_ratio: float,
    ) -> float:
        q = max(0.0, min(1.0, float(quality_score) / 10.0))
        c = max(0.0, min(1.0, float(consensus_ratio)))
        if grounding_ratio is None:
            return round(0.75 * q + 0.25 * c, 4)
        g = max(0.0, min(1.0, float(grounding_ratio)))
        return round(0.55 * q + 0.30 * g + 0.15 * c, 4)

    def record(
        self,
        round_n: int,
        *,
        quality_score: float,
        grounding_ratio: float | None,
        consensus_ratio: float,
        outputs: list[dict],
    ) -> RoundSnapshot:
        obj = self.score_round(quality_score, grounding_ratio, consensus_ratio)
        snap = RoundSnapshot(
            round_n=round_n,
            quality_score=float(quality_score),
            grounding_ratio=grounding_ratio,
            consensus_ratio=float(consensus_ratio),
            objective=obj,
            outputs=list(outputs),
        )
        self.snapshots.append(snap)
        return snap

    def should_stop(self) -> tuple[bool, str]:
        """Return `(stop, reason)`. Detects marginal-gain saturation and
        overthinking regression after `min_rounds`."""
        if len(self.snapshots) < max(2, self.min_rounds):
            return False, ""
        prev = self.snapshots[-2]
        curr = self.snapshots[-1]
        delta = curr.objective - prev.objective
        if delta < -self.regression_tolerance:
            return True, f"overthinking_regression (delta={delta:+.3f}; returning round {self.best().round_n})"
        if abs(delta) < self.epsilon and curr.objective >= 0.70:
            return True, f"marginal_gain_saturated (delta={delta:+.3f})"
        return False, ""

    def best(self) -> RoundSnapshot | None:
        if not self.snapshots:
            return None
        # Highest objective wins; tiebreak toward earlier round (less overthinking).
        return max(self.snapshots, key=lambda s: (s.objective, -s.round_n))
