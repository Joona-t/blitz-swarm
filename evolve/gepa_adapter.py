"""GEPA adapter — wraps the gepa-ai/gepa library against blitz-swarm.

Anchor: arXiv 2507.19457 (ICLR 2026 oral) "GEPA: Reflective Prompt
Evolution Can Outperform Reinforcement Learning."

This module ships the adapter layer (no GEPA dependency required at
import time). The actual gepa.optimize() call lives in
scripts/optimize_prompts.py — that file imports gepa lazily and only
runs when Joona invokes the script.

EXPERIMENTAL, UNWIRED: `BlitzGEPAAdapter.evaluate` refuses unless
`[evolve] enabled = true`.

The adapter is responsible for:
    1. Loading swarm role prompts as a candidate dict
    2. Wrapping the bench as an evaluator
    3. Translating GEPA's reflective dataset format into per-role
       feedback drawn from quality_judge breakdowns
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from evolve import require_enabled


@dataclass(slots=True)
class SwarmTask:
    task_id: str
    topic: str
    domain: str
    expected_traits: dict
    judge_rubric: dict


@dataclass(slots=True)
class SwarmTrajectory:
    task: SwarmTask
    role_outputs: dict[str, str]
    judge_breakdown: dict[str, float]
    final_score: float
    failure_modes: list[str] = field(default_factory=list)


# Pluggable hooks
RunWithPromptsFn = Callable[[SwarmTask, dict[str, str]], SwarmTrajectory]
ScoreFn = Callable[[SwarmTrajectory, dict], float]


@dataclass(slots=True)
class BlitzGEPAAdapter:
    """Adapter exposing the GEPA-required surface.

    GEPA expects:
        adapter.evaluate(candidate, batch, capture_traces) ->
            EvaluationBatch(outputs, scores, trajectories)
        adapter.make_reflective_dataset(candidate, eval_batch, components) ->
            dict[component_name, list[reflection_example]]

    We provide a lightweight in-process implementation. The full
    gepa.api.GEPAAdapter integration lives in scripts/optimize_prompts.py.
    """

    run_fn: RunWithPromptsFn
    score_fn: ScoreFn
    blitz_cfg: Any = None          # BlitzConfig for the [evolve] gate; None = blitz.toml
    # v0.5 WP4 safeguards:
    # - single_slot_target (Nguyen 2609.02889): optimize one prompt slot at a time.
    # - critique_word_cap (Kenton 2608.17776): cap reflective critique at 150 words
    #   to prevent reward hacking of the prompt optimizer.
    single_slot_target: str | None = None
    critique_word_cap: int = 150

    def evaluate(
        self,
        candidate: dict[str, str],
        batch: list[SwarmTask],
        *,
        capture_traces: bool = True,
    ) -> dict:
        require_enabled(self.blitz_cfg, what="evolve.gepa_adapter.BlitzGEPAAdapter.evaluate")
        outputs: list[str] = []
        scores: list[float] = []
        trajectories: list[SwarmTrajectory | None] = []
        for task in batch:
            traj = self.run_fn(task, candidate)
            score = self.score_fn(traj, task.judge_rubric)
            outputs.append(traj.role_outputs.get("synthesizer", ""))
            scores.append(score)
            trajectories.append(traj if capture_traces else None)
        return {
            "outputs": outputs,
            "scores": scores,
            "trajectories": trajectories,
        }

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: dict,
        components_to_update: list[str],
    ) -> dict[str, list[dict]]:
        """Per-component reflection examples GEPA's reflection_lm rewrites.

        Honours `single_slot_target` (Nguyen 2609.02889) when set, updating
        only that prompt slot to avoid diluting optimization budget.
        """
        targets = (
            [self.single_slot_target]
            if self.single_slot_target and self.single_slot_target in components_to_update
            else list(components_to_update)
        )
        result: dict[str, list[dict]] = {comp: [] for comp in targets}
        for traj, score, out in zip(
            eval_batch["trajectories"], eval_batch["scores"], eval_batch["outputs"]
        ):
            if traj is None:
                continue
            for comp in targets:
                role_output = traj.role_outputs.get(comp, "")
                result[comp].append({
                    "Inputs": {"task": traj.task.topic, "domain": traj.task.domain},
                    "Generated Output": role_output[:2000],
                    "Feedback": self._build_feedback(traj, comp, score),
                })
        return result

    def _build_feedback(
        self, traj: SwarmTrajectory, component: str, score: float,
    ) -> str:
        """Build feedback string capped at `critique_word_cap` words (Kenton 2608.17776)."""
        parts: list[str] = []
        parts.append(f"Score: {score:.2f}")
        if traj.judge_breakdown:
            dims = ", ".join(
                f"{k}={v:.1f}" for k, v in traj.judge_breakdown.items()
            )
            parts.append(f"Per-dim: {dims}")
        if traj.failure_modes:
            parts.append("Failure modes: " + ", ".join(traj.failure_modes))
        # Component-specific hint
        if "researcher" in component:
            parts.append("Suggestion: deeper grounded citations + concrete numeric specifics.")
        elif "critic" in component:
            parts.append("Suggestion: isolate the decisive crux, demand evidence.")
        elif "synthesizer" in component:
            parts.append("Suggestion: preserve grounded minority findings; resolve cruxes explicitly.")
        raw = "\n".join(parts)
        cap = max(10, int(self.critique_word_cap or 150))
        words = raw.split()
        if len(words) > cap:
            return " ".join(words[:cap])
        return raw


class ChangePointStopper:
    """Anytime-valid plateau/regression stopper for GEPA runs (Yin 2610.04756).

    Tracks held-out evaluation scores per iteration, halts after `patience`
    iterations without improvement exceeding `min_delta`, and identifies the
    best historical iteration index to return.
    """

    def __init__(self, *, patience: int = 3, min_delta: float = 0.01) -> None:
        self.patience = max(1, int(patience))
        self.min_delta = float(min_delta)
        self.scores: list[float] = []
        self.best_idx: int = -1
        self.best_score: float = float("-inf")
        self._stale: int = 0

    def observe(self, score: float) -> bool:
        """Record iteration score; return True when the run should stop."""
        idx = len(self.scores)
        s = float(score)
        self.scores.append(s)
        if s > self.best_score + self.min_delta:
            self.best_score = s
            self.best_idx = idx
            self._stale = 0
            return False
        self._stale += 1
        return self._stale >= self.patience


def load_role_prompts(
    role_files: dict[str, Path],
) -> dict[str, str]:
    """Load role prompts from disk into a candidate dict for GEPA."""
    return {role: path.read_text(encoding="utf-8") for role, path in role_files.items()}
