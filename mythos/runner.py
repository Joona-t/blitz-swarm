"""Mythos Swarm — main orchestration loop.

Plan → execute (parallel) → verify → either accept or replan, up to
max_replans rounds. Hard cost ceiling enforced. Every phase writes its
artifacts to disk so a partial run is still useful for debugging.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import artifact as artifact_mod
from . import planner as planner_mod
from . import verifier as verifier_mod
from .executor import ExecutorOutput, run_executors_parallel
from .planner import Plan
from .policies import MYTHOS_ROLES, CostBudget, MythosConfig
from .verifier import Verification


def _fmt_cost(cost: float | None) -> str:
    """`$0.0123` for a known cost, `n/a` when the provider did not report one."""
    return "n/a" if cost is None else f"${cost:.4f}"


def _sum_known(costs) -> float | None:
    """Sum of the costs that are known; None when none of them is."""
    known = [c for c in costs if c is not None]
    return sum(known) if known else None


@dataclass
class MythosResult:
    task: str
    status: str                        # "passed" | "exhausted_replans" | "cost_exceeded" | "planner_failed"
    rounds: int                        # number of plan-exec-verify cycles run
    final_plan: Plan
    final_executor_outputs: list[ExecutorOutput]
    final_verification: Verification
    cost_usd: float
    wall_clock_s: float
    run_dir: Path
    history: list[dict] = field(default_factory=list)   # per-round summary

    def summary_dict(self) -> dict:
        return {
            "task": self.task,
            "status": self.status,
            "rounds": self.rounds,
            "cost_usd": round(self.cost_usd, 4),
            "wall_clock_s": round(self.wall_clock_s, 1),
            "run_dir": str(self.run_dir),
            "final_verdict": self.final_verification.verdict,
            "history": self.history,
        }



def describe_models(cfg: MythosConfig) -> str:
    """`planner=<model>(tier,effort) | ...` resolved for the active backend;
    resolution errors are shown inline (dry-run friendly, no model call)."""
    from backends.models import ModelResolutionError  # noqa: PLC0415
    from config import load_config  # noqa: PLC0415
    from ._invoke import resolve_role_model  # noqa: PLC0415

    try:
        blitz_cfg = load_config()
    except Exception as exc:  # malformed blitz.toml: say so, do not guess
        return f"config error: {exc}"
    parts = []
    for role in MYTHOS_ROLES:
        try:
            r = resolve_role_model(role, cfg.tier_for(role), blitz_cfg, mode_backend=cfg.backend or None)
            parts.append(f"{role}={r.model} ({r.backend_id}:{r.tier}, effort={r.effort or '-'})")
        except ModelResolutionError as exc:
            parts.append(f"{role}=! {exc}")
    return " | ".join(parts)

# ---------------------------------------------------------------------------
# G-Memory (use_memory): prior findings in, verified-artifact summary out
# ---------------------------------------------------------------------------


def _memory_open(cfg: MythosConfig):
    """The shared G-Memory store (blitz.toml [storage] sqlite_path), or None."""
    if not cfg.use_memory:
        return None
    try:
        from gmemory.store import MemoryStore  # noqa: PLC0415
        return MemoryStore.open_default()
    except Exception as exc:  # memory is optional; the run must not die here
        print(f"  Memory: unavailable ({exc}); running without prior findings")
        return None


def _memory_retrieve(store, task: str) -> str:
    """Fenced `## Relevant prior findings` block for the planner ("" when none)."""
    if store is None:
        return ""
    try:
        context, result = store.context_for(task)
        print(f"  Memory: {len(result.insights)} insights, "
              f"{len(result.related_queries)} related queries for the planner")
        return context
    except Exception as exc:
        print(f"  Memory: retrieval failed ({exc})")
        return ""


def _memory_persist(store, result: MythosResult) -> None:
    """Store the run as a query node (status-tagged) and, when the verifier
    passed, the verified-artifact summary as an insight CANDIDATE -- the
    N=3 distinct-query promotion gate decides if it ever becomes an insight."""
    if store is None:
        return
    try:
        verification = result.final_verification
        executors = [{
            "agent_id": f"executor[{o.spec_id}]",
            "findings": o.deliverable,
            "key_points": [],               # deliverables are traces, not lessons
            "confidence": o.confidence,
        } for o in result.final_executor_outputs]
        verifier = {
            "agent_id": "verifier",
            "findings": verification.summary,
            "confidence": verification.confidence,
            # Only a PASSED artifact's summary may become a lesson.
            "key_points": [verification.summary] if result.status == "passed" and verification.summary else [],
        }
        report = store.persist_task(
            result.task,
            "resolved" if result.status == "passed" else "failed",
            [executors, [verifier]],
            n_agents=len(executors) + 2,
            cost_usd=result.cost_usd if result.cost_usd else None,
            wall_clock_s=result.wall_clock_s,
            quality_score=verification.confidence if result.status == "passed" else None,
            tags=["swarm:mythos", f"meta:status={result.status}"],
        )
        print(f"  Memory: stored query {report.query_id[:8]} | "
              f"{len(report.candidate_ids)} candidates, {len(report.promoted_ids)} promoted | "
              f"vectors: {report.vector_source}")
    except Exception as exc:
        print(f"  Memory: persistence failed ({exc})")
    finally:
        store.close()


async def run_mythos(task: str, config: MythosConfig | None = None) -> MythosResult:
    """Run the full Mythos loop on a task.

    Lifecycle:
        [memory: prior findings] → plan → execute → verify
        if needs_work and budget allows → replan → execute → verify (up to max_replans)
        else → finalize → [memory: verified summary as insight candidate]
    """
    cfg = config or MythosConfig()
    store = _memory_open(cfg)
    prior_findings = _memory_retrieve(store, task)
    result = await _run_mythos_loop(task, cfg, prior_findings)
    _memory_persist(store, result)
    return result


async def _run_mythos_loop(task: str, cfg: MythosConfig, prior_findings: str = "") -> MythosResult:
    """plan → execute → verify → maybe replan; memory-free."""
    budget = CostBudget(ceiling_usd=cfg.cost_ceiling_usd, token_ceiling=cfg.token_ceiling)

    run_dir = artifact_mod.make_run_dir(task, cfg.output_dir)
    t_start = time.monotonic()

    print(f"\n{'='*60}")
    print(f"MYTHOS SWARM — {task}")
    print(f"Run dir: {run_dir}")
    print(f"Budget:  ${budget.ceiling_usd:.2f} | tokens: {budget.token_ceiling or 'unlimited'} | "
          f"max replans: {cfg.max_replans} | "
          f"max executors: {cfg.max_executors}")
    print(f"Models:  {describe_models(cfg)}")
    print(f"{'='*60}\n")

    history: list[dict] = []

    # --- Initial planning round ---
    print(f"--- Round 0: Planner ---")
    t0 = time.monotonic()
    plan = planner_mod.decompose(task, cfg, prior_findings=prior_findings)
    budget.charge(plan.cost_usd, tokens=plan.tokens)
    print(f"  Planner done [{time.monotonic()-t0:.1f}s] "
          f"cost={_fmt_cost(plan.cost_usd)} budget=${budget.spent_usd:.2f}/${budget.ceiling_usd:.2f}")

    if plan.error or not plan.sub_specs:
        # Couldn't even produce an initial plan
        empty_v = Verification(
            verdict="needs_work",
            invariant_results=[],
            spec_results=[],
            required_fixes=[],
            summary=f"Planner failed: {plan.error or 'no sub-specs returned'}",
            confidence=0.0,
        )
        artifact_mod.write_plan(run_dir, plan, round_n=0)
        artifact_mod.write_verification(run_dir, empty_v, round_n=0)
        artifact_mod.write_final_artifact(
            run_dir, task, plan, [], empty_v, status="planner_failed",
        )
        result = MythosResult(
            task=task, status="planner_failed", rounds=0,
            final_plan=plan, final_executor_outputs=[],
            final_verification=empty_v,
            cost_usd=budget.spent_usd,
            wall_clock_s=time.monotonic() - t_start,
            run_dir=run_dir,
            history=history,
        )
        artifact_mod.write_run_summary(run_dir, result.summary_dict())
        _print_summary(result)
        return result

    artifact_mod.write_plan(run_dir, plan, round_n=0)

    # Cap sub-specs at max_executors (defensive — schema also enforces)
    if len(plan.sub_specs) > cfg.max_executors:
        print(f"  Plan had {len(plan.sub_specs)} sub-specs; capping to {cfg.max_executors}")
        plan.sub_specs = plan.sub_specs[: cfg.max_executors]

    # --- Iterate: execute → verify → maybe replan ---
    executor_outputs: list[ExecutorOutput] = []
    verification: Verification | None = None
    round_n = 0

    for round_n in range(cfg.max_replans + 1):
        # --- Cost ceiling check before executors ---
        if budget.exceeded():
            return _finalize_aborted(
                "tokens_exceeded" if budget.tokens_exceeded() else "cost_exceeded", task, plan, executor_outputs, verification,
                budget, round_n, run_dir, history, t_start,
            )

        # --- Execute (parallel) ---
        print(f"--- Round {round_n}: Executors ({len(plan.sub_specs)} parallel) ---")
        t0 = time.monotonic()
        executor_outputs = await run_executors_parallel(plan.sub_specs, cfg)
        for o in executor_outputs:
            budget.charge(o.cost_usd, tokens=o.tokens)
        elapsed = time.monotonic() - t0
        round_exec_cost = _sum_known(o.cost_usd for o in executor_outputs)
        print(f"  Executors done [{elapsed:.1f}s] cost={_fmt_cost(round_exec_cost)} "
              f"budget=${budget.spent_usd:.2f}/${budget.ceiling_usd:.2f}")
        artifact_mod.write_executors(run_dir, executor_outputs, round_n=round_n)

        if budget.exceeded():
            return _finalize_aborted(
                "tokens_exceeded" if budget.tokens_exceeded() else "cost_exceeded", task, plan, executor_outputs, verification,
                budget, round_n, run_dir, history, t_start,
            )

        # --- Verify ---
        print(f"--- Round {round_n}: Verifier ---")
        t0 = time.monotonic()
        verification = verifier_mod.verify(task, plan, executor_outputs, cfg)
        budget.charge(verification.cost_usd, tokens=verification.tokens)
        print(f"  Verifier done [{time.monotonic()-t0:.1f}s] "
              f"verdict={verification.verdict} cost={_fmt_cost(verification.cost_usd)} "
              f"budget=${budget.spent_usd:.2f}/${budget.ceiling_usd:.2f}")
        for note in verification.gate_notes:
            print(f"  Verifier gate: {note}")
        artifact_mod.write_verification(run_dir, verification, round_n=round_n)

        round_in_tok = (
            int(getattr(plan, "input_tokens", 0) or 0)
            + sum(int(getattr(o, "input_tokens", 0) or 0) for o in executor_outputs)
            + int(getattr(verification, "input_tokens", 0) or 0)
        )
        round_out_tok = (
            int(getattr(plan, "output_tokens", 0) or 0)
            + sum(int(getattr(o, "output_tokens", 0) or 0) for o in executor_outputs)
            + int(getattr(verification, "output_tokens", 0) or 0)
        )
        history.append({
            "round": round_n,
            "verdict": verification.verdict,
            "exec_cost_usd": None if round_exec_cost is None else round(round_exec_cost, 4),
            "verifier_cost_usd": None if verification.cost_usd is None else round(verification.cost_usd, 4),
            "cumulative_cost_usd": round(budget.spent_usd, 4),
            "input_tokens": round_in_tok,
            "output_tokens": round_out_tok,
        })

        # --- Decide: pass, replan, or out of rounds ---
        if verification.passed:
            return _finalize_passed(
                task, plan, executor_outputs, verification,
                budget, round_n, run_dir, history, t_start,
            )

        if round_n >= cfg.max_replans:
            print(f"  Max replans ({cfg.max_replans}) reached. Finalizing as exhausted_replans.\n")
            break

        if budget.exceeded():
            return _finalize_aborted(
                "tokens_exceeded" if budget.tokens_exceeded() else "cost_exceeded", task, plan, executor_outputs, verification,
                budget, round_n, run_dir, history, t_start,
            )

        # --- Replan ---
        print(f"--- Round {round_n+1}: Replanner ---")
        t0 = time.monotonic()
        prev_plan = plan
        plan = planner_mod.replan(
            task, prev_plan,
            [o.to_dict() for o in executor_outputs],
            verification.to_dict(),
            cfg,
        )
        budget.charge(plan.cost_usd, tokens=plan.tokens)
        print(f"  Replan done [{time.monotonic()-t0:.1f}s] "
              f"cost={_fmt_cost(plan.cost_usd)} budget=${budget.spent_usd:.2f}/${budget.ceiling_usd:.2f}")
        artifact_mod.write_plan(run_dir, plan, round_n=round_n + 1)

        if plan.error or not plan.sub_specs:
            print(f"  Replan failed: {plan.error or 'no sub-specs'}. Finalizing.")
            break

        if len(plan.sub_specs) > cfg.max_executors:
            plan.sub_specs = plan.sub_specs[: cfg.max_executors]

    # Fell through the loop = exhausted replans
    return _finalize_aborted(
        "exhausted_replans", task, plan, executor_outputs, verification,
        budget, round_n, run_dir, history, t_start,
    )


def _finalize_passed(
    task, plan, executor_outputs, verification,
    budget, round_n, run_dir, history, t_start,
) -> MythosResult:
    artifact_mod.write_final_artifact(
        run_dir, task, plan, executor_outputs, verification, status="passed",
    )
    result = MythosResult(
        task=task,
        status="passed",
        rounds=round_n + 1,
        final_plan=plan,
        final_executor_outputs=executor_outputs,
        final_verification=verification,
        cost_usd=budget.spent_usd,
        wall_clock_s=time.monotonic() - t_start,
        run_dir=run_dir,
        history=history,
    )
    artifact_mod.write_run_summary(run_dir, result.summary_dict())
    artifact_mod.write_metrics(run_dir, _build_metrics(history, budget, t_start))
    _print_summary(result)
    return result


def _finalize_aborted(
    status, task, plan, executor_outputs, verification,
    budget, round_n, run_dir, history, t_start,
) -> MythosResult:
    if verification is None:
        verification = Verification(
            verdict="needs_work",
            invariant_results=[],
            spec_results=[],
            required_fixes=[f"Run aborted before verification ({status})"],
            summary=f"Aborted: {status}",
            confidence=0.0,
        )
    artifact_mod.write_final_artifact(
        run_dir, task, plan, executor_outputs, verification, status=status,
    )
    result = MythosResult(
        task=task,
        status=status,
        rounds=round_n + 1 if executor_outputs else 0,
        final_plan=plan,
        final_executor_outputs=executor_outputs,
        final_verification=verification,
        cost_usd=budget.spent_usd,
        wall_clock_s=time.monotonic() - t_start,
        run_dir=run_dir,
        history=history,
    )
    artifact_mod.write_run_summary(run_dir, result.summary_dict())
    artifact_mod.write_metrics(run_dir, _build_metrics(history, budget, t_start))
    _print_summary(result)
    return result


def _build_metrics(history, budget, t_start) -> dict:
    # Token totals (C6): jobs/blitz_upgrade._read_mythos_tokens reads
    # "total_input_tokens"/"total_output_tokens" from this metrics.json.
    # We sum per-round usage from the history entries — accepting either
    # top-level "input_tokens"/"output_tokens" or the same keys nested
    # under "usage". NOTE: today run_mythos's round records carry only
    # cost fields (ExecutorOutput/Verification drop the per-call
    # input_tokens/output_tokens that mythos._invoke.InvokeResult
    # captures), so these sums are honestly 0 until usage is threaded
    # into the round records — we sum what exists, never fabricate.
    def _tok(entry: dict, key: str) -> int:
        val = entry.get(key)
        if val is None:
            usage = entry.get("usage")
            if isinstance(usage, dict):
                val = usage.get(key)
        try:
            return int(val or 0)
        except (TypeError, ValueError):
            return 0

    total_input_tokens = 0
    total_output_tokens = 0
    for entry in history or []:
        if not isinstance(entry, dict):
            continue
        total_input_tokens += _tok(entry, "input_tokens")
        total_output_tokens += _tok(entry, "output_tokens")

    return {
        "rounds": history,
        "total_cost_usd": round(budget.spent_usd, 4),
        "cost_ceiling_usd": budget.ceiling_usd,
        "token_ceiling": budget.token_ceiling,
        "tokens_spent": budget.tokens_spent,
        "wall_clock_s": round(time.monotonic() - t_start, 1),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
    }


def _print_summary(result: MythosResult) -> None:
    print(f"\n{'='*60}")
    print(f"MYTHOS RUN COMPLETE — status: {result.status}")
    print(f"  rounds: {result.rounds}")
    print(f"  cost:   ${result.cost_usd:.4f} (provider-reported cost only; unknown cost is n/a, never 0)")
    print(f"  wall:   {result.wall_clock_s:.1f}s")
    print(f"  output: {result.run_dir}")
    print(f"{'='*60}\n")
