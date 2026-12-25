"""Live Reactive Synchronized Swarm Engine (`--mode sync`, Blitz-Swarm v0.6).

Brings the founding BLITZ-SWARM vision ("No waves. All agents live. Shared
live blackboard. Iterate together until consensus.") to life on top of v0.5's
grounding, CascadeGuard, blinded evaluation, Select-Then-Patch synthesis,
post-synthesis faithfulness audit, and G-Memory persistence.

Key properties:
  1. Zero artificial Round-1 wave barrier: evaluators wake reactively the
     instant the first researcher publishes claims onto `SyncBlackboard`.
  2. Surgical challenge-response: a challenge wakes ONLY the challenged claim's
     author (unchallenged agents stay asleep at 0 token cost).
  3. Bounded concurrency (`asyncio.Semaphore`) prevents CPU/RAM oversubscription.
  4. Provable termination: hard per-agent cycle budgets, quiescence detection,
     global wall-clock timeout, and clean `shutdown` event broadcast.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agents import BlitzAgent, plan_agents
from backends import AgentBackend
from backends.models import resolve_model
from consensus import check_consensus, extract_dissent, should_override_holdout
from grounding import (
    EvidenceStore,
    GroundingEngine,
    audit_synthesis,
    format_post_audit_appendix,
    plan_and_retrieve,
    verify_agent_output_grounding,
)
from mechanisms.cascade_guard import CascadeGuard
from mechanisms.crux import _query_from_text
from metrics import METRICS_PATH, MetricsCollector
from sync.concurrency import resolve_max_concurrency
from sync.state import ClaimNode, SyncBlackboard

_HANDLE_RE = re.compile(r"\[S(\d+)\]")
_RETRACT_RE = re.compile(r"\b(?:retract(?:ed|ing)?|withdraw(?:n|ing)?|cannot verify|unsupport(?:ed|able))\b", re.I)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class SyncRunSummary:
    """Structured telemetry returned alongside the saved markdown report."""

    filepath: Path
    trace_path: Path
    topic: str
    convergence_reason: str
    consensus_reached: bool
    override_applied: bool
    revisions: int
    events_count: int
    claim_counts: dict[str, int]
    challenges_raised: int
    challenges_resolved: int
    invocations: int
    peak_concurrency: int
    wall_clock_s: float
    early_evaluator_start: bool  # True when an evaluator started before all researchers finished
    agent_cycles: dict[str, int] = field(default_factory=dict)


def _extract_claims_from_output(output: dict[str, Any], *, max_claims: int = 6) -> list[tuple[str, list[str]]]:
    """Extract (claim_text, cited_handles) pairs from a researcher output."""
    claims: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    g_info = output.get("_grounding") or {}
    verified_handles = set(g_info.get("cited_source_ids") or [])

    def _add(raw: str) -> None:
        clean = " ".join((raw or "").split()).strip()
        if len(clean) < 12:
            return
        key = clean.lower()[:120]
        if key in seen:
            return
        seen.add(key)
        inline = [f"S{m}" for m in _HANDLE_RE.findall(clean)]
        handles = sorted(set(inline) | (verified_handles if not inline and verified_handles else set()))
        claims.append((clean[:400], handles))

    for kp in output.get("key_points") or []:
        _add(str(kp))
        if len(claims) >= max_claims:
            return claims

    if not claims:
        findings = str(output.get("findings") or "")
        for sent in _SENTENCE_SPLIT_RE.split(findings):
            _add(sent)
            if len(claims) >= max_claims:
                break
    return claims


def _pick_claim_for_issue(issue: str, claims: list[ClaimNode]) -> ClaimNode | None:
    """Match an evaluator gap/note to the most relevant active claim."""
    active = [c for c in claims if c.status != "retracted"]
    if not active:
        return None
    # Explicit claim_id mention wins immediately.
    for c in active:
        if c.claim_id in issue:
            return c
    issue_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", issue or "")}
    best: ClaimNode | None = None
    best_score = -1
    for c in active:
        c_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", c.text)}
        overlap = len(issue_words & c_words)
        # Slight tie-break preference for unverified/proposed claims.
        bonus = 1 if c.status == "proposed" else 0
        score = overlap * 2 + bonus
        if score > best_score:
            best_score = score
            best = c
    return best


async def run_sync_swarm(
    topic: str,
    *,
    max_cycles: int = 3,
    use_redis: bool = True,
    backend_id: str | None = None,
    quality_profile: str | None = None,
    sandbox: str | None = None,
    use_selector: bool | None = None,
    use_cascade_guard: bool | None = None,
    use_grounding: bool | None = None,
    use_post_audit: bool | None = None,
    use_llm_plan: bool = True,
    grounding_fetch=None,
    citation_fetch=None,
    max_concurrency: int | None = None,
    coalesce_ms: int | None = None,
    sync_timeout_s: float | None = None,
    backend: AgentBackend | None = None,
) -> SyncRunSummary:
    """Run the live reactive Agentic Synchronisation swarm (`--mode sync`)."""
    # Lazy import from orchestrator avoids circular imports at module load time.
    import orchestrator as orch  # noqa: PLC0415

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    runtime_cfg = orch.load_config()
    scratch_dir = orch.scratch_cwd(run_id)
    profile = quality_profile or runtime_cfg.swarm.quality_profile
    context_budget = int(getattr(runtime_cfg.swarm, "context_budget_chars", 0) or orch.MAX_CONTEXT_CHARS)
    _, selected_backend, provider, resolved_sandbox = orch._backend_settings(
        cfg=runtime_cfg,
        backend_id=backend_id,
        sandbox=sandbox,
    )
    rt_backend = backend or orch._make_runtime_backend(
        cfg=runtime_cfg,
        backend_id=selected_backend,
        sandbox=resolved_sandbox,
    )

    sync_cfg = getattr(runtime_cfg, "sync", None)
    effective_cycles = max(1, int(max_cycles or getattr(sync_cfg, "max_agent_cycles", 3) or 3))
    effective_coalesce_s = max(
        0.0,
        (coalesce_ms if coalesce_ms is not None else int(getattr(sync_cfg, "coalesce_ms", 25))) / 1000.0,
    )
    effective_timeout_s = float(
        sync_timeout_s if sync_timeout_s is not None else getattr(sync_cfg, "timeout_seconds", 600)
    )
    effective_concurrency = resolve_max_concurrency(max_concurrency, runtime_cfg)

    guard_enabled = orch._feature_enabled(
        profile=profile,
        configured=runtime_cfg.guard.enabled,
        override=use_cascade_guard,
        name="cascade_guard",
    )
    selector_enabled = orch._feature_enabled(
        profile=profile,
        configured=runtime_cfg.selector.enabled,
        override=use_selector,
        name="selector",
    )
    grounding_enabled = orch._feature_enabled(
        profile=profile,
        configured=runtime_cfg.grounding.enabled,
        override=use_grounding,
        name="grounding",
    )
    post_audit_enabled = orch._feature_enabled(
        profile=profile,
        configured=runtime_cfg.deliberation.post_synthesis_audit,
        override=use_post_audit,
        name="post_synthesis_audit",
    )
    blind_evaluators = bool(runtime_cfg.deliberation.blind_evaluators)

    evidence_store = EvidenceStore()
    grounding_engine: GroundingEngine | None = None
    if grounding_enabled:
        cache_p = runtime_cfg.grounding.cache_path
        resolved_cache = (
            (Path(__file__).resolve().parent.parent / cache_p)
            if cache_p and not Path(cache_p).is_absolute()
            else (Path(cache_p) if cache_p else None)
        )
        grounding_engine = GroundingEngine(
            providers=tuple(runtime_cfg.grounding.providers),
            fetch=grounding_fetch,
            cache_path=resolved_cache,
            offline=bool(runtime_cfg.grounding.offline),
            max_results_per_query=int(runtime_cfg.grounding.max_results_per_query),
        )

    guard = None
    if guard_enabled:
        guard = CascadeGuard.from_config(runtime_cfg, selected_backend)
        if grounding_enabled:
            guard.cfg.corroboration_enabled = False

    agents = plan_agents(
        topic,
        use_llm=use_llm_plan,
        domain=runtime_cfg.swarm.domain,
        persona_critics=runtime_cfg.swarm.persona_critics,
        backend_id=selected_backend,
        sandbox=resolved_sandbox,
        max_agents=runtime_cfg.swarm.max_agents,
        include_quality_judge=True,
    )
    researchers = [a for a in agents if a.role == "researcher"]
    evaluators = [a for a in agents if a.role in ("critic", "fact_checker", "quality_judge")]
    synthesizer_agents = [a for a in agents if a.role == "synthesizer"]

    redis_bb = orch._open_blackboard(use_redis, runtime_cfg, run_id=run_id)
    redis_bb.initialize(topic, [a.id for a in agents])
    board = SyncBlackboard(topic, redis_blackboard=redis_bb)

    memory_context = ""
    mem_writer = orch._try_init_memory()
    if mem_writer is not None:
        try:
            memory_context, _ = mem_writer.context_for(topic)
        except Exception:
            memory_context = ""

    mc = MetricsCollector(cfg=runtime_cfg, backend_id=selected_backend)
    mc.start_run(run_id, topic)
    mc.start_round("sync_live")

    print(f"\n{'='*60}")
    print(f"BLITZ-SWARM SYNC (LIVE NO-WAVES) — {topic}")
    print(f"{'='*60}")
    print(
        f"Agents: {len(researchers)} researchers, {len(evaluators)} evaluators, "
        f"{len(synthesizer_agents)} synthesizer | max_concurrency={effective_concurrency} "
        f"| max_cycles={effective_cycles} | grounding={'on' if grounding_enabled else 'off'}"
    )

    t_start = time.monotonic()
    sem = asyncio.Semaphore(effective_concurrency)
    active_calls = 0
    peak_concurrency = 0
    invocations = 0
    agent_cycles: dict[str, int] = {a.id: 0 for a in researchers + evaluators}
    initial_research_done: set[str] = set()
    eval_cycles_done: dict[str, int] = {a.id: 0 for a in evaluators}
    eval_last_rev: dict[str, int] = {a.id: 0 for a in evaluators}
    early_evaluator_start = False
    challenges_raised = 0
    challenges_resolved = 0
    all_live_outputs: list[dict[str, Any]] = []

    async def _call_bounded(agent: BlitzAgent, ctx: str, task_text: str) -> dict[str, Any]:
        nonlocal active_calls, peak_concurrency, invocations
        async with sem:
            active_calls += 1
            peak_concurrency = max(peak_concurrency, active_calls)
            invocations += 1
            await board.set_agent_state(agent.id, "working")
            try:
                return await asyncio.to_thread(
                    orch.invoke_agent,
                    agent,
                    ctx,
                    task_text,
                    backend=rt_backend,
                    backend_id=selected_backend,
                    sandbox=resolved_sandbox,
                    cfg=runtime_cfg,
                    scratch_dir=scratch_dir,
                )
            finally:
                active_calls -= 1

    async def _researcher_worker(agent: BlitzAgent) -> None:
        nonlocal challenges_resolved
        # 1. Per-subtopic grounding (concurrent, zero wave barrier)
        if grounding_enabled and grounding_engine is not None:
            try:
                guard_resolved = resolve_model("guard", selected_backend, runtime_cfg)
                await asyncio.to_thread(
                    plan_and_retrieve,
                    topic,
                    agent.subtopic,
                    store=evidence_store,
                    engine=grounding_engine,
                    backend=rt_backend,
                    resolved_model=guard_resolved,
                    provider_cfg=provider,
                    scratch_dir=scratch_dir,
                    sandbox=resolved_sandbox,
                    max_queries=int(runtime_cfg.grounding.max_queries_per_agent),
                    use_llm_queries=bool(runtime_cfg.grounding.llm_query_planning),
                )
            except Exception:
                pass

        # 2. Initial research dive -> immediate ClaimGraph publication
        agent_cycles[agent.id] += 1
        ev_ctx = evidence_store.format_context() if (grounding_enabled and len(evidence_store) > 0) else ""
        peer_ctx = board.render_sync_context(
            for_role=agent.role, agent_id=agent.id, since_rev=0, max_chars=context_budget // 2,
        ) if board.revision > 0 else ""
        init_ctx = "\n\n".join(p for p in (memory_context, ev_ctx, peer_ctx) if p)
        task_text = (
            f"Research and analyze: {topic}\n\n"
            "You are running live on a shared synchronized blackboard. "
            "Cite verified [S#] handles when available and emit crisp, atomic key_points "
            "so peer evaluators can immediately verify or challenge individual claims."
        )
        out = await _call_bounded(agent, init_ctx, task_text)
        if grounding_enabled and not out.get("_error"):
            g_info = verify_agent_output_grounding(
                out,
                evidence_store,
                check_external_citations=bool(runtime_cfg.grounding.check_external_citations),
                fetch=citation_fetch,
                offline=bool(runtime_cfg.grounding.offline) if citation_fetch is None else False,
            )
            if guard is not None and g_info.get("verified_claims"):
                guard.seed_verified_claims(g_info["verified_claims"], round_n=0)

        guarded = orch._apply_guard(guard, [out], agent_cycles[agent.id])
        out = guarded[0]
        await board.record_agent_output(agent.id, out)
        all_live_outputs.append(out)

        if not out.get("_error") and not out.get("_blocked"):
            conf = float(out.get("confidence") or 0.7)
            for c_text, handles in _extract_claims_from_output(out):
                await board.propose_claim(
                    agent.id, c_text, confidence=conf, evidence_ids=handles,
                )

        initial_research_done.add(agent.id)
        cursor = board.revision
        await board.set_agent_state(agent.id, "waiting")

        # 3. Reactive challenge-response loop (wakes ONLY when own claims are challenged)
        while agent_cycles[agent.id] < effective_cycles and board.shutdown_reason is None:
            cursor, events = await board.wait_for_events(
                cursor,
                kinds={"claim_challenged"},
                target_agent=agent.id,
                timeout=max(0.5, effective_timeout_s - (time.monotonic() - t_start)),
            )
            if board.shutdown_reason is not None or not events:
                break

            # Gather open challenges targeting this researcher's claims
            open_for_me = [
                (c, ch)
                for c in board.graph.claims.values()
                if c.author_id == agent.id and c.status != "retracted"
                for ch in c.open_challenges
            ]
            if not open_for_me:
                continue

            # Optional targeted re-retrieval for challenged queries
            if grounding_enabled and grounding_engine is not None:
                queries = [
                    (ch.suggested_query or _query_from_text(ch.reason, topic), grounding_engine.providers[0])
                    for _, ch in open_for_me[:3]
                ]
                queries = [(q, prov) for q, prov in queries if q]
                if queries:
                    try:
                        await asyncio.to_thread(grounding_engine.retrieve, queries, evidence_store)
                    except Exception:
                        pass

            agent_cycles[agent.id] += 1
            ev_ctx = evidence_store.format_context() if (grounding_enabled and len(evidence_store) > 0) else ""
            sync_ctx = board.render_sync_context(
                for_role=agent.role, agent_id=agent.id, since_rev=max(0, cursor - len(events)), max_chars=context_budget,
            )
            ch_lines = "\n".join(
                f"- Claim `{c.claim_id}` ({c.text[:180]}): challenged by {ch.challenger_id} [{ch.challenge_id}] — {ch.reason}"
                for c, ch in open_for_me
            )
            defend_task = (
                f"Respond to live peer challenges on: {topic}\n\n"
                f"Challenges targeting YOUR claims:\n{ch_lines}\n\n"
                "For each challenged claim, either supply verified [S#] evidence and a refined "
                "statement, OR explicitly state 'retract' if the claim cannot be supported."
            )
            resp = await _call_bounded(agent, "\n\n".join(p for p in (ev_ctx, sync_ctx) if p), defend_task)
            if grounding_enabled and not resp.get("_error"):
                verify_agent_output_grounding(
                    resp,
                    evidence_store,
                    check_external_citations=bool(runtime_cfg.grounding.check_external_citations),
                    fetch=citation_fetch,
                    offline=bool(runtime_cfg.grounding.offline) if citation_fetch is None else False,
                )
            resp = orch._apply_guard(guard, [resp], agent_cycles[agent.id])[0]
            await board.record_agent_output(agent.id, resp)
            all_live_outputs.append(resp)

            if not resp.get("_error") and not resp.get("_blocked"):
                resp_text = str(resp.get("findings") or "")
                g_handles = set((resp.get("_grounding") or {}).get("cited_source_ids") or [])
                inline_handles = {f"S{m}" for m in _HANDLE_RE.findall(resp_text)}
                new_handles = sorted(g_handles | inline_handles)
                retracted = bool(_RETRACT_RE.search(resp_text)) or float(resp.get("confidence") or 0.0) < 0.35
                updated_kps = [str(kp) for kp in (resp.get("key_points") or []) if str(kp).strip()]
                for idx, (c, ch) in enumerate(open_for_me):
                    if retracted:
                        await board.retract_claim(agent.id, c.claim_id, reason=resp_text[:240])
                    else:
                        refined = updated_kps[idx] if idx < len(updated_kps) else None
                        await board.resolve_challenge(
                            agent.id,
                            c.claim_id,
                            ch.challenge_id,
                            resolution=(resp_text or "Evidence supplied")[:300],
                            evidence_ids=new_handles,
                            updated_text=refined,
                        )
                    challenges_resolved += 1
            cursor = board.revision
            await board.set_agent_state(agent.id, "waiting")

        await board.set_agent_state(agent.id, "done")

    async def _evaluator_worker(agent: BlitzAgent) -> None:
        nonlocal early_evaluator_start, challenges_raised
        cursor = 0
        await board.set_agent_state(agent.id, "waiting")
        trigger_kinds = {"claim_proposed", "claim_endorsed", "crux_resolved", "claim_retracted"}

        while eval_cycles_done[agent.id] < effective_cycles and board.shutdown_reason is None:
            cursor, events = await board.wait_for_events(
                cursor,
                kinds=trigger_kinds,
                timeout=max(0.5, effective_timeout_s - (time.monotonic() - t_start)),
            )
            if board.shutdown_reason is not None or not events:
                break

            # Coalesce bursts of simultaneous claim posts briefly to avoid thrash.
            if effective_coalesce_s > 0:
                await asyncio.sleep(effective_coalesce_s)
                more = board.delta_since(cursor, kinds=trigger_kinds)
                if more:
                    cursor = board.revision
                    events.extend(more)
            if board.shutdown_reason is not None:
                break

            # Track whether this evaluator began live work BEFORE all researchers finished.
            if len(initial_research_done) < len(researchers):
                early_evaluator_start = True

            eval_rev = board.last_claim_rev or board.revision
            eval_cycles_done[agent.id] += 1
            agent_cycles[agent.id] += 1

            ev_ctx = evidence_store.format_context() if (grounding_enabled and len(evidence_store) > 0) else ""
            sync_ctx = board.render_sync_context(
                for_role=agent.role,
                agent_id=agent.id,
                since_rev=eval_last_rev[agent.id],
                max_chars=context_budget,
                blind_evaluators=blind_evaluators,
            )
            eval_task = (
                f"Live-evaluate the synchronized Claim Graph on: {topic}\n\n"
                "You are blinded to peer evaluator votes. Verify claims against [S#] evidence, "
                "flag specific contradictions/gaps in gaps_identified or quality_notes (mentioning "
                "claim IDs like cl_... when possible), and vote 'ready' only when active claims are solid."
            )
            out = await _call_bounded(agent, "\n\n".join(p for p in (ev_ctx, sync_ctx) if p), eval_task)
            out = orch._apply_guard(guard, [out], eval_cycles_done[agent.id])[0]
            await board.record_agent_output(agent.id, out)
            all_live_outputs.append(out)

            vote = out.get("quality_vote") or "needs_work"
            conf = float(out.get("confidence") or 0.0)
            notes = str(out.get("quality_notes") or "")
            dissent = str(out.get("dissent") or "")
            all_claims = list(board.graph.claims.values())

            if not out.get("_error") and not out.get("_blocked"):
                if vote == "needs_work":
                    issues = [str(g) for g in (out.get("gaps_identified") or []) if str(g).strip()]
                    if not issues and notes.strip():
                        issues = [notes.strip()]
                    for issue in issues[:2]:
                        target = _pick_claim_for_issue(issue, all_claims)
                        if target is not None:
                            ch, _ = await board.challenge_claim(
                                agent.id,
                                target.claim_id,
                                issue,
                                suggested_query=_query_from_text(issue, topic),
                            )
                            if ch is not None:
                                challenges_raised += 1
                elif vote == "ready":
                    for c in all_claims:
                        if c.status == "proposed":
                            await board.verify_claim(agent.id, c.claim_id, note=notes[:160])

            eval_last_rev[agent.id] = eval_rev
            await board.cast_vote(
                agent.id,
                agent.role,
                vote,
                confidence=conf,
                notes=notes,
                dissent=dissent,
                evaluated_rev=eval_rev,
            )
            cursor = board.revision
            await board.set_agent_state(agent.id, "waiting")

        await board.set_agent_state(agent.id, "done")

    async def _convergence_watcher() -> tuple[str, bool, bool]:
        """Monitor SyncBlackboard state transitions and terminate on convergence or quiescence."""
        cursor = 0
        deadline = t_start + effective_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                await board.signal_shutdown("timeout")
                return "timeout", False, False

            all_init_done = len(initial_research_done) >= len(researchers)
            open_ch = board.graph.open_challenges()
            votes_list = list(board.votes.values())
            max_ec = max(eval_cycles_done.values(), default=0)

            # Check if every active evaluator has evaluated the latest claim revision.
            active_evals = [a.id for a in evaluators if board.agent_states.get(a.id) != "errored"]
            all_evals_current = (
                bool(active_evals)
                and all(
                    aid in board.votes and board.votes[aid].get("evaluated_rev", 0) >= board.last_claim_rev
                    for aid in active_evals
                )
            )

            if all_init_done and not open_ch and all_evals_current:
                if check_consensus(votes_list):
                    await board.signal_shutdown("consensus")
                    return "consensus", True, False
                if should_override_holdout(max(max_ec, 3 if max_ec >= 2 else max_ec), votes_list):
                    await board.signal_shutdown("holdout_override")
                    return "holdout_override", True, True

            # Quiescence check: all initial research done, nobody actively working,
            # and no pending work any agent can still pick up within its cycle cap.
            nobody_working = all(
                board.agent_states.get(a.id) in ("waiting", "done", "errored")
                for a in researchers + evaluators
            )
            researchers_can_act = any(
                c.author_id in agent_cycles
                and agent_cycles[c.author_id] < effective_cycles
                and board.agent_states.get(c.author_id) != "done"
                for c in board.graph.claims.values()
                if c.status == "disputed"
            )
            evals_can_act = any(
                eval_cycles_done[a.id] < effective_cycles
                and board.agent_states.get(a.id) != "done"
                and (
                    board.last_claim_rev > eval_last_rev[a.id]
                    or (board.last_claim_rev > 0 and eval_cycles_done[a.id] == 0)
                )
                for a in evaluators
            )
            if all_init_done and nobody_working and not researchers_can_act and not evals_can_act:
                if not evaluators:
                    await board.signal_shutdown("quiescence")
                    return "quiescence", True, False
                if check_consensus(votes_list):
                    await board.signal_shutdown("consensus")
                    return "consensus", True, False
                await board.signal_shutdown("quiescence_budget")
                return "quiescence_budget", False, False

            cursor, _ = await board.wait_for_events(cursor, timeout=min(0.25, remaining))

    # --- LAUNCH ALL AGENTS LIVE SIMULTANEOUSLY (NO WAVES) ---
    r_tasks = [asyncio.create_task(_researcher_worker(a)) for a in researchers]
    e_tasks = [asyncio.create_task(_evaluator_worker(a)) for a in evaluators]
    watcher_task = asyncio.create_task(_convergence_watcher())

    try:
        convergence_reason, consensus_reached, override_applied = await watcher_task
    finally:
        if board.shutdown_reason is None:
            await board.signal_shutdown("cancelled")
        await asyncio.gather(*r_tasks, *e_tasks, return_exceptions=True)

    mc.end_round("sync_live", all_live_outputs)
    votes_list = list(board.votes.values())
    ready_count = sum(1 for v in votes_list if v.get("quality_vote") == "ready")
    avg_conf = (sum(float(v.get("confidence", 0.0)) for v in votes_list) / len(votes_list)) if votes_list else 0.0
    mc.record_consensus_state("sync_live", ready_count, len(votes_list), avg_conf)

    # --- FINALIZE: Synthesize from the converged ClaimGraph + EvidenceStore ---
    mc.start_round("synthesis")
    researcher_outputs = [o for o in all_live_outputs if o.get("role") == "researcher" and not o.get("_error")]
    eval_outputs = [o for o in all_live_outputs if o.get("role") in ("critic", "fact_checker", "quality_judge")]

    synth_context = board.render_sync_context(
        for_role="synthesizer", agent_id="synthesizer", since_rev=0, max_chars=context_budget, blind_evaluators=False,
    )
    if grounding_enabled and len(evidence_store) > 0:
        synth_context = evidence_store.format_context() + "\n\n" + synth_context

    synth_task = (
        f"Synthesize the live synchronized Claim Graph on: {topic}\n\n"
        "Integrate all verified claims, preserve [S#] citations verbatim, omit retracted claims, "
        "and clearly surface any remaining disputed claims or dissenting views."
    )
    if not consensus_reached:
        synth_task += f"\n\nNote: Swarm stopped via '{convergence_reason}' without full consensus."

    if selector_enabled and len(researcher_outputs) >= 2:
        synth_out = await orch._run_selector_synthesis(
            topic=topic,
            researcher_outputs=researcher_outputs,
            guard=guard,
            backend=rt_backend,
            cfg=runtime_cfg,
            backend_id=selected_backend,
            provider=provider,
            sandbox=resolved_sandbox,
            scratch_dir=scratch_dir,
            feedback_outputs=eval_outputs,
            warning="" if consensus_reached else f"Stopped via {convergence_reason} without full consensus.",
        )
        synth_outputs = orch._apply_guard(guard, [synth_out], effective_cycles + 1)
    else:
        synth_outputs = await orch.blast_agents(
            synthesizer_agents,
            synth_context,
            synth_task,
            backend=rt_backend,
            backend_id=selected_backend,
            sandbox=resolved_sandbox,
            cfg=runtime_cfg,
            scratch_dir=scratch_dir,
        )
        synth_outputs = orch._apply_guard(guard, synth_outputs, effective_cycles + 1)

    mc.end_round("synthesis", synth_outputs)
    synth_output = synth_outputs[0] if synth_outputs else None

    post_audit_report = None
    post_audit_appendix = ""
    if post_audit_enabled and synth_output and synth_output.get("findings") and not synth_output.get("_error"):
        post_audit_report = audit_synthesis(
            synth_output["findings"],
            evidence_store,
            researcher_outputs,
            check_external_citations=bool(runtime_cfg.grounding.check_external_citations),
            fetch=citation_fetch,
            offline=bool(runtime_cfg.grounding.offline) if citation_fetch is None else False,
            annotate_fabricated=True,
        )
        synth_output["findings"] = post_audit_report.annotated_text
        synth_output["_post_audit"] = post_audit_report.to_dict()
        post_audit_appendix = format_post_audit_appendix(post_audit_report, evidence_store)

    all_rounds = [all_live_outputs, synth_outputs]
    mc.record_consensus_result(max(agent_cycles.values(), default=1), consensus_reached, override_applied)
    mc.finalize()
    metrics_record = mc.save()

    try:
        orch._persist_to_memory(
            mem_writer, redis_bb, topic, consensus_reached, override_applied,
            all_rounds, agents, metrics_record=metrics_record,
        )
    except Exception:
        pass

    # Append Synchronized Claim Graph summary section
    counts = board.graph.summary_counts()
    sync_section_lines = [
        "## Agentic Synchronisation Summary",
        "",
        f"- **Convergence:** `{convergence_reason}` (consensus={'yes' if consensus_reached else 'no'})",
        f"- **Blackboard Revisions:** {board.revision} ({len(board.events)} events)",
        f"- **Claims:** {counts['total']} total — {counts['verified']} verified, {counts['disputed']} disputed, "
        f"{counts['proposed']} proposed, {counts['retracted']} retracted",
        f"- **Challenges:** {challenges_raised} raised, {challenges_resolved} resolved",
        f"- **Execution:** {invocations} invocations, peak concurrency {peak_concurrency}/{effective_concurrency}, "
        f"early live evaluation={'yes' if early_evaluator_start else 'no'}",
        "",
    ]
    open_dissent = extract_dissent(votes_list)
    if open_dissent:
        sync_section_lines.append("### Unresolved Dissent")
        for d in open_dissent:
            sync_section_lines.append(f"- **{d['role']} ({d['agent_id']})**: {d.get('quality_notes', '')[:240]}")
        sync_section_lines.append("")

    final_doc = orch.format_final_output(
        topic,
        all_rounds,
        synth_output,
        post_audit_appendix=post_audit_appendix,
        crux_section="\n".join(sync_section_lines),
    )
    filepath = orch.save_output(topic, final_doc)
    trace_path = filepath.with_suffix(".sync_trace.json")
    try:
        filepath.with_suffix(".rounds.json").write_text(json.dumps(all_rounds, default=str), encoding="utf-8")
        trace_path.write_text(json.dumps(board.snapshot(), indent=2, default=str), encoding="utf-8")
        if grounding_enabled and len(evidence_store) > 0:
            evidence_store.save(filepath.with_suffix(".evidence.json"))
        if post_audit_report is not None:
            filepath.with_suffix(".audit.json").write_text(
                json.dumps(post_audit_report.to_dict(), indent=2, default=str), encoding="utf-8"
            )
    except OSError:
        pass

    wall_clock_s = round(time.monotonic() - t_start, 3)
    print(f"\n{'='*60}")
    print(f"SYNC OUTPUT SAVED: {filepath}")
    print(f"Trace: {trace_path} | Revisions: {board.revision} | Reason: {convergence_reason}")
    print(f"Claims: {counts} | Peak concurrency: {peak_concurrency}/{effective_concurrency} | Wall: {wall_clock_s:.2f}s")
    print(f"Metrics: {METRICS_PATH}")
    print(f"{'='*60}\n")

    shutil.rmtree(scratch_dir, ignore_errors=True)
    return SyncRunSummary(
        filepath=filepath,
        trace_path=trace_path,
        topic=topic,
        convergence_reason=convergence_reason,
        consensus_reached=consensus_reached,
        override_applied=override_applied,
        revisions=board.revision,
        events_count=len(board.events),
        claim_counts=counts,
        challenges_raised=challenges_raised,
        challenges_resolved=challenges_resolved,
        invocations=invocations,
        peak_concurrency=peak_concurrency,
        wall_clock_s=wall_clock_s,
        early_evaluator_start=early_evaluator_start,
        agent_cycles=dict(agent_cycles),
    )
