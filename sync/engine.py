"""Live Reactive Synchronized Swarm Engine (`--mode sync`, Blitz-Swarm v0.6.1).

Brings the founding BLITZ-SWARM vision ("No waves. All agents live. Shared
live blackboard. Iterate together until consensus.") to life with 2026
research-backed safeguards:
  1. Zero artificial Round-1 wave barrier: evaluators wake reactively the
     instant the first researcher publishes claims onto `SyncBlackboard`.
  2. Strict claim-level grounding (ZERO citation laundering across sibling
     key points; inline [S#] verified against EvidenceStore).
  3. Surgical challenge-response + Airlock causal descendant quarantine
     (arXiv:2611.06727): retracting a claim quarantines ONLY its descendants.
  4. Peacemaker + Troublemaker structural balance (Yao et al. arXiv:2509.23055):
     critics run with an explicit falsifier mandate against sycophantic collapse.
  5. Composed with v0.5's `BestRoundSelector`, `tri_state_decision`,
     Select-Then-Patch synthesis, post-synthesis audit, and G-Memory persistence.
  6. Tracks live Effective Team Diversity (`N_eff`, arXiv:2606.02646) and
     Evidence Alignment (Consistency Illusion check, arXiv:2606.08457).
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
from mechanisms.crux import _query_from_text, tri_state_decision
from mechanisms.stopping import BestRoundSelector
from metrics import METRICS_PATH, MetricsCollector
from sync.concurrency import resolve_max_concurrency
from sync.metrics import compute_effective_diversity, compute_evidence_alignment
from sync.state import ClaimNode, SyncBlackboard

_HANDLE_RE = re.compile(r"\[S(\d+)\]")
_EXPLICIT_RETRACT_TAG_RE = re.compile(r"\[RETRACT\]", re.I)
_NEGATED_RETRACT_RE = re.compile(
    r"\b(?:not|do\s+not|don['’]t|won['’]t|never|decline\s+to|refuse\s+to|without)\s+"
    r"(?:retract(?:ing|ed)?|withdraw(?:ing|n)?)\b",
    re.I,
)
_AFFIRMATIVE_RETRACT_RE = re.compile(
    r"(?:\b(?:i|we)\s+(?:hereby\s+)?(?:retract|withdraw)\b|(?:^|\n)\s*retract(?:ed|ing)?\s*:)",
    re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _is_explicit_retraction(text: str, confidence: float) -> bool:
    """Detect intentional claim withdrawal without false positives on negated prose.

    Live pilot fix (2026-12-25): researchers who wrote 'I am not retracting the claim'
    or 'cannot verify from [S1]; keeping [UNVERIFIED]' were previously misclassified
    as retractions by a bare substring match.
    """
    if confidence < 0.35:
        return True
    if _EXPLICIT_RETRACT_TAG_RE.search(text):
        return True
    if _NEGATED_RETRACT_RE.search(text):
        return False
    return bool(_AFFIRMATIVE_RETRACT_RE.search(text))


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
    early_evaluator_start: bool
    agent_cycles: dict[str, int] = field(default_factory=dict)
    diversity: dict[str, Any] = field(default_factory=dict)
    evidence_alignment: dict[str, Any] = field(default_factory=dict)
    tri_state_verdict: str = "accept"


def _extract_claims_from_output(
    output: dict[str, Any],
    *,
    evidence_store: EvidenceStore | None = None,
    max_claims: int = 6,
) -> list[tuple[str, list[str]]]:
    """Extract (claim_text, verified_inline_handles) pairs with ZERO citation laundering.

    Unlike naive output-level attribution, an uncited claim NEVER inherits [S#]
    handles from a neighboring claim. Only explicit inline [S#] handles inside
    the claim itself are attached — and when an EvidenceStore is populated,
    every handle is checked against the store (and excerpt overlap when present).
    """
    claims: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    store_nonempty = evidence_store is not None and len(evidence_store) > 0

    def _valid_handles_for(clean: str) -> list[str]:
        inline = sorted({f"S{int(m)}" for m in _HANDLE_RE.findall(clean)})
        if not inline or not store_nonempty or evidence_store is None:
            return inline
        verified: list[str] = []
        for sid in inline:
            rec = evidence_store.get(sid)
            if rec is None or rec.verified_status != "verified":
                continue
            # If the source has an excerpt/title, verify textual support when claim is substantive.
            if (rec.excerpt or rec.title) and not evidence_store.verify_quote(sid, clean, min_overlap=0.25):
                continue
            verified.append(sid)
        return verified

    def _add(raw: str) -> None:
        clean = " ".join((raw or "").split()).strip()
        if len(clean) < 12:
            return
        key = clean.lower()[:120]
        if key in seen:
            return
        seen.add(key)
        claims.append((clean[:400], _valid_handles_for(clean)))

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
    active = [c for c in claims if c.status != "retracted" and not c.superseded_by]
    if not active:
        return None
    for c in active:
        if c.claim_id in issue:
            return c
    issue_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", issue or "")}
    best: ClaimNode | None = None
    best_score = -1
    for c in active:
        c_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", c.text)}
        overlap = len(issue_words & c_words)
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
    best_round_return = bool(runtime_cfg.deliberation.best_round_return)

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
    print(f"BLITZ-SWARM SYNC (LIVE NO-WAVES v0.6.1) — {topic}")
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
    best_selector = BestRoundSelector(min_rounds=2)
    snapshot_seq = 0

    def _record_best_snapshot() -> None:
        nonlocal snapshot_seq
        snapshot_seq += 1
        votes = list(board.votes.values())
        ready_ratio = (
            sum(1 for v in votes if v.get("quality_vote") == "ready") / len(votes)
            if votes else 0.0
        )
        avg_c = (sum(float(v.get("confidence", 0.0)) for v in votes) / len(votes)) if votes else 0.5
        align = compute_evidence_alignment(board)
        best_selector.record(
            snapshot_seq,
            quality_score=round(avg_c * 10.0, 3),
            grounding_ratio=align.grounded_claim_ratio if grounding_enabled else align.verified_claim_ratio,
            consensus_ratio=ready_ratio,
            outputs=list(all_live_outputs),
        )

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

        agent_cycles[agent.id] += 1
        seen_peer_claim_ids = [
            c.claim_id for c in board.graph.claims.values()
            if c.status == "verified" and not c.superseded_by
        ][:6]
        ev_ctx = evidence_store.format_context() if (grounding_enabled and len(evidence_store) > 0) else ""
        peer_ctx = board.render_sync_context(
            for_role=agent.role, agent_id=agent.id, since_rev=0, max_chars=context_budget // 2,
        ) if board.revision > 0 else ""
        init_ctx = "\n\n".join(p for p in (memory_context, ev_ctx, peer_ctx) if p)
        task_text = (
            f"Research and analyze: {topic}\n\n"
            "You are running live on a shared synchronized blackboard. "
            "Attach explicit inline [S#] handles to EVERY individual key_point supported by "
            "retrieved evidence (uncited points remain unverified proposals). Focus on orthogonal "
            "evidence not already covered by peer claims."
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

        out = orch._apply_guard(guard, [out], agent_cycles[agent.id])[0]
        out["_sync_kind"] = "initial_research"
        await board.record_agent_output(agent.id, out)
        all_live_outputs.append(out)

        if not out.get("_error") and not out.get("_blocked"):
            conf = float(out.get("confidence") or 0.7)
            for c_text, handles in _extract_claims_from_output(
                out, evidence_store=evidence_store if grounding_enabled else None,
            ):
                await board.propose_claim(
                    agent.id,
                    c_text,
                    confidence=conf,
                    evidence_ids=handles,
                    parent_claim_ids=seen_peer_claim_ids,
                )

        initial_research_done.add(agent.id)
        cursor = board.revision
        await board.set_agent_state(agent.id, "waiting")

        # Reactive challenge-response loop (wakes ONLY on challenges targeting this researcher)
        while agent_cycles[agent.id] < effective_cycles and board.shutdown_reason is None:
            cursor, events = await board.wait_for_events(
                cursor,
                kinds={"claim_challenged"},
                target_agent=agent.id,
                timeout=max(0.5, effective_timeout_s - (time.monotonic() - t_start)),
            )
            if board.shutdown_reason is not None or not events:
                break

            open_for_me = [
                (c, ch)
                for c in board.graph.claims.values()
                if c.author_id == agent.id and c.status != "retracted"
                for ch in c.open_challenges
            ]
            if not open_for_me:
                continue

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
                "For each challenged claim, supply explicit inline [S#] evidence or a refined "
                "statement (keeping honest [UNVERIFIED] tags when accurate background knowledge "
                "lacks a primary source), OR include the exact tag [RETRACT] ONLY if the claim "
                "is false and should be withdrawn."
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
            resp["_sync_kind"] = "challenge_response"
            await board.record_agent_output(agent.id, resp)
            all_live_outputs.append(resp)

            if not resp.get("_error") and not resp.get("_blocked"):
                resp_text = str(resp.get("findings") or "")
                retracted = _is_explicit_retraction(resp_text, float(resp.get("confidence") or 0.0))
                extracted_kps = _extract_claims_from_output(
                    resp, evidence_store=evidence_store if grounding_enabled else None,
                )
                resp_inline = sorted({f"S{int(m)}" for m in _HANDLE_RE.findall(resp_text)})
                if grounding_enabled and len(evidence_store) > 0:
                    resp_inline = [sid for sid in resp_inline if evidence_store.has(sid)]

                for idx, (c, ch) in enumerate(open_for_me):
                    if retracted:
                        # Triggers Airlock quarantine on any causal descendants automatically!
                        await board.retract_claim(agent.id, c.claim_id, reason=resp_text[:240])
                    else:
                        refined_text: str | None = None
                        claim_handles: list[str] = list(resp_inline)
                        if idx < len(extracted_kps):
                            refined_text, kp_handles = extracted_kps[idx]
                            claim_handles = sorted(set(kp_handles) | set(resp_inline))
                        await board.resolve_challenge(
                            agent.id,
                            c.claim_id,
                            ch.challenge_id,
                            resolution=(resp_text or "Evidence supplied")[:300],
                            evidence_ids=claim_handles,
                            updated_text=refined_text,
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
        # Peacemaker + Troublemaker balance (Yao et al. arXiv:2509.23055):
        # critics act as adversarial falsifiers to prevent sycophantic disagreement collapse.
        is_troublemaker = agent.role == "critic"

        while eval_cycles_done[agent.id] < effective_cycles and board.shutdown_reason is None:
            cursor, events = await board.wait_for_events(
                cursor,
                kinds=trigger_kinds,
                timeout=max(0.5, effective_timeout_s - (time.monotonic() - t_start)),
            )
            if board.shutdown_reason is not None or not events:
                break

            if effective_coalesce_s > 0:
                await asyncio.sleep(effective_coalesce_s)
                more = board.delta_since(cursor, kinds=trigger_kinds)
                if more:
                    cursor = board.revision
                    events.extend(more)
            if board.shutdown_reason is not None:
                break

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
            role_directive = (
                "TROUBLEMAKER / FALSIFIER MANDATE: Actively seek counterexamples, missing "
                "trade-offs, ungrounded leaps, and reasoning contradictions. Never rubber-stamp "
                "unverified claims."
                if is_troublemaker
                else "INDEPENDENT VERIFIER MANDATE: Verify claims strictly against [S#] evidence "
                "and logical consistency; confirm whether open cruxes are genuinely resolved."
            )
            eval_task = (
                f"Live-evaluate the synchronized Claim Graph on: {topic}\n\n"
                f"{role_directive}\n"
                "You are blinded to peer evaluator votes. Flag specific contradictions/gaps in "
                "gaps_identified or quality_notes (mentioning claim IDs like cl_... when possible), "
                "and vote 'ready' only when active claims are solid."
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
            _record_best_snapshot()
            cursor = board.revision
            await board.set_agent_state(agent.id, "waiting")

        await board.set_agent_state(agent.id, "done")

    async def _convergence_watcher() -> tuple[str, bool, bool]:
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

            # Overthinking collapse early stop via BestRoundSelector (v0.5 WP2)
            if all_init_done and not open_ch and max_ec >= 2:
                should_stop_now, stop_why = best_selector.should_stop()
                if should_stop_now and stop_why == "overthinking_regression":
                    await board.signal_shutdown("overthinking_regression")
                    return "overthinking_regression", check_consensus(votes_list), False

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

    # Record quality_judge numeric scores into metrics.jsonl (parity with consensus mode)
    latest_judge_avg: float | None = None
    for jo in all_live_outputs:
        if jo.get("role") == "quality_judge" and not jo.get("_error") and jo.get("coverage_score") is not None:
            mc.record_quality_scores(jo)
            dims = [
                float(jo[k]) for k in ("coverage_score", "accuracy_score", "clarity_score", "depth_score")
                if isinstance(jo.get(k), (int, float))
            ]
            if dims:
                latest_judge_avg = sum(dims) / len(dims)

    diversity = compute_effective_diversity(board)
    alignment = compute_evidence_alignment(board)
    tri_verdict = tri_state_decision(
        score=latest_judge_avg if latest_judge_avg is not None else avg_conf * 10.0,
        confidence=avg_conf,
        grounding_ratio=alignment.grounded_claim_ratio if grounding_enabled else alignment.verified_claim_ratio,
        has_fabricated_citations=False,
    )

    # Best-round return selection if overthinking regression occurred
    selected_outputs = all_live_outputs
    if best_round_return:
        best_snap = best_selector.best()
        if best_snap is not None and best_snap.outputs and convergence_reason == "overthinking_regression":
            selected_outputs = best_snap.outputs

    # --- FINALIZE: Synthesize from the converged ClaimGraph + EvidenceStore ---
    mc.start_round("synthesis")
    researcher_outputs = [o for o in selected_outputs if o.get("role") == "researcher" and not o.get("_error")]
    primary_researcher_outputs = [
        o for o in researcher_outputs if o.get("_sync_kind") != "challenge_response"
    ] or researcher_outputs
    challenge_response_outputs = [
        o for o in researcher_outputs if o.get("_sync_kind") == "challenge_response"
    ]
    eval_outputs = [o for o in selected_outputs if o.get("role") in ("critic", "fact_checker", "quality_judge")]

    synth_context = board.render_sync_context(
        for_role="synthesizer", agent_id="synthesizer", since_rev=0, max_chars=context_budget, blind_evaluators=False,
    )
    if grounding_enabled and len(evidence_store) > 0:
        synth_context = evidence_store.format_context() + "\n\n" + synth_context

    synth_task = (
        f"Synthesize the live synchronized Claim Graph on: {topic}\n\n"
        "Integrate all verified claims, preserve [S#] citations verbatim, omit retracted or superseded claims, "
        "and clearly surface any remaining disputed claims or dissenting views."
    )
    if not consensus_reached:
        synth_task += f"\n\nNote: Swarm stopped via '{convergence_reason}' without full consensus."

    if selector_enabled and len(primary_researcher_outputs) >= 2:
        synth_out = await orch._run_selector_synthesis(
            topic=topic,
            researcher_outputs=primary_researcher_outputs,
            guard=guard,
            backend=rt_backend,
            cfg=runtime_cfg,
            backend_id=selected_backend,
            provider=provider,
            sandbox=resolved_sandbox,
            scratch_dir=scratch_dir,
            feedback_outputs=eval_outputs + challenge_response_outputs,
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
        if post_audit_report.fabricated_source_ids or post_audit_report.fabricated_external:
            tri_verdict = tri_state_decision(
                score=avg_conf * 10.0,
                confidence=avg_conf,
                grounding_ratio=alignment.grounded_claim_ratio if grounding_enabled else alignment.verified_claim_ratio,
                has_fabricated_citations=True,
            )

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

    counts = board.graph.summary_counts()
    sync_section_lines = [
        "## Agentic Synchronisation Summary",
        "",
        f"- **Convergence:** `{convergence_reason}` | tri-state: `{tri_verdict}` (consensus={'yes' if consensus_reached else 'no'})",
        f"- **Blackboard Revisions:** {board.revision} ({len(board.events)} events)",
        f"- **Claims:** {counts['total']} total — {counts['verified']} verified, {counts['disputed']} disputed, "
        f"{counts['proposed']} proposed, {counts['retracted']} retracted (tainted={counts['tainted']}, superseded={counts['superseded']})",
        f"- **Challenges:** {challenges_raised} raised, {challenges_resolved} resolved",
        f"- **Effective Diversity (Ringelmann check):** N_eff={diversity.n_effective}/{diversity.n_researchers} "
        f"(ratio={diversity.diversity_ratio:.2f}, warning={'YES' if diversity.ringelmann_warning else 'no'})",
        f"- **Evidence Alignment (Consistency Illusion check):** verified={alignment.verified_claim_ratio:.0%}, "
        f"grounded={alignment.grounded_claim_ratio:.0%}, warning={'YES' if alignment.consistency_illusion_warning else 'no'}",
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
    trace_payload = board.snapshot()
    trace_payload["diversity"] = diversity.to_dict()
    trace_payload["evidence_alignment"] = alignment.to_dict()
    trace_payload["tri_state_verdict"] = tri_verdict
    try:
        filepath.with_suffix(".rounds.json").write_text(json.dumps(all_rounds, default=str), encoding="utf-8")
        trace_path.write_text(json.dumps(trace_payload, indent=2, default=str), encoding="utf-8")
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
    print(f"Trace: {trace_path} | Revisions: {board.revision} | Reason: {convergence_reason} ({tri_verdict})")
    print(
        f"Claims: {counts} | N_eff={diversity.n_effective}/{diversity.n_researchers} "
        f"| Peak concurrency: {peak_concurrency}/{effective_concurrency} | Wall: {wall_clock_s:.2f}s"
    )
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
        diversity=diversity.to_dict(),
        evidence_alignment=alignment.to_dict(),
        tri_state_verdict=tri_verdict,
    )
