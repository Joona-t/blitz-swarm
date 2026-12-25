"""Comprehensive test suite for Blitz-Swarm v0.6 Agentic Synchronisation.

Covers:
  1. CRDT semilattice laws (commutativity, associativity, idempotency) & derived status invariants.
  2. Zero-polling SyncBlackboard reactive wakeups & blinded evaluator rendering.
  3. Live "No Waves" reactive swarm engine (proving early evaluator start before slow sibling
     researcher finishes, surgical single-agent challenge-response, retraction, bounded concurrency,
     and full causal trace output).
  4. Mythos DAG + live interface contract synchronization & cycle-safe deadlock prevention.
  5. Zero-dependency JSON-RPC 2.0 MCP server protocol & tool execution.
  6. G-Memory SQLite WAL + busy_timeout durability.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from backends.core import AgentCall, AgentResult, BackendCapabilities
from gmemory.store import MemoryStore
from grounding.evidence import EvidenceStore, SourceRecord
from mcp_server import TOOLS, handle_rpc_request
from mythos.executor import ExecutorOutput, run_executors_parallel
from mythos.policies import MythosConfig
from sync.concurrency import bounded_gather, resolve_max_concurrency
from sync.engine import _extract_claims_from_output, run_sync_swarm
from sync.metrics import compute_effective_diversity, compute_evidence_alignment
from sync.mythos_sync import (
    extract_interface_signatures,
    run_executors_synchronized,
    sanitize_dependencies,
)
from sync.state import (
    Challenge,
    ClaimGraph,
    ClaimNode,
    SyncBlackboard,
    challenge_id_for,
    claim_id_for,
)


# ---------------------------------------------------------------------------
# 1. CRDT Semilattice Mathematical Laws & Derived State Machine
# ---------------------------------------------------------------------------


def test_claim_node_crdt_commutativity_associativity_idempotency():
    cid = claim_id_for("SQLite WAL allows concurrent readers during writes")
    ch_id = challenge_id_for(cid, "critic_01", "Needs benchmark citation")

    a = ClaimNode(
        claim_id=cid,
        text="SQLite WAL allows concurrent readers during writes",
        author_id="researcher_01",
        first_rev=1,
        last_rev=1,
        supporters={"researcher_01": 0.75},
        evidence_ids=set(),
        challenges={
            ch_id: Challenge(
                challenge_id=ch_id,
                claim_id=cid,
                challenger_id="critic_01",
                reason="Needs benchmark citation",
                opened_at_rev=2,
            )
        },
    )
    b = ClaimNode(
        claim_id=cid,
        text="SQLite WAL allows concurrent readers during writes",
        author_id="researcher_02",
        first_rev=3,
        last_rev=4,
        supporters={"researcher_02": 0.90},
        evidence_ids={"S1"},
        verified_by={"fact_checker_01"},
    )
    c = ClaimNode(
        claim_id=cid,
        text="SQLite WAL allows concurrent readers during writes",
        author_id="researcher_01",
        first_rev=1,
        last_rev=5,
        supporters={"researcher_01": 0.85},
        evidence_ids={"S2"},
        challenges={
            ch_id: Challenge(
                challenge_id=ch_id,
                claim_id=cid,
                challenger_id="critic_01",
                reason="Needs benchmark citation",
                opened_at_rev=2,
                resolved_at_rev=5,
                resolved_by="researcher_01",
                resolution="Backed by [S1] and [S2]",
            )
        },
    )

    # Commutativity: merge(a, b) == merge(b, a)
    assert a.merge(b).to_dict() == b.merge(a).to_dict()
    assert a.merge(c).to_dict() == c.merge(a).to_dict()

    # Associativity: merge(merge(a, b), c) == merge(a, merge(b, c))
    left = a.merge(b).merge(c)
    right = a.merge(b.merge(c))
    assert left.to_dict() == right.to_dict()

    # Idempotency: merge(x, x) == x
    assert left.merge(left).to_dict() == left.to_dict()

    # Resolution dominates open challenge -> verified
    assert left.status == "verified"
    assert left.evidence_ids == {"S1", "S2"}
    assert left.supporters == {"researcher_01": 0.85, "researcher_02": 0.90}


def test_claim_graph_merge_commutes_across_divergent_replicas():
    g1 = ClaimGraph()
    g2 = ClaimGraph()
    c1_id = claim_id_for("Fact Alpha")
    c2_id = claim_id_for("Fact Beta")

    g1.upsert(ClaimNode(c1_id, "Fact Alpha", "r1", 1, 1, supporters={"r1": 0.7}))
    g2.upsert(ClaimNode(c1_id, "Fact Alpha", "r2", 2, 2, supporters={"r2": 0.8}, evidence_ids={"S1"}))
    g2.upsert(ClaimNode(c2_id, "Fact Beta", "r2", 3, 3, supporters={"r2": 0.6}))

    assert g1.merge(g2).to_dict() == g2.merge(g1).to_dict()
    merged = g1.merge(g2)
    assert merged.claims[c1_id].status == "verified"
    assert merged.claims[c2_id].status == "proposed"


def test_crdt_500_trial_random_property_fuzzer():
    """Adversarial 500-trial fuzzer proving strict commutativity, associativity, and idempotency."""
    import random

    rng = random.Random(20261225)
    cid = claim_id_for("Fuzz claim subject")
    for _ in range(500):
        nodes = []
        for _k in range(3):
            chs = {}
            if rng.random() < 0.75:
                res_rev = rng.choice([None, 3, 4, 5])
                chs["ch_1"] = Challenge(
                    challenge_id="ch_1",
                    claim_id=cid,
                    challenger_id=rng.choice(["c1", "c2"]),
                    # Equal-length strings explicitly stress tie-break commutativity!
                    reason=rng.choice(["reason A", "reason B", "longer challenge reason"]),
                    opened_at_rev=rng.choice([1, 2]),
                    suggested_query=rng.choice(["", "query X", "query Y", "longer query"]),
                    resolved_at_rev=res_rev,
                    resolved_by=rng.choice(["r1", "r2"]) if res_rev else "",
                    resolution=rng.choice(["res A", "res B"]) if res_rev else "",
                )
            first_rev = rng.choice([1, 2, 3])
            text_rev = rng.choice([first_rev, first_rev + 1, first_rev + 2])
            nodes.append(ClaimNode(
                claim_id=cid,
                text=rng.choice(["text A", "text B", "refined text C"]),
                author_id=rng.choice(["r1", "r2"]),
                first_rev=first_rev,
                last_rev=max(text_rev, rng.choice([3, 4, 5])),
                text_rev=text_rev,
                supporters={a: rng.choice([0.5, 0.8]) for a in rng.sample(["r1", "r2", "r3"], rng.randint(1, 2))},
                evidence_ids=set(rng.sample(["S1", "S2", "S3"], rng.randint(0, 2))),
                parent_claim_ids=set(rng.sample(["cl_p1", "cl_p2"], rng.randint(0, 1))),
                tainted_by=set(rng.sample(["cl_p1", "cl_p2"], rng.randint(0, 1))),
                superseded_by=set(rng.sample(["cl_new1", "cl_new2"], rng.randint(0, 1))),
                challenges=chs,
                retracted_by=set(rng.sample(["r1", "r2"], rng.randint(0, 1))),
                verified_by=set(rng.sample(["fc1", "c1"], rng.randint(0, 1))),
            ))
        a, b, c = nodes
        assert a.merge(b).to_dict() == b.merge(a).to_dict()
        assert a.merge(b).merge(c).to_dict() == a.merge(b.merge(c)).to_dict()
        assert a.merge(a).to_dict() == a.to_dict()


@pytest.mark.asyncio
async def test_crdt_lww_text_refinement_survives_replica_merge():
    """Refined text from resolve_challenge must NEVER be overwritten by older replicas."""
    bb = SyncBlackboard("CRDT text refinement")
    n1, _ = await bb.propose_claim("r1", "Original flawed claim", confidence=0.7)
    ch, _ = await bb.challenge_claim("c1", n1.claim_id, "Needs precision")
    assert ch is not None
    await bb.resolve_challenge(
        "r1", n1.claim_id, ch.challenge_id, "Refined",
        evidence_ids=["S1"], updated_text="Refined accurate claim [S1]",
    )
    stale_replica = ClaimNode(
        claim_id=n1.claim_id, text="Original flawed claim", author_id="r1",
        first_rev=1, last_rev=1, text_rev=1, supporters={"r1": 0.7},
    )
    refined = bb.graph.claims[n1.claim_id]
    assert refined.merge(stale_replica).text == "Refined accurate claim [S1]"
    assert stale_replica.merge(refined).text == "Refined accurate claim [S1]"


def test_no_echo_chamber_promotion_and_no_citation_laundering():
    """Two homogeneous researchers without evidence stay 'proposed'; uncited claims never inherit [S1]."""
    echo = ClaimNode(
        claim_id=claim_id_for("Shared ungrounded assertion"),
        text="Shared ungrounded assertion",
        author_id="r1",
        first_rev=1,
        last_rev=2,
        supporters={"r1": 0.85, "r2": 0.90},
        evidence_ids=set(),
        verified_by=set(),
    )
    assert echo.status == "proposed"

    store = EvidenceStore()
    store.add(SourceRecord(
        kind="arxiv", ident="2601.00001",
        title="SQLite WAL append-only log frames",
        excerpt="SQLite WAL appends page frames to a sequential write-ahead log file.",
    ))
    out = {
        "findings": "SQLite WAL appends page frames [S1]. Floppy disks get 999x speed.",
        "key_points": [
            "SQLite WAL appends page frames to a sequential write-ahead log [S1].",
            "SQLite WAL increases write throughput by exactly 999x on floppy disks.",
            "Fabricated citation handle check [S99].",
        ],
        "_grounding": {"cited_source_ids": ["S1"]},
    }
    extracted = _extract_claims_from_output(out, evidence_store=store)
    assert extracted[0][1] == ["S1"]
    assert extracted[1][1] == []  # zero citation laundering!
    assert extracted[2][1] == []  # invalid handle rejected!


@pytest.mark.asyncio
async def test_airlock_causal_quarantine_temporal_supersession_and_private_spaces():
    """Airlock quarantines ONLY causal descendants; BeliefGraph supersedes cleanly; private spaces stay isolated."""
    bb = SyncBlackboard("Airlock + BeliefGraph + Private Space")
    root, _ = await bb.propose_claim("r1", "Root assumption A", confidence=0.8, evidence_ids=["S1"])
    child, _ = await bb.propose_claim(
        "r2", "Derived claim B depending on A", confidence=0.8, evidence_ids=["S1"],
        parent_claim_ids=[root.claim_id],
    )
    grandchild, _ = await bb.propose_claim(
        "r3", "Grandchild C depending on B", confidence=0.8, evidence_ids=["S1"],
        parent_claim_ids=[child.claim_id],
    )
    healthy, _ = await bb.propose_claim(
        "r4", "Independent healthy claim D", confidence=0.9, evidence_ids=["S2"],
    )

    # Retract root -> Airlock quarantines ONLY B and C; D stays verified and untouched!
    await bb.retract_claim("r1", root.claim_id, reason="Counterexample found")
    assert bb.graph.claims[root.claim_id].status == "retracted"
    assert bb.graph.claims[child.claim_id].status == "disputed"
    assert root.claim_id in bb.graph.claims[child.claim_id].tainted_by
    assert bb.graph.claims[grandchild.claim_id].status == "disputed"
    assert root.claim_id in bb.graph.claims[grandchild.claim_id].tainted_by
    assert bb.graph.claims[healthy.claim_id].status == "verified"
    assert bb.graph.claims[healthy.claim_id].tainted_by == set()

    # Temporal supersession (BeliefGraph / MemClaw)
    replacement, _ = await bb.propose_claim(
        "r4", "Updated independent claim D v2", confidence=0.95, evidence_ids=["S2"],
        supersedes=[healthy.claim_id],
    )
    assert replacement.claim_id in bb.graph.claims[healthy.claim_id].superseded_by

    # Public vs. Private scratchpad isolation
    bb.write_private("r1", "private_draft_secret_token_xyz")
    assert "private_draft_secret_token_xyz" in bb.render_sync_context(for_role="researcher", agent_id="r1")
    assert "private_draft_secret_token_xyz" not in bb.render_sync_context(for_role="researcher", agent_id="r2")


@pytest.mark.asyncio
async def test_ringelmann_diversity_and_consistency_illusion_diagnostics():
    """Detect homogeneous Ringelmann collapse (N_eff) and unverified Consistency Illusion."""
    # Homogeneous identical researchers -> Ringelmann warning
    bb_hom = SyncBlackboard("Homogeneous")
    await bb_hom.propose_claim("r1", "SQLite WAL uses append log frames for concurrent readers", claim_id="cl_r1")
    await bb_hom.propose_claim("r2", "SQLite WAL uses append log frames for concurrent readers", claim_id="cl_r2")
    div_hom = compute_effective_diversity(bb_hom)
    assert div_hom.ringelmann_warning is True
    assert div_hom.n_effective < 1.1

    # Unanimous ready over unverified claims -> Consistency Illusion warning!
    await bb_hom.cast_vote("critic", "critic", "ready", confidence=0.9)
    await bb_hom.cast_vote("fact_checker", "fact_checker", "ready", confidence=0.9)
    align_hom = compute_evidence_alignment(bb_hom)
    assert align_hom.consistency_illusion_warning is True

    # Orthogonal researchers with verified evidence -> healthy diversity & alignment
    bb_div = SyncBlackboard("Diverse")
    await bb_div.propose_claim("r1", "SQLite WAL checkpoints flush frames to main database", evidence_ids=["S1"])
    await bb_div.propose_claim("r2", "Linux io_uring submission queues avoid syscall overhead", evidence_ids=["S2"])
    await bb_div.cast_vote("critic", "critic", "ready", confidence=0.9)
    div_ok = compute_effective_diversity(bb_div)
    align_ok = compute_evidence_alignment(bb_div)
    assert div_ok.ringelmann_warning is False
    assert div_ok.n_effective > 1.8
    assert align_ok.consistency_illusion_warning is False


# ---------------------------------------------------------------------------
# 2. Reactive Event Bus & Blinded Context Rendering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sync_blackboard_reactive_wakeup_and_blinding():
    bb = SyncBlackboard("SQLite WAL internals")
    woke_at: list[float] = []

    async def waiter():
        rev, events = await bb.wait_for_events(0, kinds={"claim_challenged"}, target_agent="r1", timeout=2.0)
        woke_at.append(time.monotonic())
        return rev, events

    task = asyncio.create_task(waiter())
    await asyncio.sleep(0.02)
    node, _ = await bb.propose_claim("r1", "WAL writes append sequentially to a separate file", confidence=0.8)
    # Proposing should NOT wake the challenge-only waiter.
    assert not task.done()

    t_send = time.monotonic()
    ch, _ = await bb.challenge_claim("critic_01", node.claim_id, "Specify checkpointing trade-off")
    rev, events = await task
    assert ch is not None
    assert rev == bb.revision
    assert len(events) == 1
    assert events[0].kind == "claim_challenged"
    assert (woke_at[0] - t_send) < 0.5

    # Peer evaluator votes are hidden when blind_evaluators=True, visible to synthesizer.
    await bb.cast_vote("critic_01", "critic", "needs_work", confidence=0.8, notes="secret peer note")
    blind_ctx = bb.render_sync_context(for_role="fact_checker", agent_id="fact_checker_01", blind_evaluators=True)
    assert "secret peer note" not in blind_ctx
    synth_ctx = bb.render_sync_context(for_role="synthesizer", agent_id="synthesizer", blind_evaluators=False)
    assert "secret peer note" in synth_ctx


# ---------------------------------------------------------------------------
# 3. Bounded Concurrency Primitive
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bounded_gather_caps_peak_concurrency_and_preserves_order():
    active = 0
    peak = 0

    async def work(i: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return i * 10

    results = await bounded_gather([(lambda i=i: work(i)) for i in range(10)], limit=3)
    assert results == [i * 10 for i in range(10)]
    assert peak <= 3
    assert peak >= 2


def test_resolve_max_concurrency_precedence(monkeypatch):
    monkeypatch.setenv("BLITZ_MAX_CONCURRENCY", "5")
    assert resolve_max_concurrency(2) == 2
    assert resolve_max_concurrency(None) == 5
    monkeypatch.delenv("BLITZ_MAX_CONCURRENCY", raising=False)
    assert resolve_max_concurrency(None) >= 1


# ---------------------------------------------------------------------------
# 4. Live "No Waves" Reactive Swarm Engine E2E
# ---------------------------------------------------------------------------


class _ReactiveFakeBackend:
    """Thread-safe fake backend that simulates asymmetric agent speeds & live challenge-response."""

    capabilities = BackendCapabilities(
        adapter_kind="fake",
        schema_policy="native", tool_policy="allowlist", cost_policy="reported",
        effort=True, max_turns=True,
    )

    def __init__(self, *, slow_r2_delay: float = 0.16, trigger_retract: bool = False):
        import threading

        self.slow_r2_delay = slow_r2_delay
        self.trigger_retract = trigger_retract
        self.calls: list[tuple[str, float]] = []
        self._lock = threading.Lock()
        self._first_researcher_subtopic: str | None = None
        self._critic_challenged = False

    def call(self, call: AgentCall) -> AgentResult:
        role = call.role
        self.calls.append((role, time.monotonic()))

        if role == "researcher":
            if "Challenges targeting YOUR claims" in call.prompt:
                if self.trigger_retract:
                    payload = {
                        "findings": "Cannot verify this sub-claim; I retract the earlier claim.",
                        "key_points": [],
                        "confidence": 0.2,
                        "gaps_identified": [],
                        "quality_vote": "ready",
                        "quality_notes": "Retracted unverified claim.",
                        "dissent": "",
                    }
                else:
                    payload = {
                        "findings": "WAL frames are periodically checkpointed back to the main DB [S1].",
                        "key_points": ["SQLite WAL checkpoints transfer frames cleanly back to main DB [S1]."],
                        "confidence": 0.92,
                        "gaps_identified": [],
                        "quality_vote": "ready",
                        "quality_notes": "Resolved challenge with evidence.",
                        "dissent": "",
                    }
            else:
                subtopic_line = call.prompt.splitlines()[1] if len(call.prompt.splitlines()) > 1 else ""
                with self._lock:
                    if self._first_researcher_subtopic is None:
                        self._first_researcher_subtopic = subtopic_line
                    is_first = (subtopic_line == self._first_researcher_subtopic)
                if is_first:
                    payload = {
                        "findings": "SQLite WAL separates writes into an append-only log file.",
                        "key_points": ["SQLite WAL allows concurrent readers during writes without locking."],
                        "confidence": 0.85,
                        "gaps_identified": [],
                        "quality_vote": "ready",
                        "quality_notes": "Initial dive complete.",
                        "dissent": "",
                    }
                else:
                    time.sleep(self.slow_r2_delay)
                    payload = {
                        "findings": "WAL reduces fsync overhead on write-heavy workloads.",
                        "key_points": ["WAL batches page commits for lower fsync latency."],
                        "confidence": 0.88,
                        "gaps_identified": [],
                        "quality_vote": "ready",
                        "quality_notes": "Done.",
                        "dissent": "",
                    }
        elif role == "critic":
            with self._lock:
                should_challenge = (
                    not self._critic_challenged
                    and "SQLite WAL allows concurrent readers" in call.prompt
                )
                if should_challenge:
                    self._critic_challenged = True
            if should_challenge:
                payload = {
                    "findings": "Checkpointing trade-off missing on WAL concurrent readers claim.",
                    "key_points": [],
                    "confidence": 0.8,
                    "gaps_identified": ["Clarify checkpointing trade-off for SQLite WAL concurrent readers"],
                    "quality_vote": "needs_work",
                    "quality_notes": "Needs checkpointing detail on concurrent readers claim.",
                    "dissent": "",
                }
            else:
                payload = {
                    "findings": "All challenges resolved cleanly.",
                    "key_points": [],
                    "confidence": 0.9,
                    "gaps_identified": [],
                    "quality_vote": "ready",
                    "quality_notes": "Claims verified and complete.",
                    "dissent": "",
                }
        elif role in ("fact_checker", "quality_judge"):
            payload = {
                "findings": "Verified against shared Claim Graph.",
                "key_points": [],
                "confidence": 0.9,
                "gaps_identified": [],
                "quality_vote": "ready",
                "quality_notes": "Looks accurate.",
                "dissent": "",
            }
        else:  # synthesizer
            payload = {
                "findings": "## Synchronized Synthesis\n\nSQLite WAL enables concurrent readers and checkpointed writes.",
                "key_points": ["Concurrent readers + checkpointing verified."],
                "confidence": 0.92,
                "gaps_identified": [],
                "quality_vote": "ready",
                "quality_notes": "Synthesized.",
                "dissent": "",
            }

        raw = json.dumps(payload)
        return AgentResult(
            backend_id="fake",
            model=call.model or "fake-model",
            raw_stdout=raw,
            text=raw,
            parsed=payload,
            cost_usd=0.001,
            input_tokens=100,
            output_tokens=60,
            elapsed_s=0.01,
        )


@pytest.mark.asyncio
async def test_run_sync_swarm_no_waves_early_eval_and_surgical_challenge(tmp_path, monkeypatch):
    import orchestrator as orch

    monkeypatch.setattr(orch, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(orch, "_try_init_memory", lambda: None)
    fake = _ReactiveFakeBackend(slow_r2_delay=0.18, trigger_retract=False)

    summary = await run_sync_swarm(
        "SQLite WAL internals",
        max_cycles=3,
        use_redis=False,
        use_selector=False,
        use_grounding=False,
        use_post_audit=True,
        use_llm_plan=False,
        max_concurrency=3,
        coalesce_ms=5,
        sync_timeout_s=15.0,
        backend=fake,
    )

    assert summary.filepath.exists()
    assert summary.trace_path.exists()
    assert summary.consensus_reached is True
    assert summary.convergence_reason == "consensus"
    # Proves "No waves": evaluator began live work BEFORE slow researcher_02 finished.
    assert summary.early_evaluator_start is True
    # Proves surgical challenge-response: ONLY the challenged researcher woke a 2nd time!
    assert summary.challenges_raised >= 1
    assert summary.challenges_resolved >= 1
    r_cycles = sorted(v for k, v in summary.agent_cycles.items() if k.startswith("researcher_"))
    assert r_cycles == [1, 2]
    # Proves bounded concurrency enforced.
    assert summary.peak_concurrency <= 3
    # Verify causal trace JSON structure.
    trace = json.loads(summary.trace_path.read_text(encoding="utf-8"))
    assert trace["revision"] == summary.revisions
    kinds = {e["kind"] for e in trace["events"]}
    assert {"claim_proposed", "claim_challenged", "crux_resolved", "vote_cast", "shutdown"} <= kinds


@pytest.mark.asyncio
async def test_run_sync_swarm_handles_claim_retraction_cleanly(tmp_path, monkeypatch):
    import orchestrator as orch

    monkeypatch.setattr(orch, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(orch, "_try_init_memory", lambda: None)
    fake = _ReactiveFakeBackend(slow_r2_delay=0.02, trigger_retract=True)

    summary = await run_sync_swarm(
        "SQLite WAL retraction test",
        max_cycles=3,
        use_redis=False,
        use_selector=False,
        use_grounding=False,
        use_post_audit=False,
        use_llm_plan=False,
        max_concurrency=4,
        coalesce_ms=5,
        sync_timeout_s=15.0,
        backend=fake,
    )

    assert summary.claim_counts["retracted"] >= 1
    assert summary.claim_counts["open_challenges"] == 0
    assert summary.consensus_reached is True


def test_is_explicit_retraction_ignores_negated_prose_and_unverified_notes():
    """Live pilot regression (2026-12-25): 'I am not retracting the claim' must NOT retract."""
    from sync.engine import _is_explicit_retraction

    assert _is_explicit_retraction(
        "I am not retracting the claim, because it is well known and I am confident in it.", 0.75
    ) is False
    assert _is_explicit_retraction(
        "Cannot verify from [S1]; keeping [UNVERIFIED] without withdrawing.", 0.7
    ) is False
    assert _is_explicit_retraction("I do not retract this claim.", 0.8) is False
    assert _is_explicit_retraction("[RETRACT] This claim was factually incorrect.", 0.8) is True
    assert _is_explicit_retraction("I retract the earlier claim.", 0.8) is True
    assert _is_explicit_retraction("Low confidence fallback", 0.2) is True


# ---------------------------------------------------------------------------
# 5. Mythos Reactive DAG + Live Interface Contract Synchronization
# ---------------------------------------------------------------------------


def test_extract_interface_signatures_and_cycle_sanitization():
    code = "def parse_packet(raw: bytes) -> dict:\n    pass\nclass RingBuffer:\n    pass\ndef _private(): pass\n"
    sigs = extract_interface_signatures(code)
    names = [n for n, _ in sigs]
    assert names == ["parse_packet", "RingBuffer"]

    # Cycle A -> B -> A must be broken deterministically without hanging.
    cyclic = [
        {"id": "spec_a", "depends_on": ["spec_b"]},
        {"id": "spec_b", "depends_on": ["spec_a"]},
    ]
    clean = sanitize_dependencies(cyclic)
    # At least one edge broken so graph is acyclic.
    assert not ("spec_b" in clean["spec_a"] and "spec_a" in clean["spec_b"])


@pytest.mark.asyncio
async def test_mythos_synchronized_dag_passes_upstream_contracts_without_wave_barrier():
    seen_upstream: dict[str, list[str]] = {}
    completion_order: list[str] = []

    def fake_exec(spec: dict, cfg) -> ExecutorOutput:
        sid = spec["id"]
        seen_upstream[sid] = list(spec.get("upstream_contracts") or [])
        if sid == "spec_slow_sibling":
            time.sleep(0.15)
        elif sid == "spec_core":
            time.sleep(0.01)
            completion_order.append(sid)
            return ExecutorOutput(
                spec_id=sid,
                deliverable="def encode_frame(x: int) -> bytes:\n    return b''",
                acceptance_check=[],
                concerns=[],
                confidence=0.95,
            )
        completion_order.append(sid)
        return ExecutorOutput(spec_id=sid, deliverable="ok", acceptance_check=[], concerns=[], confidence=0.9)

    specs = [
        {"id": "spec_core", "title": "Core encoder"},
        {"id": "spec_consumer", "title": "Uses core encoder", "depends_on": ["spec_core"]},
        {"id": "spec_slow_sibling", "title": "Independent slow module"},
    ]
    outputs, board = await run_executors_synchronized(
        specs, MythosConfig(), run_one=fake_exec, max_concurrency=3,
    )
    assert [o.spec_id for o in outputs] == ["spec_core", "spec_consumer", "spec_slow_sibling"]
    # spec_consumer ran right after spec_core BEFORE spec_slow_sibling finished!
    assert completion_order.index("spec_core") < completion_order.index("spec_consumer")
    assert completion_order.index("spec_consumer") < completion_order.index("spec_slow_sibling")
    # spec_consumer received the live extracted signature published by spec_core!
    assert any("encode_frame(x: int)" in c for c in seen_upstream["spec_consumer"])
    assert "spec_core" in board.interfaces


@pytest.mark.asyncio
async def test_mythos_run_executors_parallel_respects_max_concurrency(monkeypatch):
    import mythos.executor as ex_mod

    active = 0
    peak = 0

    def fake_one(spec, cfg):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        time.sleep(0.02)
        active -= 1
        return ExecutorOutput(spec_id=spec["id"], deliverable="done", acceptance_check=[], concerns=[], confidence=0.9)

    monkeypatch.setattr(ex_mod, "run_executor", fake_one)
    specs = [{"id": f"s{i}", "title": f"Spec {i}"} for i in range(8)]
    outs = await run_executors_parallel(specs, MythosConfig(), max_concurrency=2)
    assert len(outs) == 8
    assert peak <= 2


# ---------------------------------------------------------------------------
# 6. Zero-Dependency MCP Server Protocol
# ---------------------------------------------------------------------------


def test_mcp_server_protocol_initialize_list_and_tools(tmp_path):
    init = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None
    assert init["result"]["serverInfo"]["name"] == "blitz-swarm"
    assert init["result"]["serverInfo"]["version"] == "0.6.0"

    # Notifications produce no response
    assert handle_rpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    # List tools
    listed = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert listed is not None
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {t["name"] for t in TOOLS} == names
    assert {"blitz_list_models", "blitz_plan", "blitz_memory_query", "blitz_run_sync", "blitz_run_consensus", "blitz_run_mythos"} <= names

    # blitz_plan (model-free)
    plan_resp = handle_rpc_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "blitz_plan", "arguments": {"topic": "CRDT consensus"}},
    })
    assert plan_resp is not None and not plan_resp["result"]["isError"]
    plan_data = json.loads(plan_resp["result"]["content"][0]["text"])
    assert plan_data["ok"] is True and plan_data["agent_count"] >= 4

    # blitz_memory_query against fresh tmp DB
    db_file = tmp_path / "mem.db"
    mem_resp = handle_rpc_request({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "blitz_memory_query", "arguments": {"topic": "SQLite WAL", "db_path": str(db_file)}},
    })
    assert mem_resp is not None and not mem_resp["result"]["isError"]
    assert json.loads(mem_resp["result"]["content"][0]["text"])["ok"] is True

    # Unknown tool -> JSON-RPC -32601
    err_resp = handle_rpc_request({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "no_such_tool", "arguments": {}},
    })
    assert err_resp is not None and err_resp["error"]["code"] == -32601


# ---------------------------------------------------------------------------
# 7. G-Memory SQLite WAL & Busy Timeout
# ---------------------------------------------------------------------------


def test_gmemory_opens_in_wal_mode_with_busy_timeout(tmp_path):
    store = MemoryStore.open(tmp_path / "gmem.db", embedder=None, llm=None)
    try:
        mode = store.db.execute("PRAGMA journal_mode").fetchone()[0]
        timeout = store.db.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(timeout) >= 30000
    finally:
        store.close()
