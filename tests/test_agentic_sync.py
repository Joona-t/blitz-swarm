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
from mcp_server import TOOLS, handle_rpc_request
from mythos.executor import ExecutorOutput, run_executors_parallel
from mythos.policies import MythosConfig
from sync.concurrency import bounded_gather, resolve_max_concurrency
from sync.engine import run_sync_swarm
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
