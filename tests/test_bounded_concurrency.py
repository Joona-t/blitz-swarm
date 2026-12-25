"""Tests proving blitz-swarm bounds concurrent LLM agent & Mythos executor fan-out via asyncio.Semaphore."""
from __future__ import annotations

import asyncio
import os
import threading
import time
from unittest import mock

import orchestrator as orch
from mythos import executor as mexec
from mythos.policies import MythosConfig
from agents import BlitzAgent


def _dummy_agent(i: int) -> BlitzAgent:
    return BlitzAgent(id=f"a{i}", role="researcher", subtopic=f"sub{i}", system_prompt="sys")


def test_blast_agents_respects_max_concurrency_bound():
    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_invoke(agent, context, task):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.06)
        with lock:
            active -= 1
        return {"agent_id": agent.id, "role": agent.role, "findings": []}

    agents = [_dummy_agent(i) for i in range(10)]
    with mock.patch.object(orch, "invoke_agent", side_effect=fake_invoke):
        results = asyncio.run(orch.blast_agents(agents, "ctx", "task", max_concurrency=3))

    assert len(results) == 10
    assert [r["agent_id"] for r in results] == [f"a{i}" for i in range(10)]
    assert peak <= 3, f"expected peak concurrency <= 3, observed {peak}"
    assert peak >= 2, f"expected parallel execution, observed peak={peak}"


def test_resolve_max_concurrency_env_override():
    with mock.patch.dict(os.environ, {"BLITZ_MAX_CONCURRENCY": "4"}):
        assert orch._resolve_max_concurrency() == 4
        assert orch._resolve_max_concurrency(2) == 2
    with mock.patch.dict(os.environ, {"BLITZ_MAX_CONCURRENCY": "invalid"}):
        assert orch._resolve_max_concurrency() == orch.DEFAULT_MAX_CONCURRENCY


def test_mythos_executors_parallel_respects_concurrency_bound():
    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_run(spec, config):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return mexec.ExecutorOutput(
            spec_id=spec["id"], deliverable="ok", acceptance_check=[], concerns=[], confidence=1.0
        )

    specs = [{"id": f"s{i}"} for i in range(8)]
    with mock.patch.object(mexec, "run_executor", side_effect=fake_run):
        outs = asyncio.run(mexec.run_executors_parallel(specs, MythosConfig(), max_concurrency=2))

    assert [o.spec_id for o in outs] == [f"s{i}" for i in range(8)]
    assert peak <= 2, f"expected peak concurrency <= 2, observed {peak}"
    assert peak == 2
