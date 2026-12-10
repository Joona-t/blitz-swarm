"""Targeted regression tests for every v0.5 WP0 defect fix."""

from __future__ import annotations

import json
import subprocess

import agents as agents_mod
from backends import AgentCall, AgentResult
from backends.adapters import cli as cli_adapters
from bench import runner as bench_runner


def test_claude_adapter_raises_max_turns_to_2_when_native_schema_is_requested(monkeypatch):
    cli_adapters.reset_claude_probe_cache()
    cmds = []
    monkeypatch.setattr(cli_adapters.shutil, "which", lambda name: "/usr/bin/claude")

    def fake_run(cmd, **kwargs):
        cmds.append(cmd)
        if cmd[:2] == ["claude", "--help"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="--tools --max-turns --effort", stderr="")
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"structured_output": {"x": 1}}), stderr=""
        )

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    be = cli_adapters.ClaudeCLIBackend()
    res = be.call(AgentCall(
        role="r", prompt="p", model="m", tools=None, max_turns=1,
        schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
    ))
    assert not res.errored and res.parsed == {"x": 1}
    model_cmd = [c for c in cmds if c[:2] != ["claude", "--help"]][0]
    assert model_cmd[model_cmd.index("--max-turns") + 1] == "2"
    assert model_cmd[model_cmd.index("--tools") + 1] == ""
    cli_adapters.reset_claude_probe_cache()


def test_blitz_swarm_version_reads_local_pyproject_first():
    assert bench_runner._blitz_swarm_version() == "0.5.0"


def test_plan_agents_does_not_waste_max_agents_slot_when_quality_judge_excluded():
    roster = agents_mod.plan_agents(
        "Test topic", use_llm=False, domain="general", persona_critics=False,
        max_agents=5, include_quality_judge=False,
    )
    assert len(roster) == 5
    roles = [a.role for a in roster]
    assert "quality_judge" not in roles
    assert roles.count("researcher") == 2


def test_llm_plan_uses_configured_planner_timeout_and_shared_outline(monkeypatch):
    seen_timeouts = []

    def fake_backend_json(prompt, system_prompt, schema, *, timeout_s=180, backend_id=None, sandbox=None):
        seen_timeouts.append(timeout_s)
        return {
            "researcher_count": 2,
            "critic_count": 1,
            "needs_fact_checker": True,
            "subtopics": ["mechanisms", "benchmarks"],
            "outline": ["Mechanisms", "Benchmarks", "Limitations"],
        }

    monkeypatch.setattr(agents_mod, "_planning_backend_json", fake_backend_json)
    roster = agents_mod.plan_agents("T", use_llm=True, domain="general", persona_critics=False, max_agents=10)
    assert seen_timeouts and seen_timeouts[0] >= 180
    researchers = [a for a in roster if a.role == "researcher"]
    assert all(r.shared_outline == ("Mechanisms", "Benchmarks", "Limitations") for r in researchers)
