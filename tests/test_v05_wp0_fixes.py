"""Targeted regression tests for every v0.5 WP0 defect fix."""

from __future__ import annotations

import agents as agents_mod
from bench import runner as bench_runner


def test_blitz_swarm_version_reads_local_pyproject_first():
    assert bench_runner._blitz_swarm_version() == "0.6.0"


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
