"""Tests for WP3: Select-Then-Patch synthesis, both-order BT position-bias
neutralization, candidate_cap enforcement, smooth_fn, blinded evaluators, and
decoupled 48k context budget."""

from __future__ import annotations

import pytest

import orchestrator
from mechanisms.selector_synth import (
    PairwiseVerdict,
    SelectorConfig,
    SelectorSynth,
    Span,
)


def _out(aid: str, text: str, round_n: int = 1) -> dict:
    return {"agent_id": aid, "role": "researcher", "findings": text, "_round": round_n}


def test_both_orders_catches_position_bias_and_turns_flips_into_ties():
    # Biased judge ALWAYS prefers whoever is passed in slot A!
    def biased_judge(a: Span, b: Span, topic: str, jid: str, seed: int) -> PairwiseVerdict:
        return PairwiseVerdict(jid, a.id, b.id, "a", "always pick first")

    cfg = SelectorConfig(granularity="whole", n_judges=2, both_orders=True)
    sel = SelectorSynth(cfg, pairwise_judge_fn=biased_judge)
    res = sel.synthesize([_out("r0", "alpha " * 30), _out("r1", "beta " * 30)], topic="t")
    assert res.diagnostics["order_flips"] == 2
    assert res.diagnostics["judge_calls"] == 4
    # Equal ties -> uniform BT scores (both ~1.0)
    scores = list(res.bt_scores.values())
    assert scores[0] == pytest.approx(scores[1], abs=1e-3)


def test_candidate_cap_bounds_quadratic_pairwise_calls():
    # 10 candidates in one cluster with candidate_cap=4 -> C(4, 2) = 6 pairs (not C(10, 2) = 45!)
    calls = []

    def count_judge(a: Span, b: Span, topic: str, jid: str, seed: int) -> PairwiseVerdict:
        calls.append((a.id, b.id))
        return PairwiseVerdict(jid, a.id, b.id, "a", "ok")

    outputs = [
        _out(f"r{i}", f"## Overview\n\nDetailed paragraph {i} citing [S1] " + ("x" * (50 + i * 20)), round_n=1)
        for i in range(10)
    ]
    cfg = SelectorConfig(granularity="section", n_judges=1, candidate_cap=4, both_orders=False)
    res = SelectorSynth(cfg, pairwise_judge_fn=count_judge).synthesize(outputs, topic="t")
    assert len(calls) == 6
    assert res.diagnostics["judge_calls"] == 6


def test_select_then_patch_grafts_unique_grounded_claims_from_non_winning_spans():
    def pick_longer(a: Span, b: Span, topic: str, jid: str, seed: int) -> PairwiseVerdict:
        return PairwiseVerdict(jid, a.id, b.id, "a" if len(a.text) >= len(b.text) else "b", "len")

    r0 = _out(
        "r0",
        "## Architecture\n\n"
        "Primary architecture uses parallel fan-out across stateless subagents [S1]. "
        + "Additional architectural context explaining isolation boundaries and latency budgets. " * 4,
    )
    r1 = _out(
        "r1",
        "## Architecture\n\n"
        "Deterministic citation verification eliminates 84.7 percent of synthesis errors [S2].",
    )
    cfg = SelectorConfig(
        granularity="section",
        n_judges=1,
        both_orders=True,
        patch_unique_grounded=True,
    )
    res = SelectorSynth(cfg, pairwise_judge_fn=pick_longer).synthesize([r0, r1], topic="research swarms")
    assert res.diagnostics["patched_claims"] >= 1
    assert "parallel fan-out" in res.final_text
    assert "84.7 percent of synthesis errors [S2]" in res.final_text


def test_smooth_transition_strategy_invokes_smooth_fn():
    r0 = _out("r0", "## Architecture\n\n" + ("Body A " * 40) + "\n\n## Evaluation\n\n" + ("Body B " * 40))
    cfg = SelectorConfig(granularity="section", transition_strategy="smooth")
    sel = SelectorSynth(cfg, smooth_fn=lambda spans, topic: f"SMOOTH({topic}): " + " | ".join(s.heading or "" for s in spans))
    res = sel.synthesize([r0], topic="WAL")
    assert res.final_text == "SMOOTH(WAL): Architecture | Evaluation"


def test_blind_evaluators_hides_peer_votes_and_48k_budget_keeps_long_research():
    outs = [
        {"role": "researcher", "agent_id": "r0", "_round": 1, "findings": "R0_BODY " + ("a" * 3500), "key_points": [], "confidence": 0.9},
        {"role": "critic", "agent_id": "critic_00", "_round": 1, "findings": "PEER_CRITIC_SECRET_OPINION"},
        {"role": "fact_checker", "agent_id": "fact_checker", "_round": 1, "findings": "PEER_FC_SECRET_OPINION"},
    ]
    blind = orchestrator.build_context(outs, for_role="critic", blind_evaluators=True)
    assert "R0_BODY" in blind
    assert "PEER_CRITIC_SECRET_OPINION" not in blind
    assert "PEER_FC_SECRET_OPINION" not in blind
    # Unblinded researcher STILL sees critic feedback so it can revise
    r_ctx = orchestrator.build_context(outs, for_role="researcher", blind_evaluators=True)
    assert "PEER_CRITIC_SECRET_OPINION" in r_ctx
    # 48,000-char budget preserves full 3,500-char researcher findings without truncation!
    assert "truncated" not in blind
    assert orchestrator.MAX_CONTEXT_CHARS >= 48000
