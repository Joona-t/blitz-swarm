"""Tests for WP2: crux isolation, tri-state verdicts, EMS safe-lead stopping,
CITE mode certification, best-round return, and CascadeGuard v0.5 upgrades."""

from __future__ import annotations

import pytest

from mechanisms.cascade_guard import CascadeGuard, GuardConfig
from mechanisms.crux import (
    clopper_pearson_upper,
    extract_cruxes,
    format_crux_section,
    format_crux_task,
    select_pivotal_cruxes,
    tri_state_decision,
)
from mechanisms.judge_ensemble import JudgeVote
from mechanisms.stopping import BestRoundSelector, CITETracker, EMSJudgePanel


# ---------------------------------------------------------------------------
# Crux isolation, pivotal-vote routing, and Clopper-Pearson tri-state
# ---------------------------------------------------------------------------


def test_clopper_pearson_upper_matches_known_values():
    # For 0 errors in 20 trials at alpha=0.05, upper bound is 1 - 0.05^(1/20) ≈ 0.1391
    assert clopper_pearson_upper(0, 20, alpha=0.05) == pytest.approx(1 - 0.05 ** (1 / 20), abs=1e-4)
    # 0 errors in 0 trials -> 1.0 (uninformative)
    assert clopper_pearson_upper(0, 0) == 1.0
    # More errors -> strictly higher upper bound
    assert clopper_pearson_upper(2, 20) > clopper_pearson_upper(0, 20)


def test_tri_state_verdict_routes_accept_retrieve_abstain():
    assert tri_state_decision(8.2, 0.85, grounding_ratio=1.0) == "accept"
    assert tri_state_decision(6.5, 0.70, grounding_ratio=0.8) == "retrieve_and_rejudge"
    assert tri_state_decision(8.5, 0.90, grounding_ratio=0.2) == "retrieve_and_rejudge"
    assert tri_state_decision(8.5, 0.90, has_fabricated_citations=True) == "retrieve_and_rejudge"
    assert tri_state_decision(3.0, 0.40) == "abstain"


def test_extract_cruxes_prioritizes_fabricated_citations_and_pivotal_splits():
    outputs = [
        {
            "agent_id": "researcher_00",
            "role": "researcher",
            "findings": "Claims backed by [S99].",
            "_grounding": {"fabricated_citations": ["S99 (not in EvidenceStore)"]},
        },
        {
            "agent_id": "critic",
            "role": "critic",
            "quality_vote": "needs_work",
            "dissent": "WAL checkpoint starvation under long-running readers was omitted.",
            "gaps_identified": ["Explain wal_autocheckpoint threshold behavior"],
        },
        {
            "agent_id": "fact_checker",
            "role": "fact_checker",
            "quality_vote": "ready",
            "dissent": "",
        },
    ]
    cruxes = extract_cruxes(outputs, topic="SQLite WAL internals")
    assert cruxes[0].kind == "fabricated_citation" and cruxes[0].is_pivotal is True
    # 1 ready vs 1 needs_work -> margin == 0 <= 1 -> pivotal split!
    pivotal = [c for c in cruxes if c.kind == "pivotal_split"]
    assert len(pivotal) == 1 and pivotal[0].is_pivotal is True and pivotal[0].vote_margin == 0

    top = select_pivotal_cruxes(cruxes, max_items=2)
    assert len(top) == 2
    task = format_crux_task("SQLite WAL internals", top)
    assert "Targeted Crux Resolution" in task and "[C1" in task
    sec = format_crux_section(top)
    assert "## Unresolved Cruxes & Abstentions" in sec


# ---------------------------------------------------------------------------
# EMS Safe-Lead Stopping, CITE certification, Best-Round Return
# ---------------------------------------------------------------------------


def _jvote(score: float, jid: str = "j0") -> JudgeVote:
    return JudgeVote(
        judge_id=jid, round_n=1, rubric_scores={"accuracy": score},
        aggregate_score=score, score_bucket=int(round(score)), rationale="ok",
    )


def test_ems_safe_lead_stops_early_when_remaining_judges_cannot_flip():
    # Reliability weights [3.0, 1.0, 1.0]; threshold = 7.0; judge 0 scores 9.5, judge 1 scores 9.0
    # After 2 judges: weighted_sum = 3*9.5 + 1*9.0 = 37.5; even if judge 2 scores 0.0,
    # worst_case = 37.5 / 5.0 = 7.5 >= 7.0 -> SAFE PASS, skips judge 2!
    called = []

    def vote_fn(idx: int) -> JudgeVote:
        called.append(idx)
        scores = {0: 9.5, 1: 9.0, 2: 1.0}
        return _jvote(scores[idx], f"j{idx}")

    panel = EMSJudgePanel(threshold=7.0, weights=(3.0, 1.0, 1.0))
    res = panel.evaluate(vote_fn)
    assert res.passed is True
    assert res.safe_lead_stopped is True
    assert res.judges_called == 2 and res.judges_saved == 1
    assert called == [0, 1]


def test_ems_safe_lead_also_early_stops_on_certain_fail():
    # Judge 0 (weight 4.0) scores 1.0; judge 1 (weight 1.0) max is 10.0 -> (4 + 10)/5 = 2.8 < 7.0!
    panel = EMSJudgePanel(threshold=7.0, weights=(4.0, 1.0))
    res = panel.evaluate(lambda idx: _jvote(1.0 if idx == 0 else 10.0))
    assert res.passed is False
    assert res.safe_lead_stopped is True
    assert res.judges_called == 1 and res.judges_saved == 1


def test_cite_tracker_certifies_unanimous_mode_and_rejects_split():
    t_split = CITETracker(alpha=0.05, min_samples=3)
    for label in ("accept", "abstain", "accept", "abstain", "accept", "abstain"):
        st = t_split.observe(label)
    assert st.certified is False

    t_unanim = CITETracker(alpha=0.05, min_samples=3)
    certified_at = None
    for step in range(1, 40):
        st = t_unanim.observe("accept")
        if st.certified:
            certified_at = step
            break
    assert certified_at is not None and st.mode == "accept"


def test_best_round_selector_catches_overthinking_regression_and_returns_best():
    sel = BestRoundSelector(min_rounds=2, epsilon=0.02, regression_tolerance=0.03)
    sel.record(1, quality_score=8.5, grounding_ratio=1.0, consensus_ratio=0.5, outputs=[{"r": 1}])
    stop1, _ = sel.should_stop()
    assert stop1 is False
    # Round 2 degrades (overthinking collapse!)
    sel.record(2, quality_score=6.0, grounding_ratio=0.6, consensus_ratio=0.5, outputs=[{"r": 2}])
    stop2, reason = sel.should_stop()
    assert stop2 is True and "overthinking_regression" in reason
    assert sel.best().round_n == 1 and sel.best().outputs == [{"r": 1}]


# ---------------------------------------------------------------------------
# CascadeGuard v0.5 upgrades: contrastive non-false-Red, evidence root of trust,
# real parent_claim_ids genealogy taint propagation
# ---------------------------------------------------------------------------


def test_cascade_guard_does_not_false_block_contrastive_different_subjects():
    g = CascadeGuard(GuardConfig(mode="strict", corroboration_enabled=False))
    g.seed_verified_claims(["Bitcoin uses proof of work consensus for block production."], round_n=0)
    # Completely TRUE contrastive statement about Ethereum — must NOT be flagged RED!
    out = g.on_agent_output({
        "agent_id": "r1",
        "role": "researcher",
        "findings": "Ethereum does not use proof of work consensus for block production.",
    }, round_n=1)
    assert not out.get("_blocked"), f"contrastive statement falsely blocked: {out}"
    assert g.round_summary(1).red == 0

    # Direct contradiction about the SAME subject (Bitcoin) MUST still be blocked RED!
    bad = g.on_agent_output({
        "agent_id": "r2",
        "role": "researcher",
        "findings": "Bitcoin does not use proof of work consensus for block production.",
    }, round_n=1)
    assert bad.get("_blocked") is True
    assert g.round_summary(1).red >= 1


def test_cascade_guard_evidence_root_disables_echo_chamber_corroboration():
    g = CascadeGuard(GuardConfig(mode="balanced", corroboration_enabled=False))
    g.on_agent_output({"agent_id": "r1", "role": "researcher", "findings": "Hallucinated theorem holds universally."}, 1)
    g.on_agent_output({"agent_id": "r2", "role": "researcher", "findings": "Hallucinated theorem holds universally."}, 1)
    assert g.close_round(1) == 0, "echo-chamber agreement must not promote when corroboration_enabled=False"
    assert g.round_summary(1).green == 0


def test_cascade_guard_real_parent_claim_ids_propagate_taint():
    g = CascadeGuard(GuardConfig(mode="balanced"))
    r1_out = g.on_agent_output({"agent_id": "r1", "role": "researcher", "findings": "Claim alpha holds."}, 1)
    parent_ids = g.claim_ids_for_round(1)
    assert parent_ids == r1_out["_claim_ids"]
    r2_out = g.on_agent_output({
        "agent_id": "r2",
        "role": "researcher",
        "findings": "Building on claim alpha, claim beta holds.",
        "parent_claim_ids": parent_ids,
    }, 2)
    tainted_desc = g.on_agent_error("r1", 1, "late_grounding_failure")
    assert tainted_desc >= 1
    assert g.filter_context([r1_out, r2_out]) == []
