"""WP5 End-to-End Adversarial Fault-Injection & SOTA v0.5 Pipeline Tests.

Drives `orchestrator.run_swarm` and `bench.arms.run_b1g` end-to-end with
injectable fake backends and fake HTTP responses (zero network, zero model calls)
to prove every v0.5 safety and quality invariant holds under injected faults:

  1. Fabricated `[S99]` handles and fabricated `arXiv:9999.99999` IDs injected
     by a researcher or synthesizer are deterministically caught, annotated
     inline, and logged to `<output>.audit.json`.
  2. Grounded minority findings dropped during synthesis survive automatically
     in `## Preserved Grounded Minority Findings`.
  3. Blinded evaluators never receive peer evaluator votes in Round 2+.
  4. Crux routing isolates pivotal disagreements and sends focused crux tasks
     to Round 2 researchers instead of generic re-research prompts.
  5. Overthinking collapse in Round 2 triggers Best-Round Return so synthesis
     uses Round 1's superior outputs.
  6. Grounded `B1G` arm populates EvidenceStore and appends `## Verified Sources`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import metrics as metrics_mod
import orchestrator
from backends import AgentCall, AgentResult
from bench.arms import ArmContext, make_arm
from config import load_config

ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2608.24306v1</id>
    <title>Who is the Agent to Blame?</title>
    <summary>Per-invocation faithfulness checks show 84.7 percent of final-report errors originate at synthesis.</summary>
    <published>2026-08-20T00:00:00Z</published>
    <author><name>Hirsch</name></author>
  </entry>
</feed>"""

WIKI_RESP = json.dumps({
    "query": {
        "pages": {
            "1": {
                "index": 1,
                "title": "Write-ahead logging",
                "fullurl": "https://en.wikipedia.org/wiki/Write-ahead_logging",
                "extract": "Write-ahead logging records changes to a sequential log before updating main data pages.",
            }
        }
    }
})


def _fake_grounding_fetch(url: str, method: str = "GET", timeout_s: float = 15.0) -> tuple[int, str]:
    if "export.arxiv.org" in url:
        return 200, ARXIV_FEED
    if "en.wikipedia.org" in url:
        return 200, WIKI_RESP
    return 404, ""


def _fake_citation_fetch(url: str, method: str = "GET") -> tuple[int, str]:
    if "export.arxiv.org" in url:
        if "2608.24306" in url and "9999.99999" not in url:
            return 200, ARXIV_FEED
        if "9999.99999" in url:
            # Return empty feed for fabricated ID (or only the real one if batched).
            return 200, ARXIV_FEED if "2608.24306" in url else '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    return 404, ""


class _FaultInjectionBackend:
    """Scripted backend injecting specific adversarial faults per role."""

    backend_id = "claude"

    def __init__(self, *, degrade_round2: bool = False):
        self.calls: list[AgentCall] = []
        self.degrade_round2 = degrade_round2
        self._researcher_calls = 0
        self._critic_calls = 0
        self._judge_calls = 0

    def is_available(self) -> bool:
        return True

    def call(self, call: AgentCall) -> AgentResult:
        self.calls.append(call)
        if call.role == "search_planner":
            parsed = {
                "queries": [
                    {"query": "agent synthesis errors", "provider": "arxiv"},
                    {"query": "write-ahead logging", "provider": "wikipedia"},
                ]
            }
        elif call.role == "researcher":
            self._researcher_calls += 1
            if self._researcher_calls % 2 == 1:
                parsed = {
                    "findings": (
                        "## Synthesis Risk\n\n"
                        "Faithfulness audits show 84.7 percent of final-report errors originate at synthesis [S1]. "
                        "Also see fabricated claim [S99]."
                    ),
                    "key_points": ["84.7 percent of errors originate at synthesis [S1]"],
                    "confidence": 0.85,
                    "gaps_identified": [],
                    "quality_vote": "ready",
                    "quality_notes": "ok",
                    "dissent": "",
                }
            else:
                parsed = {
                    "findings": (
                        "## Logging Durability\n\n"
                        "Write-ahead logging records changes to a sequential log before updating main data pages [S2]."
                    ),
                    "key_points": ["Write-ahead logging records sequential log before updating pages [S2]"],
                    "confidence": 0.9,
                    "gaps_identified": [],
                    "quality_vote": "ready",
                    "quality_notes": "ok",
                    "dissent": "",
                }
        elif call.role == "critic":
            self._critic_calls += 1
            vote = "needs_work" if self._critic_calls == 1 else "ready"
            parsed = {
                "findings": "PEER_CRITIC_VOTE_MARKER: check [S99] citation.",
                "key_points": ["Check S99"],
                "confidence": 0.8,
                "gaps_identified": ["Verify S99 source existence"],
                "quality_vote": vote,
                "quality_notes": "PEER_CRITIC_VOTE_MARKER: S99 unverified" if vote == "needs_work" else "resolved",
                "dissent": "S99 appears fabricated" if vote == "needs_work" else "",
            }
        elif call.role == "fact_checker":
            parsed = {
                "findings": "PEER_FACTCHECK_MARKER: S1 and S2 verified.",
                "key_points": ["S1 verified"],
                "confidence": 0.9,
                "gaps_identified": [],
                "quality_vote": "ready",
                "quality_notes": "verified S1",
                "dissent": "",
            }
        elif call.role == "judge_ensemble":
            self._judge_calls += 1
            # When testing overthinking regression, drop Round 2 judge scores sharply!
            score = 8.8 if (not self.degrade_round2 or self._judge_calls <= 3) else 4.5
            parsed = {
                "rubric_scores": {"coverage": score, "accuracy": score, "clarity": score, "depth": score},
                "aggregate_score": score,
                "rationale": "Expected facts: synthesis errors and WAL durability.",
            }
        elif call.role == "synthesizer":
            # Adversarial synthesizer: keeps S1, DROPS researcher_01's grounded S2 claim,
            # AND hallucinates both [S88] and arXiv:9999.99999!
            parsed = {
                "findings": (
                    "## Synthesis\n\n"
                    "Final-report errors originate predominantly at synthesis [S1]. "
                    "Unsupported bonus claim cites [S88] and arXiv:9999.99999."
                ),
                "key_points": ["synthesis errors [S1]"],
                "confidence": 0.9,
                "gaps_identified": [],
                "quality_vote": "ready",
                "quality_notes": "done",
                "dissent": "",
            }
        else:
            parsed = {"winner": "a", "rationale": "ok"}

        return AgentResult(
            backend_id="claude", model=call.model, text=json.dumps(parsed),
            raw_stdout=json.dumps(parsed), parsed=parsed, elapsed_s=0.01,
            cost_usd=0.005, input_tokens=100, output_tokens=50,
        )


def _patch_env(monkeypatch, tmp_path, fake_backend, *, selector_enabled: bool = False):
    out_dir = tmp_path / "output"
    monkeypatch.setattr(orchestrator, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(metrics_mod, "METRICS_PATH", out_dir / "metrics.jsonl")
    monkeypatch.setattr(orchestrator, "METRICS_PATH", out_dir / "metrics.jsonl")
    monkeypatch.setattr(orchestrator, "_try_init_memory", lambda: None)
    monkeypatch.setattr(orchestrator, "_make_runtime_backend", lambda **kw: fake_backend)
    cfg = load_config()
    cfg.grounding.enabled = True
    cfg.grounding.cache_path = str(tmp_path / "grounding_cache.json")
    cfg.grounding.providers = ["arxiv", "wikipedia"]
    cfg.grounding.check_external_citations = True
    cfg.deliberation.blind_evaluators = True
    cfg.deliberation.crux_routing = True
    cfg.deliberation.ems_stopping = True
    cfg.deliberation.best_round_return = True
    cfg.deliberation.post_synthesis_audit = True
    cfg.selector.enabled = selector_enabled
    cfg.judge_ensemble.enabled = True
    cfg.judge_ensemble.n_judges = 3
    monkeypatch.setattr(orchestrator, "load_config", lambda *a, **kw: cfg)
    return out_dir


def test_fault_injection_end_to_end_catches_fabricated_citations_cruxes_blind_evals_and_minority(
    monkeypatch, tmp_path
):
    fake = _FaultInjectionBackend(degrade_round2=False)
    _patch_env(monkeypatch, tmp_path, fake, selector_enabled=False)

    out_path = asyncio.run(orchestrator.run_swarm(
        "Research synthesis faithfulness and WAL durability",
        max_rounds=2,
        use_redis=False,
        use_llm_plan=False,
        backend_id="claude",
        grounding_fetch=_fake_grounding_fetch,
        citation_fetch=_fake_citation_fetch,
    ))

    doc = out_path.read_text(encoding="utf-8")
    # 1. Evidence Store & Audit JSON artifacts written alongside report
    ev_path = out_path.with_suffix(".evidence.json")
    audit_path = out_path.with_suffix(".audit.json")
    assert ev_path.exists() and audit_path.exists()
    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
    assert ev_data["count"] == 2
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))

    # 2. Fabricated [S88] and arXiv:9999.99999 caught and annotated inline!
    assert audit_data["passed"] is False
    assert "S88" in audit_data["fabricated_source_ids"]
    assert any("9999.99999" in f for f in audit_data["fabricated_external"])
    assert "[S88 — UNVERIFIED: not in Evidence Store]" in doc
    assert "[UNVERIFIED CITATION: FABRICATED/NOT FOUND]" in doc

    # 3. Minority-Claim Survival rescued researcher_01's dropped [S2] WAL claim!
    assert "## Preserved Grounded Minority Findings" in doc
    assert "Write-ahead logging records changes to a sequential log" in doc
    assert "## Verified Sources" in doc and "**[S1]**" in doc

    # 4. Crux routing sent Targeted Crux Resolution to Round 2 researchers!
    r_calls = [c for c in fake.calls if c.role == "researcher"]
    assert len(r_calls) >= 4
    assert any("Targeted Crux Resolution" in c.prompt for c in r_calls[2:])

    # 5. Blinded evaluators in Round 2 NEVER saw peer critic/fact_checker votes!
    r2_fc_calls = [c for c in fake.calls if c.role == "fact_checker"][1:]
    assert r2_fc_calls and all("PEER_CRITIC_VOTE_MARKER" not in c.prompt for c in r2_fc_calls)
    r2_critic_calls = [c for c in fake.calls if c.role == "critic"][1:]
    assert r2_critic_calls and all("PEER_FACTCHECK_MARKER" not in c.prompt for c in r2_critic_calls)

    # 6. EMS Safe-Lead saved judge calls! (weights 3,2,1 with score 8.8 -> safe pass after 2 judges)
    j_calls = [c for c in fake.calls if c.role == "judge_ensemble"]
    assert len(j_calls) < 6, f"EMS should have saved judge calls, ran {len(j_calls)}"


def test_fault_injection_overthinking_collapse_triggers_best_round_return(monkeypatch, tmp_path, capsys):
    fake = _FaultInjectionBackend(degrade_round2=True)
    # Keep critic saying needs_work so Round 2 runs and overthinking drop fires.
    orig_call = fake.call

    def always_needs_work_critic(call: AgentCall):
        res = orig_call(call)
        if call.role == "critic" and isinstance(res.parsed, dict):
            res.parsed["quality_vote"] = "needs_work"
        return res

    fake.call = always_needs_work_critic  # type: ignore[method-assign]
    _patch_env(monkeypatch, tmp_path, fake, selector_enabled=False)

    out_path = asyncio.run(orchestrator.run_swarm(
        "Research synthesis faithfulness and WAL durability",
        max_rounds=3,
        use_redis=False,
        use_llm_plan=False,
        backend_id="claude",
        grounding_fetch=_fake_grounding_fetch,
        citation_fetch=_fake_citation_fetch,
    ))
    stdout = capsys.readouterr().out
    assert "overthinking_regression" in stdout
    assert "Best-round return: selecting round 1" in stdout
    rounds = json.loads(out_path.with_suffix(".rounds.json").read_text(encoding="utf-8"))
    # Halted at round 2 (didn't burn round 3!) + synthesis = 3 entries
    assert len(rounds) == 3


def test_grounded_b1g_bench_arm_retrieves_evidence_and_appends_bibliography(tmp_path):
    class _FakeGen:
        backend_id = "claude"

        def __init__(self):
            self.prompts: list[str] = []

        def call(self, call: AgentCall):
            self.prompts.append(call.prompt)
            return AgentResult(
                backend_id="claude", model=call.model,
                text="Grounded report citing [S1] on synthesis errors.",
                raw_stdout="", parsed=None, elapsed_s=0.05, cost_usd=0.01,
                input_tokens=100, output_tokens=500,
            )

    cfg = load_config()
    cfg.grounding.providers = ["arxiv", "wikipedia"]
    fake_be = _FakeGen()
    ctx = ArmContext(
        run_dir=tmp_path / "b1g_run",
        cfg=cfg,
        backend=fake_be,
        backend_id="claude",
        output_token_budget=1000,
        grounding_fetch=_fake_grounding_fetch,
    )
    arm_fn = make_arm("B1G", ctx)
    report_path, _rounds, rec = asyncio.run(arm_fn("Agent synthesis errors and WAL"))
    report = report_path.read_text(encoding="utf-8")
    assert rec["arm"] == "B1G" and rec["calls"] == 3
    assert any("Verified Evidence Store" in p for p in fake_be.prompts)
    assert "## Verified Sources" in report and "**[S1]**" in report
