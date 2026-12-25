"""Phase 1 WP1-3, WP6, WP10: arms, the pairwise judge and preflight, all
against a fake backend. No model, no network."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from backends import AgentResult
from bench import judge as J
from bench.arms import ArmContext, B1_MAX_CALLS, make_arm, prompt_key, tier_budgets
from config import load_config

TOPIC = "Explain how a write-ahead log makes commits durable."

TOML = '''
[models]
default = "standard"
judge_provider = "jud"

[backend]
default = "gen"

[backend.providers.gen]
adapter = "generic_cli"
command = ["gen-tool", "{model}", "{prompt_file}"]
allow_degrade = ["no_tools"]
[backend.providers.gen.tiers]
fast = "g"
standard = "g"
deep = "g"

[backend.providers.jud]
adapter = "generic_cli"
command = ["jud-tool", "{model}", "{prompt_file}"]
allow_degrade = ["no_tools"]
[backend.providers.jud.tiers]
fast = "j"
standard = "j"
deep = "j"
'''


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "blitz.toml"
    p.write_text(TOML, encoding="utf-8")
    return load_config(p)


class FakeBackend:
    """Scripted backend. Generation calls get numbered drafts; judge calls
    answer per `judge` (a function of the prompt)."""

    backend_id = "gen"
    adapter_kind = "fake"
    capabilities = None

    def __init__(self, *, out_tokens=1000, judge=None, fail_kinds=()):
        self.calls: list = []
        self.out_tokens = out_tokens
        self.judge = judge or (lambda prompt: {c: "tie" for c in J.CRITERIA})
        self.fail_kinds = set(fail_kinds)
        self.n = 0

    def is_available(self):
        return True

    def call(self, call):
        self.calls.append(call)
        kind = call.role.replace("bench_", "")
        if kind in self.fail_kinds:
            return AgentResult(backend_id="gen", adapter_kind="fake", model=call.model, text="", raw_stdout="",
                               parsed=None, elapsed_s=0.1, errored=True, error="boom")
        if call.model_role == "judge":
            verdict = {"expected_facts": ["f"], "rationale": "r", **self.judge(call.prompt)}
            return AgentResult(backend_id="jud", adapter_kind="fake", model=call.model, text=json.dumps(verdict),
                               raw_stdout="", parsed=verdict, elapsed_s=0.1, cost_usd=0.01,
                               input_tokens=50, output_tokens=20, cost_policy="reported")
        self.n += 1
        text = f"# Report {self.n}\nSENTINEL_{self.n} body for {kind}."
        if kind == "merge":
            text = "# Merged\n" + " ".join(f"SENTINEL_{i}" for i in range(1, self.n))
        return AgentResult(backend_id="gen", adapter_kind="fake", model=call.model, text=text, raw_stdout=text,
                           parsed=None, elapsed_s=0.2, cost_usd=None, input_tokens=100,
                           output_tokens=self.out_tokens)


def _ctx(tmp_path, cfg, backend, **kw):
    return ArmContext(run_dir=tmp_path / "run", cfg=cfg, backend=backend, system_prompt="SYS", n_drafts=3, **kw)


def _run(name, ctx):
    return asyncio.run(make_arm(name, ctx)(TOPIC, max_rounds=1, use_redis=False))


def _log_rows(ctx):
    return [json.loads(l) for l in (ctx.run_dir / "calls" / f"{prompt_key(TOPIC)}.jsonl").read_text().splitlines()]


def test_b0_is_one_researcher_call_with_no_tools(tmp_path, cfg):
    b = FakeBackend()
    ctx = _ctx(tmp_path, cfg, b)
    path, rounds, record = _run("B0", ctx)
    assert len(b.calls) == 1 and record["calls"] == 1
    c = b.calls[0]
    assert c.model_role == "researcher" and c.tools is None and c.max_turns == 1 and c.system_prompt == "SYS"
    assert TOPIC in c.prompt and path.read_text().startswith("# Report 1")
    assert record["total_output_tokens"] == 1000 and record["total_cost_usd"] is None and record["cost_incomplete"]
    assert rounds[0][0]["role"] == "researcher"
    assert sum(r["output_tokens"] for r in _log_rows(ctx)) == record["total_output_tokens"]


def test_b1_minimum_three_calls_then_stops_at_budget(tmp_path, cfg):
    b = FakeBackend(out_tokens=1000)
    ctx = _ctx(tmp_path, cfg, b, output_token_budget=0)
    _, _, record = _run("B1", ctx)
    assert record["calls"] == 3 and [c.role for c in b.calls] == ["bench_draft", "bench_critique", "bench_revise"]
    assert "Report 1" in b.calls[1].prompt, "the critique must see the draft"
    assert "Report 1" in b.calls[2].prompt and "Report 2" in b.calls[2].prompt, "the revision sees draft and critique"

    b2 = FakeBackend(out_tokens=1000)
    _, _, rec2 = _run("B1", _ctx(tmp_path / "x", cfg, b2, output_token_budget=4500))
    assert rec2["calls"] == 5, "3 calls = 3000 < 4500, so one more cycle; 5000 >= 4500 stops"


def test_b1_never_exceeds_max_calls_and_uses_per_prompt_budget(tmp_path, cfg):
    b = FakeBackend(out_tokens=10)
    ctx = _ctx(tmp_path, cfg, b, output_token_budget=10**9)
    _, _, record = _run("B1", ctx)
    assert record["calls"] == B1_MAX_CALLS
    b2 = FakeBackend(out_tokens=1000)
    ctx2 = _ctx(tmp_path / "y", cfg, b2, output_token_budget=10**9)
    ctx2.budget_by_key = {prompt_key(TOPIC): 2500}
    assert _run("B1", ctx2)[2]["calls"] == 3, "the per-prompt (tier) budget overrides the flat one"


def test_b2_returns_the_draft_the_judge_prefers_in_both_orders(tmp_path, cfg):
    def judge(prompt):
        a = prompt.split("<<<REPORT A>>>")[1].split("<<<END REPORT A>>>")[0]
        pick = "A" if "SENTINEL_2" in a else ("B" if "SENTINEL_2" in prompt.split("<<<REPORT B>>>")[1] else "tie")
        return {c: pick for c in J.CRITERIA}

    b = FakeBackend(judge=judge)
    ctx = _ctx(tmp_path, cfg, b)
    path, rounds, record = _run("B2", ctx)
    assert "SENTINEL_2" in path.read_text()
    assert len(rounds[0]) == 3 and len(list((ctx.run_dir / "drafts" / prompt_key(TOPIC)).iterdir())) == 3
    judge_calls = [c for c in b.calls if c.model_role == "judge"]
    assert len(judge_calls) == 6, "3 pairs x 2 orders"
    assert record["calls"] == 9 and record["generation_output_tokens"] == 3000
    assert record["total_cost_usd"] == pytest.approx(0.06) and record["cost_incomplete"] is True
    assert set(record["providers"]) == {"gen", "jud"}


def test_b2_refuses_a_same_family_judge(tmp_path, cfg):
    cfg.models.providers.clear()
    with pytest.raises(J.SameFamilyJudge, match="judge_provider"):
        _run("B2", _ctx(tmp_path, cfg, FakeBackend()))
    path, _, _ = _run("B2", _ctx(tmp_path / "ok", cfg, FakeBackend(), allow_same_family=True))
    assert path.exists()


def test_b3_merge_keeps_every_draft_sentinel(tmp_path, cfg):
    b = FakeBackend()
    path, rounds, record = _run("B3", _ctx(tmp_path, cfg, b))
    text = path.read_text()
    assert all(f"SENTINEL_{i}" in text for i in (1, 2, 3))
    merge = [c for c in b.calls if c.role == "bench_merge"][0]
    assert all(f"<<<REPORT {i}>>>" in merge.prompt for i in (1, 2, 3)) and "Keep every distinct claim" in merge.prompt
    assert record["calls"] == 4 and len(rounds[0]) == 3


def test_failed_generation_is_an_arm_error_not_an_empty_report(tmp_path, cfg):
    from bench.arms import ArmError
    with pytest.raises(ArmError, match="boom"):
        _run("B0", _ctx(tmp_path, cfg, FakeBackend(fail_kinds={"draft"})))


def test_unknown_arm_and_s_passthrough():
    with pytest.raises(ValueError, match="unknown arm"):
        make_arm("B9", None)
    import orchestrator
    assert make_arm("S", None) is orchestrator.run_swarm


# --- judge -----------------------------------------------------------------


def test_position_biased_judge_yields_ties_and_counts_flips():
    v = J.compare("t", "report x", "report y", lambda p, s, schema: {c: "A" for c in J.CRITERIA})
    assert v["winner"] == "tie" and v["ties"] == 4 and v["order_flips"] == 4


def test_judge_preferring_a_marker_wins_in_both_orders_and_is_cached():
    asked = []

    def ask(prompt, system, schema):
        asked.append(prompt)
        a = prompt.split("<<<REPORT A>>>")[1].split("<<<END REPORT A>>>")[0]
        return {c: ("A" if "GOOD" in a else "B") for c in J.CRITERIA}

    cache: dict = {}
    v = J.compare("t", "the GOOD one", "the other", ask, cache=cache)
    assert v["winner"] == "x" and v["x_wins"] == 4 and v["order_flips"] == 0
    assert (v["len_x"], v["len_y"]) == (12, 9)
    assert J.compare("t", "the GOOD one", "the other", ask, cache=cache) is v and len(asked) == 2
    assert J.compare("t", "the other", "the GOOD one", ask)["winner"] == "y"


def test_failed_judgement_is_errored_tie_and_not_cached():
    cache: dict = {}
    v = J.compare("t", "a", "b", lambda p, s, schema: None, cache=cache)
    assert v["errored"] and v["winner"] == "tie" and cache == {}


def test_judge_prompt_asks_for_expected_facts_before_the_reports():
    p = J.build_prompt("task", "AAA", "BBB")
    assert p.index("expected_facts") < p.index("<<<REPORT A>>>") < p.index("<<<REPORT B>>>")
    assert "Do not reward length" in p


# --- budgets and preflight ---------------------------------------------------


def test_tier_budgets_are_medians_of_scored_prompts(tmp_path):
    class Slate:
        def by_id(self, pid):
            return type("P", (), {"tier": {"a": "easy", "b": "easy", "c": "easy", "d": "hard"}[pid]})()

    rows = [{"prompt_id": "a", "output_tokens": 100}, {"prompt_id": "b", "output_tokens": 300},
            {"prompt_id": "c", "output_tokens": 0, "error": "x"}, {"prompt_id": "d", "output_tokens": 900}]
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert tier_budgets(tmp_path, Slate()) == {"easy": 200, "hard": 900}


def test_preflight_names_each_problem(tmp_path, cfg):
    from bench.preflight import run_preflight
    from bench.runner import BenchConfig

    ok = run_preflight(BenchConfig(slate_path=Path("x"), arm="B0", citations="off"), blitz_cfg=cfg,
                       which=lambda b: "/bin/" + b)
    assert ok == []
    missing = run_preflight(BenchConfig(slate_path=Path("x"), arm="B2", citations="off"), blitz_cfg=cfg,
                            which=lambda b: None)
    assert any("gen-tool" in m for m in missing) and any("jud-tool" in m for m in missing)
    no_budget = run_preflight(BenchConfig(slate_path=Path("x"), arm="B1", citations="off"), blitz_cfg=cfg,
                              which=lambda b: "/bin/" + b)
    assert any("B1 has no budget" in m for m in no_budget)
    cfg.models.providers.clear()
    same = run_preflight(BenchConfig(slate_path=Path("x"), arm="B2", citations="off"), blitz_cfg=cfg,
                         which=lambda b: "/bin/" + b)
    assert any("judge provider" in m for m in same)
    full = run_preflight(BenchConfig(slate_path=Path("x"), arm="B0", citations="off"), blitz_cfg=cfg,
                         which=lambda b: "/bin/" + b,
                         disk_usage=lambda p: type("U", (), {"free": 5e8})())
    assert any("GB free" in m for m in full)


def test_call_log_records_finish_reason_so_truncation_is_visible(tmp_path, cfg):
    """2026-11-12 (vLLM live run): the adapter put finish_reason in metadata but
    the call log dropped it, so a report cut at the token limit looked complete."""

    class Truncating(FakeBackend):
        def call(self, call):
            r = super().call(call)
            r.metadata = {"finish_reason": "length", "thinking_chars": 0}
            return r

    ctx = _ctx(tmp_path, cfg, Truncating())
    _, _, record = _run("B0", ctx)
    row = _log_rows(ctx)[0]
    assert row["finish_reason"] == "length" and row["thinking_chars"] == 0
    assert record["truncated_calls"] == 1
    # A backend that reports nothing logs None, not a guess.
    ctx2 = _ctx(tmp_path / "b", cfg, FakeBackend())
    _, _, record2 = _run("B0", ctx2)
    assert _log_rows(ctx2)[0]["finish_reason"] is None and record2["truncated_calls"] == 0

    class OllamaTruncating(FakeBackend):
        def call(self, call):
            r = super().call(call)
            r.metadata = {"done_reason": "length"}
            return r

    ctx3 = _ctx(tmp_path / "c", cfg, OllamaTruncating())
    _, _, record3 = _run("B0", ctx3)
    assert _log_rows(ctx3)[0]["finish_reason"] == "length" and record3["truncated_calls"] == 1


# ---------------------------------------------------------------------------
# ITER-P1e: fairness fixes after the thinking-on rerun
# ---------------------------------------------------------------------------


class ScriptedBackend(FakeBackend):
    """Generation call number -> ("empty" | "length" | "http" | "slow")."""

    def __init__(self, script, **kw):
        super().__init__(**kw)
        self.script = dict(script)
        self.gen_calls = 0

    def call(self, call):
        if call.model_role == "judge":
            return super().call(call)
        self.gen_calls += 1
        what = self.script.get(self.gen_calls)
        if what == "empty":      # a thinking model that spent the whole request on reasoning
            self.calls.append(call)
            return AgentResult(backend_id="gen", adapter_kind="fake", model=call.model, text="", raw_stdout="",
                               parsed=None, elapsed_s=0.1, errored=True, output_tokens=46795,
                               error="openai_http: empty content (finish_reason='length')",
                               metadata={"finish_reason": "length", "reasoning_tokens": 46795})
        if what == "http":
            self.calls.append(call)
            return AgentResult(backend_id="gen", adapter_kind="fake", model=call.model, text="", raw_stdout="",
                               parsed=None, elapsed_s=0.1, errored=True, error="openai_http HTTP 500: x")
        result = super().call(call)
        if what == "length":     # cut at the token limit but with some content
            result.metadata = {"finish_reason": "length"}
        return result


def test_empty_reply_is_retried_once_and_both_calls_are_counted(tmp_path, cfg):
    b = ScriptedBackend({3: "empty"}, out_tokens=1000)        # the first revise comes back empty
    ctx = _ctx(tmp_path, cfg, b, output_token_budget=0)
    path, _, record = _run("B1", ctx)
    assert [c.role for c in b.calls] == ["bench_draft", "bench_critique", "bench_revise", "bench_revise"]
    assert record["calls"] == 4 and record["errored_calls"] == 1 and path.read_text().startswith("# Report 3")
    assert record["generation_output_tokens"] == 3000 + 46795, "the wasted call is still a cost"
    assert record["finished_generation_output_tokens"] == 3000, "but it is not budget"
    assert [r["errored"] for r in _log_rows(ctx)] == [False, False, True, False]


def test_second_empty_reply_and_other_errors_fail_the_arm(tmp_path, cfg):
    b = ScriptedBackend({1: "empty", 2: "empty"})
    with pytest.raises(Exception, match="empty content.*after one retry"):
        _run("B0", _ctx(tmp_path, cfg, b))
    assert b.gen_calls == 2
    b2 = ScriptedBackend({1: "http"})
    with pytest.raises(Exception, match="HTTP 500"):
        _run("B0", _ctx(tmp_path / "x", cfg, b2))
    assert b2.gen_calls == 1, "an HTTP error is not retried"


def test_b1_budget_counts_only_normally_finished_tokens_and_retry_is_not_a_cycle(tmp_path, cfg):
    # Calls 2 and 3 are cut at the limit: 3 calls = 3000 tokens generated, 1000 finished.
    b = ScriptedBackend({2: "length", 3: "length"}, out_tokens=1000)
    _, _, record = _run("B1", _ctx(tmp_path, cfg, b, output_token_budget=2500))
    assert record["calls"] == 5, "1000 finished < 2500, so one more cycle; 3000 >= 2500 stops"
    assert record["generation_output_tokens"] == 5000 and record["finished_generation_output_tokens"] == 3000
    # A retried empty reply does not use up one of the nine calls.
    b2 = ScriptedBackend({3: "empty"}, out_tokens=10)
    _, _, rec2 = _run("B1", _ctx(tmp_path / "y", cfg, b2, output_token_budget=10**9))
    assert rec2["calls"] == B1_MAX_CALLS + 1 and rec2["errored_calls"] == 1


def test_no_call_starts_after_the_prompt_time_limit(tmp_path, cfg, monkeypatch):
    from bench import arms as A
    now = [1000.0]
    monkeypatch.setattr(A.time, "monotonic", lambda: now[0])

    class Slow(FakeBackend):
        def call(self, call):
            now[0] += 40                      # every call takes 40 s
            return super().call(call)

    b = Slow(out_tokens=10)
    ctx = _ctx(tmp_path, cfg, b, output_token_budget=10**9, prompt_timeout_s=100, timeout_s=900)
    with pytest.raises(Exception, match="prompt time limit of 100s reached"):
        A.run_b1(ctx, TOPIC)
    assert len(b.calls) == 3, "calls at 0, 40 and 80 s start; the one due at 120 s does not"
    assert [c.timeout_s for c in b.calls] == [100, 60, 20], "a call may not outlive the prompt's limit"
    # Without a prompt limit the configured call timeout is used as is.
    b2 = FakeBackend()
    A.run_b0(_ctx(tmp_path / "z", cfg, b2, timeout_s=1234), TOPIC)
    assert b2.calls[0].timeout_s == 1234


def test_tier_budgets_prefer_finished_generation_tokens(tmp_path):
    from bench import load_slate
    slate = load_slate(Path(__file__).resolve().parents[2] / "bench" / "slate_v1.toml")
    tier = slate.by_id("s001").tier
    (tmp_path / "results.jsonl").write_text(json.dumps(
        {"prompt_id": "s001", "output_tokens": 1468886, "finished_generation_output_tokens": 400000,
         "error": None, "timeout": False}) + "\n", encoding="utf-8")
    assert tier_budgets(tmp_path, slate) == {tier: 400000}


def test_sync_arm_wraps_run_sync_swarm_and_preflight_checks_sync_and_b1g(tmp_path, cfg, monkeypatch):
    import sync.engine as sync_engine
    from bench.arms import ARMS
    from bench.preflight import run_preflight
    from bench.runner import BenchConfig

    assert "SYNC" in ARMS and "B1G" in ARMS
    fake_out = tmp_path / "sync_out.md"
    fake_out.write_text("# Sync Report\n\nContent.", encoding="utf-8")
    seen = {}

    async def fake_run_sync(topic, **kwargs):
        seen["topic"] = topic
        seen.update(kwargs)
        return type("Summary", (), {"filepath": fake_out})()

    monkeypatch.setattr(sync_engine, "run_sync_swarm", fake_run_sync)
    arm_fn = make_arm("SYNC", None)
    got = asyncio.run(arm_fn(TOPIC, max_rounds=2, use_redis=False, backend_id="gen"))
    assert got == fake_out
    assert seen["topic"] == TOPIC and seen["max_cycles"] == 2 and seen["backend_id"] == "gen"

    # Preflight validates SYNC roles and B1G compute-matched budget
    assert run_preflight(BenchConfig(slate_path=Path("x"), arm="SYNC", citations="off"),
                         blitz_cfg=cfg, which=lambda b: "/bin/" + b) == []
    missing_sync = run_preflight(BenchConfig(slate_path=Path("x"), arm="SYNC", citations="off"),
                                 blitz_cfg=cfg, which=lambda b: None)
    assert any("gen-tool" in m for m in missing_sync)
    no_b1g_budget = run_preflight(BenchConfig(slate_path=Path("x"), arm="B1G", citations="off"),
                                  blitz_cfg=cfg, which=lambda b: "/bin/" + b)
    assert any("B1G has no budget" in m for m in no_b1g_budget)


def test_runner_copies_report_and_sync_trace_and_reads_invocations(tmp_path):
    import time
    from bench import load_slate
    from bench.runner import BenchConfig, run_one_prompt

    slate = load_slate(Path(__file__).resolve().parents[2] / "bench" / "slate_v1.toml")
    prompt = slate.by_id("s001")
    metrics_path = tmp_path / "metrics.jsonl"
    out_md = tmp_path / "sync_report.md"
    out_md.write_text("# SQLite WAL\n\nWAL file structure and checkpointing.", encoding="utf-8")
    out_md.with_suffix(".sync_trace.json").write_text(json.dumps({"diversity": {"n_effective": 2.0}}), encoding="utf-8")

    async def fake_sync_swarm(topic, **_kw):
        metrics_path.write_text(json.dumps({
            "run_id": "sync_1", "topic": topic, "timestamp": time.time() + 1.0,
            "total_agent_invocations": 6, "total_output_tokens": 1200,
            "finished_generation_output_tokens": 900, "total_cost_usd": 0.12,
            "consensus_reached": True, "rounds_to_consensus": 1,
        }) + "\n", encoding="utf-8")
        return out_md

    run_dir = tmp_path / "run_sync"
    run_dir.mkdir()
    cfg = BenchConfig(slate_path=Path("x"), arm="SYNC", citations="off")
    row = asyncio.run(run_one_prompt(prompt, cfg, run_dir, swarm_fn=fake_sync_swarm, metrics_path=metrics_path))
    assert row.arm == "SYNC" and row.calls == 6 and row.finished_generation_output_tokens == 900
    assert (run_dir / "reports" / "s001.md").exists()
    assert json.loads((run_dir / "reports" / "s001.sync_trace.json").read_text())["diversity"]["n_effective"] == 2.0
