"""Blitz-Swarm bench runner — executes a slate against the swarm.

Lifecycle:
    1. load_slate
    2. filter by args
    3. for each prompt:
         a. budget gate
         b. invoke run_swarm (or injected swarm_fn for tests)
         c. find matching metrics.jsonl record
         d. read final markdown output
         e. compute coverage hits, MAST flags
         f. write per-prompt JSONL row (atomic, fsync)
    4. aggregate -> summary.json
    5. write stats.md

Design notes:
- `swarm_fn` is injected so tests can mock without spending $.
- `swarm_fn` contract (bench-01): returns the output Path, or
  `(Path, rounds)` where `rounds` is the per-round list of per-agent output
  dicts. The MAST detectors (`bench.detectors.detect_all`) run only on real
  per-agent outputs — never on aggregates. A plain Path still works: the
  runner looks for a sibling `<output>.rounds.json` (the orchestrator writes
  one) and otherwise records that the detectors did not run.
- Per-prompt rows are appended to results.jsonl with fsync; the runner
  is resumable: re-running skips prompt_ids already present in the file.
- Cost tracking uses `total_cost_usd` from `metrics.jsonl` (CLI envelope).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

# Make the blitz-swarm package root importable when running as a module.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench import BenchPrompt, BenchSlate, load_slate
from bench.detectors import detect_all, research_quality_composite
from bench.stats import bootstrap_ci, paired_t_test, cohens_d


BENCH_ROOT = Path(__file__).resolve().parent
RUNS_DIR = BENCH_ROOT / "runs"
METRICS_PATH = _REPO_ROOT / "output" / "metrics.jsonl"   # metrics.py writes here (WP3)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BenchConfig:
    """Runtime config for one bench run."""

    slate_path: Path
    slate_filter_ids: tuple[str, ...] = ()
    slate_filter_tiers: tuple[str, ...] = ()
    slate_filter_domains: tuple[str, ...] = ()
    parallel_prompts: int = 2
    # Audit fix C5a: hard research prompts routinely exceed 20 min; the old
    # 1200s default produced spurious timeouts that poisoned the bench mean.
    per_prompt_timeout_s: int = 3600
    total_budget_usd: float = 8.00
    max_rounds: int = 4
    use_redis: bool = False
    seed: int = 42
    backend_id: str | None = None  # swarm backend (e.g. "codex"); None = blitz default
    started_utc: str = ""
    git_sha: str = ""
    # Phase 1 (2026-11-11): comparison arms and metrics that can lose.
    arm: str = "S"                      # bench/arms.py: S | B0 | B1 | B2 | B3
    output_token_budget: int = 0        # B1 stop rule (flat); see budget_from
    budget_from: str = ""               # S run dir: per-tier median output tokens become B1's budget
    n_drafts: int = 0                   # B2/B3; 0 = the planner's researcher count
    allow_same_family: bool = False     # let B2's judge share the generator's provider (biased)
    citations: str = "off"              # M1: off | offline (cache only) | live
    output_token_cap: int = 0           # stop starting prompts once the run has generated this many
    arm_call_timeout_s: int = 900       # baseline arms: limit for one generation call
    condition: str = ""                 # label for what differs from other runs of this arm (e.g. "think-off")

    def filter_slate(self, slate: BenchSlate) -> list[BenchPrompt]:
        return slate.filter(
            ids=self.slate_filter_ids or None,
            tiers=self.slate_filter_tiers or None,
            domains=self.slate_filter_domains or None,
        )


@dataclass(slots=True)
class PromptResult:
    """One row of bench/runs/<run_id>/results.jsonl."""

    prompt_id: str
    run_id: str
    swarm_run_id: str
    prompt_sha256: str
    output_md_path: str
    started_utc: str
    elapsed_s: float
    cost_usd: float
    input_tokens: int
    output_tokens: int
    consensus_reached: bool
    rounds_to_consensus: int
    quality: dict          # {coverage, accuracy, clarity, depth, avg} — LLM-judge (SECONDARY)
    functional_composite: dict  # research_quality_composite() output (PRIMARY signal);
                                # all-None (MISSING) on timeout/error — excluded from mean (C5a)
    coverage_hits: int
    coverage_total: int
    timeout: bool
    error: str | None
    mast_flags: list[str]
    # bench-01: True only when detect_all actually ran on per-agent outputs.
    # An empty mast_flags with this False means "not checked", not "clean".
    mast_detectors_ran: bool = False
    arm: str = "S"
    calls: int = 0                       # model calls (baseline arms; 0 = not recorded for S)
    generation_output_tokens: int = 0    # output tokens excluding judge calls
    finished_generation_output_tokens: int = 0   # ...and excluding errored / cut-off calls (B1's budget basis)
    cost_incomplete: bool = False        # some call reported no cost -> cost_usd is a lower bound
    citation_check: dict | None = None   # bench/citations.py M1 block (None = not run)
    beta: dict | None = None             # detectors.beta_coverage over the arm's drafts


# Type alias for the swarm function (injected for testing). Returns either
# the output Path or (Path, rounds) — see the module docstring.
SwarmFn = Callable[..., Awaitable["Path | tuple[Path, list[list[dict]]]"]]


def _provider_options(blitz_cfg, provider_id: str) -> dict:
    """Open-ended provider settings that change what a call does (for
    example an Ollama `think = false`). Recorded per run: two runs of the
    same model with different options are not the same condition."""
    try:
        meta = dict(blitz_cfg.backend.get_provider(provider_id).metadata or {})
    except (KeyError, AttributeError):
        return {}
    return {k: v for k, v in sorted(meta.items()) if isinstance(v, (str, int, float, bool, list, dict))}

def _arm_record(result: Any) -> dict | None:
    """The metrics record a baseline arm returns as the third tuple item
    (bench/arms.py); None for the swarm, whose record is in metrics.jsonl."""
    if isinstance(result, tuple) and len(result) == 3 and isinstance(result[2], dict):
        return result[2]
    return None


def _split_swarm_result(result: Any) -> tuple[Any, list[list[dict]]]:
    """Normalise a swarm_fn return value into (out_path, rounds)."""
    if isinstance(result, tuple) and len(result) == 3:
        result = result[:2]
    if isinstance(result, tuple) and len(result) == 2:
        out_path, rounds = result
        if _valid_rounds(rounds):
            return out_path, rounds
        return out_path, []
    return result, []


def _valid_rounds(data: Any) -> bool:
    return (
        isinstance(data, list)
        and all(isinstance(rnd, list) for rnd in data)
        and all(isinstance(o, dict) for rnd in data for o in rnd)
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _portable(path) -> str:
    """A path as it should appear in committed artefacts: relative to the
    repo root when inside it, else with the home directory collapsed to
    `~`. Absolute home paths in bench/runs/*.json tripped the leak gate on
    2026-11-04 (no home folders in anything public)."""
    if not path:
        return ""
    try:
        pth = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return str(path)
    try:
        return str(pth.relative_to(_REPO_ROOT))
    except ValueError:
        pass
    try:
        return "~/" + str(pth.relative_to(Path.home()))
    except ValueError:
        return str(pth)


def _git_sha() -> str:
    """Return short git SHA, or 'nogit' if unavailable."""
    try:
        # subprocess with argv, not os.popen with an unquoted path: a repo
        # path containing spaces made this silently return "nogit"
        # (AUDIT 2026-10-27 M5).
        proc = subprocess.run(["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10)
        sha = proc.stdout.strip() if proc.returncode == 0 else ""
        return sha[:12] if sha else "nogit"
    except Exception:
        return "nogit"


def _blitz_swarm_version() -> str:
    """Package version from local pyproject.toml when in a checkout, else
    installed metadata (wheel), else 'unknown'.

    Preferring pyproject.toml avoids a stale editable install in site-packages
    shadowing the checked-out version (v0.5 WP0).
    """
    pyproject = _REPO_ROOT / "pyproject.toml"
    if pyproject.exists():
        try:
            import tomllib

            with open(pyproject, "rb") as f:
                return str(tomllib.load(f)["project"]["version"])
        except Exception:
            pass
    try:
        from importlib.metadata import version as _pkg_version

        return _pkg_version("blitz-swarm")
    except Exception:
        return "unknown"


def _run_id(cfg: BenchConfig, slate: BenchSlate) -> str:
    """Deterministic run_id: started_utc + git_sha + slate_id."""
    timestamp = cfg.started_utc.replace(":", "").replace("-", "").split("+")[0]
    arm = "" if cfg.arm == "S" else f"_{cfg.arm}"
    return f"{timestamp}_{cfg.git_sha}_{slate.slate_id}{arm}"


def _resumable_ids(run_dir: Path) -> set[str]:
    """Read existing results.jsonl and return prompt_ids already done."""
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        return set()
    done: set[str] = set()
    with results_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if "prompt_id" in row:
                    done.add(row["prompt_id"])
            except json.JSONDecodeError:
                continue
    return done


def _append_jsonl(path: Path, row: dict) -> None:
    """Atomic append + fsync."""
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _coverage_count(md: str, expected: list[str]) -> int:
    """Count how many expected_coverage keywords are present (case-insensitive)."""
    if not md or not expected:
        return 0
    md_lower = md.lower()
    hits = 0
    for kw in expected:
        if kw.lower() in md_lower:
            hits += 1
    return hits


def _normalize_topic(topic: str) -> str:
    """Normalize a topic string for robust metrics-record matching (H4).

    Collapses every whitespace run to a single space, strips, casefolds, and
    truncates to the first 120 characters. This tolerates the drift we have
    observed between the prompt text the runner sends and the topic the swarm
    writes to metrics.jsonl (trailing newlines, double spaces, case changes,
    long-topic truncation) — drift that used to silently zero cost/tokens.
    """
    collapsed = " ".join((topic or "").split())
    return collapsed.casefold()[:120]


def _find_metrics_record_for_topic(
    topic: str,
    *,
    metrics_path: Path = METRICS_PATH,
    after_timestamp: float | None = None,
) -> dict | None:
    """Find the most recent metrics.jsonl record matching the topic.

    Audit fix H4: topics are compared via ``_normalize_topic`` (collapse
    whitespace, strip, casefold, first 120 chars) instead of exact string
    equality, PLUS the existing after-timestamp window so an old run with the
    same topic is never picked up. A miss returns None — the caller logs it
    loudly and records cost/tokens as 0 rather than crashing.
    """
    if not metrics_path.exists():
        return None
    want = _normalize_topic(topic)
    matches: list[dict] = []
    with metrics_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if _normalize_topic(str(row.get("topic") or "")) != want:
                continue
            if after_timestamp is not None and float(row.get("timestamp", 0)) <= after_timestamp:
                continue
            matches.append(row)
    if not matches:
        return None
    return max(matches, key=lambda r: float(r.get("timestamp", 0)))


def _build_quality_dict(record: dict | None) -> dict:
    """Extract quality scores from a metrics.jsonl record."""
    if not record:
        return {"coverage": 0, "accuracy": 0, "clarity": 0, "depth": 0, "avg": 0.0}
    return {
        "coverage": float(record.get("coverage", 0) or 0),
        "accuracy": float(record.get("accuracy", 0) or 0),
        "clarity": float(record.get("clarity", 0) or 0),
        "depth": float(record.get("depth", 0) or 0),
        "avg": float(record.get("avg_quality", 0) or 0),
    }


def _slate_entry_for(prompt: BenchPrompt) -> dict:
    """Build the `slate_entry` dict that `research_quality_composite` reads.

    `BenchPrompt` (bench/__init__.py) is a frozen dataclass that only carries
    `expected_coverage`; the upgrade slate's richer `expected_subtopics` field
    is not loaded into the dataclass. We therefore feed the keyword list under
    both `expected_subtopics` (coverage scoring) and leave sources empty unless
    a future loader supplies them. This keeps the functional coverage sub-score
    consistent with the existing keyword-based `_coverage_count`.
    """
    expected = list(prompt.expected_coverage)
    return {
        "expected_subtopics": expected,
        "sources": [],
    }


# A composite scorecard for prompts that never produced an artifact
# (timeout / error). Audit fix C5a: the composite is MISSING (None), not 0.0.
# A prompt that never finished tells us nothing about artifact quality, so it
# must be EXCLUDED from the functional mean — scoring it 0.0 punished slow
# backends twice (timeout flag AND a quality crater) and poisoned A/B
# comparisons. Missing prompts are surfaced loudly instead, via
# summary["functional_composite"]["missing"] and summary["timeouts"].
_MISSING_COMPOSITE: dict = {
    "arxiv_validity": None,
    "citation_grounding": None,
    "citations": None,
    "coverage": None,
    "dedup_overlap": None,
    "novelty": None,
    "composite": None,
}


def _load_round_outputs(out_path: Any) -> list[list[dict]]:
    """Best-effort load of per-agent round outputs for the MAST detectors (G6).

    The detectors in ``bench/detectors.detect_all`` need the full per-round,
    per-agent structured outputs as a ``list[list[dict]]``. metrics.jsonl does
    not carry these. If a run writes a sibling ``rounds.json`` next to the
    output markdown (``<output>.md`` -> ``<output>.rounds.json``, or a
    ``rounds.json`` in the same directory), shaped as ``[[{...}, ...], ...]``,
    we load and return it. Otherwise we return ``[]`` so the caller keeps
    ``flags=[]`` rather than fabricating failure modes.
    """
    if not isinstance(out_path, Path):
        return []
    candidates = [
        out_path.with_suffix(".rounds.json"),
        out_path.parent / "rounds.json",
    ]
    for cand in candidates:
        try:
            if not cand.exists():
                continue
            data = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        # Validate shape: list of rounds, each a list of agent-output dicts.
        if _valid_rounds(data):
            return data
    return []


# ---------------------------------------------------------------------------
# Per-prompt execution
# ---------------------------------------------------------------------------


async def run_one_prompt(
    prompt: BenchPrompt,
    cfg: BenchConfig,
    run_dir: Path,
    *,
    swarm_fn: SwarmFn,
    metrics_path: Path = METRICS_PATH,
    prior: Sequence[str] = (),
) -> PromptResult:
    """Run a single prompt through the swarm and collect its result.

    `prior` is the list of earlier prompt outputs (markdown) in the run, used
    by the functional research-quality scorer to penalise near-duplicate
    artifacts (novelty sub-score). Empty `prior` means everything is novel.
    """
    started = time.monotonic()
    started_utc_iso = _utc()
    pre_run_timestamp = time.time()

    try:
        swarm_result = await asyncio.wait_for(
            swarm_fn(
                prompt.text,
                max_rounds=cfg.max_rounds,
                use_redis=cfg.use_redis,
                # Only pass backend_id when set, so injected test swarm_fns that
                # don't accept the kwarg keep working (default = blitz backend).
                **({"backend_id": cfg.backend_id} if cfg.backend_id else {}),
            ),
            timeout=cfg.per_prompt_timeout_s,
        )
    except asyncio.TimeoutError:
        row = _timeout_result(prompt, run_dir, started, started_utc_iso)
        row.arm = cfg.arm            # a failed row of a baseline arm is not an S row
        return row
    except Exception as e:
        row = _error_result(prompt, run_dir, started, started_utc_iso, repr(e))
        row.arm = cfg.arm
        return row

    out_path, returned_rounds = _split_swarm_result(swarm_result)
    elapsed = round(time.monotonic() - started, 1)

    arm_record = _arm_record(swarm_result)
    record = arm_record or _find_metrics_record_for_topic(
        prompt.text, metrics_path=metrics_path, after_timestamp=pre_run_timestamp,
    )
    # H4: one loud line per prompt so a metrics miss is never silent. A miss
    # must not crash the run — cost/tokens stay 0 — but it must be visible.
    if arm_record is not None:
        print(f"[bench] arm {cfg.arm} record for {prompt.id}: {arm_record.get('calls')} calls", flush=True)
    elif record is not None:
        print(f"[bench] metrics record MATCHED for {prompt.id}", flush=True)
    else:
        print(
            f"[bench] metrics record MISS for {prompt.id} — no metrics.jsonl row "
            f"matched the normalized topic in the post-start window; "
            f"cost/tokens recorded as 0",
            flush=True,
        )

    md = ""
    if isinstance(out_path, Path) and out_path.exists():
        try:
            md = out_path.read_text(encoding="utf-8")
        except OSError:
            md = ""
        # Copy the report (and any v0.5/v0.6 sidecar telemetry) into run_dir/reports
        # so bench.compare can always re-score committed S / SYNC runs cleanly.
        if md:
            try:
                reports_dir = run_dir / "reports"
                reports_dir.mkdir(parents=True, exist_ok=True)
                dest_md = reports_dir / f"{prompt.id}.md"
                if not dest_md.exists():
                    dest_md.write_text(md, encoding="utf-8")
                for suffix in (".sync_trace.json", ".audit.json", ".evidence.json"):
                    src_sidecar = out_path.with_suffix(suffix)
                    if src_sidecar.exists():
                        (reports_dir / f"{prompt.id}{suffix}").write_text(
                            src_sidecar.read_text(encoding="utf-8"), encoding="utf-8",
                        )
            except OSError:
                pass

    # ---- G6 / bench-01: MAST failure-mode detectors (rule-based, no LLM) --
    # detect_all() needs per-agent round outputs (list[list[dict]]). They come
    # from the swarm_fn return value `(Path, rounds)` or from the sibling
    # `<output>.rounds.json` the orchestrator writes. metrics.jsonl only
    # carries aggregates, so without either the detectors do NOT run and the
    # row says so (mast_detectors_ran=False) — we never fabricate "clean".
    rounds_list = returned_rounds or _load_round_outputs(out_path)
    detectors_ran = bool(rounds_list)
    if detectors_ran:
        flags = detect_all(rounds_list, output_md_chars=len(md))
    else:
        flags = []
        print(
            f"[bench] MAST detectors not run for {prompt.id} (no per-agent outputs)",
            flush=True,
        )

    quality = _build_quality_dict(record)
    coverage_hits = _coverage_count(md, prompt.expected_coverage)

    # ---- G1: PRIMARY functional research-quality composite ----------------
    # ---- M1: citation resolution (off | offline | live) --------------------
    citation_check = None
    if cfg.citations in ("offline", "live") and md:
        from bench.citations import check_report
        try:
            citation_check = check_report(md, offline=cfg.citations == "offline")
        except Exception as exc:      # the bench never dies on a metric
            print(f"[bench] citation check failed for {prompt.id}: {exc!r}", flush=True)
    functional = research_quality_composite(
        md, _slate_entry_for(prompt), prior=list(prior), citation_check=citation_check,
    )
    # ---- M4: co-failure on coverage items across the arm's drafts ----------
    beta = None
    first_round = rounds_list[0] if rounds_list else []
    drafts = [str(o.get("findings") or "") for o in first_round
              if o.get("role") == "researcher" and not o.get("_error")]
    if len(drafts) >= 2:
        from bench.detectors import beta_coverage
        beta = beta_coverage(drafts, list(prompt.expected_coverage))

    return PromptResult(
        prompt_id=prompt.id,
        run_id=run_dir.name,
        swarm_run_id=record.get("run_id", "") if record else "",
        prompt_sha256=hashlib.sha256(prompt.text.encode()).hexdigest(),
        output_md_path=_portable(out_path) if isinstance(out_path, Path) else "",
        started_utc=started_utc_iso,
        elapsed_s=elapsed,
        cost_usd=float(record.get("total_cost_usd", 0) or 0) if record else 0.0,
        input_tokens=int(record.get("total_input_tokens", 0) or 0) if record else 0,
        output_tokens=int(record.get("total_output_tokens", 0) or 0) if record else 0,
        consensus_reached=bool(record.get("consensus_reached", False)) if record else False,
        rounds_to_consensus=int(record.get("rounds_to_consensus", 0) or 0) if record else 0,
        quality=quality,
        functional_composite=functional,
        coverage_hits=coverage_hits,
        coverage_total=len(prompt.expected_coverage),
        timeout=False,
        error=None,
        mast_flags=flags,
        mast_detectors_ran=detectors_ran,
        arm=cfg.arm,
        calls=int(record.get("calls") or record.get("total_agent_invocations") or 0) if record else 0,
        generation_output_tokens=int(
            record.get("generation_output_tokens", record.get("total_output_tokens", 0)) or 0
        ) if record else 0,
        finished_generation_output_tokens=int(
            record.get("finished_generation_output_tokens", 0) or 0) if record else 0,
        cost_incomplete=bool(record.get("cost_incomplete", False)) if record else False,
        citation_check=citation_check,
        beta=beta,
    )


def _timeout_result(prompt: BenchPrompt, run_dir: Path, started: float, started_utc_iso: str) -> PromptResult:
    return PromptResult(
        prompt_id=prompt.id,
        run_id=run_dir.name,
        swarm_run_id="",
        prompt_sha256=hashlib.sha256(prompt.text.encode()).hexdigest(),
        output_md_path="",
        started_utc=started_utc_iso,
        elapsed_s=round(time.monotonic() - started, 1),
        cost_usd=0.0,
        input_tokens=0,
        output_tokens=0,
        consensus_reached=False,
        rounds_to_consensus=0,
        quality={"coverage": 0, "accuracy": 0, "clarity": 0, "depth": 0, "avg": 0.0},
        functional_composite=dict(_MISSING_COMPOSITE),
        coverage_hits=0,
        coverage_total=len(prompt.expected_coverage),
        timeout=True,
        error="timeout",
        mast_flags=["FM-3.1"],
    )


def _error_result(
    prompt: BenchPrompt, run_dir: Path, started: float, started_utc_iso: str, msg: str,
) -> PromptResult:
    return PromptResult(
        prompt_id=prompt.id,
        run_id=run_dir.name,
        swarm_run_id="",
        prompt_sha256=hashlib.sha256(prompt.text.encode()).hexdigest(),
        output_md_path="",
        started_utc=started_utc_iso,
        elapsed_s=round(time.monotonic() - started, 1),
        cost_usd=0.0,
        input_tokens=0,
        output_tokens=0,
        consensus_reached=False,
        rounds_to_consensus=0,
        quality={"coverage": 0, "accuracy": 0, "clarity": 0, "depth": 0, "avg": 0.0},
        functional_composite=dict(_MISSING_COMPOSITE),
        coverage_hits=0,
        coverage_total=len(prompt.expected_coverage),
        timeout=False,
        error=msg,
        mast_flags=[],
    )


# ---------------------------------------------------------------------------
# Aggregation + summary
# ---------------------------------------------------------------------------


def _read_results(run_dir: Path) -> list[dict]:
    path = run_dir / "results.jsonl"
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def aggregate(run_dir: Path, slate: BenchSlate, cfg: BenchConfig) -> dict:
    """Aggregate per-prompt rows into a single summary.json. Returns the dict."""
    rows = _read_results(run_dir)
    # Quality statistics use SCORED prompts only. An errored or timed-out
    # prompt has no artifact; averaging its zeros in pulled every mean down
    # and made a flaky backend look like a bad swarm (AUDIT M5). Errors are
    # reported separately under slate.prompts_errored / prompts_timed_out.
    scored = [r for r in rows if r.get("quality") and not r.get("error") and not r.get("timeout")]

    # Per-dim aggregates
    by_dim: dict[str, dict[str, float]] = {}
    for dim in ("avg", "coverage", "accuracy", "clarity", "depth"):
        vals = [r["quality"].get(dim, 0) for r in scored]
        if not vals:
            by_dim[dim] = {"mean": 0.0, "stddev": 0.0, "ci95": [0.0, 0.0]}
            continue
        mean = float(statistics.mean(vals))
        sd = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
        ci_lo, ci_hi = bootstrap_ci(vals, ci=95.0, n_resamples=2000, seed=cfg.seed)
        by_dim[dim] = {"mean": round(mean, 3), "stddev": round(sd, 3),
                       "ci95": [round(ci_lo, 3), round(ci_hi, 3)]}

    # By tier
    by_tier: dict[str, dict] = {}
    for tier in ("easy", "medium", "hard"):
        tier_rows = [r for r in scored if slate.by_id(r["prompt_id"]).tier == tier
                     if r.get("prompt_id") and any(p.id == r["prompt_id"] for p in slate.prompts)]
        if tier_rows:
            avgs = [r["quality"].get("avg", 0) for r in tier_rows]
            costs = [r.get("cost_usd", 0) for r in tier_rows]
            by_tier[tier] = {
                "n": len(tier_rows),
                "avg_quality": round(statistics.mean(avgs), 3) if avgs else 0,
                "avg_cost": round(statistics.mean(costs), 4) if costs else 0,
            }
        else:
            by_tier[tier] = {"n": 0, "avg_quality": 0, "avg_cost": 0}

    # MAST flag summary (+ how many rows the detectors actually ran on)
    flag_counts: dict[str, int] = {}
    for r in rows:
        for fm in r.get("mast_flags", []) or []:
            flag_counts[fm] = flag_counts.get(fm, 0) + 1
    mast_detectors_ran = sum(1 for r in rows if r.get("mast_detectors_ran"))

    # PRIMARY signal — functional research-quality composite (deterministic).
    # CONTRACT (read by the driver's _bench_avg_quality):
    #   summary["functional_composite"] = {
    #       "mean": <float 0..1> | None,        # None when NO prompt was scoreable
    #       "per_prompt": {prompt_id: composite},  # scored prompts only
    #       "missing": [prompt_id, ...],        # timeout/error rows, EXCLUDED from mean
    #   }
    # Audit fix C5a: a timed-out or errored prompt has no artifact to score.
    # Its composite is MISSING (None) and must not contribute 0.0 to the mean
    # — that punished slow backends twice and poisoned A/B comparisons. If
    # every prompt is missing, mean is None (not 0.0): "no signal", never
    # "measured zero quality". The driver falls back to the judge avg then.
    fc_per_prompt: dict[str, float] = {}
    fc_missing: list[str] = []
    for r in rows:
        pid = r.get("prompt_id")
        if not pid:
            continue
        fc = r.get("functional_composite") or {}
        comp = fc.get("composite")
        if comp is None:
            fc_missing.append(pid)
            continue
        fc_per_prompt[pid] = round(float(comp), 4)
    fc_mean = (
        round(statistics.mean(fc_per_prompt.values()), 4) if fc_per_prompt else None
    )
    functional_composite = {
        "mean": fc_mean,
        "per_prompt": fc_per_prompt,
        "missing": sorted(fc_missing),
    }
    timeout_ids = sorted({
        r["prompt_id"] for r in rows if r.get("timeout") and r.get("prompt_id")
    })

    summary = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "started_utc": cfg.started_utc,
        "ended_utc": _utc(),
        "code": {
            "git_sha": cfg.git_sha,
            "blitz_swarm_version": _blitz_swarm_version(),
            "python_version": sys.version.split()[0],
        },
        "config": {
            "slate_path": _portable(cfg.slate_path),
            "max_rounds": cfg.max_rounds,
            "use_redis": cfg.use_redis,
            "seed": cfg.seed,
            "total_budget_usd": cfg.total_budget_usd,
            "per_prompt_timeout_s": cfg.per_prompt_timeout_s,
        },
        "slate": {
            "slate_id": slate.slate_id,
            "sha256": slate.sha256,
            "prompt_count": len(slate),
            "prompts_run": len([r for r in rows if not r.get("error")]),
            "prompts_skipped": 0,
            "prompts_timed_out": len([r for r in rows if r.get("timeout")]),
            "prompts_errored": len([r for r in rows if r.get("error") and not r.get("timeout")]),
        },
        # PRIMARY: deterministic functional research-quality composite.
        "functional_composite": functional_composite,
        # C5a: prompt ids that hit per_prompt_timeout_s — loud, machine-readable.
        "timeouts": timeout_ids,
        # SECONDARY: LLM-judge aggregate (kept for comparison, no longer the
        # gating signal — the driver reads functional_composite.mean first).
        "aggregate_quality": by_dim,
        "by_tier": by_tier,
        "consensus": {
            "rate": round(
                sum(1 for r in rows if r.get("consensus_reached")) / max(len(rows), 1), 3,
            ),
            "avg_rounds_to_consensus": round(
                statistics.mean([r.get("rounds_to_consensus", 0) for r in rows]) if rows else 0,
                3,
            ),
        },
        "cost": {
            "total_usd": round(sum(r.get("cost_usd", 0) for r in rows), 4),
            "input_tokens_total": sum(r.get("input_tokens", 0) for r in rows),
            "output_tokens_total": sum(r.get("output_tokens", 0) for r in rows),
        },
        "mast_flags_summary": flag_counts,
        # bench-01: rows on which detect_all actually ran. 0 => "not checked".
        "mast_detectors_ran": mast_detectors_ran,
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def paired_comparison(summary: dict, baseline: dict) -> dict:
    """Paired stats of this run vs a baseline run over the prompts both scored.

    Pairs on `functional_composite.per_prompt` (the PRIMARY signal). Returns
    n, mean delta, paired t, p, df, Cohen's d_z and the p-value method; with
    n < 2 the test is not computable and `reason` says why (bench-03: no
    fabricated p from one pair, no normal approximation at tiny n — see
    bench/stats.t_two_sided_p).
    """
    mine = (summary.get("functional_composite") or {}).get("per_prompt") or {}
    base = (baseline.get("functional_composite") or {}).get("per_prompt") or {}
    common = sorted(set(mine) & set(base))
    out: dict[str, Any] = {
        "baseline_run_id": baseline.get("run_id", ""),
        "n_pairs": len(common),
        "prompt_ids": common,
    }
    if len(common) < 2:
        out.update({"t_stat": None, "p_value": None, "df": None, "cohens_d": None,
                    "mean_delta": None,
                    "reason": "fewer than 2 prompts scored in both runs"})
        return out
    a = [float(mine[pid]) for pid in common]
    b = [float(base[pid]) for pid in common]
    t, p, df = paired_t_test(a, b)
    out.update({
        "mean_delta": round(statistics.mean(x - y for x, y in zip(a, b)), 4),
        "t_stat": round(t, 4), "p_value": round(p, 6), "df": df,
        "cohens_d": round(cohens_d(a, b), 4),
        "p_method": _p_method(df),
    })
    return out


def _p_method(df: int) -> str:
    try:
        import scipy  # noqa: F401

        return "scipy.stats.t"
    except ImportError:
        from bench.stats import NORMAL_APPROX_MIN_DF

        return "student-t (incomplete beta)" if df < NORMAL_APPROX_MIN_DF else "normal approx (df>=30)"


def _paired_comparison_lines(summary: dict, baseline: dict) -> list[str]:
    cmp = paired_comparison(summary, baseline)
    lines = [f"## Paired comparison vs baseline `{cmp['baseline_run_id']}`", ""]
    if cmp.get("p_value") is None:
        lines.append(f"_Not computable: {cmp.get('reason')} (n={cmp['n_pairs']})._")
    else:
        lines.append(f"- Pairs: {cmp['n_pairs']} (functional composite, PRIMARY)")
        lines.append(f"- Mean delta (this - baseline): {cmp['mean_delta']}")
        lines.append(f"- Paired t = {cmp['t_stat']}, df = {cmp['df']}, p = {cmp['p_value']} ({cmp['p_method']})")
        lines.append(f"- Cohen's d_z = {cmp['cohens_d']}")
    lines.append("")
    return lines


def write_stats_md(run_dir: Path, summary: dict, *, baseline_summary: dict | None = None) -> Path:
    """Write a one-page stats.md report."""
    lines = [
        f"# Bench run {run_dir.name}",
        "",
        f"Started: {summary['started_utc']}  →  Ended: {summary['ended_utc']}",
        f"Slate: {summary['slate']['slate_id']} (sha256={summary['slate']['sha256'][:12]}...)",
        f"Prompts: ran {summary['slate']['prompts_run']} / {summary['slate']['prompt_count']}, "
        f"timed out {summary['slate']['prompts_timed_out']}, "
        f"errored {summary['slate']['prompts_errored']}",
        "",
    ]

    # PRIMARY: functional research-quality composite (0-1, deterministic).
    fc = summary.get("functional_composite") or {}
    lines.append("## Functional research-quality composite (0-1) — PRIMARY")
    lines.append("")
    fc_mean = fc.get("mean")
    if fc_mean is None:
        lines.append("Mean composite: **n/a — no scoreable prompts (all missing)**")
    else:
        lines.append(f"Mean composite: **{fc_mean}**")
    missing = fc.get("missing") or []
    if missing:
        lines.append("")
        lines.append(
            f"Missing (timeout/error — excluded from mean): {', '.join(missing)}"
        )
    timeouts = summary.get("timeouts") or []
    if timeouts:
        lines.append("")
        lines.append(f"Timed out: {', '.join(timeouts)}")
    lines.append("")
    per_prompt = fc.get("per_prompt") or {}
    if per_prompt:
        lines.append("| Prompt | Composite |")
        lines.append("|---|---|")
        for pid in sorted(per_prompt):
            lines.append(f"| {pid} | {per_prompt[pid]} |")
        lines.append("")

    lines.append("## Aggregate quality (0-10) — SECONDARY (LLM-judge)")
    lines.append("")
    lines.append("| Dim | Mean | SD | CI95 |")
    lines.append("|---|---|---|---|")
    for dim, stats_dict in summary["aggregate_quality"].items():
        ci = stats_dict["ci95"]
        lines.append(f"| {dim} | {stats_dict['mean']} | {stats_dict['stddev']} | "
                     f"[{ci[0]}, {ci[1]}] |")
    lines.append("")
    lines.append("## By tier")
    lines.append("")
    lines.append("| Tier | N | Avg quality | Avg cost ($) |")
    lines.append("|---|---|---|---|")
    for tier, st in summary["by_tier"].items():
        lines.append(f"| {tier} | {st['n']} | {st['avg_quality']} | {st['avg_cost']} |")
    lines.append("")
    lines.append("## MAST flags")
    lines.append("")
    if summary["mast_flags_summary"]:
        lines.append("| FM | Count |")
        lines.append("|---|---|")
        for fm in sorted(summary["mast_flags_summary"]):
            lines.append(f"| {fm} | {summary['mast_flags_summary'][fm]} |")
    elif summary.get("mast_detectors_ran", 0) > 0:
        lines.append(
            f"_No MAST flags raised (detectors ran on "
            f"{summary['mast_detectors_ran']} prompt(s))._"
        )
    else:
        lines.append("_MAST detectors not run (no per-agent outputs)._")
    lines.append("")
    if baseline_summary is not None:
        lines.extend(_paired_comparison_lines(summary, baseline_summary))
    lines.append("## Cost")
    lines.append("")
    cost = summary["cost"]
    lines.append(f"- Total: ${cost['total_usd']}")
    lines.append(f"- Input tokens:  {cost['input_tokens_total']:,}")
    lines.append(f"- Output tokens: {cost['output_tokens_total']:,}")
    lines.append("")
    path = run_dir / "stats.md"
    path.write_text("\n".join(lines))
    return path


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------


async def run_bench(
    cfg: BenchConfig,
    *,
    swarm_fn: SwarmFn | None = None,
    metrics_path: Path = METRICS_PATH,
    baseline_run_dir: Path | None = None,
) -> Path:
    """Top-level: load slate, run prompts, aggregate. Returns the run dir.

    `baseline_run_dir`: an earlier run dir; its summary.json is paired against
    this run's per-prompt composites in stats.md (+ comparison.json).
    """
    cfg.git_sha = cfg.git_sha or _git_sha()
    cfg.started_utc = cfg.started_utc or _utc()
    slate = load_slate(cfg.slate_path)
    pending_all = cfg.filter_slate(slate)

    run_id = _run_id(cfg, slate)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    arm_ctx = None
    if swarm_fn is None:
        # Lazy imports: only require the orchestrator / backends when running live.
        from bench.arms import ArmContext, make_arm, prompt_key, tier_budgets
        if cfg.arm not in ("S", "SYNC"):
            from backends import make_role_router
            from config import load_config
            blitz_cfg = load_config()
            arm_ctx = ArmContext(
                run_dir=run_dir, cfg=blitz_cfg,
                backend=make_role_router(cfg.backend_id, blitz_cfg),
                backend_id=cfg.backend_id, output_token_budget=cfg.output_token_budget,
                n_drafts=cfg.n_drafts, allow_same_family=cfg.allow_same_family,
                timeout_s=cfg.arm_call_timeout_s, prompt_timeout_s=cfg.per_prompt_timeout_s,
            )
            if cfg.budget_from:
                budgets = tier_budgets(Path(cfg.budget_from), slate)
                arm_ctx.budget_by_key = {
                    prompt_key(p.text): budgets.get(p.tier, cfg.output_token_budget) for p in pending_all
                }
                print(f"[bench] B1 output-token budgets by tier from {cfg.budget_from}: {budgets}", flush=True)
        swarm_fn = make_arm(cfg.arm, arm_ctx)
        # Which provider and model served each role in this run: the bench
        # config alone does not say (pins live in blitz.toml / BLITZ_CONFIG).
        try:
            from backends.models import list_models
            from config import load_config as _load
            _cfg = _load()
            rows = list_models(_cfg, cfg.backend_id)
            (run_dir / "providers.json").write_text(json.dumps(
                [{**{k: r[k] for k in ("role", "backend", "tier", "model", "effort")},
                  "options": _provider_options(_cfg, r["backend"])} for r in rows], indent=1,
            ) + "\n", encoding="utf-8")
        except Exception as exc:
            print(f"[bench] providers.json not written: {exc!r}", flush=True)

    # Resume detection
    done_ids = _resumable_ids(run_dir)
    pending = [p for p in pending_all if p.id not in done_ids]

    # Snapshot config + slate hash for reproducibility
    (run_dir / "config.json").write_text(json.dumps({
        **{k: (_portable(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
    }, indent=2))

    sem = asyncio.Semaphore(max(cfg.parallel_prompts, 1))
    budget_remaining = [cfg.total_budget_usd]
    tokens_spent = [0]
    budget_lock = asyncio.Lock()
    results_path = run_dir / "results.jsonl"

    # Prior artifacts for the functional novelty sub-score. Seeded from any
    # already-completed (resumed) outputs, then grown as prompts finish. A
    # prompt scores novelty against whatever artifacts completed before it;
    # under concurrency this is scheduling-dependent (best-effort) but the
    # novelty weight is small (0.15) and distinct slate prompts score ~1.0
    # regardless.
    prior_lock = asyncio.Lock()
    prior_outputs: list[str] = []
    for _row in _read_results(run_dir):
        _mp = _row.get("output_md_path") or ""
        if _mp and Path(_mp).exists():
            try:
                prior_outputs.append(Path(_mp).read_text(encoding="utf-8"))
            except OSError:
                pass

    async def _bounded(p: BenchPrompt) -> PromptResult:
        async with sem:
            async with budget_lock:
                if budget_remaining[0] < p.budget_usd:
                    return _error_result(
                        p, run_dir, time.monotonic(), _utc(),
                        "budget_exhausted",
                    )
                # Token gate: Codex and local providers report no dollars, so a
                # USD cap alone cannot stop a run on them.
                if cfg.output_token_cap and tokens_spent[0] >= cfg.output_token_cap:
                    return _error_result(
                        p, run_dir, time.monotonic(), _utc(),
                        "token_budget_exhausted",
                    )
                budget_remaining[0] -= p.budget_usd
            async with prior_lock:
                prior_snapshot = list(prior_outputs)
            result = await run_one_prompt(
                p, cfg, run_dir,
                swarm_fn=swarm_fn,
                metrics_path=metrics_path,
                prior=prior_snapshot,
            )
            async with budget_lock:
                # Reconcile against ACTUAL spend: refund what was not used and
                # charge any overspend. Before 2026-11-04 only the unused part
                # came back and overspend was never charged, so a 30-prompt
                # slate at the observed $0.5-3.7/run could pass an $8 cap by
                # ~10x (AUDIT M5). Unknown cost keeps the planned deduction.
                if isinstance(result.cost_usd, (int, float)):
                    budget_remaining[0] += p.budget_usd - float(result.cost_usd)
                tokens_spent[0] += int(result.output_tokens or 0)
            # Record this artifact so later prompts can score novelty against it.
            if result.output_md_path and Path(result.output_md_path).exists():
                async with prior_lock:
                    try:
                        prior_outputs.append(
                            Path(result.output_md_path).read_text(encoding="utf-8")
                        )
                    except OSError:
                        pass
            return result

    if pending:
        for coro in asyncio.as_completed([_bounded(p) for p in pending]):
            row = await coro
            _append_jsonl(results_path, asdict(row))
            print(f"  [{row.prompt_id}] q={row.quality.get('avg', '?')} "
                  f"cov={row.coverage_hits}/{row.coverage_total} "
                  f"${row.cost_usd:.3f} {row.elapsed_s:.0f}s "
                  f"{'TIMEOUT' if row.timeout else ('ERR' if row.error else 'ok')}")

    summary = aggregate(run_dir, slate, cfg)
    baseline_summary = None
    if baseline_run_dir is not None:
        base_path = Path(baseline_run_dir) / "summary.json"
        baseline_summary = json.loads(base_path.read_text(encoding="utf-8"))
        (run_dir / "comparison.json").write_text(
            json.dumps(paired_comparison(summary, baseline_summary), indent=2)
        )
    write_stats_md(run_dir, summary, baseline_summary=baseline_summary)
    return run_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    import argparse

    from bench.arms import ARMS

    ap = argparse.ArgumentParser(description="Blitz-Swarm bench runner")
    ap.add_argument("--slate", default=str(BENCH_ROOT / "slate_v1.toml"))
    ap.add_argument("--filter-id", action="append", default=[], dest="filter_ids")
    ap.add_argument("--filter-tier", action="append", default=[], dest="filter_tiers",
                    choices=["easy", "medium", "hard"])
    ap.add_argument("--filter-domain", action="append", default=[], dest="filter_domains")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--budget", type=float, default=8.0)
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--per-prompt-timeout", type=int, default=3600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-redis", action="store_true")
    ap.add_argument("--backend", default=None,
                    help="provider id from blitz.toml (default: blitz.toml [backend].default)")
    ap.add_argument("--baseline", default=None,
                    help="earlier bench run dir to pair against (paired t / Cohen's d in stats.md)")
    ap.add_argument("--arm", default="S", choices=list(ARMS),
                    help="S consensus swarm | SYNC v0.6 live sync swarm | B0 one call | B1 self-refine | B1G grounded self-refine | B2 best-of-N | B3 merge-of-N")
    ap.add_argument("--output-token-budget", type=int, default=0,
                    help="B1: keep revising until this many output tokens were generated (3-9 calls)")
    ap.add_argument("--budget-from", default="",
                    help="B1: an S run dir; its per-tier median output tokens become the budget")
    ap.add_argument("--n-drafts", type=int, default=0, help="B2/B3 drafts (0 = planner's researcher count)")
    ap.add_argument("--allow-same-family", action="store_true",
                    help="B2: let the judge run on the generator's provider (biased; off by default)")
    ap.add_argument("--citations", default="live", choices=["off", "offline", "live"],
                    help="M1 citation resolution: live network, cache only, or off")
    ap.add_argument("--output-token-cap", type=int, default=0,
                    help="stop starting prompts once the run has generated this many output tokens")
    ap.add_argument("--arm-call-timeout", type=int, default=900,
                    help="baseline arms: seconds one generation call may take (never past the per-prompt limit)")
    ap.add_argument("--condition", default="",
                    help="label for this run's condition (e.g. think-off); bench.compare keeps conditions apart")
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()

    cfg = BenchConfig(
        slate_path=Path(args.slate),
        slate_filter_ids=tuple(args.filter_ids),
        slate_filter_tiers=tuple(args.filter_tiers),
        slate_filter_domains=tuple(args.filter_domains),
        parallel_prompts=args.parallel,
        per_prompt_timeout_s=args.per_prompt_timeout,
        total_budget_usd=args.budget,
        max_rounds=args.max_rounds,
        use_redis=args.use_redis,
        seed=args.seed,
        backend_id=args.backend,
        arm=args.arm,
        output_token_budget=args.output_token_budget,
        budget_from=args.budget_from,
        n_drafts=args.n_drafts,
        allow_same_family=args.allow_same_family,
        citations=args.citations,
        output_token_cap=args.output_token_cap,
        arm_call_timeout_s=args.arm_call_timeout,
        condition=args.condition,
    )
    if not args.skip_preflight:
        from bench.preflight import run_preflight
        problems = run_preflight(cfg)
        if problems:
            for line in problems:
                print(f"[preflight] FAIL: {line}")
            raise SystemExit(2)
        print("[preflight] ok")
    run_dir = asyncio.run(run_bench(
        cfg, baseline_run_dir=Path(args.baseline) if args.baseline else None,
    ))
    print(f"\nrun complete: {run_dir}")


if __name__ == "__main__":
    main()
