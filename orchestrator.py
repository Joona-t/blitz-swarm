"""Blitz-Swarm orchestrator — main entrypoint for the parallel agent swarm.

Usage:
    python orchestrator.py "topic string"
    python orchestrator.py "topic string" --max-rounds 3
    python orchestrator.py "topic string" --no-redis
"""

import asyncio
import json
import os
import re
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

from agents import (
    AGENT_OUTPUT_SCHEMA,
    BlitzAgent,
    plan_agents,
)
from backends import AgentBackend, AgentCall, make_provider_backend, make_role_router
from backends.models import ModelResolutionError, ResolvedModel, format_models_table, resolve_model
from blackboard import Blackboard, InMemoryBlackboard
from config import ConfigError, load_config
from consensus import (
    check_consensus,
    extract_dissent,
    final_votes,
    format_convergence_report,
    format_dissent_section,
    should_override_holdout,
)
from context import fence_agent_output
from grounding import (
    EvidenceStore,
    GroundingEngine,
    audit_synthesis,
    format_post_audit_appendix,
    plan_and_retrieve,
    verify_agent_output_grounding,
)
from mechanisms.cascade_guard import CascadeGuard
from mechanisms.crux import (
    extract_cruxes,
    format_crux_section,
    format_crux_task,
    select_pivotal_cruxes,
    tri_state_decision,
)
from mechanisms.judge_ensemble import JudgeConfig, JudgeEnsemble, JudgeVote
from mechanisms.selector_synth import (
    PairwiseVerdict,
    SelectorConfig as MechanismSelectorConfig,
    SelectorSynth,
    Span,
)
from mechanisms.stopping import BestRoundSelector, EMSJudgePanel
from metrics import METRICS_PATH, MetricsCollector
from sync.concurrency import bounded_gather, resolve_max_concurrency
from sync.engine import run_sync_swarm

# ---------------------------------------------------------------------------
# Constants — loaded from config.py / blitz.toml
# ---------------------------------------------------------------------------


def _load_config_or_die():
    """Import-time config load. As the CLI entrypoint a malformed blitz.toml
    is a one-line error + exit 2, never a traceback (core-loop-07); when
    imported as a module the ConfigError propagates to the caller."""
    try:
        return load_config()
    except ConfigError as exc:
        if __name__ == "__main__":
            print(f"blitz-swarm: config error: {exc}", file=sys.stderr)
            sys.exit(2)
        raise


_config = _load_config_or_die()

DEFAULT_MAX_ROUNDS = _config.swarm.max_rounds
AGENT_TIMEOUT_SECONDS = _config.swarm.timeout_seconds
# The synthesizer reads the whole blackboard and writes the longest text;
# live run 2026-11-04: Codex needed > 300 s and timed out, so it gets its
# own budget ([swarm] synthesizer_timeout_seconds, default 2x).
SYNTHESIZER_TIMEOUT_SECONDS = _config.swarm.synthesizer_timeout_seconds or AGENT_TIMEOUT_SECONDS * 2
# Judge-ensemble and selector calls: `[swarm] judge_timeout_seconds`, else the
# historical cap of min(timeout_seconds, 90). A slow local server needs more.
JUDGE_TIMEOUT_SECONDS = _config.swarm.judge_timeout_seconds or min(AGENT_TIMEOUT_SECONDS, 90)
OUTPUT_DIR = Path(_config.storage.output_dir) if not Path(_config.storage.output_dir).is_absolute() else Path(_config.storage.output_dir)
if not OUTPUT_DIR.is_absolute():
    OUTPUT_DIR = Path(__file__).parent / _config.storage.output_dir
MAX_CONTEXT_TOKENS = _config.memory.max_context_tokens
# Decoupled from [memory].max_context_tokens (v0.5 WP0): inter-agent blackboard
# context gets a full budget (~12k tokens) so researchers aren't truncated to
# ~170 words before critics, fact-checkers, or the synthesizer see them.
MAX_CONTEXT_CHARS = int(getattr(_config.swarm, "context_budget_chars", 0) or (MAX_CONTEXT_TOKENS * 4))

# Consensus-mode agents answer from knowledge: no tools, one turn. These are
# the explicit per-call fields the adapters forward (core-loop-04).
CONSENSUS_TOOLS: list[str] | None = None
CONSENSUS_MAX_TURNS = 1

STAGING_BANNER = (
    "Staging: round 1: researchers → evaluators → judges (data dependency); "
    "round 2+: single blast"
)


def scratch_cwd(run_id: str | None = None) -> Path:
    """Working directory for every CLI invocation of a run:
    `<output_dir>/scratch/<run_id>/` — never the repo root (core-loop-04)."""
    path = OUTPUT_DIR / "scratch" / (run_id or f"adhoc_{os.getpid()}")
    path.mkdir(parents=True, exist_ok=True)
    return path

JUDGE_VOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "rubric_scores": {"type": "object"},
        "aggregate_score": {"type": "number", "minimum": 0, "maximum": 10},
        "rationale": {"type": "string"},
    },
    "required": ["aggregate_score", "rationale"],
}

def _judge_vote_schema(rubric_dims: tuple[str, ...]) -> dict:
    """JUDGE_VOTE_SCHEMA with rubric_scores keyed by the actual rubric dims.

    A free-form `{"type": "object"}` cannot be expressed in Codex's strict
    structured-output mode, so the scores would be forced to `{}`. Naming
    the dimensions keeps per-dimension scores on every backend (BUG-002).
    """
    schema = json.loads(json.dumps(JUDGE_VOTE_SCHEMA))
    schema["properties"]["rubric_scores"] = {
        "type": "object",
        "properties": {
            dim: {"type": "number", "minimum": 0, "maximum": 10}
            for dim in rubric_dims
        },
        "required": list(rubric_dims),
    }
    return schema


PAIRWISE_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "winner": {"type": "string", "enum": ["a", "b", "tie"]},
        "rationale": {"type": "string"},
    },
    "required": ["winner", "rationale"],
}

# ---------------------------------------------------------------------------
# Backend/runtime helpers
# ---------------------------------------------------------------------------


FeatureOverride = Literal[True, False, None]


def _backend_settings(
    *,
    cfg=None,
    backend_id: str | None = None,
    sandbox: str | None = None,
):
    """Resolve backend/provider settings without mutating loaded config."""
    cfg = cfg or load_config()
    selected = backend_id or cfg.backend.default or "codex"
    try:
        provider = cfg.backend.get_provider(selected)
    except KeyError:
        raise ValueError(f"Unknown backend '{selected}'")
    resolved_sandbox = sandbox or provider.sandbox or "read-only"
    return cfg, selected, provider, resolved_sandbox


def _resolved_for_agent(agent: BlitzAgent, backend_id: str, cfg) -> ResolvedModel:
    """Resolve the agent's model+effort through [models] role tiers -> provider tiers.

    `agent.model` is not consulted: the role tier, `--model` / `BLITZ_MODEL` /
    `BLITZ_MODEL_<ROLE>` are the contract (backends/models.py). Raises
    ModelResolutionError, never a silent default.
    """
    return resolve_model(agent.role, backend_id, cfg)


def _model_for_agent(agent: BlitzAgent, backend_id: str, provider, cfg) -> str:
    """Model string for `agent` (see `_resolved_for_agent`)."""
    return _resolved_for_agent(agent, backend_id, cfg).model


def _model_label(role: str, backend_id: str, cfg) -> str:
    """`<model> (<tier>, effort=<e>)` for dry-run / banner prints; a resolution
    error is shown inline instead of raised so dry runs stay informative."""
    try:
        r = resolve_model(role, backend_id, cfg)
    except ModelResolutionError as exc:
        return f"! {exc}"
    return f"{r.model} ({r.tier}, effort={r.effort or '-'})"


def _make_runtime_backend(
    *,
    cfg=None,
    backend_id: str | None = None,
    sandbox: str | None = None,
) -> AgentBackend:
    cfg, selected, provider, resolved_sandbox = _backend_settings(
        cfg=cfg,
        backend_id=backend_id,
        sandbox=sandbox,
    )
    # Data-driven by provider.adapter; wraps the [backend] fallback chain so
    # an "unavailable"-class error is retried once on the next provider, and
    # (WP7) routes pinned roles to their own provider.
    return make_role_router(selected, cfg, sandbox=resolved_sandbox)


def _feature_enabled(
    *,
    profile: str,
    configured: bool,
    override: FeatureOverride,
    enabled_in_max: bool = True,
    name: str | None = None,
) -> bool:
    # Highest precedence: BLITZ_FEATURE_OVERRIDES env var — a JSON object
    # mapping feature name -> bool, e.g. '{"judge_ensemble": false}'.
    # Lets jobs/CI force-toggle a mechanism without touching profile or
    # config. Malformed JSON or a non-dict payload is ignored (fall through
    # to the normal precedence chain) so a bad env var can never break a run.
    if name:
        raw = os.environ.get("BLITZ_FEATURE_OVERRIDES")
        if raw:
            try:
                env_overrides = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                env_overrides = None
            if isinstance(env_overrides, dict) and name in env_overrides:
                return bool(env_overrides[name])
    if override is not None:
        return override
    profile = (profile or "balanced").lower()
    if profile == "max" and enabled_in_max:
        return True
    if profile == "cheap":
        return False
    return bool(configured)


def _apply_guard(
    guard: CascadeGuard | None,
    outputs: list[dict],
    round_n: int,
) -> list[dict]:
    if guard is None:
        for output in outputs:
            output.setdefault("_round", round_n)
        return outputs
    guarded = [guard.on_agent_output(output, round_n) for output in outputs]
    # Round close: corroborated Yellow claims become the Green anchors the
    # next round's screen needs (AUDIT H7: there were never any).
    guard.close_round(round_n)
    summary = guard.round_summary(round_n)
    if summary.blocked_outputs or summary.tainted_descendants or summary.promoted:
        print(
            f"  Cascade guard: blocked={summary.blocked_outputs} "
            f"tainted_descendants={summary.tainted_descendants} "
            f"promoted_green={summary.promoted}"
        )
    return guarded


def _filter_guarded(guard: CascadeGuard | None, outputs: list[dict]) -> list[dict]:
    return guard.filter_context(outputs) if guard is not None else list(outputs)


# ---------------------------------------------------------------------------
# Agent invocation
# ---------------------------------------------------------------------------


def invoke_agent(
    agent: BlitzAgent,
    context: str,
    task: str,
    max_retries: int = 1,
    *,
    backend: AgentBackend | None = None,
    backend_id: str | None = None,
    sandbox: str | None = None,
    cfg=None,
    scratch_dir: Path | None = None,
) -> dict:
    """Invoke a single agent through the configured backend layer.

    Retries once on parse/schema failure and normalizes telemetry across
    Codex, Gemini, Ollama, OpenAI-HTTP, ACP, and generic CLI adapters. Runs with no tools, one turn, in
    `scratch_dir` (default: an ad-hoc output/scratch/ dir).
    """
    agent_label = f"{agent.role}({agent.id})"
    trace_id = str(uuid.uuid4())
    scratch_dir = scratch_dir or scratch_cwd()
    cfg, selected_backend, provider, resolved_sandbox = _backend_settings(
        cfg=cfg,
        backend_id=backend_id,
        sandbox=sandbox,
    )
    active_backend = backend or _make_runtime_backend(
        cfg=cfg,
        backend_id=selected_backend,
        sandbox=resolved_sandbox,
    )
    resolved = _resolved_for_agent(agent, selected_backend, cfg)
    model = resolved.model
    _telemetry = {}

    def _tag(output: dict) -> dict:
        """Inject trace metadata and backend telemetry into every output."""
        output["_trace_id"] = trace_id
        output["_wall_clock_s"] = round(time.monotonic() - _invoke_start, 1)
        output.update(_telemetry)
        return output

    _invoke_start = time.monotonic()

    for attempt in range(1 + max_retries):
        user_prompt = _build_user_prompt(agent, context, task)

        try:
            result = active_backend.call(AgentCall(
                role=agent.role,
                model_role=agent.role,
                prompt=user_prompt,
                system_prompt=agent.system_prompt,
                schema=AGENT_OUTPUT_SCHEMA,
                model=model,
                timeout_s=(SYNTHESIZER_TIMEOUT_SECONDS if agent.role == "synthesizer"
                           else AGENT_TIMEOUT_SECONDS),
                cwd=scratch_dir,
                sandbox=resolved_sandbox,
                approval_policy=provider.approval_policy,
                reasoning_effort=resolved.effort or provider.reasoning_effort or None,
                ephemeral=provider.ephemeral,
                tools=CONSENSUS_TOOLS,
                max_turns=CONSENSUS_MAX_TURNS,
            ))
            _telemetry = {
                "_backend_id": result.backend_id,
                "_model": result.model or model,
                "_elapsed_s": round(result.elapsed_s, 1),
                "_cost_usd": result.cost_usd,
                "_cost_policy": result.cost_policy,
                "_schema_mode": result.schema_mode,
                "_input_tokens": result.input_tokens,
                "_output_tokens": result.output_tokens,
                # "length" = cut at the token limit (adapters that report it).
                "_finish_reason": ((result.metadata or {}).get("finish_reason")
                                   or (result.metadata or {}).get("done_reason")),   # openai_http | ollama_http
                "_thinking_chars": (result.metadata or {}).get("thinking_chars"),
                "_reasoning_tokens": (result.metadata or {}).get("reasoning_tokens"),
                "_validation_errors": result.validation_errors,
                "backend_id": result.backend_id,
                "model": result.model or model,
                "elapsed_s": round(result.elapsed_s, 1),
                "errored": result.errored,
                "raw_stdout": result.raw_stdout[-4000:],
                "parsed": result.parsed,
                "cost_usd": result.cost_usd,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }

            if result.errored and result.parsed is None:
                print(f"  {agent_label} ERROR: {result.error or 'backend failure'}")
                return _tag(_error_output(agent, result.error or "backend failure"))

            if result.parsed:
                output = dict(result.parsed)
                output["agent_id"] = agent.id
                output["role"] = agent.role
            else:
                output = _parse_agent_output(agent, result.text or result.raw_stdout)

            # Retry on malformed output (raw text, not structured JSON)
            if (output.get("_raw") or result.validation_errors) and attempt < max_retries:
                print(
                    f"  {agent_label} malformed output, retrying "
                    f"[{result.elapsed_s:.1f}s]"
                )
                task = (
                    f"{task}\n\n"
                    "IMPORTANT: Your previous response did not satisfy the "
                    "required JSON schema. Respond with ONLY a JSON object, "
                    "no other text."
                )
                continue

            # WP2: after the retry, an unstructured or schema-failing reply is
            # an ERROR (excluded from votes and context), not a low-confidence
            # `needs_work` vote that blocks consensus (AUDIT H5, M9).
            if output.get("_raw") or result.validation_errors:
                detail = "; ".join(result.validation_errors[:3]) or "unstructured output"
                print(f"  {agent_label} ERROR: schema failure after retry ({detail[:120]})")
                return _tag(_error_output(agent, f"schema failure after retry: {detail}"))

            if not output.get("_error"):
                retry_note = f" (retry {attempt})" if attempt > 0 else ""
                print(f"  {agent_label} done [{result.elapsed_s:.1f}s]{retry_note}")
            return _tag(output)

        except Exception as e:
            print(f"  {agent_label} EXCEPTION: {e}")
            return _tag(_error_output(agent, str(e)))

    return _tag(_error_output(agent, "All retries exhausted"))


def _build_user_prompt(agent: BlitzAgent, context: str, task: str) -> str:
    """Build the user-facing prompt for an agent invocation."""
    sections = []

    sections.append(f"## Your Assigned Subtopic\n{agent.subtopic}")

    if agent.role == "researcher" and getattr(agent, "shared_outline", ()):
        outline_lines = "\n".join(
            f"{idx + 1}. {sec}" for idx, sec in enumerate(agent.shared_outline)
        )
        sections.append(
            "## Shared Team Outline (full scope visibility)\n"
            "Coordinate against this full outline so your assigned focus complements "
            f"other sections without contradictions:\n{outline_lines}"
        )

    if context:
        sections.append(f"## Shared Context (current blackboard state)\n{context}")

    sections.append(f"## Task\n{task}")

    sections.append(
        "## Output Format\n"
        "CRITICAL: Do NOT use any tools. Do NOT read files or run commands. "
        "Respond directly from your knowledge with ONLY a JSON object.\n\n"
        "JSON fields:\n"
        "- findings (string): Your detailed analysis in markdown\n"
        "- key_points (array of strings): Most important takeaways\n"
        "- confidence (number 0-1): Your confidence in accuracy\n"
        "- gaps_identified (array of strings): Areas needing more research\n"
        "- quality_vote (string): 'ready' or 'needs_work'\n"
        "- quality_notes (string): Explanation for your vote\n"
        "- dissent (string): Any disagreements with other findings"
    )

    if agent.role == "quality_judge":
        sections.append(
            "## Quality Scores (REQUIRED for quality_judge)\n"
            "Include these numeric fields in your JSON:\n"
            "- coverage_score (number 0-10)\n"
            "- accuracy_score (number 0-10)\n"
            "- clarity_score (number 0-10)\n"
            "- depth_score (number 0-10)"
        )

    return "\n\n".join(sections)


def _parse_agent_output(agent: BlitzAgent, stdout: str) -> dict:
    """Parse agent stdout into a structured dict.

    Handles CLI envelope unwrapping, then tries JSON parsing, markdown
    code blocks, and brace extraction. Sets _raw flag on unstructured output.
    """
    stdout = stdout.strip()
    if not stdout:
        return _error_output(agent, "Empty output")

    # --output-format json wraps response in a CLI envelope.
    # Unwrap the "result" field first.
    try:
        envelope = json.loads(stdout)
        if isinstance(envelope, dict) and "result" in envelope:
            inner = envelope["result"]
            if isinstance(inner, dict):
                inner["agent_id"] = agent.id
                inner["role"] = agent.role
                return inner
            if inner is None:
                return _error_output(agent, "No result (model may have exhausted turns)")
            # result is a string — continue parsing below
            stdout = str(inner).strip()
        elif isinstance(envelope, dict) and "type" in envelope and "num_turns" in envelope:
            # CLI envelope without result — model exhausted turns
            return {
                "agent_id": agent.id,
                "role": agent.role,
                "findings": f"Agent exhausted {envelope.get('num_turns', '?')} turns",
                "_raw": True,
                "key_points": [],
                "confidence": 0.0,
                "quality_vote": "needs_work",
                "quality_notes": "Agent exhausted turn limit",
                "dissent": "",
            }
    except (json.JSONDecodeError, TypeError):
        pass

    if not stdout:
        return _error_output(agent, "Empty result after envelope unwrap")

    # Try direct JSON parse
    try:
        data = json.loads(stdout)
        if isinstance(data, dict):
            data["agent_id"] = agent.id
            data["role"] = agent.role
            return data
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from markdown code blocks
    json_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", stdout, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(1))
            if isinstance(data, dict):
                data["agent_id"] = agent.id
                data["role"] = agent.role
                return data
        except json.JSONDecodeError:
            pass

    # WP2: no brace-scan. Prose with a `{` in it is not data (AUDIT H5).
    # Last resort: wrap raw text as findings (flagged as _raw for retry)
    return {
        "agent_id": agent.id,
        "role": agent.role,
        "findings": stdout[:3000],
        "key_points": [],
        "confidence": 0.3,
        "gaps_identified": ["Output was not structured JSON — raw text captured"],
        "quality_vote": "needs_work",
        "quality_notes": "Agent produced unstructured output",
        "dissent": "",
        "_raw": True,
    }


def _error_output(agent: BlitzAgent, error_msg: str) -> dict:
    """Create a standardized error output dict for a failed agent."""
    return {
        "agent_id": agent.id,
        "role": agent.role,
        "findings": f"[ERROR] {error_msg}",
        "key_points": [],
        "confidence": 0.0,
        "gaps_identified": [f"Agent failed: {error_msg}"],
        "quality_vote": "needs_work",
        "quality_notes": f"Agent error: {error_msg}",
        "dissent": "",
        "_error": True,
        "_error_msg": error_msg,
    }


# ---------------------------------------------------------------------------
# Parallel blast
# ---------------------------------------------------------------------------


async def blast_agents(
    agents: list[BlitzAgent],
    context: str,
    task: str,
    *,
    backend: AgentBackend | None = None,
    backend_id: str | None = None,
    sandbox: str | None = None,
    cfg=None,
    scratch_dir: Path | None = None,
    max_concurrency: int | None = None,
) -> list[dict]:
    """Invoke agents in parallel under bounded concurrency and collect outputs."""
    limit = resolve_max_concurrency(max_concurrency, cfg)
    thunks = [
        (lambda a=agent: asyncio.to_thread(
            invoke_agent,
            a,
            context,
            task,
            backend=backend,
            backend_id=backend_id,
            sandbox=sandbox,
            cfg=cfg,
            scratch_dir=scratch_dir,
        ))
        for agent in agents
    ]
    return await bounded_gather(thunks, limit=limit)


# ---------------------------------------------------------------------------
# Context building
# ---------------------------------------------------------------------------


# Share of MAX_CONTEXT_CHARS each section may use. Before 2026-11-04 every
# researcher was cut to 800 chars, critics/judges to 500, and the whole
# string was then cut at MAX_CONTEXT_CHARS oldest-first, so with 4
# researchers x 3 rounds the synthesizer lost half of the final round and
# ALL critic and judge text (AUDIT 2026-10-27 H2). Budgets are per section
# and newest round comes first, so a section can shrink but never vanish.
CONTEXT_BUDGET = {
    "researcher": 0.60,
    "critic": 0.18,
    "fact_checker": 0.12,
    "quality_judge": 0.10,
}
# Per-entry caps: the newest round keeps full findings (up to the section
# budget); older rounds are summarised to this many chars each.
CONTEXT_OLDER_ROUND_CHARS = 600


def _round_of(o: dict) -> int:
    try:
        return int(o.get("_round") or 0)
    except (TypeError, ValueError):
        return 0


def _render_section(title: str, outputs: list[dict], budget: int, *, with_header: bool) -> list[str]:
    """Newest round first; the newest round's entries are kept whole (within
    budget), older rounds are capped per entry; the oldest entries are the
    first to go when the budget runs out. At least one entry always survives,
    truncated to the budget, so the section can never be silently empty."""
    if not outputs:
        return []
    ordered = sorted(outputs, key=_round_of, reverse=True)
    newest = _round_of(ordered[0])
    n_newest = sum(1 for o in ordered if _round_of(o) == newest)
    # Every newest-round entry gets an equal slice, so all of them appear
    # even when one agent writes far more than the others.
    newest_cap = max(200, budget // max(1, n_newest) - 160)   # 160 ~ header + fence overhead
    rendered: list[str] = []
    used = 0
    for o in ordered:
        aid = o.get("agent_id", "unknown")
        findings = (o.get("findings", "") or "")
        if _round_of(o) == newest:
            if len(findings) > newest_cap:
                findings = findings[:newest_cap] + " [truncated to share]"
        else:
            findings = findings[:CONTEXT_OLDER_ROUND_CHARS]
        body = findings
        kps = o.get("key_points", []) or []
        if with_header and kps:
            body += "\nKey points: " + "; ".join(str(k) for k in kps[:5])
        if with_header:
            conf = o.get("confidence", 0) or 0
            head = f"**{aid}** (confidence: {conf:.0%}, round {_round_of(o)}):"
        else:
            head = f"**{aid}** (round {_round_of(o)}):"
        remaining = budget - used
        if _round_of(o) != newest:
            # older rounds are optional: stop when the budget is spent
            if remaining <= 0 or len(body) > remaining:
                break
        elif len(body) > remaining and remaining > 0 and n_newest == 1:
            body = body[:remaining] + "\n[truncated to section budget]"
        block = head + "\n" + fence_agent_output(aid, body) + "\n"
        rendered.append(block)
        used += len(block)
    return [f"### {title}", *rendered]


def build_context(
    outputs: list[dict],
    for_role: str = "",
    *,
    max_chars: int | None = None,
    blind_evaluators: bool = False,
) -> str:
    """Build a role-filtered context string from agent outputs.

    `outputs` is the round snapshot read back from the blackboard
    (`bb.read_all_outputs()` / `bb.read_round_outputs(n)`), never a
    separate in-memory list (core-loop-02). Every injected output is
    wrapped in the untrusted-data fence (context.fence_agent_output).

    - Researchers see: prior researcher findings + critic/fact-checker feedback
    - Critics/Fact-checkers/Judges see: all researcher findings (+ prior feedback
      only when `blind_evaluators=False`; blinded mode prevents peer conformity)
    - Synthesizer sees: everything

    Each section has its own share of `max_chars` (CONTEXT_BUDGET),
    newest round first; no section is dropped by a later one overflowing.
    """
    budget_total = int(max_chars or MAX_CONTEXT_CHARS)
    by_role: dict[str, list[dict]] = {}
    for o in outputs:
        by_role.setdefault(o.get("role", "unknown"), []).append(o)

    is_evaluator = for_role in ("critic", "fact_checker", "quality_judge")
    sees_feedback = (
        for_role in ("synthesizer", "researcher")
        or (is_evaluator and not blind_evaluators)
    )
    plan = [("Researcher Findings", "researcher", True, True)]
    plan.append(("Critic Feedback", "critic", False, sees_feedback))
    plan.append(("Fact-Checker Verification", "fact_checker", False, sees_feedback))
    plan.append(("Quality Judge Assessment", "quality_judge", False, for_role == "synthesizer"))

    # Budget not used by absent sections flows to the researchers.
    active = [key for _, key, _, show in plan if show and by_role.get(key)]
    spare = sum(CONTEXT_BUDGET[k] for k in CONTEXT_BUDGET if k not in active)
    sections: list[str] = []
    for title, key, with_header, show in plan:
        if not show or not by_role.get(key):
            continue
        share = CONTEXT_BUDGET[key] + (spare if key == "researcher" else 0.0)
        sections.extend(_render_section(title, by_role[key], int(budget_total * share), with_header=with_header))
        sections.append("")

    context = "\n".join(sections)
    if len(context) > budget_total * 1.1:   # fences/headers only; sections already budgeted
        context = context[:budget_total] + "\n\n[Context truncated to fit token limit]"
    return context


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def format_final_output(
    topic: str,
    all_round_outputs: list[list[dict]],
    synthesizer_output: dict | None,
    *,
    post_audit_appendix: str = "",
    crux_section: str = "",
) -> str:
    """Format the final research document from all swarm outputs."""
    lines = [
        f"# {topic}",
        "",
        f"*Generated by Blitz-Swarm on {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        "",
    ]

    if synthesizer_output and synthesizer_output.get("findings") and not synthesizer_output.get("_error"):
        lines.append(synthesizer_output["findings"])
        lines.append("")
    else:
        lines.append("## Research Findings")
        lines.append("")
        # The last entry is the synthesis round (which just failed); fall back
        # to the latest round that actually holds researcher findings. Live
        # run 2026-11-04: the synthesizer timed out and this printed nothing.
        last_round = next(
            (rnd for rnd in reversed(all_round_outputs)
             if any(o.get("role") == "researcher" and not o.get("_error") for o in rnd)),
            [],
        )
        for o in last_round:
            if o.get("role") == "researcher":
                lines.append(f"### {o.get('agent_id', 'Researcher')}")
                lines.append(o.get("findings", ""))
                lines.append("")

    if post_audit_appendix:
        lines.append(post_audit_appendix)
        lines.append("")

    if crux_section:
        lines.append(crux_section)
        lines.append("")

    # Only unresolved votes: each agent's LAST vote across rounds (core-loop-08).
    dissent = extract_dissent(final_votes(all_round_outputs))
    dissent_section = format_dissent_section(dissent)
    if dissent_section:
        lines.append(dissent_section)

    lines.append(format_convergence_report(all_round_outputs))

    return "\n".join(lines)


def save_output(topic: str, content: str) -> Path:
    """Save the final output to a markdown file."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", topic.lower().strip())[:50].strip("_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = OUTPUT_DIR / f"{slug}_{timestamp}.md"
    filepath.write_text(content, encoding="utf-8")
    return filepath


# ---------------------------------------------------------------------------
# Blackboard integration helpers
# ---------------------------------------------------------------------------


def _open_blackboard(use_redis: bool, cfg=None, *, run_id: str = ""):
    """The run's blackboard: Redis-backed (`[redis]` in blitz.toml) when
    requested and reachable, else the in-memory implementation of the same
    interface. Never None — every round is written here and read back."""
    cfg = cfg or _config
    if use_redis:
        try:
            return Blackboard(host=cfg.redis.host, port=cfg.redis.port, db=cfg.redis.db,
                              namespace=f"blackboard:{run_id}" if run_id else "blackboard")
        except Exception as e:
            print(f"Warning: Redis unavailable ({e}). Using the in-memory blackboard.\n")
    return InMemoryBlackboard()


def _write_to_blackboard(bb, round_n: int, outputs: list[dict]):
    """Write round outputs to the blackboard."""
    for o in outputs:
        bb.write_agent_output(round_n, o.get("agent_id", "unknown"), o)


def _read_prior_rounds(bb, round_n: int) -> list[dict]:
    """Snapshot of every round before `round_n`, read back from the blackboard."""
    outputs: list[dict] = []
    for r in range(1, round_n):
        outputs.extend(bb.read_round_outputs(r))
    return outputs


def _judge_ks_halt(round_outputs: list[dict], cfg) -> str | None:
    """Secondary stopping rule (core-loop-03): with `[judge_ensemble] halt =
    true`, a judge-ensemble KS-stop (`ks_stable` / `unanimous_saturation`)
    halts the swarm. Returns the halt reason, or None. Unanimity + holdout
    override stays the primary rule and is checked first by the caller."""
    if not cfg.judge_ensemble.halt:
        return None
    for o in round_outputs:
        if not o.get("_judge_ensemble"):
            continue
        log = o.get("_judge_state_log") or []
        if log and log[-1].get("halted") and log[-1].get("halt_reason") in (
            "ks_stable", "unanimous_saturation",
        ):
            return f"judge_ensemble:{log[-1]['halt_reason']}"
    return None


def _try_init_memory():
    """Open the G-Memory store at `[storage] sqlite_path` (migrating a legacy
    memory/-schema file in place). Returns the store, or None when it cannot
    be opened -- the swarm then runs without memory, never crashes."""
    try:
        from gmemory.store import MemoryStore

        store = MemoryStore.open_default(_config)
        st = store.stats()
        print(f"Memory: {st['queries']} queries, {st['insights']} insights "
              f"({st['insight_candidates']} candidates) | vectors: {st['vector_side']}")
        return store
    except Exception as e:
        print(f"Warning: Memory system unavailable ({e})")
        return None


def _persist_to_memory(
    mem_store, bb, topic, consensus_reached, override_applied,
    all_round_outputs, agents, metrics_record: dict | None = None,
):
    """Persist the completed task to G-Memory (all three tiers, promotion
    gate, eviction cycle) and finalize the blackboard."""
    if mem_store:
        try:
            report = mem_store.persist_task(
                topic,
                "resolved" if consensus_reached else "failed",
                all_round_outputs,
                n_agents=len(agents),
                cost_usd=(metrics_record or {}).get("total_cost_usd"),
                wall_clock_s=float((metrics_record or {}).get("total_wall_clock_s") or 0.0),
                quality_score=(metrics_record or {}).get("avg_quality"),
                tags=["swarm:consensus", f"meta:override={'yes' if override_applied else 'no'}"],
            )
            print(f"Memory: stored query {report.query_id[:8]} | "
                  f"{report.n_utterances} utterances, {len(report.candidate_ids)} candidates "
                  f"({report.distilled_by}), {len(report.promoted_ids)} promoted | "
                  f"vectors: {report.vector_source}"
                  + (f" | eviction: {report.eviction}" if report.eviction else ""))
        finally:
            mem_store.close()

    if bb:
        bb.finalize()


# ---------------------------------------------------------------------------
# Max-quality mechanisms
# ---------------------------------------------------------------------------


class _CallTally:
    """Cost/token/provider telemetry for hook-driven calls (judge ensemble,
    selector pairwise judges). Live run 2026-11-04: those calls were
    invisible to metrics (synthesis round by_role={}, cost None), so the
    run's cost was a lower bound for a reason nobody could see."""

    def __init__(self):
        self.calls = 0
        self.cost_usd: float | None = None
        self.cost_unknown = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.backend_ids: set[str] = set()

    def add(self, result) -> None:
        self.calls += 1
        if isinstance(result.cost_usd, (int, float)):
            self.cost_usd = (self.cost_usd or 0.0) + float(result.cost_usd)
        else:
            self.cost_unknown += 1
        self.input_tokens += int(result.input_tokens or 0)
        self.output_tokens += int(result.output_tokens or 0)
        if result.backend_id:
            self.backend_ids.add(result.backend_id)

    def snapshot(self) -> dict:
        return {"calls": self.calls, "cost_usd": self.cost_usd, "cost_unknown": self.cost_unknown,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "backend_ids": sorted(self.backend_ids)}

    @staticmethod
    def telemetry(now: dict, before: dict | None = None) -> dict:
        """Output fields for the calls made since `before` (metrics-compatible)."""
        before = before or {"calls": 0, "cost_usd": None, "cost_unknown": 0, "input_tokens": 0, "output_tokens": 0}
        calls = now["calls"] - before["calls"]
        unknown = now["cost_unknown"] - before["cost_unknown"]
        cost = None
        if now["cost_usd"] is not None or before["cost_usd"] is not None:
            cost = (now["cost_usd"] or 0.0) - (before["cost_usd"] or 0.0)
        if unknown > 0:
            cost = None      # any uncosted call -> unknown, never a partial number as if complete
        elif cost is not None:
            cost = round(cost, 6)
        return {
            "_backend_id": (now["backend_ids"] or [""])[0],
            "_hook_calls": calls,
            "_cost_usd": cost,
            "_input_tokens": now["input_tokens"] - before["input_tokens"],
            "_output_tokens": now["output_tokens"] - before["output_tokens"],
        }


def _make_judge_fn(
    *,
    backend: AgentBackend,
    cfg,
    backend_id: str,
    provider,
    sandbox: str,
    scratch_dir: Path | None = None,
):
    """Build JudgeEnsemble's pluggable LLM hook on top of AgentBackend.

    The judge model is the `judge` role tier (blitz.toml [models].judge);
    JudgeConfig.judge_models is filled from the same resolution by
    `_run_judge_ensemble`, so `model_alias` is the resolved model string.
    """
    judge = resolve_model("judge", backend_id, cfg)
    scratch_dir = scratch_dir or scratch_cwd()
    tally = _CallTally()

    def _judge(
        candidate: str,
        history: str,
        judge_id: str,
        model_alias: str,
        seed: int,
        rubric_dims: tuple[str, ...],
    ) -> JudgeVote:
        model = model_alias or judge.model
        prompt = (
            f"You are {judge_id}, an independent quality judge.\n\n"
            f"Step 1 (pre-commitment): In `rationale`, first state 3–5 concrete facts or "
            f"mechanisms you expect a correct answer to contain.\n"
            f"Step 2: Evaluate this candidate research output strictly against those "
            f"expectations and any Verified Evidence Store. Do not reward length; penalize "
            f"fabricated or unsupported citations.\n"
            f"Rubric dimensions: {', '.join(rubric_dims)}.\n"
            f"Score each dimension and provide an aggregate_score from 0 to 10.\n\n"
            f"Prior debate history:\n{history or '[none]'}\n\n"
            f"Candidate:\n{candidate}\n\n"
            "Return JSON with aggregate_score, rationale, and rubric_scores object."
        )
        result = backend.call(AgentCall(
            role="judge_ensemble",
            model_role="judge",     # routes through [models] judge_provider (RoleRouter)
            prompt=prompt,
            system_prompt="Return JSON only. Be strict, independent, and concise.",
            schema=_judge_vote_schema(tuple(rubric_dims)),
            model=model,
            timeout_s=JUDGE_TIMEOUT_SECONDS,
            cwd=scratch_dir,
            sandbox=sandbox,
            approval_policy=provider.approval_policy,
            reasoning_effort=judge.effort or provider.reasoning_effort or None,
            ephemeral=provider.ephemeral,
            tools=CONSENSUS_TOOLS,
            max_turns=CONSENSUS_MAX_TURNS,
        ))
        tally.add(result)
        parsed = result.parsed or {}
        if result.errored and not parsed:
            return JudgeVote(
                judge_id=judge_id,
                round_n=0,
                rubric_scores={dim: 0.0 for dim in rubric_dims},
                aggregate_score=0.0,
                score_bucket=0,
                rationale=result.error or "judge backend error",
                model=model or "",
                seed=seed,
                errored=True,
            )

        raw_rubric = parsed.get("rubric_scores", {})
        rubric: dict[str, float] = {}
        for dim in rubric_dims:
            value = 0.0
            if isinstance(raw_rubric, dict) and raw_rubric.get(dim) is not None:
                value = raw_rubric.get(dim, 0.0)
            elif parsed.get(f"{dim}_score") is not None:
                value = parsed.get(f"{dim}_score", 0.0)
            elif parsed.get("aggregate_score") is not None:
                value = parsed.get("aggregate_score", 0.0)
            try:
                rubric[dim] = max(0.0, min(10.0, float(value)))
            except (TypeError, ValueError):
                rubric[dim] = 0.0

        aggregate = parsed.get("aggregate_score")
        try:
            aggregate_score = max(0.0, min(10.0, float(aggregate)))
        except (TypeError, ValueError):
            aggregate_score = sum(rubric.values()) / max(len(rubric), 1)

        return JudgeVote(
            judge_id=judge_id,
            round_n=0,
            rubric_scores=rubric,
            aggregate_score=aggregate_score,
            score_bucket=int(round(aggregate_score)),
            rationale=str(parsed.get("rationale", "")),
            model=model or "",
            seed=seed,
            errored=bool(result.validation_errors),
        )

    _judge.tally = tally
    return _judge


async def _run_judge_ensemble(
    *,
    topic: str,
    candidate_outputs: list[dict],
    history_outputs: list[dict],
    backend: AgentBackend,
    cfg,
    backend_id: str,
    provider,
    sandbox: str,
    scratch_dir: Path | None = None,
    ensemble: JudgeEnsemble | None = None,
    judge_fn=None,
    use_ems: bool = False,
    evidence_context: str = "",
) -> tuple[dict, JudgeEnsemble]:
    """One judge-ensemble scoring of THIS swarm round.

    When `use_ems=True`, uses `EMSJudgePanel` safe-lead stopping so judges
    whose maximum possible swing cannot flip the threshold verdict are skipped
    (Liu 2604.02863). Otherwise fans out all N judge calls concurrently via
    `JudgeEnsemble.round_async`.
    """
    ctx_budget = int(getattr(cfg.swarm, "context_budget_chars", 0) or MAX_CONTEXT_CHARS)
    candidate = build_context(candidate_outputs, for_role="quality_judge", max_chars=ctx_budget)
    if evidence_context:
        candidate = evidence_context + "\n\n" + candidate
    history = build_context(history_outputs, for_role="quality_judge", max_chars=ctx_budget)
    if ensemble is None:
        model = resolve_model("judge", backend_id, cfg).model
        judge_cfg = JudgeConfig(
            n_judges=cfg.judge_ensemble.n_judges,
            ks_threshold=cfg.judge_ensemble.ks_threshold,
            ks_consecutive=cfg.judge_ensemble.ks_consecutive,
            min_rounds=cfg.judge_ensemble.min_rounds,
            judge_models=tuple(model for _ in range(cfg.judge_ensemble.n_judges)),
        )
        ensemble = JudgeEnsemble(
            judge_cfg,
            judge_fn=judge_fn or _make_judge_fn(
                backend=backend,
                cfg=cfg,
                backend_id=backend_id,
                provider=provider,
                sandbox=sandbox,
                scratch_dir=scratch_dir,
            ),
        )

    ems_meta: dict = {}
    if use_ems and ensemble.cfg.n_judges >= 2:
        round_n = len(ensemble.history) + 1
        # Descending reliability weights give EMS early stopping leverage when
        # the top judge(s) establish a mathematically safe margin.
        weights = tuple(max(1.0, float(ensemble.cfg.n_judges - i)) for i in range(ensemble.cfg.n_judges))
        ems_panel = EMSJudgePanel(threshold=7.0, weights=weights, min_judges=1)
        ems_res = await asyncio.to_thread(
            ems_panel.evaluate,
            lambda idx: ensemble._vote_one(idx, candidate, history, round_n),
        )
        state = ensemble._record_round(ems_res.votes, round_n)
        ems_meta = {
            "_ems_safe_lead_stopped": ems_res.safe_lead_stopped,
            "_ems_judges_called": ems_res.judges_called,
            "_ems_judges_saved": ems_res.judges_saved,
        }
    else:
        state = await ensemble.round_async(candidate, history)

    score = state.mean_score or 0.0
    tally = getattr(ensemble.judge_fn, "tally", None)
    telemetry: dict = {}
    if tally is not None:
        now = tally.snapshot()
        telemetry = _CallTally.telemetry(now, getattr(ensemble, "_tally_seen", None))
        ensemble._tally_seen = now
    breakdown = ensemble.aggregate_breakdown()
    halt_reason = state.halt_reason if state is not None else "not_started"
    tri_verdict = tri_state_decision(score, max(0.0, min(1.0, score / 10.0)))
    notes = f"Judge ensemble score {score:.1f}/10; verdict={tri_verdict}; halt_reason={halt_reason}"
    return {
        "agent_id": "judge_ensemble",
        "role": "quality_judge",
        "findings": (
            f"## Judge Ensemble Assessment\n\n{notes}\n\n"
            f"Topic: {topic}"
        ),
        "key_points": [
            notes,
            f"majority_bucket={ensemble.majority_vote()}",
        ],
        "confidence": max(0.0, min(1.0, score / 10.0)),
        "gaps_identified": [] if score >= 7.0 else ["Quality score below readiness threshold"],
        "quality_vote": "ready" if score >= 7.0 else "needs_work",
        "quality_notes": notes,
        "dissent": "" if score >= 7.0 else "Judge ensemble requested another iteration.",
        "coverage_score": breakdown.get("coverage", 0.0),
        "accuracy_score": breakdown.get("accuracy", 0.0),
        "clarity_score": breakdown.get("clarity", 0.0),
        "depth_score": breakdown.get("depth", 0.0),
        **telemetry,
        **ems_meta,
        "_tri_state": tri_verdict,
        "_judge_ensemble": True,
        "_judge_state_log": [
            {
                "round_n": s.round_n,
                "mean_score": s.mean_score,
                "ks_stat": s.ks_stat,
                "halted": s.halted,
                "halt_reason": s.halt_reason,
            }
            for s in ensemble.state_log
        ],
    }, ensemble


def _make_pairwise_judge_fn(
    *,
    backend: AgentBackend,
    cfg,
    backend_id: str,
    provider,
    sandbox: str,
    scratch_dir: Path | None = None,
):
    """Build SelectorSynth's pairwise judge hook on top of AgentBackend.

    Pairwise judges run on the `judge` role tier (blitz.toml [models].judge).
    """
    judge = resolve_model("judge", backend_id, cfg)
    scratch_dir = scratch_dir or scratch_cwd()
    tally = _CallTally()

    def _pairwise(span_a: Span, span_b: Span, topic: str, judge_id: str, seed: int) -> PairwiseVerdict:
        model = judge.model
        prompt = (
            f"You are {judge_id}, judging two candidate research spans for: {topic}\n\n"
            "Choose the span that is more accurate, specific, complete, and clear. "
            "Return winner='a', winner='b', or winner='tie'.\n\n"
            f"Span A:\n{span_a.text}\n\n"
            f"Span B:\n{span_b.text}\n"
        )
        result = backend.call(AgentCall(
            role="selector",
            model_role="judge",     # pairwise judges are judges: same provider pin
            prompt=prompt,
            system_prompt="Return JSON only with winner and rationale.",
            schema=PAIRWISE_VERDICT_SCHEMA,
            model=model,
            timeout_s=JUDGE_TIMEOUT_SECONDS,
            cwd=scratch_dir,
            sandbox=sandbox,
            approval_policy=provider.approval_policy,
            reasoning_effort=judge.effort or provider.reasoning_effort or None,
            ephemeral=provider.ephemeral,
            tools=CONSENSUS_TOOLS,
            max_turns=CONSENSUS_MAX_TURNS,
        ))
        tally.add(result)
        parsed = result.parsed or {}
        winner = parsed.get("winner", "tie")
        if winner not in ("a", "b", "tie"):
            winner = "tie"
        return PairwiseVerdict(
            judge_id=judge_id,
            span_a_id=span_a.id,
            span_b_id=span_b.id,
            winner=winner,
            rationale=str(parsed.get("rationale", result.error or "")),
        )

    _pairwise.tally = tally
    return _pairwise


async def _run_selector_synthesis(
    *,
    topic: str,
    researcher_outputs: list[dict],
    guard: CascadeGuard | None,
    backend: AgentBackend,
    cfg,
    backend_id: str,
    provider,
    sandbox: str,
    scratch_dir: Path | None = None,
    feedback_outputs: list[dict] | None = None,
    warning: str = "",
) -> dict:
    """Selection-bottleneck synthesis. Every pairwise judgement fans out via
    `asyncio.to_thread` + `gather` (SelectorSynth.synthesize_async).

    `feedback_outputs` (critic / fact-checker / judge outputs) and `warning`
    (the no-consensus note) are appended to the selected text as a
    "Critique and dissent" section, so the selector path keeps what the
    synthesizer prompt always asked for (AUDIT 2026-10-27, PR #2 defect 2:
    the selector assembled researcher spans only and dropped dissent).
    """
    judge_model = resolve_model("judge", backend_id, cfg).model
    selector_cfg = MechanismSelectorConfig(
        granularity=cfg.selector.granularity,
        n_judges=cfg.selector.n_judges,
        judge_models=tuple(judge_model for _ in range(cfg.selector.n_judges)),
        both_orders=bool(getattr(cfg.selector, "both_orders", False)),
        candidate_cap=int(getattr(cfg.selector, "candidate_cap", 5) or 5),
        patch_unique_grounded=bool(getattr(cfg.selector, "patch_unique_grounded", True)),
    )
    selector = SelectorSynth(
        selector_cfg,
        pairwise_judge_fn=_make_pairwise_judge_fn(
            backend=backend,
            cfg=cfg,
            backend_id=backend_id,
            provider=provider,
            sandbox=sandbox,
            scratch_dir=scratch_dir,
        ),
    )
    result = await selector.synthesize_async(
        researcher_outputs,
        topic=topic,
        guard_filter=(lambda outs: _filter_guarded(guard, outs)) if guard else None,
    )
    ready = not result.final_text.startswith("[no ")
    final_text = result.final_text
    tally = getattr(selector.pairwise_judge_fn, "tally", None)
    telemetry = _CallTally.telemetry(tally.snapshot()) if tally is not None else {}
    dissent_lines: list[str] = []
    critique_lines: list[str] = []
    for o in feedback_outputs or []:
        aid = o.get("agent_id", "unknown")
        role = o.get("role", "")
        if o.get("_error") or o.get("_blocked"):
            continue
        note = (o.get("quality_notes") or "").strip()
        if note:
            critique_lines.append(f"- **{role} ({aid})**, vote `{o.get('quality_vote', '?')}`: {note[:400]}")
        d = (o.get("dissent") or "").strip()
        if d:
            dissent_lines.append(f"- **{role} ({aid})**: {d[:600]}")
    if ready and (critique_lines or dissent_lines or warning):
        extra = ["", "## Critique and dissent", ""]
        if warning:
            extra += [f"> {warning.strip()}", ""]
        if critique_lines:
            extra += ["### Evaluator notes", *critique_lines, ""]
        if dissent_lines:
            extra += ["### Dissent (preserved verbatim)", *dissent_lines, ""]
        final_text = final_text.rstrip() + "\n" + "\n".join(extra)
    return {
        "agent_id": "selector_synth",
        "role": "synthesizer",
        "findings": final_text,
        "key_points": [
            f"selected_spans={len(result.selected_span_ids)}",
            f"judge_calls={result.diagnostics.get('judge_calls', 0)}",
        ],
        "confidence": 0.85 if ready else 0.0,
        "gaps_identified": [] if ready else ["Selector synthesis had no usable inputs"],
        "quality_vote": "ready" if ready else "needs_work",
        "quality_notes": "Selection-bottleneck synthesis completed." if ready else result.final_text,
        "dissent": "\n".join(dissent_lines),
        **telemetry,
        "_selector_synth": True,
        "_selector_diagnostics": result.diagnostics,
    }


def _contribution_scores(outputs: list[dict]) -> dict[str, float]:
    scores: dict[str, float] = {}
    counts: dict[str, int] = {}
    for output in outputs:
        aid = output.get("agent_id")
        if not aid:
            continue
        score = 0.0
        if not output.get("_error") and not output.get("_raw") and not output.get("_blocked"):
            score += 0.4
        score += max(0.0, min(0.3, float(output.get("confidence", 0.0) or 0.0) * 0.3))
        score += min(0.2, len(output.get("findings", "") or "") / 4000)
        score += min(0.1, len(output.get("key_points", []) or []) / 50)
        scores[aid] = scores.get(aid, 0.0) + score
        counts[aid] = counts.get(aid, 0) + 1
    return {aid: scores[aid] / max(counts.get(aid, 1), 1) for aid in scores}


def _prune_low_contribution_agents(
    agents: list[BlitzAgent],
    outputs: list[dict],
    *,
    selector_enabled: bool,
) -> list[BlitzAgent]:
    """AgentDropout-style conservative pruning with role floors."""
    if not outputs or len(agents) <= 3:
        return agents
    scores = _contribution_scores(outputs)
    floors = {
        "researcher": 2 if selector_enabled else 1,
        "critic": 1,
        "fact_checker": 1,
        "quality_judge": 1,
    }
    by_role: dict[str, list[BlitzAgent]] = {}
    for agent in agents:
        by_role.setdefault(agent.role, []).append(agent)

    removable = [
        agent for agent in agents
        if len(by_role.get(agent.role, [])) > floors.get(agent.role, 0)
        and scores.get(agent.id, 1.0) < 0.2
    ]
    if not removable:
        return agents
    remove = min(removable, key=lambda a: scores.get(a.id, 0.0))
    print(f"  AgentDropout: pruning {remove.id} (score={scores.get(remove.id, 0.0):.2f})")
    return [agent for agent in agents if agent.id != remove.id]


# ---------------------------------------------------------------------------
# Main swarm loop — full iterative consensus
# ---------------------------------------------------------------------------


async def run_swarm(
    topic: str,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    use_redis: bool = True,
    *,
    backend_id: str | None = None,
    quality_profile: str | None = None,
    sandbox: str | None = None,
    use_selector: FeatureOverride = None,
    use_judge_ensemble: FeatureOverride = None,
    use_cascade_guard: FeatureOverride = None,
    use_grounding: FeatureOverride = None,
    use_crux_routing: FeatureOverride = None,
    use_post_audit: FeatureOverride = None,
    use_llm_plan: bool = True,
    grounding_fetch=None,
    citation_fetch=None,
) -> Path:
    """Run the Blitz-Swarm v0.5 pipeline on a topic.

    Full lifecycle:
      SPAWN -> GROUND (read-only EvidenceStore) -> STAGED R1 -> CRUX-ROUTED R2+
      -> EMS/BEST-ROUND STOP -> SELECT-THEN-PATCH SYNTHESIS -> POST-SYNTHESIS AUDIT -> PERSIST
    """
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    runtime_cfg = load_config()
    scratch_dir = scratch_cwd(run_id)
    profile = quality_profile or runtime_cfg.swarm.quality_profile
    context_budget = int(getattr(runtime_cfg.swarm, "context_budget_chars", 0) or MAX_CONTEXT_CHARS)
    _, selected_backend, provider, resolved_sandbox = _backend_settings(
        cfg=runtime_cfg,
        backend_id=backend_id,
        sandbox=sandbox,
    )
    backend = _make_runtime_backend(
        cfg=runtime_cfg,
        backend_id=selected_backend,
        sandbox=resolved_sandbox,
    )
    guard_enabled = _feature_enabled(
        profile=profile,
        configured=runtime_cfg.guard.enabled,
        override=use_cascade_guard,
        name="cascade_guard",
    )
    judge_ensemble_enabled = _feature_enabled(
        profile=profile,
        configured=runtime_cfg.judge_ensemble.enabled,
        override=use_judge_ensemble,
        name="judge_ensemble",
    )
    selector_enabled = _feature_enabled(
        profile=profile,
        configured=runtime_cfg.selector.enabled,
        override=use_selector,
        name="selector",
    )
    grounding_enabled = _feature_enabled(
        profile=profile,
        configured=runtime_cfg.grounding.enabled,
        override=use_grounding,
        name="grounding",
    )
    crux_routing_enabled = _feature_enabled(
        profile=profile,
        configured=runtime_cfg.deliberation.crux_routing,
        override=use_crux_routing,
        name="crux_routing",
    )
    post_audit_enabled = _feature_enabled(
        profile=profile,
        configured=runtime_cfg.deliberation.post_synthesis_audit,
        override=use_post_audit,
        name="post_synthesis_audit",
    )
    blind_evaluators = bool(runtime_cfg.deliberation.blind_evaluators)
    ems_stopping = bool(runtime_cfg.deliberation.ems_stopping)
    best_round_return = bool(runtime_cfg.deliberation.best_round_return)
    max_cruxes_per_round = max(1, int(runtime_cfg.deliberation.max_cruxes_per_round))

    evidence_store = EvidenceStore()
    grounding_engine: GroundingEngine | None = None
    if grounding_enabled:
        cache_p = runtime_cfg.grounding.cache_path
        resolved_cache = (
            (Path(__file__).parent / cache_p) if cache_p and not Path(cache_p).is_absolute()
            else (Path(cache_p) if cache_p else None)
        )
        grounding_engine = GroundingEngine(
            providers=tuple(runtime_cfg.grounding.providers),
            fetch=grounding_fetch,
            cache_path=resolved_cache,
            offline=bool(runtime_cfg.grounding.offline),
            max_results_per_query=int(runtime_cfg.grounding.max_results_per_query),
        )

    guard = None
    if guard_enabled:
        guard = CascadeGuard.from_config(runtime_cfg, selected_backend)
        if grounding_enabled:
            # Grounding supplies verified external Green anchors; disable
            # echo-chamber 2-agent corroboration so shared hallucinations cannot
            # self-promote.
            guard.cfg.corroboration_enabled = False

    print(f"\n{'='*60}")
    print(f"BLITZ-SWARM — {topic}")
    print(f"{'='*60}\n")
    print(
        f"Backend: {selected_backend} | default model={_model_label('*', selected_backend, runtime_cfg)} "
        f"| adapter={provider.adapter} | profile={profile} | sandbox={resolved_sandbox}"
    )
    print(
        "Mechanisms: "
        f"grounding={'on' if grounding_enabled else 'off'}, "
        f"cascade_guard={'on' if guard_enabled else 'off'}, "
        f"judge_ensemble={'on' if judge_ensemble_enabled else 'off'}"
        f"{' (ems)' if judge_ensemble_enabled and ems_stopping else ''}"
        f"{' (halt)' if judge_ensemble_enabled and runtime_cfg.judge_ensemble.halt else ''}, "
        f"selector={'on' if selector_enabled else 'off'}, "
        f"crux_routing={'on' if crux_routing_enabled else 'off'}, "
        f"post_audit={'on' if post_audit_enabled else 'off'}"
    )
    print(STAGING_BANNER)
    print(f"Scratch cwd: {scratch_dir} | tools: none | max_turns: {CONSENSUS_MAX_TURNS} | context_budget: {context_budget} chars")
    print()

    # --- METRICS: Initialize ---
    mc = MetricsCollector(cfg=runtime_cfg, backend_id=selected_backend)
    judge_ensemble_obj: JudgeEnsemble | None = None   # persists across swarm rounds
    best_selector = BestRoundSelector(min_rounds=2)
    active_cruxes = []
    mc.start_run(run_id, topic)

    # --- SPAWN ---
    agents = plan_agents(
        topic,
        use_llm=use_llm_plan,
        domain=runtime_cfg.swarm.domain,
        persona_critics=runtime_cfg.swarm.persona_critics,
        backend_id=selected_backend,
        sandbox=resolved_sandbox,
        max_agents=runtime_cfg.swarm.max_agents,
        include_quality_judge=not judge_ensemble_enabled,
    )
    researchers = [a for a in agents if a.role == "researcher"]
    if judge_ensemble_enabled:
        evaluators = [a for a in agents if a.role in ("critic", "fact_checker")]
    else:
        evaluators = [a for a in agents if a.role in ("critic", "fact_checker", "quality_judge")]
    synthesizer_agents = [a for a in agents if a.role == "synthesizer"]
    blast_agents_list = researchers + evaluators  # everyone except synthesizer

    print(f"Swarm: {len(agents)} agents ({len(researchers)} researchers, "
          f"{len(evaluators)} evaluators, {len(synthesizer_agents)} synthesizer)")
    for a in agents:
        print(f"  {a.id:20s} | {a.role:15s} | model={_model_label(a.role, selected_backend, runtime_cfg)}")
    print()

    # The blackboard is the round store (Redis or in-memory, same interface).
    bb = _open_blackboard(use_redis, runtime_cfg, run_id=run_id)
    bb.initialize(topic, [a.id for a in agents])
    print("Blackboard: Redis connected" if isinstance(bb, Blackboard) else "Blackboard: in-memory")

    # --- MEMORY: Retrieve prior findings (gmemory; FTS5 path needs no extras) ---
    # The block is fenced as untrusted data and goes to round-1 researchers.
    memory_context = ""
    mem_writer = _try_init_memory()
    if mem_writer is not None:
        try:
            memory_context, mem_result = mem_writer.context_for(topic)
            print(f"Memory: {len(mem_result.insights)} insights, "
                  f"{len(mem_result.related_queries)} related queries loaded"
                  + (" (LLM-ranked)" if mem_result.used_llm else ""))
        except Exception as e:
            print(f"Warning: Memory retrieval failed ({e})")
    else:
        print("Memory: off for this run")
    print()

    all_round_outputs = []  # list of lists, one per round — each read back from the blackboard
    consensus_reached = False
    override_applied = False
    halt_reason = None
    final_round_n = 0

    # --- BLAST + WRITE + CHECK loop ---
    for round_n in range(1, max_rounds + 1):
        final_round_n = round_n
        bb.advance_round()

        round_label = f"round_{round_n}"
        mc.start_round(round_label)

        print(f"--- Round {round_n}/{max_rounds}: "
              f"{len(blast_agents_list)} agents blasting ---")

        # Context is always the blackboard snapshot of the rounds before this one.
        prior_outputs = _filter_guarded(guard, _read_prior_rounds(bb, round_n))
        task_prompt = f"Research and analyze: {topic}"

        if round_n == 1:
            # --- GROUNDING Phase 0: read-only retrieval into EvidenceStore ---
            evidence_context = ""
            if grounding_enabled and grounding_engine is not None:
                print(f"  Phase 0 (Grounding): retrieving sources across {list(grounding_engine.providers)}...")
                g_start = time.monotonic()
                guard_resolved = resolve_model("guard", selected_backend, runtime_cfg)
                g_thunks = [
                    (lambda r=r: asyncio.to_thread(
                        plan_and_retrieve,
                        topic,
                        r.subtopic,
                        store=evidence_store,
                        engine=grounding_engine,
                        backend=backend,
                        resolved_model=guard_resolved,
                        provider_cfg=provider,
                        scratch_dir=scratch_dir,
                        sandbox=resolved_sandbox,
                        max_queries=int(runtime_cfg.grounding.max_queries_per_agent),
                        use_llm_queries=bool(runtime_cfg.grounding.llm_query_planning),
                    ))
                    for r in researchers
                ]
                await bounded_gather(g_thunks, limit=resolve_max_concurrency(None, runtime_cfg))
                evidence_context = evidence_store.format_context()
                print(
                    f"  Grounding done [{time.monotonic() - g_start:.1f}s]: "
                    f"{len(evidence_store)} verified source(s) in EvidenceStore"
                )

            # Staged: researchers -> evaluators -> judges (data dependency).
            # Round-1 researchers get the fenced memory block + Verified Evidence Store.
            initial_parts = [p for p in (memory_context, evidence_context) if p]
            initial_context = "\n\n".join(initial_parts)
            print(f"  Phase A: {len(researchers)} researchers...")
            start = time.monotonic()
            r_outputs = await blast_agents(
                researchers,
                initial_context,
                task_prompt,
                backend=backend,
                backend_id=selected_backend,
                sandbox=resolved_sandbox,
                cfg=runtime_cfg,
                scratch_dir=scratch_dir,
            )
            if grounding_enabled:
                for ro in r_outputs:
                    if not ro.get("_error"):
                        g_info = verify_agent_output_grounding(
                            ro,
                            evidence_store,
                            check_external_citations=bool(runtime_cfg.grounding.check_external_citations),
                            fetch=citation_fetch,
                            offline=bool(runtime_cfg.grounding.offline) if citation_fetch is None else False,
                        )
                        if guard is not None and g_info.get("verified_claims"):
                            guard.seed_verified_claims(g_info["verified_claims"], round_n=0)
            _write_to_blackboard(bb, round_n, _apply_guard(guard, r_outputs, round_n))
            elapsed = time.monotonic() - start
            print(f"  Researchers done [{elapsed:.1f}s]")

            # Evaluators read the researcher snapshot back from the blackboard
            # (plus EvidenceStore when grounding is active), blinded to peer votes.
            r_context = build_context(
                _filter_guarded(guard, bb.read_round_outputs(round_n)),
                for_role="critic",
                max_chars=context_budget,
                blind_evaluators=blind_evaluators,
            )
            if evidence_context:
                r_context = evidence_context + "\n\n" + r_context
            eval_task = (
                f"Evaluate the research findings on: {topic}\n\n"
                "Review the researcher outputs independently. Identify decisive cruxes, "
                "factual contradictions, unverified citations, and coverage gaps."
            )
            print(f"  Phase B: {len(evaluators)} evaluators...")
            start = time.monotonic()
            e_outputs = await blast_agents(
                evaluators,
                r_context,
                eval_task,
                backend=backend,
                backend_id=selected_backend,
                sandbox=resolved_sandbox,
                cfg=runtime_cfg,
                scratch_dir=scratch_dir,
            )
            _write_to_blackboard(bb, round_n, _apply_guard(guard, e_outputs, round_n))
            elapsed = time.monotonic() - start
            print(f"  Evaluators done [{elapsed:.1f}s]")
            if judge_ensemble_enabled:
                print("  Phase C: judge ensemble...")
        else:
            # Targeted re-retrieval for pivotal cruxes before Round 2+ when grounding + crux routing are active.
            pivotal = select_pivotal_cruxes(active_cruxes, max_items=max_cruxes_per_round) if crux_routing_enabled else []
            if grounding_enabled and grounding_engine is not None and pivotal:
                crux_queries = [
                    (c.suggested_query, grounding_engine.providers[0])
                    for c in pivotal if c.suggested_query
                ]
                if crux_queries:
                    added = await asyncio.to_thread(grounding_engine.retrieve, crux_queries, evidence_store)
                    if added:
                        print(f"  Crux retrieval: added {len(added)} targeted source(s) for {len(pivotal)} pivotal crux(es)")

            evidence_context = evidence_store.format_context() if (grounding_enabled and len(evidence_store) > 0) else ""
            prior_claim_ids = guard.claim_ids_for_round(round_n - 1) if guard is not None else []

            # Round 2+: single blast, every agent with role-appropriate context (bounded concurrency)
            thunks = []
            for agent in blast_agents_list:
                ctx = build_context(
                    prior_outputs,
                    for_role=agent.role,
                    max_chars=context_budget,
                    blind_evaluators=blind_evaluators,
                )
                if evidence_context:
                    ctx = evidence_context + "\n\n" + ctx
                if agent.role == "researcher":
                    if crux_routing_enabled and pivotal:
                        task = format_crux_task(topic, pivotal)
                    else:
                        task = (
                            f"Continue researching: {topic}\n\n"
                            "Review the shared context — prior findings and critic "
                            "feedback. Address gaps and improve coverage."
                        )
                else:
                    task = (
                        f"Re-evaluate the research on: {topic}\n\n"
                        "Review updated findings independently. Have prior cruxes and factual "
                        "issues been resolved? Vote 'ready' if quality is sufficient, 'needs_work' if not."
                    )
                thunks.append(lambda a=agent, c=ctx, t=task: asyncio.to_thread(
                    invoke_agent,
                    a,
                    c,
                    t,
                    backend=backend,
                    backend_id=selected_backend,
                    sandbox=resolved_sandbox,
                    cfg=runtime_cfg,
                    scratch_dir=scratch_dir,
                ))

            start = time.monotonic()
            blast_outputs = await bounded_gather(thunks, limit=resolve_max_concurrency(None, runtime_cfg))
            for bo in blast_outputs:
                if prior_claim_ids and not bo.get("_error"):
                    bo["parent_claim_ids"] = list(prior_claim_ids)
                if grounding_enabled and bo.get("role") == "researcher" and not bo.get("_error"):
                    g_info = verify_agent_output_grounding(
                        bo,
                        evidence_store,
                        check_external_citations=bool(runtime_cfg.grounding.check_external_citations),
                        fetch=citation_fetch,
                        offline=bool(runtime_cfg.grounding.offline) if citation_fetch is None else False,
                    )
                    if guard is not None and g_info.get("verified_claims"):
                        guard.seed_verified_claims(g_info["verified_claims"], round_n=round_n - 1)
            _write_to_blackboard(bb, round_n, _apply_guard(guard, blast_outputs, round_n))
            elapsed = time.monotonic() - start
            print(f"  All agents done [{elapsed:.1f}s]")

        if judge_ensemble_enabled:
            start = time.monotonic()
            ev_ctx_j = evidence_store.format_context() if (grounding_enabled and len(evidence_store) > 0) else ""
            judge_output, judge_ensemble_obj = await _run_judge_ensemble(
                topic=topic,
                candidate_outputs=_filter_guarded(guard, bb.read_round_outputs(round_n)),
                history_outputs=prior_outputs,
                backend=backend,
                cfg=runtime_cfg,
                backend_id=selected_backend,
                provider=provider,
                sandbox=resolved_sandbox,
                scratch_dir=scratch_dir,
                ensemble=judge_ensemble_obj,
                use_ems=ems_stopping,
                evidence_context=ev_ctx_j,
            )
            _write_to_blackboard(bb, round_n, _apply_guard(guard, [judge_output], round_n))
            print(f"  Judge ensemble done [{time.monotonic() - start:.1f}s]")

        # --- READ BACK: the round as the blackboard holds it ---
        round_outputs = bb.read_round_outputs(round_n)
        all_round_outputs.append(round_outputs)

        # --- METRICS: End round ---
        mc.end_round(round_label, round_outputs)

        # --- CHECK ---
        guarded_round_outputs = _filter_guarded(guard, round_outputs)
        eval_votes = [o for o in guarded_round_outputs
                      if o.get("role") in ("critic", "fact_checker", "quality_judge")]
        consensus_reached = check_consensus(eval_votes)

        voters = [o for o in eval_votes if o.get("quality_vote") is not None]
        ready_count = sum(1 for v in voters if v["quality_vote"] == "ready")
        total_voters = len(voters)
        avg_conf = (
            sum(v.get("confidence", 0) for v in voters) / total_voters
            if total_voters > 0 else 0
        )

        # --- METRICS: Record consensus state ---
        mc.record_consensus_state(round_label, ready_count, total_voters, avg_conf)

        # --- METRICS: Record quality scores from judge ---
        judge_outputs = [o for o in round_outputs if o.get("role") == "quality_judge"]
        round_quality = 7.0
        for jo in judge_outputs:
            if jo.get("coverage_score") is not None:
                mc.record_quality_scores(jo)
                dims = [
                    float(jo[k]) for k in ("coverage_score", "accuracy_score", "clarity_score", "depth_score")
                    if isinstance(jo.get(k), (int, float))
                ]
                if dims:
                    round_quality = sum(dims) / len(dims)

        # Track round objective for best-round return & marginal-gain stopping.
        g_ratios = [
            float(o["_grounding"]["grounding_ratio"])
            for o in guarded_round_outputs
            if o.get("role") == "researcher"
            and isinstance((o.get("_grounding") or {}).get("grounding_ratio"), (int, float))
        ]
        round_grounding = (sum(g_ratios) / len(g_ratios)) if g_ratios else None
        consensus_ratio = (ready_count / total_voters) if total_voters > 0 else 0.0
        best_selector.record(
            round_n,
            quality_score=round_quality,
            grounding_ratio=round_grounding,
            consensus_ratio=consensus_ratio,
            outputs=guarded_round_outputs,
        )
        active_cruxes = extract_cruxes(guarded_round_outputs, topic=topic, max_cruxes=max_cruxes_per_round * 2)

        print(f"\n  Consensus: {ready_count}/{total_voters} ready | "
              f"avg confidence: {avg_conf:.0%}"
              + (f" | cruxes: {len(active_cruxes)}" if active_cruxes else ""))

        if consensus_reached:
            print(f"  CONSENSUS REACHED in round {round_n}.\n")
            break

        # Check holdout override
        if should_override_holdout(round_n, eval_votes):
            dissent = extract_dissent(eval_votes)
            holdout = dissent[0] if dissent else {}
            print(f"  HOLDOUT OVERRIDE: {holdout.get('agent_id', '?')} overridden "
                  f"after round {round_n}. Dissent preserved.\n")
            override_applied = True
            consensus_reached = True
            break

        # Secondary halt: judge-ensemble KS-stop, only with [judge_ensemble] halt = true
        halt_reason = _judge_ks_halt(guarded_round_outputs, runtime_cfg)
        if halt_reason:
            print(f"  HALT ({halt_reason}): judge scores are stable after round {round_n}; "
                  "stopping without evaluator consensus. Dissent preserved.\n")
            break

        # Marginal-gain / overthinking regression halt (v0.5 WP2)
        if ems_stopping:
            should_stop_now, stop_why = best_selector.should_stop()
            if should_stop_now:
                halt_reason = stop_why
                print(f"  HALT ({halt_reason}): stopping early to preserve best round.\n")
                break

        if round_n < max_rounds:
            dissent = extract_dissent(eval_votes)
            print(f"  {len(dissent)} dissenting vote(s) — iterating...")
            for d in dissent:
                print(f"    {d['agent_id']}: {d.get('quality_notes', '')[:80]}")
            print()
        else:
            print(f"  Max rounds ({max_rounds}) reached. Force-finalizing.\n")

        if round_n < max_rounds and not consensus_reached:
            blast_agents_list = _prune_low_contribution_agents(
                blast_agents_list,
                _filter_guarded(guard, bb.read_all_outputs()),
                selector_enabled=selector_enabled,
            )
            researchers = [a for a in blast_agents_list if a.role == "researcher"]
            evaluators = [
                a for a in blast_agents_list
                if a.role in ("critic", "fact_checker", "quality_judge")
            ]

    # --- FINALIZE: Synthesizer ---
    mc.start_round("synthesis")

    guarded_accumulated = _filter_guarded(guard, bb.read_all_outputs())
    # Best-round return (Shrivastava 2606.27009): if an earlier round scored
    # higher than the last round, prefer that round's outputs for synthesis so
    # overthinking collapse cannot overwrite better findings.
    synth_source_outputs = guarded_accumulated
    if best_round_return:
        best_snap = best_selector.best()
        if best_snap is not None and best_snap.round_n < final_round_n and best_snap.outputs:
            print(
                f"  Best-round return: selecting round {best_snap.round_n} "
                f"(objective={best_snap.objective:.3f}) over final round {final_round_n}"
            )
            synth_source_outputs = best_snap.outputs

    synth_context = build_context(synth_source_outputs, for_role="synthesizer", max_chars=context_budget)
    if grounding_enabled and len(evidence_store) > 0:
        synth_context = evidence_store.format_context() + "\n\n" + synth_context
    synth_task = (
        f"Synthesize all findings on: {topic}\n\n"
        "Integrate all researcher findings, critic feedback, and fact-checker "
        "verification into a single coherent, well-structured technical summary. "
        "Preserve verified [S#] citations verbatim and preserve dissenting views "
        "and grounded minority claims in a dedicated section."
    )

    if not consensus_reached:
        synth_task += (
            "\n\nNote: The swarm did not reach full consensus"
            + (f" (halted: {halt_reason})" if halt_reason else "")
            + ". Include a quality warning noting unresolved issues."
        )

    print(f"--- Final: Synthesizer ---")
    start = time.monotonic()
    researcher_outputs_for_audit = [
        o for o in guarded_accumulated if o.get("role") == "researcher"
    ]
    if selector_enabled:
        researcher_outputs = [
            o for o in synth_source_outputs if o.get("role") == "researcher"
        ]
        synth_output = await _run_selector_synthesis(
            topic=topic,
            researcher_outputs=researcher_outputs,
            guard=guard,
            backend=backend,
            cfg=runtime_cfg,
            backend_id=selected_backend,
            provider=provider,
            sandbox=resolved_sandbox,
            scratch_dir=scratch_dir,
            feedback_outputs=[
                o for o in synth_source_outputs
                if o.get("role") in ("critic", "fact_checker", "quality_judge")
            ],
            warning=(
                "" if consensus_reached else
                "The swarm did not reach full consensus"
                + (f" (halted: {halt_reason})" if halt_reason else "") + "."
            ),
        )
        synth_outputs = _apply_guard(guard, [synth_output], final_round_n + 1)
    else:
        synth_outputs = await blast_agents(
            synthesizer_agents,
            synth_context,
            synth_task,
            backend=backend,
            backend_id=selected_backend,
            sandbox=resolved_sandbox,
            cfg=runtime_cfg,
            scratch_dir=scratch_dir,
        )
        synth_outputs = _apply_guard(guard, synth_outputs, final_round_n + 1)
    elapsed = time.monotonic() - start
    print(f"  Synthesis complete [{elapsed:.1f}s]\n")
    all_round_outputs.append(synth_outputs)

    mc.end_round("synthesis", synth_outputs)

    synth_output = synth_outputs[0] if synth_outputs else None

    # --- POST-SYNTHESIS FAITHFULNESS AUDIT (Hirsch et al., EMNLP 2026 fix) ---
    post_audit_report = None
    post_audit_appendix = ""
    if post_audit_enabled and synth_output and synth_output.get("findings") and not synth_output.get("_error"):
        post_audit_report = audit_synthesis(
            synth_output["findings"],
            evidence_store,
            researcher_outputs_for_audit,
            check_external_citations=bool(runtime_cfg.grounding.check_external_citations),
            fetch=citation_fetch,
            offline=bool(runtime_cfg.grounding.offline) if citation_fetch is None else False,
            annotate_fabricated=True,
        )
        synth_output["findings"] = post_audit_report.annotated_text
        synth_output["_post_audit"] = post_audit_report.to_dict()
        post_audit_appendix = format_post_audit_appendix(post_audit_report, evidence_store)
        if not post_audit_report.passed or post_audit_report.dropped_minority_claims:
            print(
                f"  Post-synthesis audit: passed={post_audit_report.passed} | "
                f"fabricated_handles={len(post_audit_report.fabricated_source_ids)} | "
                f"fabricated_external={len(post_audit_report.fabricated_external)} | "
                f"preserved_minority={len(post_audit_report.dropped_minority_claims)}"
            )

    # --- METRICS: Record consensus result + finalize + save ---
    mc.record_consensus_result(final_round_n, consensus_reached, override_applied)
    mc.finalize()
    metrics_record = mc.save()

    # --- Persist to memory (non-fatal if it fails) ---
    try:
        _persist_to_memory(
            mem_writer, bb, topic, consensus_reached, override_applied,
            all_round_outputs, agents, metrics_record=metrics_record,
        )
    except Exception as e:
        print(f"Warning: Memory persistence failed ({e})")

    # --- Output ---
    crux_sec = format_crux_section(active_cruxes) if (crux_routing_enabled and not consensus_reached) else ""
    final_doc = format_final_output(
        topic,
        all_round_outputs,
        synth_output,
        post_audit_appendix=post_audit_appendix,
        crux_section=crux_sec,
    )
    filepath = save_output(topic, final_doc)
    # bench-01: per-agent round outputs next to the markdown so the bench's
    # MAST detectors (bench/runner._load_round_outputs) run on real runs.
    try:
        filepath.with_suffix(".rounds.json").write_text(
            json.dumps(all_round_outputs, default=str), encoding="utf-8")
    except (OSError, TypeError) as e:
        print(f"Warning: could not write rounds.json ({e})")
    if grounding_enabled and len(evidence_store) > 0:
        try:
            evidence_store.save(filepath.with_suffix(".evidence.json"))
        except OSError as e:
            print(f"Warning: could not write evidence.json ({e})")
    if post_audit_report is not None:
        try:
            filepath.with_suffix(".audit.json").write_text(
                json.dumps(post_audit_report.to_dict(), indent=2, default=str), encoding="utf-8"
            )
        except OSError as e:
            print(f"Warning: could not write audit.json ({e})")

    total_agents_invoked = sum(len(rnd) for rnd in all_round_outputs)
    _total_cost = metrics_record.get("total_cost_usd")
    cost_str = "unknown (no cost reported; add [backend.providers.<id>.pricing])" if _total_cost is None else f"${_total_cost:.4f}"
    if _total_cost is not None and metrics_record.get("cost_incomplete"):
        cost_str = f">= ${_total_cost:.4f} (some calls reported no cost)"
    tokens_str = f"{metrics_record.get('total_input_tokens', 0) + metrics_record.get('total_output_tokens', 0):,}"

    print(f"{'='*60}")
    print(f"OUTPUT SAVED: {filepath}")
    print(f"Rounds: {final_round_n} + synthesis")
    print(f"Total agent invocations: {total_agents_invoked}")
    print(f"Consensus: {'yes' if consensus_reached else 'no'}"
          f"{' (override)' if override_applied else ''}"
          f"{f' (halted: {halt_reason})' if halt_reason else ''}")
    print(f"Cost: {cost_str} | Tokens: {tokens_str}")
    print(f"Quality: avg={metrics_record.get('avg_quality', 0)} "
          f"(cov={metrics_record.get('coverage', 0)} "
          f"acc={metrics_record.get('accuracy', 0)} "
          f"clar={metrics_record.get('clarity', 0)} "
          f"dep={metrics_record.get('depth', 0)})")
    print(f"Wall clock: {metrics_record.get('total_wall_clock_s', 0):.1f}s")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"{'='*60}\n")

    shutil.rmtree(scratch_dir, ignore_errors=True)
    return filepath


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _dry_run(
    topic: str,
    use_llm: bool,
    *,
    backend_id: str | None = None,
    quality_profile: str | None = None,
    sandbox: str | None = None,
    mode: str = "consensus",
):
    """Show the agent plan without executing."""
    from agents import plan_agents

    cfg, selected_backend, provider, resolved_sandbox = _backend_settings(
        backend_id=backend_id,
        sandbox=sandbox,
    )
    profile = quality_profile or cfg.swarm.quality_profile

    print(f"\n{'='*60}")
    print(f"BLITZ-SWARM DRY RUN — {topic}")
    print(f"{'='*60}\n")
    print(
        f"Backend: {selected_backend} | default model={_model_label('*', selected_backend, cfg)} "
        f"| adapter={provider.adapter} | profile={profile} | sandbox={resolved_sandbox}"
    )
    print("Per-role models: --list-models prints the full role -> tier -> model table.")
    _pins = getattr(cfg.models, "providers", {}) or {}
    if _pins:
        print("Role pins: " + ", ".join(f"{r} -> {p}" for r, p in sorted(_pins.items())))
    else:
        print("Role pins: none (judges and critics share the researchers' provider; "
              "set [models] judge_provider = \"<id>\" for a cross-family judge)")
    if mode == "sync":
        print(
            f"Mode: sync (live reactive no-waves over CRDT ClaimGraph; "
            f"max_concurrency={resolve_max_concurrency(None, cfg)}, "
            f"max_agent_cycles={cfg.sync.max_agent_cycles}, coalesce_ms={cfg.sync.coalesce_ms})"
        )
    else:
        print(STAGING_BANNER)
    print(
        f"v0.5 Grounding: {'on' if cfg.grounding.enabled else 'off'} "
        f"(providers={','.join(cfg.grounding.providers)}) | "
        f"Deliberation: blind_eval={cfg.deliberation.blind_evaluators}, "
        f"crux_routing={cfg.deliberation.crux_routing}, "
        f"ems_stopping={cfg.deliberation.ems_stopping}, "
        f"post_audit={cfg.deliberation.post_synthesis_audit}"
    )
    print()

    agents = plan_agents(
        topic,
        use_llm=use_llm,
        domain=cfg.swarm.domain,
        persona_critics=cfg.swarm.persona_critics,
        backend_id=selected_backend,
        sandbox=resolved_sandbox,
        max_agents=cfg.swarm.max_agents,
    )
    researchers = [a for a in agents if a.role == "researcher"]
    evaluators = [a for a in agents if a.role in ("critic", "fact_checker", "quality_judge")]
    synthesizer = [a for a in agents if a.role == "synthesizer"]

    print(f"Swarm composition: {len(agents)} agents")
    print(f"  Researchers: {len(researchers)}")
    print(f"  Evaluators:  {len(evaluators)}")
    print(f"  Synthesizer: {len(synthesizer)}")
    print()

    for a in agents:
        print(f"  {a.id:20s} | {a.role:15s} | model={_model_label(a.role, selected_backend, cfg)}")
        if a.role == "researcher":
            # Show subtopic assignment
            sub = a.subtopic
            if " — focusing on " in sub:
                sub = sub.split(" — focusing on ", 1)[1]
            print(f"  {'':20s}   subtopic: {sub[:60]}")

    print(f"\nNo agents will be invoked. Use without --dry-run to execute.")


def main(argv: list[str] | None = None):
    try:
        _main(argv)
    except ConfigError as exc:
        print(f"blitz-swarm: config error: {exc}", file=sys.stderr)
        sys.exit(2)


def _main(argv: list[str] | None = None):
    import argparse

    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "primordial":
        from primordial_bridge import primordial_cli_main

        code = primordial_cli_main(raw_argv[1:])
        if code:
            sys.exit(code)
        return

    parser = argparse.ArgumentParser(
        description="Blitz-Swarm: parallel multi-agent research swarm "
                    "(use 'blitz primordial ...' for the opt-in Primordial kernel bridge)",
    )
    parser.add_argument("topic", nargs="?", default=None, help="The topic / task spec")
    parser.add_argument(
        "--mode", choices=["consensus", "sync", "mythos"], default="consensus",
        help="Swarm mode: 'consensus' (staged R1 + blast R2+), 'sync' (live reactive "
             "no-waves Agentic Synchronisation over CRDT ClaimGraph), or 'mythos' "
             "(planner + synchronized executors + verifier)",
    )
    parser.add_argument(
        "--max-concurrency", type=int, default=None,
        help="Maximum simultaneous agent subprocess/API calls (overrides BLITZ_MAX_CONCURRENCY)",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS,
        help=f"Maximum consensus rounds (default: {DEFAULT_MAX_ROUNDS}) — consensus mode only",
    )
    parser.add_argument(
        "--no-redis", action="store_true",
        help="Run without Redis (in-memory blackboard only)",
    )
    parser.add_argument(
        "--no-llm-plan", action="store_true",
        help="Use heuristic agent planning instead of LLM — consensus mode only",
    )
    parser.add_argument(
        "--backend", default=None,
        help="Backend provider id from blitz.toml [backend.providers]",
    )
    parser.add_argument(
        "--model", default=None,
        help="Override the model for ALL roles (a model string or a tier name "
             "from [backend.providers.<id>.tiers]). Per-role: env BLITZ_MODEL_<ROLE>.",
    )
    parser.add_argument(
        "--list-models", action="store_true",
        help="Print the resolved role -> tier -> model table for the chosen "
             "backend and exit (no model is invoked)",
    )
    parser.add_argument(
        "--quality-profile", choices=["max", "balanced", "cheap"], default=None,
        help="Mechanism profile controlling quality/cost tradeoffs",
    )
    parser.add_argument(
        "--sandbox", choices=["read-only", "workspace-write"], default=None,
        help="Sandbox passed to local backend invocations",
    )
    parser.add_argument(
        "--no-selector", action="store_true",
        help="Disable selector synthesis even when max-quality enables it",
    )
    parser.add_argument(
        "--no-judge-ensemble", action="store_true",
        help="Disable judge ensemble even when max-quality enables it",
    )
    parser.add_argument(
        "--no-cascade-guard", action="store_true",
        help="Disable cascade guard context filtering",
    )
    parser.add_argument(
        "--no-grounding", action="store_true",
        help="Disable read-only search/fetch grounding (run purely from model knowledge)",
    )
    parser.add_argument(
        "--no-crux-routing", action="store_true",
        help="Disable targeted crux routing on Round 2+",
    )
    parser.add_argument(
        "--no-post-audit", action="store_true",
        help="Disable post-synthesis citation and minority-claim survival audit",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show the agent plan without executing",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable detailed logging",
    )
    # Mythos-mode flags
    parser.add_argument(
        "--max-replans", type=int, default=None,
        help="Mythos mode: max planner→exec→verify→replan rounds (default: 3)",
    )
    parser.add_argument(
        "--cost-ceiling", type=float, default=None,
        help="Mythos mode: hard $ ceiling per task (default: 5.0)",
    )

    args = parser.parse_args(raw_argv)

    if args.model:
        # Resolution step 1 for every role in this process (backends/models.py).
        os.environ["BLITZ_MODEL"] = args.model

    if args.max_concurrency is not None and args.max_concurrency > 0:
        os.environ["BLITZ_MAX_CONCURRENCY"] = str(args.max_concurrency)

    if args.list_models:
        cfg = load_config()
        print(format_models_table(cfg, args.backend))
        print(_capabilities_table(cfg, args.backend))
        return

    if not args.topic:
        parser.error("topic is required unless --list-models is given")

    if args.mode == "mythos":
        _run_mythos_mode(args)
        return

    if args.dry_run:
        _dry_run(
            args.topic,
            # A dry run is model-free: heuristic planner always. The LLM
            # planner (one fast-tier call) only runs in a real run unless
            # --no-llm-plan (AUDIT 2026-10-27, PR #2 defect 5).
            use_llm=False,
            backend_id=args.backend,
            quality_profile=args.quality_profile,
            sandbox=args.sandbox,
            mode=args.mode,
        )
        return

    if args.mode == "sync":
        summary = asyncio.run(
            run_sync_swarm(
                args.topic,
                max_cycles=args.max_rounds,
                use_redis=not args.no_redis,
                backend_id=args.backend,
                quality_profile=args.quality_profile,
                sandbox=args.sandbox,
                use_selector=False if args.no_selector else None,
                use_cascade_guard=False if args.no_cascade_guard else None,
                use_grounding=False if args.no_grounding else None,
                use_post_audit=False if args.no_post_audit else None,
                use_llm_plan=not args.no_llm_plan,
                max_concurrency=args.max_concurrency,
            )
        )
        print(f"Done. Output at: {summary.filepath} (trace: {summary.trace_path})")
        return

    filepath = asyncio.run(
        run_swarm(
            args.topic,
            max_rounds=args.max_rounds,
            use_redis=not args.no_redis,
            backend_id=args.backend,
            quality_profile=args.quality_profile,
            sandbox=args.sandbox,
            use_selector=False if args.no_selector else None,
            use_judge_ensemble=False if args.no_judge_ensemble else None,
            use_cascade_guard=False if args.no_cascade_guard else None,
            use_grounding=False if args.no_grounding else None,
            use_crux_routing=False if args.no_crux_routing else None,
            use_post_audit=False if args.no_post_audit else None,
            use_llm_plan=not args.no_llm_plan,
        )
    )
    print(f"Done. Output at: {filepath}")


def _capabilities_table(cfg, backend_id: str | None = None) -> str:
    """Capability words per provider in use (default + every pin), model-free."""
    from backends.models import provider_for_role
    ids = []
    for role in ["*", *sorted(getattr(cfg.models, "providers", {}) or {})]:
        try:
            pid = provider_for_role(role, cfg, backend_id) if role != "*" else (backend_id or cfg.backend.default)
        except ValueError as exc:
            return f"! {exc}"
        if pid and pid not in ids:
            ids.append(pid)
    lines = ["", "Provider capabilities (schema | tools | cost | effort | max_turns):"]
    for pid in ids:
        try:
            caps = make_provider_backend(pid, cfg, with_fallback=False).capabilities
            lines.append(
                f"  {pid:<12}{caps.schema_policy:<10}{caps.tool_policy:<11}{caps.cost_policy:<10}"
                f"{'yes' if caps.effort else 'no':<8}{'yes' if caps.max_turns else 'no'}"
            )
        except Exception as exc:
            lines.append(f"  {pid:<12}! {exc}")
    pins = getattr(cfg.models, "providers", {}) or {}
    if pins:
        lines.append("Role pins: " + ", ".join(f"{r} -> {p}" for r, p in sorted(pins.items())))
    return "\n".join(lines)


def _run_mythos_mode(args) -> None:
    """Dispatch to the mythos package."""
    import os

    from mythos import load_mythos_config, run_mythos

    if args.backend:
        os.environ["BLITZ_BACKEND"] = args.backend
    if args.sandbox:
        os.environ["BLITZ_SANDBOX"] = args.sandbox

    cfg = load_mythos_config()
    if args.max_replans is not None:
        cfg.max_replans = args.max_replans
    if args.cost_ceiling is not None:
        cfg.cost_ceiling_usd = args.cost_ceiling
    if args.no_redis:
        cfg.use_redis = False

    if args.dry_run:
        print(f"\n{'='*60}")
        print(f"MYTHOS DRY RUN — {args.topic}")
        print(f"{'='*60}\n")
        from mythos.runner import describe_models

        print(f"Config:")
        print(f"  planner_model     = {cfg.planner_model or '(blitz.toml [models].planner)'}  (tier)")
        print(f"  executor_model    = {cfg.executor_model or '(blitz.toml [models].executor)'}  (tier)")
        print(f"  verifier_model    = {cfg.verifier_model or '(blitz.toml [models].verifier)'}  (tier)")
        print(f"  resolved          = {describe_models(cfg)}")
        print(f"  max_replans       = {cfg.max_replans}")
        print(f"  max_executors     = {cfg.max_executors}")
        print(f"  cost_ceiling_usd  = {cfg.cost_ceiling_usd}")
        print(f"  token_ceiling     = {cfg.token_ceiling}")
        print(f"  output_dir        = {cfg.output_dir}")
        print(f"  backend           = {os.environ.get('BLITZ_BACKEND') or cfg.backend or load_config().backend.default}")
        loaded = load_config()
        default_provider = loaded.backend.get_provider(loaded.backend.default)
        print(f"  sandbox           = {os.environ.get('BLITZ_SANDBOX') or default_provider.sandbox}")
        print(f"\nNo CLI calls will be made. Use without --dry-run to execute.")
        return

    asyncio.run(run_mythos(args.topic, cfg))


if __name__ == "__main__":
    main()
