"""Mythos Executor — implements one sub-spec.

Runs on the `executor` role tier (fast by default). Sees ONE sub-spec and produces
a concrete deliverable + self-check. Multiple executors run in parallel
via asyncio.to_thread.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from context import fence_agent_output
from sync.mythos_sync import run_executors_synchronized

from . import _invoke
from .policies import MythosConfig
from .schemas import EXECUTOR_SCHEMA_JSON


@dataclass
class ExecutorOutput:
    spec_id: str
    deliverable: str
    acceptance_check: list[dict]
    concerns: list[str]
    confidence: float
    cost_usd: float | None = None     # None = provider did not report cost
    tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    raw: dict = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict:
        d = {
            "spec_id": self.spec_id,
            "deliverable": self.deliverable,
            "acceptance_check": self.acceptance_check,
            "concerns": self.concerns,
            "confidence": self.confidence,
            "cost_usd": None if self.cost_usd is None else round(self.cost_usd, 4),
            "elapsed_s": round(self.elapsed_s, 1),
        }
        if self.error:
            d["error"] = self.error
        return d


def run_executor(sub_spec: dict, config: MythosConfig) -> ExecutorOutput:
    """Synchronous executor invocation. Wrap with asyncio.to_thread to parallelize."""
    import json  # noqa: PLC0415

    spec_id = sub_spec.get("id", "unknown")
    system = _invoke.load_prompt("executor")
    upstream = sub_spec.get("upstream_contracts") or []
    clean_spec = {k: v for k, v in sub_spec.items() if k != "upstream_contracts"}
    upstream_block = ""
    if upstream:
        fenced = fence_agent_output("sync_blackboard", "\n".join(str(u) for u in upstream))
        upstream_block = f"## Synchronized upstream module contracts\n{fenced}\n\n"
    user = (
        f"{upstream_block}"
        "## Your assigned sub-spec\n"
        f"{json.dumps(clean_spec, indent=2)}\n\n"
        "## Your job\n"
        "Produce the deliverable described above. Self-check against every "
        "acceptance criterion. Surface any concerns the verifier should know about.\n\n"
        "Return only the JSON object matching the executor schema."
    )

    res = _invoke.invoke(
        role=f"executor[{spec_id}]",
        system_prompt=system,
        user_prompt=user,
        schema_json=EXECUTOR_SCHEMA_JSON,
        model_role="executor",
        tier=config.executor_model,
        timeout_s=config.executor_timeout_s,
        mode_backend=config.backend or None,
    )

    if res.parsed is None:
        return ExecutorOutput(
            spec_id=spec_id,
            deliverable="",
            acceptance_check=[],
            concerns=[],
            confidence=0.0,
            cost_usd=res.cost_usd,
            tokens=res.tokens,
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
            elapsed_s=res.elapsed_s,
            error=res.error or "executor returned no JSON",
        )

    parsed = res.parsed
    return ExecutorOutput(
        spec_id=parsed.get("spec_id", spec_id),
        deliverable=parsed.get("deliverable", ""),
        acceptance_check=list(parsed.get("acceptance_check", [])),
        concerns=list(parsed.get("concerns", [])),
        confidence=float(parsed.get("confidence", 0.0)),
        cost_usd=res.cost_usd,
        tokens=res.tokens,
        input_tokens=res.input_tokens,
        output_tokens=res.output_tokens,
        elapsed_s=res.elapsed_s,
        raw=parsed,
    )


async def run_executors_parallel(
    sub_specs: list[dict],
    config: MythosConfig,
    *,
    max_concurrency: int | None = None,
) -> list[ExecutorOutput]:
    """Run executors reactively over SyncBlackboard with bounded concurrency and live contract sharing."""
    if not sub_specs:
        return []
    outputs, _ = await run_executors_synchronized(
        sub_specs,
        config,
        run_one=run_executor,
        max_concurrency=max_concurrency,
    )
    return outputs
