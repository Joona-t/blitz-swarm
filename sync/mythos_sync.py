"""Synchronized DAG + Live Contract Sharing for Mythos Executors (v0.6).

Upgrades Mythos from blind barrier-wave execution to reactive, contract-aware
synchronization:
  - Specs without `depends_on` fire immediately in parallel under `Semaphore`.
  - As each executor completes, its exported signatures/interfaces are extracted
    and published to `SyncBlackboard` (`interface_published`).
  - Downstream specs with `depends_on` wake reactively the millisecond their
    upstream contracts land, receiving fenced upstream contract context so
    parallel agents never invent incompatible interfaces.
  - Dependency cycles are detected upfront and broken deterministically so
    deadlocks are impossible.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from typing import Any

from sync.concurrency import resolve_max_concurrency
from sync.state import SyncBlackboard

_PY_SIG_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))?", re.MULTILINE)
_TS_SIG_RE = re.compile(
    r"^\s*export\s+(?:async\s+)?(?:function|class|interface|type|const)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)


def extract_interface_signatures(deliverable: str, *, max_items: int = 12) -> list[tuple[str, str]]:
    """Deterministically extract function/class/interface signatures from an executor deliverable."""
    seen: set[str] = set()
    found: list[tuple[str, str]] = []
    text = deliverable or ""
    for m in _PY_SIG_RE.finditer(text):
        name = m.group(1)
        if name.startswith("_") or name in seen:
            continue
        seen.add(name)
        sig = f"{name}{m.group(2) or ''}"
        found.append((name, sig))
        if len(found) >= max_items:
            return found
    for m in _TS_SIG_RE.finditer(text):
        name = m.group(1)
        if name in seen:
            continue
        seen.add(name)
        found.append((name, m.group(0).strip()))
        if len(found) >= max_items:
            return found
    return found


def sanitize_dependencies(sub_specs: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Return an acyclic dependency map {spec_id: [valid_dep_ids]}.

    Unknown dep IDs are dropped; any cycle edge is pruned deterministically
    using Kahn/DFS ordering so reactive execution can never deadlock.
    """
    valid_ids = [str(s.get("id", f"spec_{i:02d}")) for i, s in enumerate(sub_specs)]
    valid_set = set(valid_ids)
    raw_deps: dict[str, list[str]] = {}
    for i, spec in enumerate(sub_specs):
        sid = valid_ids[i]
        deps = [
            str(d) for d in (spec.get("depends_on") or [])
            if str(d) in valid_set and str(d) != sid
        ]
        # Preserve order, dedupe
        raw_deps[sid] = list(dict.fromkeys(deps))

    # Break cycles deterministically via DFS back-edge removal.
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    clean_deps: dict[str, list[str]] = {sid: [] for sid in valid_ids}

    def _visit(node: str) -> None:
        state[node] = 1
        kept: list[str] = []
        for dep in raw_deps[node]:
            st = state.get(dep, 0)
            if st == 1:
                continue  # back-edge -> cycle broken
            kept.append(dep)
            if st == 0:
                _visit(dep)
        clean_deps[node] = kept
        state[node] = 2

    for sid in valid_ids:
        if state.get(sid, 0) == 0:
            _visit(sid)
    return clean_deps


async def run_executors_synchronized(
    sub_specs: list[dict[str, Any]],
    config,
    *,
    run_one: Callable[[dict[str, Any], Any], Any],
    board: SyncBlackboard | None = None,
    max_concurrency: int | None = None,
) -> tuple[list[Any], SyncBlackboard]:
    """Execute Mythos sub-specs reactively over a shared SyncBlackboard.

    Every spec waits only on its own `depends_on` upstream specs via zero-poll
    `asyncio.Event`s, injects fenced upstream interface contracts published on
    the blackboard, and runs under a bounded `asyncio.Semaphore`.
    """
    sync_board = board or SyncBlackboard("mythos-executors")
    if not sub_specs:
        return [], sync_board

    cap = resolve_max_concurrency(max_concurrency, config)
    sem = asyncio.Semaphore(cap)
    deps_map = sanitize_dependencies(sub_specs)
    spec_ids = [str(s.get("id", f"spec_{i:02d}")) for i, s in enumerate(sub_specs)]
    done_events: dict[str, asyncio.Event] = {sid: asyncio.Event() for sid in spec_ids}
    results_by_id: dict[str, Any] = {}

    async def _run_spec(spec: dict[str, Any], sid: str) -> None:
        await sync_board.set_agent_state(f"executor[{sid}]", "waiting")
        for dep_id in deps_map[sid]:
            await done_events[dep_id].wait()

        # Enrich spec copy with fenced upstream contracts from SyncBlackboard.
        enriched = dict(spec)
        if deps_map[sid]:
            upstream_contracts = []
            for dep_id in deps_map[sid]:
                for ct in sync_board.interfaces.get(dep_id, []):
                    upstream_contracts.append(f"[{dep_id}] {ct.name}: {ct.signature}")
            if upstream_contracts:
                enriched["upstream_contracts"] = upstream_contracts

        async with sem:
            await sync_board.set_agent_state(f"executor[{sid}]", "working")
            out = await asyncio.to_thread(run_one, enriched, config)
            results_by_id[sid] = out

        # Publish extracted interfaces immediately so downstream specs wake with real signatures.
        deliverable = getattr(out, "deliverable", "") or ""
        sigs = extract_interface_signatures(deliverable)
        if sigs:
            for name, signature in sigs:
                await sync_board.publish_interface(
                    f"executor[{sid}]", sid, name, signature,
                    summary=str(spec.get("title", ""))[:120],
                )
        else:
            await sync_board.publish_interface(
                f"executor[{sid}]", sid, sid, f"completed({sid})",
                summary=str(spec.get("title", ""))[:120],
            )
        state = "errored" if getattr(out, "error", None) else "done"
        await sync_board.set_agent_state(f"executor[{sid}]", state)
        done_events[sid].set()

    await asyncio.gather(*(_run_spec(spec, sid) for spec, sid in zip(sub_specs, spec_ids)))
    return [results_by_id[sid] for sid in spec_ids], sync_board
