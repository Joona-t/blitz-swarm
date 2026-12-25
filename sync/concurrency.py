"""Bounded concurrency admission control for Blitz-Swarm.

Centralizes semaphore-gated async fan-out so parallel LLM CLI subprocesses,
grounding fetches, judge panels, and reactive sync agents never oversubscribe
CPU or RAM on 16 GB developer machines.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable, Iterable
from typing import TypeVar

T = TypeVar("T")

DEFAULT_CONCURRENCY_CAP = 6


def resolve_max_concurrency(explicit: int | None = None, cfg=None) -> int:
    """Resolve effective concurrency cap.

    Precedence:
      1. explicit positive int argument
      2. env BLITZ_MAX_CONCURRENCY (positive int)
      3. cfg.swarm.max_concurrency (when > 0)
      4. min(DEFAULT_CONCURRENCY_CAP, os.cpu_count() or 4)
    """
    if explicit is not None and explicit > 0:
        return int(explicit)
    raw = os.environ.get("BLITZ_MAX_CONCURRENCY", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    if cfg is not None:
        swarm_cfg = getattr(cfg, "swarm", cfg)
        configured = getattr(swarm_cfg, "max_concurrency", 0)
        if isinstance(configured, int) and configured > 0:
            return configured
    return max(1, min(DEFAULT_CONCURRENCY_CAP, os.cpu_count() or 4))


async def bounded_gather(
    callables: Iterable[Callable[[], Awaitable[T]]],
    *,
    limit: int,
    cancel_on_error: bool = False,
) -> list[T]:
    """Run async thunks concurrently under an asyncio.Semaphore, preserving order."""
    items = list(callables)
    if not items:
        return []
    cap = max(1, int(limit))
    sem = asyncio.Semaphore(cap)

    async def _run(thunk: Callable[[], Awaitable[T]]) -> T:
        async with sem:
            return await thunk()

    tasks = [asyncio.create_task(_run(fn)) for fn in items]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        if cancel_on_error:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        raise
