"""Bounded execution of heavy computations.

Heavy engines run as module-level pure functions on picklable data inside
``anyio.to_process.run_sync`` with a shared capacity limiter and a deadline.
``compute_mode="thread"`` exists only for tests where spawning processes is
impractical; production should use the default ``"process"`` mode.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial
from typing import Any

import anyio

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode

_limiter: anyio.CapacityLimiter | None = None


def set_worker_limit(max_workers: int) -> None:
    global _limiter
    _limiter = anyio.CapacityLimiter(max_workers)


def limit_blas_threads() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")


async def run_compute[T](
    fn: Callable[..., T],
    *args: Any,
    timeout_seconds: float,
    compute_mode: str = "process",
    **kwargs: Any,
) -> T:
    """Run ``fn(*args, **kwargs)`` in a worker; COMPUTATION_LIMIT on timeout."""
    try:
        with anyio.fail_after(timeout_seconds):
            if compute_mode == "thread" or _limiter is None:
                return await anyio.to_thread.run_sync(partial(fn, *args, **kwargs))
            return await anyio.to_process.run_sync(
                partial(fn, *args, **kwargs), cancellable=True, limiter=_limiter
            )
    except TimeoutError as exc:
        raise AppError(
            ErrorCode.COMPUTATION_LIMIT,
            f"Computation exceeded the deadline of {timeout_seconds:g} seconds",
            retryable=False,
        ) from exc
