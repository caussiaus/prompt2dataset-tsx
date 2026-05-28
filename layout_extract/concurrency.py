"""Async concurrency helpers for the field-agent fan-out.

Wraps `asyncio.Semaphore` around the configured `vllm_max_concurrent_requests`
so the LLM endpoint is never asked to serve more in-flight requests than its
KV cache can hold. The slot is taken per `json_completion` call (propose,
critique, wonder), not for the whole LangGraph invoke — CPU finalize/scout
steps release the GPU for other fields.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
from typing import AsyncIterator, Awaitable, Callable, Iterable, TypeVar

from layout_extract.runtime.config import get_settings

T = TypeVar("T")

# Per-request slot for vLLM calls (set by run_corpus). Graph CPU nodes do not hold it.
_llm_request_sem: contextvars.ContextVar[asyncio.Semaphore | None] = contextvars.ContextVar(
    "llm_request_sem", default=None
)


def set_llm_request_semaphore(sem: asyncio.Semaphore | None) -> contextvars.Token:
    """Bind the shared LLM semaphore for the current asyncio task tree."""
    return _llm_request_sem.set(sem)


def reset_llm_request_semaphore(token: contextvars.Token) -> None:
    _llm_request_sem.reset(token)


@contextlib.asynccontextmanager
async def llm_request_slot() -> AsyncIterator[None]:
    """Acquire the run-level LLM semaphore only for the duration of one HTTP call."""
    sem = _llm_request_sem.get()
    if sem is None:
        yield
        return
    await sem.acquire()
    try:
        yield
    finally:
        sem.release()


def llm_semaphore(max_concurrent: int | None = None) -> asyncio.Semaphore:
    """Build a semaphore from settings (or an override for tests)."""
    if max_concurrent is None:
        max_concurrent = get_settings().vllm_max_concurrent_requests
    if max_concurrent < 1:
        raise ValueError("max_concurrent must be >= 1")
    return asyncio.Semaphore(max_concurrent)


@contextlib.asynccontextmanager
async def gated(sem: asyncio.Semaphore) -> AsyncIterator[None]:
    await sem.acquire()
    try:
        yield
    finally:
        sem.release()


async def gather_bounded(
    sem: asyncio.Semaphore,
    tasks: Iterable[Callable[[], Awaitable[T]]],
) -> list[T]:
    """Run all `tasks` concurrently with `sem` capping in-flight count."""
    async def _run(maker: Callable[[], Awaitable[T]]) -> T:
        async with gated(sem):
            return await maker()

    return await asyncio.gather(*(_run(t) for t in tasks))
