"""Token count of one request, kept in a context variable so the model client can report it without the pipeline
knowing. Outside a `usage_scope()` (evaluation scripts, smoke test) `record` does nothing.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class Usage:
    """Sums over the model calls of one scope. `unknown`: some call did not report a count."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    unknown: bool = False


_current: ContextVar[Usage | None] = ContextVar("usage", default=None)


@contextmanager
def usage_scope() -> Iterator[Usage]:
    usage = Usage()
    token = _current.set(usage)
    try:
        yield usage
    finally:
        _current.reset(token)


def record(prompt: int | None, completion: int | None) -> None:
    """Add one model call to the active scope. A value that is not an integer marks the totals as unknown."""
    usage = _current.get()
    if usage is None:
        return
    usage.calls += 1
    if type(prompt) is int and type(completion) is int:    # `bool` is an `int` subclass, not a count
        usage.prompt_tokens += prompt
        usage.completion_tokens += completion
    else:
        usage.unknown = True
