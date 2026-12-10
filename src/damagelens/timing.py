"""Tiny timing helpers: every public member function logs its wall time (logger ``damagelens.timing``)."""
from __future__ import annotations

import functools
import logging
import time
from contextlib import contextmanager
from typing import Callable, Iterator, TypeVar

log = logging.getLogger("damagelens.timing")
F = TypeVar("F", bound=Callable)


def ms_since(t0: float) -> int:
    """Milliseconds elapsed since ``t0`` (a ``time.perf_counter()`` value)."""
    return int(round((time.perf_counter() - t0) * 1000))


@contextmanager
def timed(name: str, sink: dict[str, int] | None = None) -> Iterator[None]:
    """Context manager: logs ``name`` duration; if ``sink`` is given, stores ms in ``sink[name]``."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        ms = ms_since(t0)
        if sink is not None:
            sink[name] = ms
        log.debug("%s %d ms", name, ms)


def log_time(fn: F) -> F:
    """Decorator: log the wall time of every call of ``fn`` at DEBUG level."""
    name = f"{fn.__module__.removeprefix('damagelens.')}.{fn.__qualname__}"

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            log.debug("%s %.1f ms", name, (time.perf_counter() - t0) * 1000)

    return wrapper  # type: ignore[return-value]
