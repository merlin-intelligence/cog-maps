"""Small thread-safe TTL cache for backend reads, independent of any web framework.

Replaces ``st.cache_data``: results are cached per argument tuple for ``ttl``
seconds, at most ``max_entries`` of them, and each call returns a deep copy so
a caller mutating the result can't corrupt what other callers get (the same
guarantee ``st.cache_data`` gives by pickling).
"""
from __future__ import annotations

import copy
import functools
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Generic, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


class TTLCachedFunction(Generic[P, R]):
    """A function wrapped by :func:`ttl_cache`; call it like the original, ``clear()`` to empty it."""

    def __init__(
        self, func: Callable[P, R], ttl: float | None, max_entries: int | None, copy_result: bool
    ) -> None:
        self._func = func
        self._ttl = ttl
        self._max_entries = max_entries
        self._copy = copy_result
        self._entries: OrderedDict[tuple, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        functools.update_wrapper(self, func)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        key = (args, tuple(sorted(kwargs.items())))
        now = time.monotonic()
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None and (self._ttl is None or now - hit[0] < self._ttl):
                self._entries.move_to_end(key)
                return self._out(hit[1])
        # Computed outside the lock: a slow backend call must not block every
        # other key. Two concurrent misses on the same key may both compute,
        # which is harmless for these idempotent reads.
        value = self._func(*args, **kwargs)
        with self._lock:
            self._entries[key] = (time.monotonic(), value)
            self._entries.move_to_end(key)
            if self._max_entries is not None:
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
        return self._out(value)

    def _out(self, value: Any) -> Any:
        return copy.deepcopy(value) if self._copy else value

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def ttl_cache(
    ttl: float | None = None, max_entries: int | None = None, *, copy_result: bool = True
) -> Callable[[Callable[P, R]], TTLCachedFunction[P, R]]:
    """Cache a function's results per arguments (which must be hashable).

    ``ttl=None`` keeps entries until evicted by ``max_entries`` or ``clear()``.
    """

    def decorator(func: Callable[P, R]) -> TTLCachedFunction[P, R]:
        return TTLCachedFunction(func, ttl, max_entries, copy_result)

    return decorator
