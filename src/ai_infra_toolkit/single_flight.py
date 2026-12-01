"""Thread-safe & asyncio-compatible Single-Flight Request Coalescer.

Deduplicates N concurrent identical LLM or heavy compute requests into exactly 1 upstream
execution while broadcasting the resulting value (or exception) to all waiting callers.
Never caches failed executions, always cleans up active flight state inside `finally:`,
and prevents a single cancelled async waiter from aborting the shared upstream call.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Generic, TypeVar

T = TypeVar("T")


def make_flight_key(*parts: Any, namespace: str = "default") -> str:
    """Build a deterministic SHA-256 flight key from JSON-serializable prompt/request parts."""
    canonical = json.dumps(
        {"ns": namespace, "parts": parts},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


@dataclass(frozen=True)
class FlightResult(Generic[T]):
    """Execution result paired with single-flight coalescing metadata."""

    value: T
    coalesced: bool
    from_cache: bool
    latency_ms: float


@dataclass(frozen=True)
class SingleFlightTelemetry:
    """Point-in-time telemetry snapshot for request coalescing efficiency."""

    total_requests: int
    upstream_executions: int
    coalesced_waiters: int
    cache_hits: int
    errors: int
    dedup_savings_ratio: float
    upstream_latency_ms: float
    estimated_saved_latency_ms: float


class _SyncFlight(Generic[T]):
    __slots__ = ("done", "has_value", "value", "error", "upstream_ms")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.has_value = False
        self.value: T | None = None
        self.error: BaseException | None = None
        self.upstream_ms: float = 0.0


class SingleFlight:
    """Thread-safe single-flight request coalescer with optional TTL result cache."""

    def __init__(
        self,
        *,
        cache_ttl_s: float = 0.0,
        wait_timeout_s: float | None = None,
    ) -> None:
        if cache_ttl_s < 0:
            raise ValueError("cache_ttl_s must be non-negative.")
        if wait_timeout_s is not None and wait_timeout_s <= 0:
            raise ValueError("wait_timeout_s must be positive when provided.")
        self._cache_ttl_s = float(cache_ttl_s)
        self._wait_timeout_s = wait_timeout_s
        self._lock = threading.Lock()
        self._flights: dict[str, _SyncFlight[Any]] = {}
        self._cache: dict[str, tuple[float, Any, float]] = {}

        # Telemetry counters (protected by self._lock)
        self._total_requests = 0
        self._upstream_executions = 0
        self._coalesced_waiters = 0
        self._cache_hits = 0
        self._errors = 0
        self._upstream_latency_ms = 0.0
        self._saved_latency_ms = 0.0

    def active_flight_count(self) -> int:
        with self._lock:
            return len(self._flights)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def telemetry(self) -> SingleFlightTelemetry:
        with self._lock:
            total = self._total_requests
            saved_calls = self._coalesced_waiters + self._cache_hits
            ratio = round(saved_calls / total, 4) if total > 0 else 0.0
            return SingleFlightTelemetry(
                total_requests=total,
                upstream_executions=self._upstream_executions,
                coalesced_waiters=self._coalesced_waiters,
                cache_hits=self._cache_hits,
                errors=self._errors,
                dedup_savings_ratio=ratio,
                upstream_latency_ms=round(self._upstream_latency_ms, 3),
                estimated_saved_latency_ms=round(self._saved_latency_ms, 3),
            )

    def do(self, key: str, fn: Callable[[], T]) -> T:
        """Execute `fn` under single-flight deduplication and return the value directly."""
        return self.do_with_meta(key, fn).value

    def do_with_meta(self, key: str, fn: Callable[[], T]) -> FlightResult[T]:
        """Execute `fn` under single-flight deduplication and return value + telemetry metadata."""
        t0 = time.perf_counter()
        with self._lock:
            self._total_requests += 1
            if self._cache_ttl_s > 0:
                cached = self._cache.get(key)
                if cached is not None:
                    expires_at, cached_val, cached_ms = cached
                    if time.monotonic() < expires_at:
                        self._cache_hits += 1
                        self._saved_latency_ms += cached_ms
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        return FlightResult(
                            value=cached_val,
                            coalesced=False,
                            from_cache=True,
                            latency_ms=round(elapsed_ms, 3),
                        )
                    self._cache.pop(key, None)

            existing = self._flights.get(key)
            if existing is not None:
                flight: _SyncFlight[T] = existing
                is_owner = False
                self._coalesced_waiters += 1
            else:
                flight = _SyncFlight()
                self._flights[key] = flight
                is_owner = True
                self._upstream_executions += 1

        if not is_owner:
            finished = flight.done.wait(timeout=self._wait_timeout_s)
            if not finished:
                raise TimeoutError(f"Single-flight waiter timed out for key {key!r}")
            with self._lock:
                self._saved_latency_ms += flight.upstream_ms
            if flight.error is not None:
                raise flight.error
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return FlightResult(
                value=flight.value,  # type: ignore[arg-type]
                coalesced=True,
                from_cache=False,
                latency_ms=round(elapsed_ms, 3),
            )

        # Owner path: execute upstream work outside self._lock
        try:
            result = fn()
            upstream_ms = (time.perf_counter() - t0) * 1000.0
            flight.value = result
            flight.has_value = True
            flight.upstream_ms = upstream_ms
            with self._lock:
                self._upstream_latency_ms += upstream_ms
                if self._cache_ttl_s > 0:
                    self._cache[key] = (
                        time.monotonic() + self._cache_ttl_s,
                        result,
                        upstream_ms,
                    )
            return FlightResult(
                value=result,
                coalesced=False,
                from_cache=False,
                latency_ms=round(upstream_ms, 3),
            )
        except BaseException as exc:
            upstream_ms = (time.perf_counter() - t0) * 1000.0
            flight.error = exc
            flight.upstream_ms = upstream_ms
            with self._lock:
                self._errors += 1
                self._upstream_latency_ms += upstream_ms
            raise
        finally:
            with self._lock:
                if self._flights.get(key) is flight:
                    self._flights.pop(key, None)
            flight.done.set()


class _AsyncFlight(Generic[T]):
    __slots__ = ("future", "upstream_ms")

    def __init__(self, future: asyncio.Future[T]) -> None:
        self.future = future
        self.upstream_ms: float = 0.0


class AsyncSingleFlight:
    """`asyncio`-native single-flight request coalescer with shielded waiter cancellation."""

    def __init__(
        self,
        *,
        cache_ttl_s: float = 0.0,
        wait_timeout_s: float | None = None,
    ) -> None:
        if cache_ttl_s < 0:
            raise ValueError("cache_ttl_s must be non-negative.")
        if wait_timeout_s is not None and wait_timeout_s <= 0:
            raise ValueError("wait_timeout_s must be positive when provided.")
        self._cache_ttl_s = float(cache_ttl_s)
        self._wait_timeout_s = wait_timeout_s
        self._flights: dict[str, _AsyncFlight[Any]] = {}
        self._cache: dict[str, tuple[float, Any, float]] = {}

        self._total_requests = 0
        self._upstream_executions = 0
        self._coalesced_waiters = 0
        self._cache_hits = 0
        self._errors = 0
        self._upstream_latency_ms = 0.0
        self._saved_latency_ms = 0.0

    def active_flight_count(self) -> int:
        return len(self._flights)

    def clear_cache(self) -> None:
        self._cache.clear()

    def telemetry(self) -> SingleFlightTelemetry:
        total = self._total_requests
        saved_calls = self._coalesced_waiters + self._cache_hits
        ratio = round(saved_calls / total, 4) if total > 0 else 0.0
        return SingleFlightTelemetry(
            total_requests=total,
            upstream_executions=self._upstream_executions,
            coalesced_waiters=self._coalesced_waiters,
            cache_hits=self._cache_hits,
            errors=self._errors,
            dedup_savings_ratio=ratio,
            upstream_latency_ms=round(self._upstream_latency_ms, 3),
            estimated_saved_latency_ms=round(self._saved_latency_ms, 3),
        )

    async def do(self, key: str, coro_fn: Callable[[], Awaitable[T]]) -> T:
        return (await self.do_with_meta(key, coro_fn)).value

    async def do_with_meta(self, key: str, coro_fn: Callable[[], Awaitable[T]]) -> FlightResult[T]:
        t0 = time.perf_counter()
        self._total_requests += 1

        if self._cache_ttl_s > 0:
            cached = self._cache.get(key)
            if cached is not None:
                expires_at, cached_val, cached_ms = cached
                if time.monotonic() < expires_at:
                    self._cache_hits += 1
                    self._saved_latency_ms += cached_ms
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return FlightResult(
                        value=cached_val,
                        coalesced=False,
                        from_cache=True,
                        latency_ms=round(elapsed_ms, 3),
                    )
                self._cache.pop(key, None)

        existing = self._flights.get(key)
        if existing is not None:
            self._coalesced_waiters += 1
            # Shield the shared future so one waiter cancelling never aborts the owner.
            shielded = asyncio.shield(existing.future)
            if self._wait_timeout_s is not None:
                val: T = await asyncio.wait_for(shielded, timeout=self._wait_timeout_s)
            else:
                val = await shielded
            self._saved_latency_ms += existing.upstream_ms
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return FlightResult(
                value=val,
                coalesced=True,
                from_cache=False,
                latency_ms=round(elapsed_ms, 3),
            )

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[T] = loop.create_future()
        flight = _AsyncFlight(fut)
        self._flights[key] = flight
        self._upstream_executions += 1

        try:
            result = await coro_fn()
            upstream_ms = (time.perf_counter() - t0) * 1000.0
            flight.upstream_ms = upstream_ms
            self._upstream_latency_ms += upstream_ms
            if self._cache_ttl_s > 0:
                self._cache[key] = (time.monotonic() + self._cache_ttl_s, result, upstream_ms)
            if not fut.done():
                fut.set_result(result)
            return FlightResult(
                value=result,
                coalesced=False,
                from_cache=False,
                latency_ms=round(upstream_ms, 3),
            )
        except BaseException as exc:
            upstream_ms = (time.perf_counter() - t0) * 1000.0
            flight.upstream_ms = upstream_ms
            self._errors += 1
            self._upstream_latency_ms += upstream_ms
            if not fut.done():
                fut.set_exception(exc)
                # Mark exception observed when there are 0 waiters to avoid spurious loop warnings.
                fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
            raise
        finally:
            if self._flights.get(key) is flight:
                self._flights.pop(key, None)
