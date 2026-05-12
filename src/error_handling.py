"""
=============================================================================
error_handling.py â€” Reusable Error-Handling Primitives
=============================================================================

ROLE IN THE SYSTEM:
    This module provides production-grade error-handling building blocks
    used throughout the agent. These are the "resilience primitives"
    that make the system robust against transient failures, overloads,
    and runaway operations.

    Four primitives are provided:
    1. CircuitBreaker: Prevents cascading failures by "opening" after
       repeated failures, then "half-opening" to test recovery.
    2. RateLimiter: Token-bucket rate limiter to prevent API abuse.
    3. retry_async: Exponential backoff retry for transient failures.
    4. with_timeout: Hard timeout wrapper for any async operation.
    5. SafeExecutionContext: Collects partial results when some steps fail.

INTERACTIONS WITH OTHER MODULES:
    - model_router.py: Uses CircuitBreaker per provider (OpenRouter, Gemini).
                      Uses retry_async for API call retries.
    - agentic_loop.py: Uses with_timeout for tool execution timeouts.
    - model_router.py: Uses RateLimiter to respect API rate limits.

LEARNING NOTES:
    These patterns are universal in distributed systems:
    - Circuit Breaker: Netflix Hystrix popularized this pattern.
    - Token Bucket: Used by every API rate limiter (Stripe, GitHub, etc.).
    - Exponential Backoff: The standard retry strategy for cloud APIs.
    - Timeout: Every async operation should have a hard timeout.
=============================================================================
"""



from __future__ import annotations

import asyncio
import functools
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, TypeVar

# TypeVar for generic function typing â€” allows the retry wrapper to
# preserve the return type of the wrapped function.
T = TypeVar("T")


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------
# The Circuit Breaker pattern prevents a system from repeatedly trying
# an operation that's likely to fail. It has three states:
#
#   CLOSED (normal): Requests pass through. Failures are counted.
#       â†“ (failures >= threshold)
#   OPEN (broken): All requests are immediately rejected.
#       â†“ (after recovery_timeout)
#   HALF_OPEN (testing): One request is allowed through to test recovery.
#       â†“ (success) â†’ CLOSED
#       â†“ (failure) â†’ OPEN
#
# WHY THIS MATTERS:
#   Without a circuit breaker, if OpenRouter is down, the agent would
#   wait for timeouts on EVERY request â€” wasting time and resources.
#   With a circuit breaker, it fails fast and tries Gemini instead.

class CircuitState(str, Enum):
    """The three states of a circuit breaker."""
    CLOSED = "closed"      # Normal operation â€” requests pass through
    OPEN = "open"          # Tripped â€” all requests rejected immediately
    HALF_OPEN = "half_open"  # Testing â€” one request allowed to check recovery


@dataclass
class CircuitBreaker:
    """
    Trip after *failure_threshold* consecutive failures; stay open for *recovery_timeout* seconds.

    USAGE:
        breaker = CircuitBreaker(failure_threshold=5, recovery_timeout=30.0)

        try:
            breaker.ensure_closed()  # Raises if circuit is OPEN
            result = await call_api()
            breaker.record_success()  # Reset failure count
        except Exception as e:
            breaker.record_failure(e)  # Increment failure count

    PARAMETERS:
        failure_threshold: How many consecutive failures before opening.
            Higher values = more tolerant of transient errors.
            Lower values = faster detection of real outages.
        recovery_timeout: How long to stay open before trying again.
            Should be long enough for the downstream to recover,
            but short enough to resume quickly.

    THREAD SAFETY:
        This implementation is NOT thread-safe. It's designed for the
        single-threaded async model used in this agent. For multi-threaded
        use, add threading.Lock around state mutations.
    """

    failure_threshold: int = 5
    recovery_timeout: float = 30.0

    # Private state fields (init=False means they're not constructor params).
    # field() with default_factory creates fresh instances per CircuitBreaker.
    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0.0, init=False)
    _last_error: Exception | None = field(default=None, init=False)

    @property
    def state(self) -> CircuitState:
        """
        Get the current state, with automatic OPEN â†’ HALF_OPEN transition.

        LEARNING NOTE:
            The state transition from OPEN to HALF_OPEN happens lazily â€”
            it's checked on every access, not by a timer. This avoids
            the need for background threads or asyncio tasks.
        """
        if self._state == CircuitState.OPEN and (time.monotonic() - self._last_failure_time) >= self.recovery_timeout:
            self._state = CircuitState.HALF_OPEN
        return self._state

    def record_success(self) -> None:
        """
        Record a successful call â€” resets the circuit to CLOSED.

        Called after a successful API response. Resets all failure tracking.
        """
        self._failure_count = 0
        self._state = CircuitState.CLOSED
        self._last_error = None

    def record_failure(self, error: Exception) -> None:
        """
        Record a failed call â€” may trip the circuit to OPEN.

        Args:
            error: The exception that caused the failure (stored for diagnostics).
        """
        self._failure_count += 1
        self._last_failure_time = time.monotonic()
        self._last_error = error
        if self._failure_count >= self.failure_threshold:
            self._state = CircuitState.OPEN

    def ensure_closed(self) -> None:
        """
        Check that the circuit is not OPEN. Raises if it is.

        Call this BEFORE attempting an operation. If the circuit is OPEN,
        it raises CircuitOpenError immediately instead of trying the call.

        Raises:
            CircuitOpenError: If the circuit is OPEN (too many recent failures).
        """
        current = self.state
        if current == CircuitState.OPEN:
            raise CircuitOpenError(
                f"Circuit breaker is OPEN after {self._failure_count} failures. "
                f"Last error: {self._last_error!r}. "
                f"Will retry in {self.recovery_timeout - (time.monotonic() - self._last_failure_time):.1f}s."
            )


class CircuitOpenError(RuntimeError):
    """Raised when a call is attempted while the circuit breaker is open."""
    pass


# ---------------------------------------------------------------------------
# Rate Limiter (token-bucket)
# ---------------------------------------------------------------------------
# The token bucket algorithm:
#   1. A "bucket" holds up to `max_calls` tokens.
#   2. Each call consumes one token.
#   3. Tokens are replenished over time (one per `period/max_calls` seconds).
#   4. If no tokens are available, the caller waits.
#
# This produces a smooth rate limit: up to `max_calls` burst, then
# steady `max_calls/period` calls per second.
#
# WHY TOKEN BUCKET OVER FIXED WINDOW?
#   Fixed window (N calls per second) causes burst-at-boundary problems:
#   100 calls at t=0.99 and 100 calls at t=1.01 = 200 calls in 0.02s.
#   Token bucket smooths this out.

@dataclass
class RateLimiter:
    """
    Simple async token-bucket rate limiter.

    USAGE:
        limiter = RateLimiter(max_calls=10, period=1.0)  # 10 calls/sec
        await limiter.acquire()  # Wait if necessary
        result = await api_call()

    PARAMETERS:
        max_calls: Maximum number of calls allowed in the time window.
        period: The time window in seconds.
    """

    max_calls: int = 10
    period: float = 1.0

    # deque of timestamps of recent calls. We use deque for O(1) popleft.
    _timestamps: deque = field(default_factory=deque, init=False)

    async def acquire(self) -> None:
        """
        Wait until a token is available, then consume one.

        ALGORITHM:
            1. Remove expired timestamps (older than `period`).
            2. If bucket is full, calculate wait time and sleep.
            3. Record current timestamp as a consumed token.
        """
        now = time.monotonic()
        # Remove timestamps outside the current window.
        while self._timestamps and (now - self._timestamps[0]) >= self.period:
            self._timestamps.popleft()
        # If at capacity, wait until the oldest token expires.
        if len(self._timestamps) >= self.max_calls:
            sleep_time = self.period - (now - self._timestamps[0])
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
        # Consume a token.
        self._timestamps.append(time.monotonic())


# ---------------------------------------------------------------------------
# Retry with exponential backoff
# ---------------------------------------------------------------------------
# Exponential backoff is THE standard retry strategy for cloud APIs.
# The delay between retries doubles each time:
#   Attempt 1: wait 1s
#   Attempt 2: wait 2s
#   Attempt 3: wait 4s
#   ...
#
# This gives the downstream service time to recover while still
# making progress. Adding jitter (random variation) would be even
# better to prevent "thundering herd" when many clients retry
# simultaneously.

async def retry_async(
    fn: Callable[..., Any],
    *args: Any,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
    **kwargs: Any,
) -> Any:
    """
    Call *fn* up to *max_attempts* times with exponential backoff.

    USAGE:
        result = await retry_async(
            api_call,
            url="https://api.example.com",
            max_attempts=3,
            base_delay=1.0,
            retryable_exceptions=(httpx.HTTPStatusError,),
        )

    Args:
        fn: The async function to call.
        *args: Positional arguments to pass to fn.
        max_attempts: Maximum number of attempts (including the first).
        base_delay: Initial delay in seconds (doubled each retry).
        max_delay: Maximum delay cap (prevents absurdly long waits).
        retryable_exceptions: Only retry on these exception types.
            Default retries on ANY exception. For production, specify
            only transient errors (e.g., 5xx status codes, timeouts).
        **kwargs: Keyword arguments to pass to fn.

    Returns:
        The return value of fn on success.

    Raises:
        The last exception if all attempts fail.

    ALGORITHM:
        For attempt in 1..max_attempts:
            try: return fn()
            except: if last attempt, raise; else sleep(base_delay * 2^(attempt-1))
    """
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn(*args, **kwargs)
        except retryable_exceptions as exc:
            last_exc = exc
            if attempt == max_attempts:
                break
            # Exponential backoff: base_delay * 2^(attempt-1), capped at max_delay.
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            await asyncio.sleep(delay)
    # type: ignore because we know last_exc is set (we entered the loop at least once).
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Timeout wrapper
# ---------------------------------------------------------------------------

async def with_timeout(coro: Any, timeout: float, label: str = "operation") -> Any:
    """
    Wrap an awaitable with a hard timeout and a human-readable error message.

    USAGE:
        try:
            result = await with_timeout(slow_operation(), timeout=30.0, label="page load")
        except TimeoutError as e:
            print(e)  # "page load timed out after 30.0s"

    Args:
        coro: The awaitable (coroutine, Task, or Future) to wrap.
        timeout: Maximum seconds to wait.
        label: Human-readable name for the operation (for error messages).

    Returns:
        The result of the awaitable if it completes in time.

    Raises:
        TimeoutError: If the operation doesn't complete within `timeout` seconds.

    WHY A LABEL?
        Generic "timed out" errors are unhelpful. "page load timed out
        after 30.0s" tells you exactly what failed and where to look.
    """
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        # Convert asyncio.TimeoutError to built-in TimeoutError for cleaner
        # exception handling upstream. The `from None` suppresses the
        # original asyncio exception from the traceback.
        raise TimeoutError(f"{label} timed out after {timeout:.1f}s") from None


# ---------------------------------------------------------------------------
# Safe execution context
# ---------------------------------------------------------------------------

class SafeExecutionContext:
    """
    Collects partial results and errors when running a sequence of async steps.

    USE CASE:
        When executing a list of steps where some may fail, you often want
        to continue with the rest rather than aborting entirely. This class
        tracks which steps succeeded and which failed, providing a summary.

    USAGE:
        ctx = SafeExecutionContext()
        await ctx.run_step("fetch_page", fetch_page, url)
        await ctx.run_step("parse_data", parse_data, html)
        print(ctx.summary)  # {"total_steps": 2, "succeeded": 1, "failed": 1, ...}

    DESIGN:
        This is the "partial failure" pattern â€” common in batch processing,
        ETL pipelines, and multi-step agent tasks. Instead of all-or-nothing,
        you get a nuanced result that shows what worked and what didn't.
    """

    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []

    async def run_step(self, name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """
        Execute a named step, capturing its result or error.

        Args:
            name: Human-readable step name (for the summary).
            fn: The async function to call.
            *args, **kwargs: Arguments to pass to fn.

        Returns:
            The result of fn on success, or None on failure.
        """
        try:
            result = await fn(*args, **kwargs)
            self.results.append({"step": name, "status": "ok", "result": result})
            return result
        except Exception as exc:
            self.errors.append({"step": name, "status": "error", "error": str(exc), "type": type(exc).__name__})
            return None

    @property
    def summary(self) -> dict[str, Any]:
        """
        Get a summary of all step outcomes.

        Returns:
            Dict with total_steps, succeeded, failed, and error details.
        """
        return {
            "total_steps": len(self.results) + len(self.errors),
            "succeeded": len(self.results),
            "failed": len(self.errors),
            "errors": self.errors,
        }


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Circuit Breaker: Prevents cascading failures by failing fast when
#      a downstream service is down. Three states: CLOSED â†’ OPEN â†’ HALF_OPEN.
#   2. Token Bucket Rate Limiter: Smooth rate limiting that allows bursts
#      while enforcing average throughput.
#   3. Exponential Backoff: Standard retry strategy â€” delays double each
#      retry, capped at max_delay.
#   4. Timeout Wrapper: Every async operation should have a hard timeout.
#   5. Safe Execution Context: Collects partial results for batch operations.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   - model_router.py wraps each LLM provider with a CircuitBreaker.
#   - model_router.py uses retry_async for API call resilience.
#   - agentic_loop.py uses with_timeout for tool execution.
#   These primitives compose to create robust, self-healing behavior.
#
# PRODUCTION PATTERNS TO NOTICE:
#   - Separation of concerns: each primitive does ONE thing well.
#   - Composability: primitives can be combined (retry + timeout + circuit breaker).
#   - Defensive defaults: retry ALL exceptions, 3 attempts, 1s base delay.
#   - Human-readable errors: labels in timeouts, context in circuit breaker.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add jitter to exponential backoff (prevents thundering herd).
#   - Add metrics hooks (on_retry, on_circuit_open) for observability.
#   - Consider tenacity library for more sophisticated retry policies.
#   - Add per-circuit-breaker metrics (open count, mean time to recovery).
# =============================================================================

