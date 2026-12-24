"""
Rate limiting for tool execution.

Provides rate limiting capabilities to prevent abuse and manage resource consumption.

One limiter may be driven from several event loops on several threads (a
fetcher built at import time and used from a worker's own loop, say), so its
counters are guarded by a ``threading.Lock``. Nothing awaits while holding it.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any

from dotfetch.schema.config import RateLimitConfig


class RateLimitExceeded(Exception):  # noqa: N818 - public API name, stable across releases
    """Raised when rate limit is exceeded."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class RateLimiter:
    """
    Rate limiter for tool execution.

    Supports multiple strategies:
    - Sliding window: Track calls in a time window
    - Token bucket: Refill tokens at a rate
    - Fixed window: Fixed time buckets
    """

    def __init__(self, config: RateLimitConfig | None = None) -> None:
        """
        Initialize the rate limiter.

        Args:
            config: Rate limiting configuration
        """
        self._config = config or RateLimitConfig()

        # Sliding window: deque of timestamps per key
        self._call_history: dict[str, deque[float]] = defaultdict(lambda: deque())

        # Token bucket: tokens and last refill time per key. A fresh bucket
        # starts *full*, i.e. at ``burst_size`` when one is configured: seeding
        # it with the per-minute rate capped the first burst below the
        # configured capacity (and ``reset`` re-created the same short bucket).
        self._tokens: dict[str, float] = defaultdict(self._bucket_capacity)
        self._last_refill: dict[str, float] = defaultdict(time.monotonic)

        # Fixed window: call count and window start per key
        self._window_calls: dict[str, int] = defaultdict(int)
        self._window_start: dict[str, float] = defaultdict(time.monotonic)

        # Concurrent execution tracking
        self._concurrent: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def _get_key(self, tool_name: str, namespace: str = "default") -> str:
        """Get rate limit key based on configuration."""
        if self._config.per_namespace:
            return namespace
        elif self._config.per_tool:
            return f"{namespace}.{tool_name}"
        else:
            return "global"

    def _bucket_capacity(self) -> float:
        """Token-bucket capacity: ``burst_size`` when set, else the per-minute rate.

        The one definition of "a full bucket", shared by the initial fill, the
        refill ceiling and :meth:`reset` so they cannot disagree again.
        """
        # ``is None``, not falsiness: ``or`` silently promoted any falsy
        # burst to the per-minute rate. ``0`` itself is now rejected by the
        # schema — a zero-capacity bucket clamps every refill to ``min(0, ...)``
        # and so can never accumulate the token a call needs, blocking the key
        # permanently instead of limiting it.
        if self._config.burst_size is None:
            return float(self._config.max_calls_per_minute)
        return float(self._config.burst_size)

    def _record_call(self, key: str, now: float) -> None:
        """Log an admitted call for :meth:`get_stats`, keeping one hour of history.

        The sliding-window strategy keeps this history as its own state, but
        the token-bucket and fixed-window strategies keep theirs elsewhere and
        recorded nothing here, so their ``calls_last_minute`` /
        ``calls_last_hour`` stats were always 0. Pruned on write so a strategy
        with no hourly cap cannot grow it without bound.
        """
        history = self._call_history[key]
        hour_ago = now - 3600
        while history and history[0] < hour_ago:
            history.popleft()
        history.append(now)

    async def acquire(
        self,
        tool_name: str,
        namespace: str = "default",
    ) -> None:
        """
        Acquire permission to execute a tool.

        Args:
            tool_name: Tool name
            namespace: Tool namespace

        Raises:
            RateLimitExceeded: If rate limit is exceeded
        """
        if not self._config.enabled:
            return

        key = self._get_key(tool_name, namespace)

        # One critical section covering check -> strategy -> increment, so that
        # no other call is admitted between the check and the count.
        with self._lock:
            # Check concurrent limit
            if self._concurrent[key] >= self._config.max_concurrent:
                raise RateLimitExceeded(
                    f"Concurrent execution limit ({self._config.max_concurrent}) exceeded for {key}",
                    retry_after=1.0,
                )

            # Check rate limit based on strategy. A raise here propagates
            # without incrementing the concurrency counter, as before.
            if self._config.strategy == "sliding_window":
                self._sliding_window_check(key)
            elif self._config.strategy == "token_bucket":
                self._token_bucket_check(key)
            elif self._config.strategy == "fixed_window":
                self._fixed_window_check(key)

            # Increment concurrent counter
            self._concurrent[key] += 1

    def would_exceed(self, tool_name: str, namespace: str = "default") -> str | None:
        """Whether an acquire would be refused right now, changing nothing.

        Read-only by construction — it records no call, consumes no token and
        prunes no history — so it can run *before* the work admission control
        is meant to protect. ``acquire`` remains the authority; this only
        short-circuits a call that is already over quota.

        Returns the reason, or ``None`` when the call would be admitted.
        """
        if not self._config.enabled:
            return None
        with self._lock:
            return self._refusal(self._get_key(tool_name, namespace))

    def _refusal(self, key: str) -> str | None:
        """Why an acquire of ``key`` would be refused now. Caller holds the lock."""
        if self._concurrent[key] >= self._config.max_concurrent:
            return (
                f"Concurrent execution limit ({self._config.max_concurrent}) exceeded for {key}"
            )

        if self._config.strategy == "sliding_window":
            history = self._call_history[key]
            now = time.monotonic()
            hour_ago = now - 3600
            minute_ago = now - 60
            # Counted rather than pruned: pruning is a mutation, and this must
            # leave the limiter exactly as it found it.
            in_hour = sum(1 for stamp in history if stamp >= hour_ago)
            if in_hour >= self._config.max_calls_per_hour:
                return (
                    f"Rate limit exceeded: {in_hour}/"
                    f"{self._config.max_calls_per_hour} calls per hour"
                )
            in_minute = sum(1 for stamp in history if stamp >= minute_ago)
            if in_minute >= self._config.max_calls_per_minute:
                return (
                    f"Rate limit exceeded: {in_minute}/"
                    f"{self._config.max_calls_per_minute} calls per minute"
                )
            return None

        if self._config.strategy == "token_bucket":
            now = time.monotonic()
            refill_rate = self._config.max_calls_per_minute / 60
            max_tokens = self._bucket_capacity()
            # The refill is *computed*, not stored: writing ``_tokens`` and
            # ``_last_refill`` here would make a peek indistinguishable from
            # an acquire for the next caller.
            available = min(
                max_tokens,
                self._tokens[key] + (now - self._last_refill[key]) * refill_rate,
            )
            if available < 1:
                return (
                    f"Rate limit exceeded: no tokens available "
                    f"(refills at {refill_rate:.2f}/s)"
                )
            return None

        if self._config.strategy == "fixed_window":
            now = time.monotonic()
            if now - self._window_start[key] >= 60:
                return None  # the window is due to reset, so nothing is spent
            if self._window_calls[key] >= self._config.max_calls_per_minute:
                return (
                    f"Rate limit exceeded: {self._window_calls[key]}/"
                    f"{self._config.max_calls_per_minute} calls in window"
                )
        return None

    async def release(
        self,
        tool_name: str,
        namespace: str = "default",
    ) -> None:
        """
        Release a tool execution slot.

        Args:
            tool_name: Tool name
            namespace: Tool namespace
        """
        if not self._config.enabled:
            return

        key = self._get_key(tool_name, namespace)

        # Decrement concurrent counter
        with self._lock:
            self._concurrent[key] = max(0, self._concurrent[key] - 1)

    def _sliding_window_check(self, key: str) -> None:
        """Check sliding window rate limit."""
        now = time.monotonic()
        history = self._call_history[key]

        # Clean entries older than 1 hour (the max window we care about)
        hour_ago = now - 3600
        while history and history[0] < hour_ago:
            history.popleft()

        # Check hour limit first (uses full history)
        if len(history) >= self._config.max_calls_per_hour:
            retry_after = 3600 - (now - history[0])
            raise RateLimitExceeded(
                f"Rate limit exceeded: {len(history)}/{self._config.max_calls_per_hour} calls per hour",
                retry_after=retry_after,
            )

        # Check minute limit (count only entries within the last 60 seconds)
        minute_ago = now - 60

        # ⚡ Bolt: Iterate in reverse and break early instead of using generator over entire history
        recent_count = 0
        for t in reversed(history):
            if t >= minute_ago:
                recent_count += 1
            else:
                break

        if recent_count >= self._config.max_calls_per_minute:
            # Find the oldest entry within the minute window for retry_after
            for t in history:
                if t >= minute_ago:
                    retry_after = 60 - (now - t)
                    break
            else:
                retry_after = 1.0
            raise RateLimitExceeded(
                f"Rate limit exceeded: {recent_count}/{self._config.max_calls_per_minute} calls per minute",
                retry_after=retry_after,
            )

        # Record this call
        history.append(now)

    def _token_bucket_check(self, key: str) -> None:
        """Check token bucket rate limit."""
        now = time.monotonic()

        # Refill tokens based on elapsed time
        elapsed = now - self._last_refill[key]
        refill_rate = self._config.max_calls_per_minute / 60  # tokens per second
        new_tokens = elapsed * refill_rate
        max_tokens = self._bucket_capacity()

        self._tokens[key] = min(max_tokens, self._tokens[key] + new_tokens)
        self._last_refill[key] = now

        # Check if we have tokens
        if self._tokens[key] < 1:
            # Seconds until a whole token has accrued. A bucket that never
            # refills (``max_calls_per_minute=0``) has no retry time at all:
            # the former ``1 / refill_rate`` divided by zero there, and
            # over-estimated the wait once part of a token had accrued.
            retry_after = (1 - self._tokens[key]) / refill_rate if refill_rate > 0 else None
            raise RateLimitExceeded(
                f"Rate limit exceeded: no tokens available (refills at {refill_rate:.2f}/s)",
                retry_after=retry_after,
            )

        # Consume a token
        self._tokens[key] -= 1
        self._record_call(key, now)

    def _fixed_window_check(self, key: str) -> None:
        """Check fixed window rate limit."""
        now = time.monotonic()

        # Check if we need to reset the window (every minute)
        if now - self._window_start[key] >= 60:
            self._window_calls[key] = 0
            self._window_start[key] = now

        # Check limit
        if self._window_calls[key] >= self._config.max_calls_per_minute:
            window_end = self._window_start[key] + 60
            retry_after = window_end - now
            raise RateLimitExceeded(
                f"Rate limit exceeded: {self._window_calls[key]}/{self._config.max_calls_per_minute} calls in window",
                retry_after=retry_after,
            )

        # Increment counter
        self._window_calls[key] += 1
        self._record_call(key, now)

    def get_stats(self, tool_name: str | None = None, namespace: str = "default") -> dict[str, Any]:
        """
        Get rate limiting statistics.

        Args:
            tool_name: Optional tool name to get stats for
            namespace: Tool namespace

        Returns:
            Dictionary of statistics
        """
        with self._lock:
            return self._stats(tool_name, namespace)

    def _stats(self, tool_name: str | None, namespace: str) -> dict[str, Any]:
        """The body of :meth:`get_stats`. Caller holds the lock."""
        if tool_name:
            key = self._get_key(tool_name, namespace)

            # One reverse pass for both windows. History is ordered
            # oldest-first, so the first entry older than the hour ends it.
            #
            # ``calls_last_hour`` used to be the raw length of the deque, which
            # is only pruned when a call is *admitted*: a key that went quiet
            # kept reporting the calls it made hours ago, while
            # ``calls_last_minute`` — measured against the clock — correctly
            # read 0. The two stats disagreed for as long as the key stayed
            # idle.
            now = time.monotonic()
            minute_ago, hour_ago = now - 60, now - 3600
            calls_last_minute = calls_last_hour = 0
            for call_time in reversed(self._call_history.get(key, ())):
                if call_time < hour_ago:
                    break
                calls_last_hour += 1
                if call_time >= minute_ago:
                    calls_last_minute += 1

            return {
                "key": key,
                "concurrent": self._concurrent.get(key, 0),
                "calls_last_minute": calls_last_minute,
                "calls_last_hour": calls_last_hour,
                # ``.get`` bypasses the defaultdict factory, so a bucket never
                # drawn on reports its full capacity rather than 0.
                "tokens": self._tokens.get(key, self._bucket_capacity())
                if self._config.strategy == "token_bucket"
                else None,
            }
        else:
            # Global stats
            return {
                "total_keys": len(self._call_history),
                "total_concurrent": sum(self._concurrent.values()),
                "config": {
                    "strategy": self._config.strategy,
                    "max_calls_per_minute": self._config.max_calls_per_minute,
                    "max_calls_per_hour": self._config.max_calls_per_hour,
                    "max_concurrent": self._config.max_concurrent,
                },
            }

    async def reset(self, tool_name: str | None = None, namespace: str = "default") -> None:
        """
        Reset rate limit counters.

        Args:
            tool_name: Optional tool name to reset (resets all if None)
            namespace: Tool namespace
        """
        with self._lock:
            if tool_name:
                key = self._get_key(tool_name, namespace)
                self._call_history[key].clear()
                self._tokens[key] = self._bucket_capacity()
                self._last_refill[key] = time.monotonic()
                self._window_calls[key] = 0
                self._window_start[key] = time.monotonic()
                self._concurrent[key] = 0
            else:
                self._call_history.clear()
                self._tokens.clear()  # re-created full by the defaultdict factory
                self._last_refill.clear()
                self._window_calls.clear()
                self._window_start.clear()
                self._concurrent.clear()
