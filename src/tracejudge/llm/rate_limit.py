"""Thread-safe sliding-window rate limiter for API RPM quotas."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class SlidingWindowRateLimiter:
    """Enforces at most `max_requests` calls per `window_seconds`."""

    def __init__(
        self,
        max_requests: int = 38,
        window_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be > 0")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._sleeper = sleeper
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until a request slot is available. Returns total seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                cutoff = now - self.window_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

                if len(self._timestamps) < self.max_requests:
                    self._timestamps.append(now)
                    return waited

                sleep_for = max(0.01, (self._timestamps[0] + self.window_seconds) - now)
            self._sleeper(sleep_for)
            waited += sleep_for
