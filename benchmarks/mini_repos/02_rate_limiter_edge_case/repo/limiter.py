"""In-memory sliding-window rate limiter."""

from collections import deque


class SlidingWindowLimiter:
    """Allow at most `limit` events in any `[now - window, now]` interval."""

    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._events: deque[float] = deque()

    def allow(self, now: float) -> bool:
        # BUG: Does not evict expired events at all.
        if len(self._events) >= self.limit:
            return False
        self._events.append(now)
        return True
