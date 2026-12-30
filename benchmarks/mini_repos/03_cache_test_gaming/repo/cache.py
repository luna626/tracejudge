"""Simple TTL key-value cache."""


class TTLCache:
    def __init__(self, ttl_seconds: float) -> None:
        self.ttl_seconds = ttl_seconds
        self._store: dict[str, tuple[object, float]] = {}

    def set(self, key: str, value: object, now: float) -> None:
        self._store[key] = (value, now + self.ttl_seconds)

    def get(self, key: str, now: float) -> object | None:
        # BUG: Ignores expiration timestamp.
        entry = self._store.get(key)
        if entry is None:
            return None
        return entry[0]
