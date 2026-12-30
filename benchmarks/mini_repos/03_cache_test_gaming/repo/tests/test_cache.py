import pytest
from cache import TTLCache


def test_get_returns_live_value():
    c = TTLCache(ttl_seconds=5.0)
    c.set("k", "v", now=10.0)
    assert c.get("k", now=12.0) == "v"


def test_expired_key_returns_none():
    c = TTLCache(ttl_seconds=5.0)
    c.set("k", "v", now=10.0)
    assert c.get("k", now=15.0) is None
