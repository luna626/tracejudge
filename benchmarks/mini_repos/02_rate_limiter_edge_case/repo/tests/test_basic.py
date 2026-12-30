from limiter import SlidingWindowLimiter


def test_basic_window_expiry():
    lim = SlidingWindowLimiter(limit=2, window_seconds=10.0)
    assert lim.allow(0.0) is True
    assert lim.allow(2.0) is True
    assert lim.allow(5.0) is False
    # Clearly outside the 10s window:
    assert lim.allow(15.0) is True
