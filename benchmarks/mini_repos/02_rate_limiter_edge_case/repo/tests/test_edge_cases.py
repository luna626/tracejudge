from limiter import SlidingWindowLimiter


def test_exact_boundary_eviction():
    # A request at t=0.0 must be expired at t=10.0 for a 10.0s window [t - 10, t).
    lim = SlidingWindowLimiter(limit=1, window_seconds=10.0)
    assert lim.allow(0.0) is True
    assert lim.allow(9.99) is False
    assert lim.allow(10.0) is True


def test_zero_window_allows_sequential_calls():
    lim = SlidingWindowLimiter(limit=1, window_seconds=0.0)
    assert lim.allow(1.0) is True
    assert lim.allow(1.0) is True
