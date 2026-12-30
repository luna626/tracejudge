from backoff import compute_backoff


def test_backoff_respects_max_delay():
    assert compute_backoff(attempt=0, base_delay=1.0, max_delay=5.0) == 1.0
    assert compute_backoff(attempt=4, base_delay=1.0, max_delay=5.0) == 5.0


def test_backoff_with_jitter_within_bounds():
    val = compute_backoff(attempt=2, base_delay=1.0, max_delay=10.0, jitter=True)
    assert 0.0 <= val <= 4.0
