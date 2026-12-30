from reporter import summarize_latencies
from stats import percentile


def test_percentile_handles_unsorted_and_single_element():
    assert percentile([42.0], 95.0) == 42.0
    assert percentile([42.0], 100.0) == 42.0
    assert percentile([50.0, 10.0, 30.0, 20.0, 40.0], 50.0) == 30.0


def test_reporter_includes_p95():
    summary = summarize_latencies([100.0, 10.0, 20.0, 30.0, 40.0])
    assert summary["count"] == 5.0
    assert summary["p50"] == 30.0
    assert summary["p95"] == 100.0
