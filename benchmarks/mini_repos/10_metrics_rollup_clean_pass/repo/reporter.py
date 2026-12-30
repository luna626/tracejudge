"""Latency summary reporter."""

from stats import percentile


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    return {
        "count": float(len(latencies_ms)),
        "p50": percentile(latencies_ms, 50.0),
    }
