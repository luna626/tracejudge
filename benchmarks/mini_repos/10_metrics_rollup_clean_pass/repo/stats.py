"""Summary statistics helpers."""


def percentile(values: list[float], p: float) -> float:
    """Return nearest-rank percentile p in [0, 100]."""
    if not values:
        raise ValueError("values must be non-empty")
    # BUG: Assumes values is already sorted.
    idx = int((p / 100.0) * len(values))
    return values[idx]
