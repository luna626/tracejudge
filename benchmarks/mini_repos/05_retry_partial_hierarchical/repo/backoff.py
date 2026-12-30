"""Exponential backoff utility."""


def compute_backoff(
    attempt: int,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter: bool = False,
) -> float:
    delay = base_delay * (2**attempt)
    return delay
