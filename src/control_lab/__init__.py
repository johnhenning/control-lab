"""Controller primitives for simulation."""

from math import isfinite


def proportional(error: float, gain: float, limit: float) -> float:
    if not all(map(isfinite, (error, gain, limit))) or gain < 0 or limit <= 0:
        raise ValueError("Invalid controller input")
    return min(limit, max(-limit, error * gain))
