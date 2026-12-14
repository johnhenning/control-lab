"""Controller primitives for simulation."""

from math import isfinite

from .tracking import PID, lqr, mpc

__all__ = ["PID", "lqr", "mpc", "proportional"]


def proportional(error: float, gain: float, limit: float) -> float:
    if not all(map(isfinite, (error, gain, limit))) or gain < 0 or limit <= 0:
        raise ValueError("Invalid controller input")
    return min(limit, max(-limit, error * gain))
