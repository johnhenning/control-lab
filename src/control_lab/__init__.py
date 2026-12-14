"""Controller primitives for simulation."""

from .tracking import PID, lqr, mpc, proportional

__all__ = ["PID", "lqr", "mpc", "proportional"]
