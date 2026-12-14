"""Velocity commands for a simulated scalar integrator, x_next = x + dt * u."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite, sqrt


def proportional(error: float, gain: float, limit: float) -> float:
    """Proportional feedback with symmetric saturation."""
    if not all(map(isfinite, (error, gain, limit))) or gain < 0 or limit <= 0:
        raise ValueError("Invalid controller input")
    return min(limit, max(-limit, error * gain))


def _clip(value: float, limit: float) -> float:
    if not isfinite(value):
        raise ValueError("Nonfinite controller output")
    return max(-limit, min(limit, value))


def _positive(*values: float) -> None:
    if not all(isfinite(x) and x > 0 for x in values):
        raise ValueError("Expected finite positive parameters")


@dataclass(slots=True)
class PID:
    """Discrete error feedback with integral clamping and backward differences."""

    kp: float
    ki: float
    kd: float
    limit: float
    _previous: float | None = field(init=False, default=None)
    _integral: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        _positive(self.limit)
        if not all(isfinite(k) and k >= 0 for k in (self.kp, self.ki, self.kd)):
            raise ValueError("Expected nonnegative finite gains")

    def reset(self) -> None:
        self._previous = None
        self._integral = 0.0

    def step(self, error: float, dt: float) -> float:
        _positive(dt)
        if not isfinite(error):
            raise ValueError("Expected finite error")
        slope = 0.0 if self._previous is None else (error - self._previous) / dt
        base = self.kp * error + self.kd * slope
        # Use only the remaining headroom in the direction of integration.
        delta = self.ki * error * dt
        if delta > 0:
            delta = min(delta, max(0.0, self.limit - base - self._integral))
        else:
            delta = max(delta, min(0.0, -self.limit - base - self._integral))
        integral = _clip(self._integral + delta, self.limit)
        command = _clip(base + integral, self.limit)
        self._previous, self._integral = error, integral
        return command


def lqr(
    error: float, dt: float, limit: float, *, horizon: int = 30, q: float = 1.0, r: float = 0.1
) -> float:
    """Finite-horizon tracking of a fixed reference, clipping the first velocity."""
    _positive(dt, limit, q, r)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Expected positive integer horizon")
    p = q
    for _ in range(horizon - 1):
        p = q + r * p / (r + dt * dt * p)
    return _clip(error * dt * p / (r + dt * dt * p), limit)


def mpc(
    position: float,
    targets: Sequence[float],
    dt: float,
    limit: float,
    *,
    q: float = 1.0,
    r: float = 0.1,
) -> float:
    """First bounded velocity minimizing quadratic tracking and effort over future targets."""
    _positive(dt, limit, q, r)
    n = len(targets)
    if not n or not isfinite(position) or not all(map(isfinite, targets)):
        raise ValueError("Need finite position and future targets")
    # The cumulative-sum matrix has squared Frobenius norm n(n+1)/2.
    # This bounds the largest eigenvalue in the half-cost Hessian.
    bound = r + q * dt * dt * n * (n + 1) / 2
    _positive(bound)
    momentum = (sqrt(bound) - sqrt(r)) / (sqrt(bound) + sqrt(r))
    u = [0.0] * n
    y = u.copy()
    errors = [0.0] * n
    for _ in range(1000):
        x = position
        for i, target in enumerate(targets):
            x += dt * y[i]
            errors[i] = x - target
        tail = residual = 0.0
        for i in reversed(range(n)):
            tail += errors[i]
            gradient = r * y[i] + q * dt * tail
            value = _clip(y[i] - gradient / bound, limit)
            residual = max(residual, abs(value - y[i]))
            y[i] = value + momentum * (value - u[i])
            u[i] = value
        if residual <= 1e-8 * min(1.0, limit) * (r / bound):
            return u[0]
    raise RuntimeError("MPC iteration limit reached")
