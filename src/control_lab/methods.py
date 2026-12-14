"""Seeded simulation of noisy scalar trajectory tracking at 30 Hz."""

from functools import partial
from math import sin, sqrt
from random import Random
from typing import Any

from robolab_methods import Method, serve

from .tracking import PID, lqr, mpc


def _trial(controller: str, seed: int, config: dict[str, Any]) -> dict[str, Any]:
    if config.keys() - {"noise_m", "limit_mps"}:
        raise ValueError("Expected noise_m and limit_mps only")
    noise = config.get("noise_m", 0.01)
    limit = config.get("limit_mps", 1.2)
    if type(noise) not in (float, int) or not 0 <= noise <= 1:
        raise ValueError("Expected noise_m in [0, 1]")
    if type(limit) not in (float, int) or not 0.01 <= limit <= 10:
        raise ValueError("Expected limit_mps in [0.01, 10]")

    rng = Random(seed)
    dt, steps, horizon = 1 / 30, 180, 15
    reference = [sin(1.4 * dt * i) for i in range(steps + horizon)]
    pid = PID(4, 0.4, 0.05, limit)
    position = 0.0
    errors, velocities = [], []
    for i in range(steps):
        measured = position + rng.gauss(0, noise)
        error = reference[i + 1] - measured
        if controller == "pid":
            velocity = pid.step(error, dt)
        elif controller == "lqr":
            velocity = lqr(error, dt, limit, horizon=horizon)
        else:
            velocity = mpc(measured, reference[i + 1 : i + 1 + horizon], dt, limit)
        position += dt * velocity
        velocities.append(velocity)
        errors.append(reference[i + 1] - position)

    return {
        "metrics": {
            "rmse_m": sqrt(sum(e * e for e in errors) / steps),
            "peak_error_m": max(map(abs, errors)),
            "rms_velocity_mps": sqrt(sum(v * v for v in velocities) / steps),
            "saturated_ticks": sum(abs(v) >= limit for v in velocities),
        },
        "scenario": {"noise_m": noise, "limit_mps": limit, "hz": 30, "ticks": steps},
        "error_m": errors,
        "velocity_mps": velocities,
    }


def methods() -> list[Method]:
    return [
        Method("pid", "PID with clamped integral", partial(_trial, "pid")),
        Method("lqr", "Finite-horizon feedback on the next reference", partial(_trial, "lqr")),
        Method("mpc", "Constrained optimization with reference preview", partial(_trial, "mpc")),
    ]


def main() -> None:
    serve("control-lab", methods())
