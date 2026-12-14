from math import cos, hypot, inf, nan, sin

import pytest
from benchmark_native import METHODS, Reference

from control_lab.native import PlanarController


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("hz", (12.5, 30.0, 60.0))
def test_trajectory(method: str, hz: float) -> None:
    native = PlanarController(method=method, hz=hz)
    reference = Reference(method, hz)
    actual = expected = (0.1, -0.4)
    for tick in range(240):
        if tick == 115:
            native.reset()
            reference = Reference(method, hz)
        target = (sin(tick / 30), cos(tick / 20) + (1 if tick < 70 else -1))
        cap = (0.2, 1.05, 3.0)[tick % 3]
        x, y = native.step(actual, target, cap)
        u, v = reference.step(expected, target, cap)
        assert hypot(x, y) <= cap + 1e-14
        assert (x, y) == pytest.approx((u, v), abs=1e-11)
        actual = (actual[0] + x / hz, actual[1] + y / hz)
        expected = (expected[0] + u / hz, expected[1] + v / hz)
        assert actual == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("bad", [0.0, -1.0, inf, nan])
def test_invalid_limits(bad: float) -> None:
    with pytest.raises(ValueError):
        PlanarController("pid", bad)
    native = PlanarController("pid", 30)
    with pytest.raises(ValueError):
        native.step((0, 0), (1, 1), bad)


def test_invalid_step_preserves_pid_history() -> None:
    with pytest.raises(ValueError):
        PlanarController("unknown", 30)
    native = PlanarController("pid", 30)
    reference = Reference("pid", 30)
    for i in range(4):
        with pytest.raises(ValueError):
            native.step((0, 0), (1, nan), 1)
        with pytest.raises(ValueError):
            native.step((inf, 0), (0, 0), 1)
        target = (0.1 * i, -0.1 * i)
        assert native.step((0, 0), target, speed_cap=1) == pytest.approx(
            reference.step((0, 0), target, 1)
        )
