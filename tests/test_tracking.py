from math import inf, nan

import pytest

from control_lab import PID, lqr, mpc


def test_pid_differences_clamping_and_reset() -> None:
    pid = PID(1, 2, 0.1, 3)
    assert pid.step(1, 0.1) == pytest.approx(1.2)
    assert pid.step(0.5, 0.1) == pytest.approx(0.3)
    pid.reset()
    for _ in range(100):
        assert pid.step(10, 0.1) == 3
    assert pid.step(0, 0.1) == -3
    assert pid.step(0, 0.1) == 0
    pid.reset()
    assert pid.step(-1, 0.1) == pytest.approx(-1.2)
    pure = PID(0, 2, 0, 1)
    assert pure.step(2, 1) == 1
    assert pure.step(-0.25, 1) == 0.5


def test_closed_form_and_saturation() -> None:
    # One-step minimum of (x + dt*u - target)^2 + r*u^2.
    assert lqr(1, 0.5, 2, horizon=1, r=0.25) == pytest.approx(1)
    assert mpc(1, [2], 0.5, 2, r=0.25) == pytest.approx(1)
    for sign in (-1, 1):
        assert lqr(sign * 10, 1, 0.25) == sign * 0.25
        assert mpc(0, [sign * 10] * 3, 1, 0.25) == sign * 0.25


def test_mpc_anticipates_future_limit() -> None:
    # With q=r=dt=1, targets (-1, 4), u1 clips to 1. Differentiating
    # the remaining cost gives u0=(4-1-1)/3. Clipping the unconstrained
    # solution alone would give u0=0.4.
    assert mpc(0, [-1, 4], 1, 1, r=1) == pytest.approx(2 / 3)


def test_rolling_tracking() -> None:
    x = -1.0
    for _ in range(90):
        u = mpc(x, [0.0] * 30, 1 / 30, 4)
        assert u == pytest.approx(lqr(-x, 1 / 30, 4), abs=1e-7)
        x += u / 30
    assert abs(x) < 0.001


def test_invalid_inputs() -> None:
    for v in (nan, inf, -1, 0):
        with pytest.raises(ValueError):
            PID(1, 1, 1, v)
        with pytest.raises(ValueError):
            PID(1, 1, 1, 2).step(1, v)
        with pytest.raises(ValueError):
            lqr(1, 0.1, 2, q=v)
        with pytest.raises(ValueError):
            mpc(1, [1], 0.1, 2, r=v)
    with pytest.raises(ValueError):
        PID(-1, 1, 1, 2)
    with pytest.raises(ValueError):
        mpc(0, [], 0.1, 2)
    with pytest.raises(ValueError):
        lqr(0, 1, 1, horizon=0)
