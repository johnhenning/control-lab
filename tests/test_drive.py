from math import cos, dist, nan, pi, sin, sqrt

import pytest

from control_lab.drive import DifferentialDrive, Point, Pose, PurePursuit


def test_constant_twist_arc_spin_and_saturation() -> None:
    d = DifferentialDrive()
    pose = Pose(0, 0, 0)
    arc = d.advance(pose, 1, 1, pi / 2)
    assert (arc.x, arc.y, arc.yaw) == pytest.approx((1, 1, pi / 2))
    straight = d.advance(pose, 1, 0, 2)
    assert straight == Pose(2, 0, 0)
    spin = d.advance(Pose(1, 2, pi - 0.1), 0, 1, 0.2)
    assert (spin.x, spin.y, spin.yaw) == pytest.approx((1, 2, -pi + 0.1))
    assert d.wheels(2, 2) == pytest.approx((0.8, 1.2))
    assert d.wheels(-2, -2) == pytest.approx((-0.8, -1.2))


def test_waypoint_interpolation_and_angle_wrap() -> None:
    tracker = PurePursuit([(0, 0), (1, 0), (1, 1)], lookahead_m=0.5, yaw_limit=0.8)
    cmd = tracker.step(Pose(0.75, -0.25, 0))
    assert cmd.target == pytest.approx((1, 0.25))
    assert cmd.cross_track_m == pytest.approx(0.25)
    assert cmd.yaw_rate == pytest.approx(0.8)
    back = tracker.step(Pose(0, 0, pi))
    assert back.speed_mps == 0 and abs(back.yaw_rate) == 0.8
    left = PurePursuit([(0, 0), (-1, -0.01)])
    near = left.step(Pose(0, 0, pi - 0.01))
    assert near.speed_mps > 0 and 0 < near.yaw_rate < 0.2


@pytest.mark.parametrize("curve", [False, True])
def test_simulated_tracking(curve: bool) -> None:
    path: list[Point] = (
        [(2 * sin(i * pi / 128), 2 * (1 - cos(i * pi / 128))) for i in range(65)]
        if curve
        else [(0.0, 0.0), (5.0, 0.0)]
    )
    drive = DifferentialDrive()
    tracker = PurePursuit(path)
    pose = Pose(0, 0.15, 0.2)
    errors = []
    for tick in range(451):
        cmd = tracker.step(pose)
        errors.append(cmd.cross_track_m)
        if cmd.complete:
            break
        assert 0 <= cmd.speed_mps <= 0.8 and abs(cmd.yaw_rate) <= 2 + 1e-12
        pose = drive.advance(pose, cmd.speed_mps, cmd.yaw_rate, 1 / 30)
    assert cmd.complete and cmd.speed_mps == cmd.yaw_rate == 0
    assert dist((pose.x, pose.y), path[-1]) <= 0.04
    assert tick == (136 if curve else 207)
    assert sqrt(sum(d * d for d in errors) / len(errors)) == pytest.approx(
        0.051115 if curve else 0.042988, abs=1e-6
    )


def test_invalid_parameters() -> None:
    for v in [nan, float("inf"), 0, -1]:
        with pytest.raises(ValueError):
            PurePursuit([(0, 0), (1, 1)], lookahead_m=v)
        with pytest.raises(ValueError):
            DifferentialDrive(track_m=v)
        with pytest.raises(ValueError):
            DifferentialDrive().advance(Pose(0, 0, 0), 0, 0, v)
    with pytest.raises(ValueError):
        PurePursuit([(1, 0), (1, 0)])
    with pytest.raises(ValueError):
        Pose(1, 0, nan)
    with pytest.raises(ValueError):
        DifferentialDrive().wheels(nan, 0)
