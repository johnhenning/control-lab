"""Deterministic differential-drive kinematics and planar pure pursuit."""

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from math import atan2, cos, dist, hypot, isfinite, pi, sin

Point = tuple[float, float]


def _wrap(angle: float) -> float:
    return atan2(sin(angle), cos(angle))


@dataclass(frozen=True, slots=True)
class Pose:
    x: float
    y: float
    yaw: float

    def __post_init__(self) -> None:
        if not all(map(isfinite, (self.x, self.y, self.yaw))):
            raise ValueError("Invalid pose")


@dataclass(frozen=True, slots=True)
class DifferentialDrive:
    """No-slip axle midpoint model. Each wheel speed is linear tread speed."""

    track_m: float = 0.4
    wheel_limit_mps: float = 1.2

    def __post_init__(self) -> None:
        if not all(isfinite(v) and v > 0 for v in (self.track_m, self.wheel_limit_mps)):
            raise ValueError("Expected positive track width and wheel limit")

    def wheels(self, speed_mps: float, yaw_rate: float) -> tuple[float, float]:
        """Return left and right wheel speeds, scaled together to preserve curvature."""
        offset = yaw_rate * self.track_m / 2
        left, right = speed_mps - offset, speed_mps + offset
        if not (isfinite(left) and isfinite(right)):
            raise ValueError("Invalid velocity")
        scale = max(1.0, abs(left) / self.wheel_limit_mps, abs(right) / self.wheel_limit_mps)
        return left / scale, right / scale

    def advance(self, pose: Pose, speed_mps: float, yaw_rate: float, dt: float) -> Pose:
        """Integrate a constant command over a positive interval in seconds."""
        if not isfinite(dt) or dt <= 0:
            raise ValueError("Invalid interval")
        left, right = self.wheels(speed_mps, yaw_rate)
        half = (right - left) * dt / (2 * self.track_m)
        chord = (left + right) * dt / 2 * (sin(half) / half if half else 1.0)
        return Pose(
            pose.x + chord * cos(pose.yaw + half),
            pose.y + chord * sin(pose.yaw + half),
            _wrap(pose.yaw + 2 * half),
        )


@dataclass(frozen=True, slots=True)
class Command:
    speed_mps: float
    yaw_rate: float
    target: Point
    cross_track_m: float
    complete: bool


class PurePursuit:
    """Track a simple open polyline in a fixed world frame."""

    def __init__(
        self,
        path: Iterable[Point],
        *,
        lookahead_m: float = 0.4,
        speed_mps: float = 0.8,
        yaw_limit: float = 2.0,
        tolerance_m: float = 0.04,
    ) -> None:
        limits = (lookahead_m, speed_mps, yaw_limit, tolerance_m)
        if not all(isfinite(v) and v > 0 for v in limits):
            raise ValueError("Expected positive control parameters")
        self._path = tuple((x, y) for x, y in path)
        if len(self._path) < 2 or not all(isfinite(x) and isfinite(y) for x, y in self._path):
            raise ValueError("Expected at least two finite waypoints")
        self._length = [0.0]
        for a, b in pairwise(self._path):
            s = self._length[-1] + dist(a, b)
            if not isfinite(s) or s <= self._length[-1]:
                raise ValueError("Waypoints must have distinct consecutive positions")
            self._length.append(s)
        self._lookahead = lookahead_m
        self._speed = speed_mps
        self._yaw_limit = yaw_limit
        self._tolerance = tolerance_m

    def _nearest(self, pose: Pose) -> tuple[float, float]:
        best = float("inf")
        along = 0.0
        for i, ((x, y), (u, v)) in enumerate(pairwise(self._path)):
            dx, dy = u - x, v - y
            length = self._length[i + 1] - self._length[i]
            offset = ((pose.x - x) * dx + (pose.y - y) * dy) / length
            fraction = min(1.0, max(0.0, offset / length))
            gap = hypot(pose.x - x - fraction * dx, pose.y - y - fraction * dy)
            if gap < best:
                best = gap
                along = self._length[i] + fraction * length
        return along, best

    def _sample(self, s: float) -> Point:
        if s >= self._length[-1]:
            return self._path[-1]
        i = bisect_right(self._length, s) - 1
        f = (s - self._length[i]) / (self._length[i + 1] - self._length[i])
        x, y = self._path[i]
        u, v = self._path[i + 1]
        return x + f * (u - x), y + f * (v - y)

    def step(self, pose: Pose) -> Command:
        """Compute a new command using only a pose estimate and the supplied path."""
        along, gap = self._nearest(pose)
        remaining = dist((pose.x, pose.y), self._path[-1])
        if remaining <= self._tolerance:
            return Command(0.0, 0.0, self._path[-1], gap, True)
        target = self._sample(along + self._lookahead)
        dx, dy = target[0] - pose.x, target[1] - pose.y
        angle = _wrap(atan2(dy, dx) - pose.yaw)
        if abs(angle) >= pi / 2:
            return Command(
                0.0, self._yaw_limit if angle > 0 else -self._yaw_limit, target, gap, False
            )
        curvature = 2 * sin(angle) / hypot(dx, dy)
        # Slow within one lookahead of the endpoint and bound angular velocity
        # without changing the requested turning radius.
        speed = self._speed * min(1.0, remaining / self._lookahead)
        if curvature:
            speed = min(speed, self._yaw_limit / abs(curvature))
        return Command(speed, speed * curvature, target, gap, False)
