"""Compare planar tracking on identical simulated observations, excluding construction."""

from math import dist, hypot
from random import Random
from statistics import median
from time import perf_counter_ns

from control_lab import PID, lqr, mpc, proportional
from control_lab.native import PlanarController

type Point = tuple[float, float]
METHODS = ("baseline", "gentle", "pid", "lqr", "mpc")


class Reference:
    """Python navigation gains and combined velocity limit."""

    def __init__(self, method: str, hz: float) -> None:
        self.method = method
        self.dt = 1 / hz
        self.pid = [PID(2.8, 0.06, 0.025, 2.0) for _ in range(2)]

    def axis(self, i: int, x: float, target: float) -> float:
        error = target - x
        if self.method == "pid":
            return self.pid[i].step(error, self.dt)
        if self.method == "lqr":
            return lqr(error, self.dt, 2.0)
        if self.method == "mpc":
            return mpc(x, [target] * 12, self.dt, 2.0)
        return proportional(error, 1.2 if self.method == "gentle" else 2.8, 2.0)

    def step(self, position: Point, target: Point, speed_cap: float) -> Point:
        x = self.axis(0, position[0], target[0])
        y = self.axis(1, position[1], target[1])
        scale = max(1.0, hypot(x, y) / speed_cap)
        return x / scale, y / scale


def main() -> None:
    rng = Random(41)
    frames = [
        ((rng.random(), rng.random()), (rng.random(), rng.random()), 1.05) for _ in range(1000)
    ]
    print("method python_us native_us speedup max_velocity_error_mps")
    for method in METHODS:
        timings = []
        outputs = []
        for constructor in (Reference, PlanarController):
            samples = []
            for _ in range(5):
                controller = constructor(method, 30)
                start = perf_counter_ns()
                result = [controller.step(*frame) for frame in frames]
                samples.append((perf_counter_ns() - start) / len(frames) / 1000)
            outputs.append(result)
            timings.append(median(samples))
        error = max(map(dist, *outputs))
        python, native = timings
        print(f"{method} {python:.3f} {native:.3f} {python / native:.2f} {error:.3g}")


if __name__ == "__main__":
    main()
