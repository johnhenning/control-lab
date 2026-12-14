# control-lab

Feedback control and simulation-based controller evaluation.

## Initial scope

Use a scalar proportional controller with symmetric saturation for simulated plants. The caller defines consistent units and a positive limit. Hardware drivers and balance control are outside this initial scope.

## Development

```sh
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
uv run --no-sync pytest -q
uv build --wheel
```

Import `control_lab` from Python 3.14. See [the executable examples](tests/test_baseline.py).
The [integration project](https://github.com/johnhenning/robotics-lab) coordinates
the stack. Keep the package usable without sibling checkouts. Research use only.

## Simulated tracking

All three controllers return a bounded velocity for one simulated axis.
The model is `x[k+1] = x[k] + dt * u[k]` with metres, seconds and metres
per second. Keep one PID instance per axis and reset at episode boundaries.

```python
from control_lab import PID, lqr, mpc

pid = PID(kp=2, ki=0.1, kd=0.05, limit=1)
x = 0.0
for step in range(90):
    v = pid.step(1 - x, 1 / 30)
    x += v / 30
pid.reset()
print(lqr(1 - x, 1 / 30, 1), mpc(x, [1.0] * 30, 1 / 30, 1))
```

PID uses target minus position, backward differences and integral clamping
at saturation. The first sample has zero derivative. LQR and MPC minimize
the sum of `q * (x[k+1] - target[k+1])² + r * u[k]²` over the horizon.
LQR uses a constant target and clips the first unconstrained Riccati output.
MPC accepts one target for each future step and constrains every velocity.
It uses accelerated projected gradients with a 1,000-iteration limit and
raises RuntimeError on nonconvergence. Recompute after each simulation tick.
Separate per-axis limits do not enforce a combined speed cap. These examples
omit actuator dynamics, physical hardware interfaces and obstacle constraints.

## Differential-drive simulation

Use a fixed XY frame in metres. Pose is the axle midpoint and yaw in radians,
counterclockwise from +X. The tracker takes the current estimated pose and an
open polyline. It projects onto the nearest segment and interpolates a target
0.4 m farther along the path. The pure pursuit curvature uses the actual
distance to that target. The tracker turns in place for targets behind the
axle, caps yaw rate at 2 rad/s and slows near the endpoint. Completion tests
position within 0.04 m, without imposing a terminal heading.

```python
from control_lab.drive import DifferentialDrive, Pose, PurePursuit

tracker = PurePursuit([(0, 0), (5, 0)])
drive = DifferentialDrive(track_m=0.4, wheel_limit_mps=1.2)
pose = Pose(0, 0.15, 0.2)
for tick in range(451):
    cmd = tracker.step(pose)  # Ideal, noiseless pose feedback
    if cmd.complete:
        break
    pose = drive.advance(pose, cmd.speed_mps, cmd.yaw_rate, 1 / 30)
```

The simulation scales both wheel tread speeds together on saturation, then
integrates a constant body twist exactly over the step. It ignores acceleration,
slip, obstacles and latency. Nearest-segment projection can jump between nearby
branches, so avoid self-intersections and tight switchbacks.

Run `uv run --no-sync pytest -q tests/test_drive.py` to verify two deterministic
30 Hz simulations starting from the pose above. Cross-track RMS includes each
sample from reset through completion and uses distance to the nearest polyline
segment. The curve uses 64 chords of a quarter circle of radius 2 m centred at
(0, 2), starting along +X. These are ideal kinematic tracking checks.

| Path | Completion tick | Simulated time | Cross-track RMS | Endpoint error |
|---|---:|---:|---:|---:|
| Straight, 5 m | 207 | 6.900 s | 42.99 mm | 38.61 mm |
| Quarter circle | 136 | 4.533 s | 51.11 mm | 38.29 mm |
