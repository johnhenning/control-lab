# control-lab

Feedback control and simulation-based controller evaluation.

## Controller modules

`control_lab.tracking` owns scalar feedback. Import `proportional`, `PID`, `lqr` and `mpc`
from `control_lab`. Proportional feedback uses a nonnegative gain and a positive
symmetric limit. `control_lab.drive` owns planar path tracking and simulated wheel
kinematics. Neither module issues hardware commands.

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

PID, LQR and MPC return a bounded velocity for one simulated axis.
The model is `x[k+1] = x[k] + dt * u[k]` with metres, seconds and metres
per second. Keep one PID instance per axis and reset at episode boundaries.

[View the example](examples/guide/feedback.py)

```sh
uv run --locked examples/guide/feedback.py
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

[View the example](examples/guide/drive_path.py)

```sh
uv run --locked examples/guide/drive_path.py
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

## Compare simulated controllers

```sh
uv run --locked control-lab methods
uv run --locked control-lab compare --methods pid lqr mpc --seed 17
```

Each controller starts at zero and tracks `sin(1.4 t)` metres for six seconds
at 30 Hz. The seed fixes additive Gaussian position noise for every method.
PID and LQR see the next target. MPC previews 15 future targets. LQR uses the
same horizon with a constant target. Both use q = 1 and r = 0.1.
Errors use true position after each simulated step. Compare tracking RMS,
peak error, RMS speed and saturation counts together. Results include signed
errors and velocities in tick order. No hardware is involved.

Pass `--config options.json` with e.g. `{"noise_m": 0.01, "limit_mps": 1.2}`
to set observation standard deviation (0–1 m) and speed limit (0.01–10 m/s).
The example values are the defaults.

## Native planar tracking

Source builds require a C++20 compiler. The wheel includes the standalone
[header](src/control_lab/include/control_lab/planar_controller.hpp) and the
pybind11 extension. Import `PlanarController` from `control_lab.native`, or
use `control_lab::PlanarController` directly in C++ with the package's
`include` directory. Construct one controller per simulated episode with
`(method, hz)`. Call `step(position, target, speed_cap)` with XY pairs in
metres and a positive speed cap in m/s. It returns an XY velocity pair.
Use `reset()` to clear both axes. Frequency and inputs must be finite, and
frequency must be positive.

The five navigation presets share a 2 m/s per-axis limit followed by joint
speed scaling. `baseline` and `gentle` use gains 2.8 and 1.2. `pid` uses
gains (2.8, 0.06, 0.025). `lqr` uses 30 steps and `mpc` uses 12 copies of
the current target. Both use q = 1 and r = 0.1. The caller owns all stop
overrides, including resetting PID on a hold. These presets model simulated
tracking only and leave the Python controller APIs unchanged.

Run the standalone C++ test and the [paired benchmark](examples/benchmark_native.py)
from the checkout. The benchmark reports median microseconds per call over
five batches of 1,000 identical seeded frames at 30 Hz, excluding construction.
It measures the tracking call including binding overhead, without simulation,
sensing or scheduling.

```sh
mkdir -p reports
c++ -std=c++20 -ffp-contract=off -Isrc/control_lab/include tests/planar.cpp -o reports/planar
reports/planar
uv run --locked examples/benchmark_native.py
```

## Humanoid-v5 actors

Use `control_lab/actor.hpp` from the package include directory to run
deterministic TQC or PPO inference on 348 simulator observations. The
caller verifies the checkpoint digest and supplies C-order tensors.
`Actor::action` returns 17 bounded controls for one simulation step.
TQC includes the frozen training observation statistics. No weights
are included. Studio keeps the NumPy reference in robotics-lab.
