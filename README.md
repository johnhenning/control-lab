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

Import `control_lab` from Python 3.12. See [the executable examples](tests/test_baseline.py).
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
