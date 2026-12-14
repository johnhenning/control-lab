from math import sqrt

import pytest

from control_lab.methods import methods


def test_tracking() -> None:
    trials = [m.run(17, {}) for m in methods()]
    assert len({t["metrics"]["rmse_m"] for t in trials}) == 3
    for m, trial in zip(methods(), trials, strict=True):
        assert m.run(17, {}) == trial
        assert len(trial["velocity_mps"]) == 180
        assert max(map(abs, trial["velocity_mps"])) <= 1.2
        assert trial["metrics"]["rmse_m"] == pytest.approx(
            sqrt(sum(e**2 for e in trial["error_m"]) / 180)
        )
        assert m.run(18, {}) != trial


@pytest.mark.parametrize(
    "config", [{"noise_m": True}, {"noise_m": float("nan")}, {"limit_mps": 0}, {"typo": 2}]
)
def test_invalid_config(config: dict[str, float]) -> None:
    for m in methods():
        with pytest.raises(ValueError):
            m.run(1, config)
