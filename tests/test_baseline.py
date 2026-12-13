import pytest

from control_lab import proportional


def test_saturation() -> None:
    assert [proportional(e, 2.0, 1.0) for e in (-2.0, 0.0, 0.2, 2.0)] == [-1.0, 0.0, 0.4, 1.0]
    with pytest.raises(ValueError):
        proportional(float("nan"), 2.0, 1.0)
