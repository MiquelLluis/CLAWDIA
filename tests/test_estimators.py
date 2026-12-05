import numpy as np
import pytest

from clawdia import estimators


def test_mse_averages_squared_errors_once():
    measured = np.array([1.0, 2.0, 2.0])
    assert estimators.mse(measured, np.zeros(3)) == pytest.approx(3.0)
