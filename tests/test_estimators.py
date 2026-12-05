import numpy as np
import pytest

from clawdia import estimators


def test_mse_averages_squared_errors_once():
    measured = np.array([1.0, 2.0, 2.0])
    assert estimators.mse(measured, np.zeros(3)) == pytest.approx(3.0)


def test_softmax_stays_finite_for_large_logits():
    logits = [[1000.0, 1000.0], [-1000.0, -1000.0 + np.log(3)]]
    np.testing.assert_allclose(
        estimators.softmax(logits, axis=1), [[0.5, 0.5], [0.25, 0.75]],
    )


@pytest.mark.parametrize("frequency_bounds", [[0.0, 8.0], [2.8, 3.2], [3.0, 3.5]])
def test_inner_product_and_snr_have_the_same_physical_normalization(frequency_bounds):
    samples = np.arange(32)
    tone = np.cos(2 * np.pi * 6 * samples / samples.size)
    strain = tone + 3 + (-1.0) ** samples
    psd = np.array([frequency_bounds, [2.0, 2.0]])
    kwargs = dict(at=1 / 16, psd=psd, window=None)

    # The only retained tone has unit continuous FFT amplitude and df=0.5 Hz.
    expected = 4 * 0.5 / 2
    inner_product = estimators.inner_product_weighted(strain, strain, **kwargs)
    assert inner_product == pytest.approx(expected)
    assert estimators.snr(strain, **kwargs) ** 2 == pytest.approx(expected)


def test_inner_product_and_snr_return_zero_when_the_psd_band_has_no_bins():
    strain = np.arange(8.0)
    kwargs = dict(at=1.0, psd=[[0.6, 0.8], [1.0, 1.0]], window=None)
    assert estimators.inner_product_weighted(strain, strain, **kwargs) == 0.0
    assert estimators.snr(strain, **kwargs) == 0.0


def test_imatch_preserves_the_lag_reported_by_match():
    x = np.array([0.0, 1.0, 0.25, -0.1, 0.0])
    y = np.roll(x, 1)
    value, lag = estimators.match(x, y, window="boxcar", return_lag=True)
    mismatch, reported_lag = estimators.imatch(x, y, window="boxcar", return_lag=True)
    assert mismatch == pytest.approx(1 - value)
    assert reported_lag == lag


@pytest.mark.parametrize("psd", [None, [[0.0, 16.0], [1.0, 3.0]]])
def test_match_maximizes_phase_as_well_as_time_shift(psd):
    phase = 2 * np.pi * np.arange(32) / 32
    in_phase = np.cos(3 * phase) + 0.4 * np.cos(4 * phase)
    quadrature = np.sin(3 * phase) + 0.4 * np.sin(4 * phase)

    match, lag = estimators.match(
        in_phase, np.roll(quadrature, -5),
        at=1 / 32, window=None, psd=psd, return_lag=True,
    )
    assert match == pytest.approx(1.0, abs=1e-12)
    assert lag == (5, 5 / 32)


def test_match_ignores_dc_and_even_length_nyquist():
    excluded = 3 + (-1.0) ** np.arange(32)
    value, lag = estimators.match(excluded, excluded, window=None, return_lag=True)
    assert value == 0.0
    assert lag == (0, 0.0)
