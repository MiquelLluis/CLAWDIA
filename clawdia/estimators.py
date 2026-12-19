"""Metrics for comparing signals and analysing strain."""

from collections.abc import Callable
from typing import Literal, TypeAlias, overload

import numpy as np
import scipy as sp
from numpy.typing import ArrayLike, NDArray

_WindowSpec: TypeAlias = str | tuple | float
_DEFAULT_OVERLAP_WINDOW = ('tukey', 0.5)


def mse(x: NDArray, y: NDArray) -> float:
    """Compute the mean squared error between two arrays.

    Parameters
    ----------
    x, y : ndarray
        Arrays with broadcast-compatible shapes.

    Returns
    -------
    float
        A single value averaged over all.

    See Also
    --------
    medse : Compute the median squared error.
    """
    return float(np.mean((x-y)**2))


def medse(x: NDArray, y: NDArray) -> float:
    """Compute the median squared error between two arrays.

    Parameters
    ----------
    x, y : ndarray
        Arrays with broadcast-compatible shapes.

    Returns
    -------
    float
        A single median computed over all.

    See Also
    --------
    mse : Compute the mean squared error.
    """
    return float(np.median((x-y)**2))


def ssim(x: NDArray, y: NDArray) -> float:
    """Compute the structural similarity index (SSIM) of two signals.

    Originally developed as a perceptual metric for image quality assessment
    [1]_, SSIM measures similarity by comparing luminance, contrast, and
    structure [2]_. For one-dimensional signals, these components are based on
    the means, standard deviations, and covariance of the signals.

    Parameters
    ----------
    x, y : ndarray of shape (n_samples,)
        Real-valued signals of equal length.

    Returns
    -------
    float
        Identical signals reach the maximum SSIM score of 1. The theoretical
        lower bound is -1. For zero-mean signals, negative scores indicate
        anti-correlation and scores close to -1 indicate nearly perfect
        anti-correlation.

    See Also
    --------
    dssim : Convert structural similarity to dissimilarity.
    match : Compare waveforms after maximising over time and phase shifts.

    Notes
    -----
    SSIM measures reconstruction fidelity at a fixed time and phase alignment.
    A phase difference of about 90 degrees can give two otherwise identical
    gravitational waveforms an SSIM at or near zero. To identify a signal when
    its arrival time and global phase are unknown, use :func:`match`, which
    maximises the normalised correlation over both shifts.
    
    This implementation computes the statistics over the entire signals. The
    original image-based formulation evaluates similarity over local windows
    [1]_.

    The stabilising constants assume a signal data range of one. The result is
    sensitive to the amplitude scale of the input signals, particularly when
    their variance is small compared with the stabilising constants.

    For zero-mean signals of equal variance, SSIM approximates the Pearson
    correlation coefficient when the stabilising constants are negligible. If
    the signal means have opposite signs, the luminance term can make SSIM
    negative even for positively correlated signals.

    References
    ----------
    .. [1] Wang, Z., Bovik, A. C., Sheikh, H. R., and Simoncelli, E. P.
           (2004). Image quality assessment: From error visibility to
           structural similarity. IEEE Transactions on Image Processing,
           13(4), 600–612.
    .. [2] https://en.wikipedia.org/wiki/Structural_similarity
    """
    mux = x.mean()
    muy = y.mean()
    cov_mat = np.cov(x, y, ddof=0)
    sx2 = cov_mat[0, 0]
    sy2 = cov_mat[1, 1]
    sxy = cov_mat[0, 1]
    l_ = 1
    c1 = (0.01*l_) ** 2
    c2 = (0.03*l_) ** 2

    res = float(
        (2 * mux * muy + c1) * (2 * sxy + c2)
        / ((mux**2 + muy**2 + c1) * (sx2 + sy2 + c2))
    )
    
    return res


def dssim(x: NDArray, y: NDArray) -> float:
    """Compute structural dissimilarity between two signals.

    Parameters
    ----------
    x, y : ndarray of shape (n_samples,)
        Real-valued signals of equal length.

    Returns
    -------
    float
        Half of one minus the structural similarity. Identical signals
        score 0.

    See Also
    --------
    ssim : Structural similarity index.
    """
    return (1 - ssim(x, y)) / 2


def residual_l2_norm(x: NDArray, y: NDArray) -> float:
    """Compute the L2 norm of the difference between two signals.

    Parameters
    ----------
    x, y : ndarray of shape (n_samples,)
        Signals of equal length.

    Returns
    -------
    float
        Euclidean norm of the difference.
    """
    return float(np.linalg.norm(x - y))


def _validate_sampling_interval(at: float) -> float:
    """Return a positive, finite sample interval in seconds."""
    try:
        at = float(at)
    except (TypeError, ValueError) as exc:
        raise ValueError("'at' must be a positive finite number") from exc
    if not np.isfinite(at) or at <= 0:
        raise ValueError("'at' must be a positive finite number")
    return at


def _prepare_psd_band(
    ff: NDArray,
    *,
    n_samples: int,
    psd: ArrayLike | None,
    validate_full_psd: bool = False,
) -> tuple[slice, NDArray | None]:
    """Select usable real FFT bins and interpolate the PSD onto them.

    Parameters
    ----------
    ff : ndarray of shape (n_samples // 2 + 1,)
        Non-negative FFT bin frequencies in Hz, as returned by
        `numpy.fft.rfftfreq` for the original signal.
    n_samples : int
        Number of time-domain samples. The last bin is the Nyquist bin only
        when this number is even.
    psd : array_like of shape (2, n_frequencies) or None
        At least two finite, strictly increasing frequencies in Hz in the first
        row and one-sided power spectral density (PSD) values in the second
        row. Pass None to use all eligible bins with unit weights.
    validate_full_psd : bool, optional
        If True, require all supplied frequencies and PSD values to be finite
        and non-negative, including those outside the selected band. By
        default, only the interpolated PSD values at the selected bins must be
        finite and strictly positive.

    Returns
    -------
    band : slice
        Slice into `ff` and the corresponding real FFT. Excludes 0 Hz and, for
        even `n_samples`, the Nyquist bin. With a PSD, the slice starts at the
        first eligible bin at or above the lower cutoff. The upper cutoff is
        rounded down to a bin index and used as the exclusive stop.
    psd_band : ndarray or None
        PSD values linearly interpolated at ``ff[band]``, one per selected bin.
        Returns None if `psd` is None or the band is empty.
    """
    start, stop = 1, (n_samples + 1) // 2
    if psd is None:
        return slice(start, stop), None

    psd = np.asarray(psd, dtype=np.float64)
    if psd.ndim != 2 or psd.shape[0] != 2 or psd.shape[1] < 2:
        raise ValueError("'psd' must have shape (2, M), with M >= 2")
    frequencies, power = psd
    if not np.all(np.isfinite(frequencies)) or np.any(
        frequencies[1:] <= frequencies[:-1]
    ):
        raise ValueError("PSD frequencies must be finite and strictly increasing")

    if validate_full_psd and (
        frequencies[0] < 0 or not np.all(np.isfinite(power)) or np.any(power < 0)
    ):
        raise ValueError("PSD frequencies and values must be finite and non-negative")

    start = max(start, int(np.searchsorted(ff, frequencies[0], side='left')))
    # PyCBC truncates the upper cutoff to an exclusive bin index.
    stop = min(stop, int(frequencies[-1] / ff[1]))
    band = slice(start, stop)
    if stop <= start:
        return band, None

    psd_band = np.interp(ff[band], frequencies, power)
    if not np.all(np.isfinite(psd_band)) or np.any(psd_band <= 0):
        raise ValueError("PSD must be finite and strictly positive at the included FFT bins")
    return band, psd_band


def inner_product_weighted(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float,
    psd: NDArray | None = None,
    window: _WindowSpec | ArrayLike = 'hann',
) -> float:
    """Compute a noise-weighted inner product between two signals.

    Parameters
    ----------
    x, y : array_like of shape (n_samples,)
        Real-valued signals of equal length.
    at : float
        Sample interval in seconds.
    psd : ndarray of shape (2, n_frequencies), optional
        Frequencies in Hz in the first row and one-sided noise power
        spectral density (PSD) values in the second row. The PSD is
        linearly interpolated onto the included FFT bins. By default,
        use unit frequency weights.
    window : str, tuple, float or array_like, optional
        Window specification for :func:`scipy.signal.windows.get_window`
        or a one-dimensional array of real window values, one per sample.
        The default is ``'hann'``.

    Returns
    -------
    float
        Real part of the one-sided weighted inner product. Returns zero
        if there are no usable bins in the selected frequency band.

    See Also
    --------
    overlap : Normalise the inner product by the signal norms.
    match : Maximise a normalised correlation over time and phase shifts.
    snr : Compute the optimal signal-to-noise ratio.

    Notes
    -----
    Fourier coefficients are scaled by the sample interval [1]_. The
    result is dimensionless with a physical one-sided noise PSD. For
    the same PSD, window, and frequency band, :math:`(x|x)` equals the
    squared SNR.

    The 0 Hz bin and, for even lengths, the Nyquist bin are excluded after
    windowing. For odd lengths the final FFT bin can be included. If a
    PSD is supplied, the search starts at the first eligible bin at or
    above its lower bound. Following PyCBC, the upper bound is rounded
    down to a bin index and used as the exclusive stop.

    References
    ----------
    .. [1] Badger et al. (2022), Eq. 12.
           https://doi.org/10.48550/arXiv.2210.06194
    """
    inner = _prepare_inner_product(
        y, at=at, psd=psd, window=window, normalise=False
    )
    return inner(x)


def _prepare_inner_product(
    y: ArrayLike,
    *,
    at: float,
    psd: NDArray | None,
    window: _WindowSpec | ArrayLike,
    normalise: bool,
) -> Callable[[ArrayLike], float]:
    """Return a function that computes inner products against a fixed signal.

    Reuse the window, frequency weights and spectrum of `y` across calls.
    For normalised products, also reuse its squared norm.
    """
    at = _validate_sampling_interval(at)
    y_array = np.asarray(y)
    ns = len(y_array)
    if not np.isrealobj(y_array):
        raise ValueError("'y' cannot be complex")

    if isinstance(window, tuple) or np.isscalar(window):
        w_array = sp.signal.windows.get_window(window, ns)
    else:
        w_array = np.asarray(window)
        if w_array.shape != (ns,) or not np.isrealobj(w_array):
            raise ValueError("'window' must contain one real value per sample")

    ff = np.fft.rfftfreq(ns, d=at)
    af = ff[1]  # Frequency spacing

    band, psd_band = _prepare_psd_band(ff, n_samples=ns, psd=psd)

    def spectrum(signal: NDArray) -> NDArray[np.complex128]:
        return at * np.fft.rfft(signal * w_array)[band]

    def inner(a: NDArray[np.complex128], b: NDArray[np.complex128]) -> float:
        product = a * b.conj()
        if psd_band is not None:
            product /= psd_band
        return 4 * af * np.sum(product).real

    hy = spectrum(y_array) if band.stop > band.start else None
    yy = None
    if normalise and hy is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
            yy = inner(hy, hy)

    def evaluate(x: ArrayLike) -> float:
        x_array = np.asarray(x)
        if len(x_array) != ns:
            raise ValueError("both 'x' and 'y' must be of the same length")
        if not np.isrealobj(x_array):
            raise ValueError("'x' cannot be complex")
        if hy is None:
            return 0.0

        hx = hy if x is y else spectrum(x_array)
        if yy is None:
            return inner(hx, hy)
        if hx is hy:
            return float(np.isfinite(yy) and yy > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            return float(np.nan_to_num(inner(hx, hy) / np.sqrt(inner(hx, hx) * yy)))

    return evaluate


def overlap(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = 1.0,
    psd: NDArray | None = None,
    window: _WindowSpec | ArrayLike = _DEFAULT_OVERLAP_WINDOW,
) -> float:
    r"""Compute the normalised overlap between two signals.

    Parameters
    ----------
    x, y : array_like of shape (n_samples,)
        Real-valued signals of equal length.
    at : float, optional
        Sample interval in seconds. The default is 1.
    psd : ndarray of shape (2, n_frequencies), optional
        Frequencies in Hz and one-sided PSD values, as in
        `inner_product_weighted`. By default, use unit frequency weights.
    window : str, tuple, float or array_like, optional
        Window specification or explicit window values, as in
        `inner_product_weighted`. The default is ``('tukey', 0.5)``.

    Returns
    -------
    float
        Weighted overlap in [-1, 1] for a positive PSD, up to rounding error.
        Returns zero if either signal has zero norm in the band.

    See Also
    --------
    inner_product_weighted : Compute the weighted inner product.
    doverlap : Convert overlap to a dissimilarity.
    match : Maximise a normalised correlation over time and phase shifts.

    Notes
    -----
    The overlap compares gravitational waveforms at a fixed time and phase
    alignment. For windowed signals with nonzero norms in the selected
    frequency band, the following values have a direct interpretation.

    - **+1** means the waveforms agree up to a positive amplitude factor.
    - **0** means the waveforms are orthogonal under the noise-weighted inner
      product. This can occur for the same waveform with a phase difference of
      90 degrees.
    - **−1** means one waveform is a sign reversal of the other up to an
      amplitude factor, equivalent to a phase difference of 180 degrees.

    Two waveforms can therefore have zero or negative overlap and still be a
    perfect match. For signal identification when arrival time and global phase
    are unknown, use :func:`match` to maximise the normalised correlation over
    both shifts.

    The overlap is :math:`(x|y) / \sqrt{(x|x)(y|y)}`, using the frequency band
    and endpoint exclusions of :func:`inner_product_weighted`.
    """
    compare = _prepare_inner_product(
        y, at=at, psd=psd, window=window, normalise=True
    )
    return compare(x)


def doverlap(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float,
    psd: NDArray | None = None,
    window: _WindowSpec | ArrayLike = _DEFAULT_OVERLAP_WINDOW,
) -> float:
    """Compute a dissimilarity from the normalised overlap.

    Parameters
    ----------
    x, y : array_like of shape (n_samples,)
        Real-valued signals of equal length.
    at : float
        Sample interval in seconds.
    psd : ndarray of shape (2, n_frequencies), optional
        Frequencies in Hz and one-sided PSD values, as in `overlap`.
    window : str, tuple, float or array_like, optional
        Window specification or explicit window values, as in
        `inner_product_weighted`. The default is ``('tukey', 0.5)``.

    Returns
    -------
    float
        Half of one minus the overlap. This is 0 for perfectly aligned signals,
        0.5 for orthogonal signals, and 1 for opposite alignment.

    See Also
    --------
    overlap : Compute the normalised overlap.
    """
    loss = _doverlap_loss(y, at=at, psd=psd, window=window)
    return loss(x)


def _doverlap_loss(
    reference: ArrayLike,
    *,
    at: float,
    psd: NDArray | None = None,
    window: _WindowSpec | ArrayLike = _DEFAULT_OVERLAP_WINDOW,
) -> Callable[[ArrayLike], float]:
    """Prepare the fixed reference only when a candidate needs scoring."""
    compare = None

    def loss(x: ArrayLike) -> float:
        nonlocal compare
        if compare is None:
            compare = _prepare_inner_product(
                reference, at=at, psd=psd, window=window, normalise=True
            )
        return (1 - compare(x)) / 2

    return loss


@overload
def match(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: _WindowSpec | None = ...,
    return_lag: Literal[False] = False
) -> float: ...


@overload
def match(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: _WindowSpec | None = ...,
    return_lag: Literal[True]
) -> tuple[float, tuple[int, float]]: ...


@overload
def match(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: _WindowSpec | None = ...,
    return_lag: bool
) -> float | tuple[float, tuple[int, float]]: ...


def match(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = 1.0,
    psd: ArrayLike | None = None,
    window: _WindowSpec | None = ('tukey', 0.5),
    return_lag: bool = False
) -> float | tuple[float, tuple[int, float]]:
    r"""Compute the cyclic match maximised over time and phase.

    Compute the magnitude of the PSD-weighted, normalised complex correlation
    between two real-valued signals and maximise it over integer-sample cyclic
    delays.

    Parameters
    ----------
    x, y : array_like of shape (n_samples,)
        Real-valued signals of equal length.
    at : float, optional
        Positive, finite sample interval in seconds. The default is 1. With
        unit frequency weights it sets the frequency and lag scales.
    psd : array_like of shape (2, n_frequencies), optional
        At least two strictly increasing, non-negative frequencies in Hz in the
        first row, and non-negative one-sided PSD values in the second row. The
        PSD is interpolated onto the frequency band selected by
        `inner_product_weighted`. By default, use unit frequency weights.
    window : str or tuple or float or None, optional
        Window specification passed to :func:`scipy.signal.windows.get_window`
        and applied to both signals before the FFT. The default is ``('tukey',
        0.5)``. Use None to compare the signals without a window. Windowing can
        affect shift invariance.
    return_lag : bool, optional
        If True, also return the lag at the maximum. A positive lag represents
        delaying `y`, so ``y_delayed[j] = y[(j - lag) % n]`` for a signal of
        length ``n``.

    Returns
    -------
    m : float
        Discrete cyclic match in [0, 1], up to rounding error. Returns zero if
        the band is empty or either signal has zero norm in it.
    lag : tuple of (int, float)
        Signed cyclic lag in samples and seconds. Returned only when
        `return_lag` is True. Both entries are zero when the band is empty or a
        signal has zero norm.

    See Also
    --------
    imatch : Convert the match to a minimisation loss.
    inner_product_weighted : Compute the weighted inner product.
    overlap : Compute a normalised overlap at zero lag and phase shift.

    Notes
    -----
    The zero-frequency bin and the Nyquist bin for even lengths are excluded
    from the correlation and norms after windowing.

    Let :math:`X(f)` and :math:`Y(f)` be the transforms of the windowed signals
    and :math:`S_n(f)` the one-sided PSD. The complex correlation over the
    selected positive-frequency band is

    .. math::

       C_{xy}(\tau) = 4 \int_{f_\min}^{f_\max}
           \frac{X(f)Y^*(f)}{S_n(f)} e^{2\pi i f \tau}\,df.

    The magnitude :math:`|C_{xy}(\tau)|` maximises over a global phase rotation
    at lag :math:`\tau`, with conjugate rotation at negative frequencies to
    preserve real signals. The match is

    .. math::

       M(x, y) = \frac{\max_\tau |C_{xy}(\tau)|}
           {\sqrt{(x|x)(y|y)}}.

    The discrete maximisation uses integer-sample cyclic shifts, without
    sub-sample interpolation or zero-padding for linear correlation.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("'x' and 'y' must be one-dimensional")
    n = x.size
    if n != y.size:
        raise ValueError("both 'x' and 'y' must be of the same length")
    if n < 3:
        raise ValueError("signals must have at least 3 samples")
    if not np.isrealobj(x) or not np.isrealobj(y):
        raise ValueError("inputs must be real-valued")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("inputs must contain only finite values")
    try:
        at = float(at)
    except (TypeError, ValueError) as exc:
        raise ValueError("'at' must be a positive finite number") from exc
    if not np.isfinite(at) or at <= 0:
        raise ValueError("'at' must be a positive finite number")

    # Apply the same window before computing both Fourier transforms.
    if window is not None:
        w = sp.signal.windows.get_window(window, n)
        x = x * w
        y = y * w
    Xf = np.fft.rfft(x)
    Yf = np.fft.rfft(y)
    ff = np.fft.rfftfreq(n, d=at)

    # Only positive frequencies.
    # For even n, the final rfft bin is the (real-valued) Nyquist bin.
    # Exclude 0 Hz and Nyquist from the correlation and norms.
    i_min, i_max = 1, (n + 1) // 2  # upper bound is exclusive

    W_band = 1.0
    if psd is not None:
        psd = np.asarray(psd, dtype=np.float64)
        if psd.ndim != 2 or psd.shape[0] != 2 or psd.shape[1] < 2:
            raise ValueError("'psd' must have shape (2, M), with M >= 2")
        psd_freqs, psd_values = psd
        if (not np.all(np.isfinite(psd))
                or psd_freqs[0] < 0
                or np.any(np.diff(psd_freqs) <= 0)
                or np.any(psd_values < 0)):
            raise ValueError("PSD frequencies must increase, and PSD values "
                             "must be finite and non-negative")
        # Restrict frequency bounds to PSD's available range:
        i_min, i_max = _psd_bin_bounds(
            ff, n_samples=n, f_min=psd_freqs[0], f_max=psd_freqs[-1]
        )

        if i_max <= i_min:
            return (0.0, (0, 0.0)) if return_lag else 0.0

        psd_interp = np.interp(ff[i_min:i_max], psd_freqs, psd_values)
        if np.any(~np.isfinite(psd_interp)) or np.any(psd_interp <= 0):
            raise ValueError("PSD must be finite and strictly positive "
                             "at the included FFT frequencies")
        W_band = 1.0 / psd_interp

    # X's and Y's spectral points to be included.
    Xb = Xf[i_min:i_max]
    Yb = Yf[i_min:i_max]

    # Compute the denominator: √(〈x|x〉 * 〈y|y〉), up to common factors.
    # The common 4*df factor cancels from correlation and both norms.
    nx = np.sum(np.abs(Xb)**2 * W_band)  # ~ 〈x|x〉
    ny = np.sum(np.abs(Yb)**2 * W_band)  # ~ 〈y|y〉
    if nx == 0.0 or ny == 0.0:
        return (0.0, (0, 0.0)) if return_lag else 0.0
    denominator = np.sqrt(nx) * np.sqrt(ny)
    if not np.isfinite(denominator) or denominator == 0.0:
        raise ValueError("non-finite PSD-weighted signal norm")

    # Normalised positive-frequency cross-spectrum.
    cross_spectrum = np.zeros(n, dtype=np.complex128)
    cross_spectrum[i_min:i_max] = (Xb * Yb.conj()) * W_band / denominator

    # Undo the IFFT's 1/n factor to obtain cc[j], approximating C_xy(j * at) / D.
    cc = np.fft.ifft(cross_spectrum) * n
    k = int(np.argmax(np.abs(cc)))
    m = float(np.abs(cc[k]))
    if 1.0 < m < 1.0 + 1e-10:  # guard for numerical roundoff only
        m = 1.0

    if return_lag:
        k_signed = k if k <= n // 2 else k - n
        return m, (k_signed, k_signed * at)
    return m


@overload
def imatch(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: _WindowSpec | None = ...,
    return_lag: Literal[False] = False
) -> float: ...


@overload
def imatch(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: _WindowSpec | None = ...,
    return_lag: Literal[True]
) -> tuple[float, tuple[int, float]]: ...


@overload
def imatch(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: _WindowSpec | None = ...,
    return_lag: bool
) -> float | tuple[float, tuple[int, float]]: ...


def imatch(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = 1.0,
    psd: ArrayLike | None = None,
    window: _WindowSpec | None = ('tukey', 0.5),
    return_lag: bool = False
) -> float | tuple[float, tuple[int, float]]:
    """Compute one minus the cyclic match.

    See :func:`match` for the parameters and defaults.

    Returns
    -------
    loss : float
        One minus the match.
    lag : tuple of (int, float)
        The signed cyclic lag returned by `match`, in samples and seconds.
        Returned only when `return_lag` is True.

    See Also
    --------
    match : Compute the cyclic match and define the lag convention.
    """
    result = match(x, y, at=at, psd=psd, window=window, return_lag=return_lag)
    if isinstance(result, tuple):
        value, lag = result
        return 1 - value, lag
    return 1 - result


def snr(
    strain: ArrayLike,
    *,
    psd: NDArray,
    at: float,
    window: _WindowSpec | ArrayLike = ('tukey', 0.5),
) -> float:
    """Compute the optimal signal-to-noise ratio of a windowed strain.

    Parameters
    ----------
    strain : array_like of shape (n_samples,)
        Real-valued time-domain strain.
    psd : ndarray of shape (2, n_frequencies)
        Frequencies in Hz and one-sided PSD values. The PSD is linearly
        interpolated onto the included FFT bins.
    at : float
        Sample interval in seconds.
    window : str, tuple, float or array_like, optional
        Window specification or explicit window values, as in
        `inner_product_weighted`. The default is ``('tukey', 0.5)``.

    Returns
    -------
    float
        Optimal signal-to-noise ratio in the selected band. Returns zero
        if the band contains no usable FFT bins.

    See Also
    --------
    inner_product_weighted : Define the frequency band and compute the
        weighted inner product whose value for a strain with itself equals
        the squared SNR with the same PSD and window.
    """
    power = inner_product_weighted(strain, strain, at=at, psd=psd, window=window)
    return np.sqrt(power)
