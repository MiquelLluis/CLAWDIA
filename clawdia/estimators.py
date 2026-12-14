"""Metrics for comparing signals and analysing strain."""

from typing import Literal, overload

import numpy as np
import scipy as sp
from numpy.typing import ArrayLike


def mse(x, y):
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


def medse(x, y):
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


def ssim(x, y):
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


def dssim(x, y):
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


def residual_l2_norm(x, y):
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
    return np.linalg.norm(x - y)


def _psd_bin_bounds(ff, n_samples, f_min, f_max):
    """Select positive-frequency FFT bins for a PSD band.

    Parameters
    ----------
    ff : ndarray
        Non-negative bin frequencies from a real FFT.
    n_samples : int
        Length of the signal before transforming.
    f_min, f_max : float
        Lower and upper frequency bounds in Hz.

    Returns
    -------
    start : int
        Inclusive start index for slicing `ff`.
    stop : int
        Exclusive stop index. Excludes the Nyquist bin for even lengths.
    """
    # Begin at the first usable bin covered by the PSD interpolation grid.
    start = max(1, int(np.searchsorted(ff, f_min, side='left')))
    # PyCBC truncates the upper cutoff to a bin index and uses it as the
    # exclusive slice stop. Also exclude the Nyquist bin for even lengths.
    stop = min((n_samples + 1) // 2, int(f_max / ff[1]))
    return start, stop


def inner_product_weighted(x, y, *, at, psd=None, window='hann'):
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
    window : str or tuple or float, optional
        Window specification passed to
        :func:`scipy.signal.windows.get_window`. The default is ``'hann'``.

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
    ns = len(x)
    if ns != len(y):
        raise ValueError("both 'x' and 'y' must be of the same length")
    if not np.isrealobj(x):
        raise ValueError("'x' cannot be complex")
    if not np.isrealobj(y):
        raise ValueError("'y' cannot be complex")
    
    w_array = sp.signal.windows.get_window(window, ns)
    
    hx = at * np.fft.rfft(x * w_array)
    hy = at * np.fft.rfft(y * w_array)
    ff = np.fft.rfftfreq(ns, d=at)
    af = ff[1]  # Frequency spacing

    # Exclude 0 Hz and the even-length Nyquist bin, retaining the odd-length
    # final positive-frequency bin. The upper index is excluded.
    i_min, i_max = 1, (ns + 1) // 2

    if psd is not None:
        # Lowest and highest frequency cut-off taken from the given psd
        f_min, f_max = psd[0][[0,-1]]
        i_min, i_max = _psd_bin_bounds(ff, ns, f_min, f_max)

    if i_max <= i_min:
        return 0.0

    hx = hx[i_min:i_max]
    hy = hy[i_min:i_max]
    ff = ff[i_min:i_max]
    
    # Compute (x|y)
    if psd is None:
        inner = 4 * af * np.sum(hx * hy.conj()).real
    else:
        psd_interp = sp.interpolate.interp1d(*psd, bounds_error=True)(ff)
        inner = 4 * af * np.sum((hx * hy.conj()) / psd_interp).real
    
    return inner


def overlap(x, y, *, at=1.0, psd=None, window=('tukey', 0.5)):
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
    window : str or tuple or float, optional
        Window specification passed to
        :func:`scipy.signal.windows.get_window`. The default is
        ``('tukey', 0.5)``.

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
    x = np.asarray(x)
    y = np.asarray(y)
    inner = lambda a, b: inner_product_weighted(a, b, at=at, psd=psd, window=window)

    with np.errstate(divide='ignore', invalid='ignore'):
        overlap = inner(x, y) / np.sqrt(inner(x, x) * inner(y, y))
        overlap = np.nan_to_num(overlap)

    return float(overlap)


def doverlap(x, y, *, at, psd=None, window=('tukey', 0.5)):
    """Compute a dissimilarity from the normalised overlap.

    Parameters
    ----------
    x, y : array_like of shape (n_samples,)
        Real-valued signals of equal length.
    at : float
        Sample interval in seconds.
    psd : ndarray of shape (2, n_frequencies), optional
        Frequencies in Hz and one-sided PSD values, as in `overlap`.
    window : str or tuple or float, optional
        Window specification passed to
        :func:`scipy.signal.windows.get_window`. The default is
        ``('tukey', 0.5)``.

    Returns
    -------
    float
        Half of one minus the overlap. This is 0 for perfectly aligned signals,
        0.5 for orthogonal signals, and 1 for opposite alignment.

    See Also
    --------
    overlap : Compute the normalised overlap.
    """
    return (1 - overlap(x, y, at=at, psd=psd, window=window)) / 2


@overload
def match(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: str | tuple | float | None = ...,
    return_lag: Literal[False] = False
) -> float: ...


@overload
def match(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: str | tuple | float | None = ...,
    return_lag: Literal[True]
) -> tuple[float, tuple[int, float]]: ...


@overload
def match(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: str | tuple | float | None = ...,
    return_lag: bool
) -> float | tuple[float, tuple[int, float]]: ...


def match(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = 1.0,
    psd: ArrayLike | None = None,
    window: str | tuple | float | None = ('tukey', 0.5),
    return_lag: bool = False
) -> float | tuple[float, tuple[int, float]]:
    """Cyclic time/phase-maximised match between two real-valued signals.

    Computes the PSD-weighted, normalised complex positive-frequency
    correlation, maximised over integer-sample cyclic time shifts. Its
    magnitude analytically maximises over an arbitrary global phase rotation
    of the positive-frequency components (with conjugate rotation of negative
    frequencies to keep the time-domain signals real).

    The comparison uses the windowed signals over the selected frequency band.
    0 Hz and Nyquist (for even lengths) are excluded from both the
    correlation and the norms. The final rFFT bin for odd lengths is eligible
    for inclusion.
    Exclusion is applied after windowing, without subtracting the input means.

    The continuous definition whose discrete approximation is computed is:

        M(x,y) = max_τϕ 〈x|y(τ,ϕ)〉 / D,       D = √(〈x|x〉 * 〈y|y〉)

    Here y(τ,ϕ) is y delayed by τ and phase-rotated by ϕ. With X(f) and Y(f)
    denoting the Fourier transforms of the windowed signals, we define the
    PSD-weighted cross-spectrum and its complex positive-frequency correlation:

        P_xy(f) = X(f) Y*(f) / S_n(f)
        C_xy(τ) = 4 ∫_[f_min,f_max] P_xy(f) exp(+2πifτ) df

    At each fixed lag τ, phase can be maximised analytically:

        max_ϕ 〈x | y(τ,ϕ)〉 = |C_xy(τ)|    ⟶    M(x,y) = max_τ |C_xy(τ)| / D

    In code, ``cross_spectrum`` contains the normalised discrete spectral
    coefficients after cancelling common factors. The resulting ``cc[j]``
    approximates ``C_xy(j * at) / D``; the time search uses cyclic sample lags.

    Parameters
    ----------
    x, y : array_like
        One-dimensional, real-valued signals of the same length (at least 3).
    at : float, optional
        Sample time step in seconds; must be positive. It only sets the
        frequency/lag scales when `psd` is None.
    psd : array_like, shape (2, M), optional
        If given, weights the frequency-domain inner product. The first row
        contains strictly increasing frequencies in Hz, the second row the
        one-sided PSD samples. The PSD is linearly interpolated onto the FFT
        frequencies. The PSD bounds select the same bins as in
        ``inner_product_weighted``. PSD values must be positive and finite at
        the included FFT frequencies.
        If None, flat frequency weighting is used (appropriate for signals
        consistently whitened using the same PSD).
    window : str | tuple | float | None, optional
        A scipy.signal window specification, applied equally to x and y
        before the FFT. If None, do not window. Windowing changes the signals
        being compared and can affect shift invariance.
    return_lag : bool, optional
        If True, also return (lag_samples, lag_seconds) at the maximum.
        Positive lag means delaying y: y_lag[j] = y[(j - lag) % n].

    Returns
    -------
    m : float
        Discrete cyclic match in [0, 1] (up to floating-point roundoff).
        Returns 0 if the analysed band is empty or either signal has zero
        norm in that band; the lag is then set to 0 by convention.
    (k, tau) : tuple[int, float], optional
        Signed cyclic lag and its value in seconds (only if return_lag=True).

    Notes
    -----
    The time maximisation is restricted to integer-sample cyclic shifts.
    No sub-sample interpolation or linear (zero-padded) correlation is used.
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
        i_min, i_max = _psd_bin_bounds(ff, n, psd_freqs[0], psd_freqs[-1])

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
    window: str | tuple | float | None = ...,
    return_lag: Literal[False] = False
) -> float: ...


@overload
def imatch(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: str | tuple | float | None = ...,
    return_lag: Literal[True]
) -> tuple[float, tuple[int, float]]: ...


@overload
def imatch(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = ...,
    psd: ArrayLike | None = ...,
    window: str | tuple | float | None = ...,
    return_lag: bool
) -> float | tuple[float, tuple[int, float]]: ...


def imatch(
    x: ArrayLike,
    y: ArrayLike,
    *,
    at: float = 1.0,
    psd: ArrayLike | None = None,
    window: str | tuple | float | None = ('tukey', 0.5),
    return_lag: bool = False
) -> float | tuple[float, tuple[int, float]]:
    """Return one minus `match`, preserving its lag when requested."""
    result = match(x, y, at=at, psd=psd, window=window, return_lag=return_lag)
    if isinstance(result, tuple):
        value, lag = result
        return 1 - value, lag
    return 1 - result


def snr(strain, *, psd, at, window=('tukey',0.5)):
    """Optimal signal-to-noise ratio of the windowed strain.

    The zero-frequency (0 Hz) bin and, for even signal lengths, the Nyquist
    bin are excluded after windowing.
    The PSD bounds select the same bins as in ``inner_product_weighted``,
    including PyCBC's downward rounding of the exclusive upper bin index.
    Returns 0 if the analysed band contains no usable bins.

    With the same PSD, window, and included bins, the squared SNR equals
    ``inner_product_weighted(strain, strain, ...)``.
    """
    # rFFT
    strain = np.asarray(strain)
    ns = len(strain)
    if isinstance(window, tuple):
        window = sp.signal.windows.get_window(window, ns)
    else:
        window = np.asarray(window)
    hh = np.fft.rfft(strain * window)
    ff = np.fft.rfftfreq(ns, d=at)
    af = ff[1]  # Frequency spacing

    # Lowest and highest frequency cut-offs taken from the given psd.
    f_min, f_max = psd[0][[0,-1]]
    i_min, i_max = _psd_bin_bounds(ff, ns, f_min, f_max)
    if i_max <= i_min:
        return 0.0

    hh = hh[i_min:i_max]
    ff = ff[i_min:i_max]

    # SNR
    psd_interp = sp.interpolate.interp1d(*psd, bounds_error=True)(ff)
    sum_ = np.sum(np.abs(hh)**2 / psd_interp)
    snr = np.sqrt(4 * at**2 * af * sum_)

    return snr


def find_merger(h: np.ndarray) -> int:
    """Estimate the index position of the merger in the given strain.
    
    This could be done with a better estimation model, like a gaussian in
    the case of binary mergers. However for our current project this does not
    make much difference.
    
    """
    return int(np.argmax(np.abs(h)))
