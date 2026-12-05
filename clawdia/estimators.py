"""
Estimators and metrics for signal analysis and comparison.

This module provides a variety of functions to compute statistical and signal-processing 
metrics, such as mean squared error, structural similarity index, overlaps, 
signal-to-noise ratios, and others. While some functions are specifically designed for 
gravitational-wave signal analysis, they can also be applied to broader signal-processing 
contexts.

"""
import numpy as np
import scipy as sp



def mse(x, y):
    """Mean Squared Error."""
    return float(np.mean((x-y)**2))


def medse(x, y):
    """Median Squared Error."""
    return float(np.median((x-y)**2))


def ssim(x, y):
    """Structural Similarity Index Measure (SSIM).

    Compute the Structural Similarity Index Measure (SSIM) between two
    arrays, `x` and `y`. SSIM is a perceptual metric that quantifies the
    similarity between two signals or images, accounting for luminance,
    contrast, and structure [1]_, [2]_.

    Reference values:

         1 → Perfect similarity.
         0 → No similarity.
        -1 → Perfect anti-correlation.

    Parameters
    ----------
    x : array_like
        Input signal or image. Must be of the same shape as `y`.
    y : array_like
        Input signal or image. Must be of the same shape as `x`.

    Returns
    -------
    res : float
        The Structural Similarity Index Measure between the signals `x` and `y`.

    References
    ----------
    .. [1] Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). 
        Image quality assessment: From error visibility to structural similarity. 
        IEEE Transactions on Image Processing, 13(4), 600-612.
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
    """Structural Dissimilarity.
    
    Reference values:

        0 → Perfect correlation.
        ½ → No correlation.
        1 → Perfect anticorrelation.
    """
    return (1 - ssim(x, y)) / 2


def issim(x, y):
    """Inverse Structural SimilarityIndex Measure.
    
    In this case:

        -  1: Perfect anti-correlation.

        -  0: No similarity.

        - -1: Perfect similarity.

    Useful as a loss function to perform minimization.
        
    """
    return -ssim(x, y)


def residual(x, y):
    """Norm of the difference between 'x' and 'y'."""
    return np.linalg.norm(x - y)


def softmax(x, axis=None):
    """Softmax probability distribution."""
    coefs = np.exp(x)
    return coefs / coefs.sum(axis=axis, keepdims=True)


def _positive_frequency_weights(n_samples, at, psd):
    """Return the usable rFFT bins and their inverse PSD weights."""
    if not np.isfinite(at) or at <= 0:
        raise ValueError("'at' must be a positive finite number")
    start, stop = 1, (n_samples + 1) // 2
    if psd is None:
        return slice(start, stop), 1.0

    psd = np.asarray(psd)
    if psd.ndim != 2 or psd.shape[0] != 2 or psd.shape[1] < 2:
        raise ValueError("'psd' must have shape (2, M), with M >= 2")
    psd_freqs, psd_values = psd
    if not np.all(np.isfinite(psd_freqs)) or np.any(np.diff(psd_freqs) <= 0):
        raise ValueError("PSD frequencies must be finite and strictly increasing")

    frequencies = np.fft.rfftfreq(n_samples, d=at)
    start = max(start, np.searchsorted(frequencies, psd_freqs[0], side='left'))
    stop = min(stop, np.searchsorted(frequencies, psd_freqs[-1], side='right'))
    band = slice(start, stop)
    power = np.interp(frequencies[band], psd_freqs, psd_values)
    if np.any(~np.isfinite(power) | (power <= 0)):
        raise ValueError("PSD must be finite and positive at the included FFT bins")
    return band, 1 / power


def inner_product_weighted(x, y, *, at, psd=None, window='hann'):
    """Compute the weighted inner product (x|y) between two signals.

    Parameters
    ----------
    x, y : ndarray
        Real one-dimensional signals of the same length.
    at : float
        Sample time step in seconds.
    psd : array-like, optional
        One-sided noise PSD with frequencies in the first row and powers
        in the second. It is interpolated onto FFT bins within its bounds.
    window : str, tuple, ndarray or None, optional
        Window applied to both signals. With None, use the unwindowed signals.

    Notes
    -----
    After windowing, the zero-frequency bin and the Nyquist bin for even
    lengths are excluded. Both PSD endpoints are eligible when they coincide
    with an included bin. The frequency spacing is computed before cropping.
    With the same PSD and window, the inner product of a signal with itself
    equals its squared SNR.

    References
    ----------
    [1]: Eq. 12, DOI: 10.48550/arxiv.2210.06194
    """
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or x.size == 0:
        raise ValueError("'x' and 'y' must be nonempty one-dimensional signals")
    if x.size != y.size:
        raise ValueError("both 'x' and 'y' must be of the same length")
    if not np.isrealobj(x):
        raise ValueError("'x' cannot be complex")
    if not np.isrealobj(y):
        raise ValueError("'y' cannot be complex")

    band, weights = _positive_frequency_weights(x.size, at, psd)
    if band.stop <= band.start:
        return 0.0

    if window is None:
        window = 1.0
    elif isinstance(window, (str, tuple)) or np.isscalar(window):
        window = sp.signal.windows.get_window(window, x.size)

    hx = at * np.fft.rfft(x * window)[band]
    hy = hx if x is y else at * np.fft.rfft(y * window)[band]
    df = 1 / (x.size * at)
    return float(4 * df * np.sum(hx * hy.conj() * weights).real)


def overlap(x, y, *, at=1, psd=None, window=('tukey', 0.5)):
    """Compute the Overlap between two signals:
        O = (x|y) / sqrt((x|x) · (y|y))

    Reference values:

         1 → Perfect correlation.
         0 → No correlation.
        -1 → Perfect anticorrelation.

    Parameters
    ----------
    x, y: array
        Signals to compare.

    at: float
        Sample time step. Leave as `at=1` if signals in whitened space.

    psd: 2d-array, optional
        PSD to weight the overlap, will be linearly interpolated to the right
        frequencies.

            psd[0] = frequencies
            psd[1] = psd samples
    
    References
    ----------
    [1]: Badger C. et al., 2022 (10.48550/arxiv.2210.06194)
    """
    x = np.asarray(x)
    y = np.asarray(y)
    inner = lambda a, b: inner_product_weighted(a, b, at=at, psd=psd, window=window)

    with np.errstate(divide='ignore', invalid='ignore'):
        overlap = inner(x, y) / np.sqrt(inner(x, x) * inner(y, y))
        overlap = np.nan_to_num(overlap)

    return float(overlap)


def doverlap(x, y, *, at, psd=None, window=('tukey', 0.5)):
    """Compute the Overlap pseudo-distance.
    
    Useful to use the overlap as loss function.

    Reference values:

        0 → Perfect correlation.
        ½ → No correlation.
        1 → Perfect anticorrelation.

    Parameters
    ----------
    x, y: array
        Signals to compare.

    at: float
        Sample time step.

    psd: 2d-array, optional
        PSD to weight the overlap, will be linearly interpolated to the right
        frequencies.

            psd[0] = frequencies
            psd[1] = psd samples
    """
    return (1 - overlap(x, y, at=at, psd=psd, window=window)) / 2


def match(x, y, *, at=1, psd=None, window=('tukey', 0.5), return_lag=False):
    """Time/phase–maximised match between two (whitened) signals.

    This computes the PSD-weighted, normalised inner product maximised over
    a cyclic time shift (lag) and over phase (by taking the absolute value).

    TODO: The values don't seem to match exactly PyCBC's `match` function. Check.

    Parameters
    ----------
    x, y : ndarray
        Signals to compare (same length).
    at : float
        Sample time step (seconds).
    psd : 2d-array, optional
        If given, weights the frequency-domain inner product; linearly
        interpolated to FFT frequencies. psd[0]=freqs, psd[1]=PSD samples.
        If None, the signal is assumed to be whitened, and therefore `at` can
        be left `at=1` since it cancels out.
    window : str | tuple, optional
        Any scipy.signal window spec; applied equally to x and y.
    return_lag : bool, optional
        If True, also return (lag_samples, lag_seconds) at which the maximum
        match is attained (cyclic correlation notion).

    Returns
    -------
    m : float
        Match in [0, 1].
    (k, tau) : tuple[int, float], optional
        Index lag and time lag in seconds (only if return_lag=True).
    """
    x = np.asarray(x)
    y = np.asarray(y)

    n = len(x)
    if n != len(y):
        raise ValueError("both 'x' and 'y' must be of the same length")
    if not np.isrealobj(x) or not np.isrealobj(y):
        raise ValueError("inputs must be real-valued")

    # Window and FFT
    w = sp.signal.windows.get_window(window, n)
    Xf = np.fft.rfft(x * w)
    Yf = np.fft.rfft(y * w)
    ff = np.fft.rfftfreq(n, d=at)

    # Optional band-limit from PSD
    if psd is not None:
        f_min, f_max = psd[0][[0, -1]]
        i_min = np.searchsorted(ff, f_min, side='left')
        i_max = np.searchsorted(ff, f_max, side='right')
    else:
        i_min, i_max = 0, Xf.size
    if i_max - i_min <= 0:
        return (0.0, (0, 0.0)) if return_lag else 0.0

    df = ff[1] - ff[0] if ff.size > 1 else 1.0 / (n * at)

    # Weighting (flat for whitened data)
    if psd is None:
        W_band = 1.0
    else:
        psd_interp = sp.interpolate.interp1d(*psd, bounds_error=True)(ff[i_min:i_max])
        W_band = 1.0 / psd_interp

    Xb = Xf[i_min:i_max]
    Yb = Yf[i_min:i_max]

    # Norms <x|x>, <y|y> (on the band)
    nx = 4.0 * df * np.sum((Xb * Xb.conj() * W_band).real)
    ny = 4.0 * df * np.sum((Yb * Yb.conj() * W_band).real)
    denom = np.sqrt(nx * ny)
    if not np.isfinite(denom) or denom == 0.0:
        return (0.0, (0, 0.0)) if return_lag else 0.0

    # Cross-spectrum on the band
    Xcross_band = (Xb * Yb.conj()) * W_band

    # ---- Correct one-sided scaling for irfft ----
    Z = np.zeros(n // 2 + 1, dtype=np.complex128)
    Z[i_min:i_max] = (4.0 * df / denom) * Xcross_band

    # Halve all interior bins; keep DC (0) and Nyquist (if present) unhalved
    weights = np.full_like(Z, 0.5, dtype=np.float64)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    Z *= weights
    # ---------------------------------------------

    # Correlation vs cyclic lag (irfft has 1/n)
    cc = np.fft.irfft(Z, n=n) * n

    k = int(np.argmax(np.abs(cc)))
    m = float(np.abs(cc[k]))
    # tiny numerical guard
    if 1.0 < m < 1.0 + 1e-10:
        m = 1.0

    if return_lag:
        # map to signed lag
        k_signed = k if k <= n // 2 else k - n
        tau = k_signed * at
        return m, (k_signed, tau)
    return m


def imatch(x, y, *, at=1, psd=None, window=('tukey', 0.5), return_lag=False):
    """Return one minus the match, preserving the lag when requested."""
    result = match(x, y, at=at, psd=psd, window=window, return_lag=return_lag)
    if return_lag:
        value, lag = result
        return 1 - value, lag
    return 1 - result


def snr(strain, *, psd, at, window=('tukey',0.5)):
    """Compute optimal SNR with the weighted inner product's frequency bins.

    The standalone FFT calculation uses the same PSD bounds, excluding DC
    and the Nyquist bin for even lengths. With the same PSD and window,
    its square equals the weighted inner product of the strain with itself.
    """
    strain = np.asarray(strain)
    if strain.ndim != 1 or strain.size == 0 or not np.isrealobj(strain):
        raise ValueError("'strain' must be a nonempty one-dimensional real signal")

    band, weights = _positive_frequency_weights(strain.size, at, psd)
    if band.stop <= band.start:
        return 0.0

    if window is None:
        window = 1.0
    elif isinstance(window, (str, tuple)) or np.isscalar(window):
        window = sp.signal.windows.get_window(window, strain.size)

    spectrum = np.fft.rfft(strain * window)[band]
    df = 1 / (strain.size * at)
    weighted_power = np.sum(np.abs(spectrum)**2 * weights)
    return np.sqrt(4 * at**2 * df * weighted_power)


def find_merger(h: np.ndarray) -> int:
    """Estimate the index position of the merger in the given strain.
    
    This could be done with a better estimation model, like a gaussian in
    the case of binary mergers. However for our current project this does not
    make much difference.
    
    """
    return np.argmax(np.abs(h))
