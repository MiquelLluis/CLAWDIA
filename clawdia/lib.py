"""General-purpose utilities for CLAWDIA."""

import warnings
from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray

# Default values same as Scipy's `optimize._zeros_py.py` module.
# Ref: https://github.com/scipy/scipy/blob/v1.15.0/scipy/optimize/_zeros_py.py
_xtol = 2e-12
_rtol = 4 * float(np.finfo(float).eps)


class BoundaryError(ValueError):
    """Indicate an interval that fails to bracket a zero boundary."""


def abs_normalise(array, axis=-1):
    """Normalise an array in place by its maximum absolute value.

    Parameters
    ----------
    array : ndarray
        Writable floating-point or complex array to modify. NaNs in the
        result, including those from all-zero slices, are replaced with zero.
    axis : None or int or tuple of int, optional
        Axis or axes over which to compute the maximum. The default is the
        last axis. If None, use the whole array.

    See Also
    --------
    l2_normalise : Normalise using the Euclidean norm.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        array /= np.max(np.abs(array), axis=axis, keepdims=True)
        np.nan_to_num(array, copy=False)


def confusion_percent_int(C: np.ndarray) -> np.ndarray:
    """Convert counts to integer row-wise percentages.

    Parameters
    ----------
    C : array_like of shape (n_rows, n_columns)
        Confusion matrix containing non-negative counts.

    Returns
    -------
    ndarray of shape (n_rows, n_columns)
        Integer percentages. Each nonempty row sums to 100 and rows with
        zero total remain all zeros.

    Notes
    -----
    Percentages are rounded down first. The remaining percentage points
    are assigned to the largest fractional remainders, with ties resolved
    in favour of the lower column index.
    """
    C = np.asarray(C)
    if C.ndim != 2:
        raise ValueError("C must be a 2D array (confusion matrix).")
    if np.any(C < 0):
        raise ValueError("C must have non-negative counts.")

    n_rows, n_cols = C.shape
    out = np.zeros((n_rows, n_cols), dtype=int)

    row_sums = C.sum(axis=1)
    for i in range(n_rows):
        n = row_sums[i]
        if n == 0:
            continue

        exact = (C[i] * 100.0) / n
        base = np.floor(exact).astype(int)

        remainder = exact - base
        need = int(100 - base.sum())  # number of +1s to distribute (should be >= 0)

        if need > 0:
            # Sort by remainder desc, then by column index asc for deterministic ties
            order = np.lexsort((np.arange(n_cols), -remainder))
            base[order[:need]] += 1

        out[i] = base

    return out


def l2_normalise(array, axis=-1):
    """Normalise an array in place by its L2 norm.

    Parameters
    ----------
    array : ndarray
        Writable floating-point or complex array to modify. NaNs in the
        result, including those from all-zero slices, are replaced with zero.
    axis : None or int or tuple of int, optional
        Axis along which to compute vector norms, or a pair of axes along
        which to compute Frobenius norms. The default is the last axis.
        If None, compute the norm over the flattened array.

    See Also
    --------
    abs_normalise : Normalise using the maximum absolute value.
    """
    _l2_normalise_with_norms(array, axis)


def _l2_normalise_with_norms(array, axis):
    """Normalise in place and return the original L2 norms with axes retained."""
    with np.errstate(divide='ignore', invalid='ignore'):
        norms = np.linalg.norm(array, axis=axis, keepdims=True)
        array /= norms
        np.nan_to_num(array, copy=False)
    return norms


def semibool_bisect(f, a, b, args=(), xtol=_xtol, rtol=_rtol, maxiter=100, verbose=False):
    """Semi-boolean bisection method for solving ``f(x)``.

    Find the boundary point ``x0`` in the interval [a, b] using a modified
    bisection method such that:

    - ``f(x) > 0 for x <= x0``
    - ``f(x) == 0 for x > x0``

    or vice versa. One of the two endpoints of the interval [a, b] must
    satisfy ``f(x) = 0``.
    The method iteratively narrows down the interval [a, b] until the
    solution is found to within the specified tolerances `xtol` and `rtol`, or
    the maximum number of iterations is reached.
    
    This algorithm is based on the `scipy.optimize.bisect` method, but includes
    modifications for this specific boundary behavior.

    Parameters
    ----------
    f : callable
        A continuous function of a single variable, ``f(x)``. The function must
        accept a single positional argument and any additional arguments via
        `args`.
    a : float
        Lower bound of the interval [a, b].
    b : float
        Upper bound of the interval [a, b].
    args : tuple, optional
        Additional arguments to pass to the function `f`.
    xtol : float, optional
        Absolute tolerance for the solution. Default is ``2e-12``.
    rtol : float, optional
        Relative tolerance for the solution. Default is `_rtol`.
    maxiter : int, optional
        Maximum number of iterations to perform. Must be positive. Default is 100.
    verbose : bool, optional
        If `True`, prints the progress of each iteration, including the
        evaluation of ``f(x)`` at the midpoint. Default is `False`.

    Returns
    -------
    solver_stats : dict
        A dictionary containing information about the solution:
        
        - `x` : float
           The last point where ``f(x) != 0``. Approximates the boundary point
           `x0`.
        - `f` : float
           The value of ``f(x)`` at the solution.
        - `converged` : bool
           Indicates whether the algorithm converged to a solution.
        - `niters` : int
           The number of iterations performed.
        - `funcalls` : int
           The total number of function evaluations.

    Raises
    ------
    BoundaryError
        If the initial interval [a, b] does not satisfy the condition that
        one endpoint evaluates to ``f(x) = 0``.
    ValueError
        If the function is not continuous or if `a` and `b` are not proper
        bounds. Also raised if `maxiter` is less than one.

    Notes
    -----
    - The `xtol` parameter controls the absolute precision of the solution,
      while the `rtol` parameter ensures relative precision with respect to the
      value of `x`.
    - This method assumes that ``f(x)`` contains exactly one boundary point
      within [a, b].

    Examples
    --------
    >>> def f(x):
    ...     return 0 if x < 2 else x
    >>> result = semibool_bisect(f, 0, 4)
    >>> print(result['x'])
    2.0
    >>> print(result['converged'])
    True

    """
    if maxiter < 1:
        raise ValueError("`maxiter` must be > 0")

    fa = f(a, *args)
    fb = f(b, *args)
    solver_stats = {'funcalls': 2}
    if (fa*fb != 0) or (fa == fb == 0):
        raise BoundaryError("There isn't a boundary point in the 0 zone")
    if fa == 0:
        a, b = b, a
        fa, fb = fb, fa
    
    dm = b - a
    for i in range(maxiter):
        dm *= 0.5
        xm = a + dm
        if verbose:
            print(f" iteration {i}, evaluating f({xm}) ...")
        fm = f(xm, *args)
        solver_stats['funcalls'] += 1
        if fm != 0:
            a = xm
            fa = fm
        if abs(dm) < xtol + rtol*abs(xm):
            solver_stats['converged'] = True
            solver_stats['niters'] = i + 1
            solver_stats['x'] = a  # Last point where f(x) != 0
            solver_stats['f'] = fa
            return solver_stats

    # Not converged
    solver_stats['converged'] = False
    solver_stats['niters'] = int(maxiter)
    solver_stats['x'] = a
    solver_stats['f'] = fa
    
    return solver_stats


def _patch_grid(signal_length, patch_size, step, allow_padding):
    """Return the number of regularly spaced patches and the right padding.

    Returns
    -------
    n_patches : int
        Number of patches per signal before applying any extraction limits.
    padding : int
        Number of zero samples to append to the right of each signal.
    """
    if isinstance(patch_size, (bool, np.bool_)) or not isinstance(
        patch_size, (int, np.integer)
    ) or patch_size <= 0:
        raise ValueError("'patch_size' must be a positive integer")
    if isinstance(step, (bool, np.bool_)) or not isinstance(
        step, (int, np.integer)
    ) or step <= 0:
        raise ValueError("'step' must be a positive integer")

    patch_size = int(patch_size)
    step = int(step)
    span = signal_length - patch_size
    if allow_padding:
        n_steps = (max(span, 0) + step - 1) // step
        padded_length = patch_size + n_steps * step
        return n_steps + 1, padded_length - signal_length
    return span // step + 1, 0


@overload
def extract_patches(
    signals, *, patch_size, n_patches=None, random_state=None,
    step=1, limits=None, patch_min=1, l2_normed=False,
    return_norm_coefs: Literal[True], allow_allzeros=True,
    allow_padding=False
) -> tuple[NDArray, NDArray]: ...


@overload
def extract_patches(
    signals, *, patch_size, n_patches=None, random_state=None,
    step=1, limits=None, patch_min=1, l2_normed=False,
    return_norm_coefs: Literal[False] = False, allow_allzeros=True,
    allow_padding=False
) -> NDArray: ...


def extract_patches(
    signals, *, patch_size, n_patches=None, random_state=None,
    step=1, limits=None, patch_min=1, l2_normed=False,
    return_norm_coefs: bool = False, allow_allzeros=True,
    allow_padding=False
) -> tuple[NDArray, NDArray] | NDArray:
    """Extract patches from 'signals'.

    TODO

    Note that if randomly selected, it is not prevented to repeat patches.

    PARAMETERS
    ----------
    signals: ndarray
        If 2d-array, must be in C-contiguous order with shape
        (n_signals, l_signal).

    patch_size: int
        Length of the patches to extract.

    limits: ndarray, optional
        Limit(s) in 'signals' such that:
            
            ```
            i0, i1 = limits[i_signal]
            signal = signals[i_signal, i0:i1]
            ```

    patch_min: int, optional
        When 'limits' are given, patch_min is the minimum samples inside the
        limits to be included in the extracted patches.
        Defaults to 1.

    n_patches: int, optional
        Total number of patches to extract. If None (default) extract the
        maximum amount.

    random_state: {None, int, array_like[ints], SeedSequence, BitGenerator, Generator}, optional
        Given to 'numpy.random.PCG64(random_state)'.

    step: int, optional
        Minimum windowing step (separation between patches).

    l2_normed: bool, optional
        If True will norm each patch to its L2 norm. False by default.

    return_norm_coefs: bool, optional
        If True, return also the coefficients used to normalise the signals
        (useful for when 'signals' come from a windowed signal that will be
        reassembled afterwards).
        False by default.

    allow_allzeros: bool, optional
        If False, exclude all-zero patches. Random extraction samples only
        from signals with an eligible nonzero window. A request for patches
        raises ValueError if every eligible window is all zero.

    allow_padding: bool, optional
        If True, right-pad signals with zeros so the final patch covers the
        original last sample. False by default, in which case an incomplete
        trailing interval is omitted.
    
    """
    signals = np.asarray(signals)
    if signals.ndim not in (1, 2):
        raise ValueError("'signals' must be a 1d- or 2d-array")
    max_pps, padding = _patch_grid(signals.shape[-1], patch_size, step, allow_padding)
    if n_patches is not None and (
        isinstance(n_patches, (bool, np.bool_))
        or not isinstance(n_patches, (int, np.integer))
        or n_patches < 0
    ):
        raise ValueError("'n_patches' must be a non-negative integer or None")
    if isinstance(patch_min, (bool, np.bool_)) or not isinstance(
        patch_min, (int, np.integer)
    ) or not 1 <= patch_min <= patch_size:
        raise ValueError("'patch_min' must be an integer between 1 and 'patch_size'")

    if signals.ndim == 1:
        signals = signals[np.newaxis, :]

    n_signals, original_length = signals.shape
    if original_length == 0:
        raise ValueError("'signals' must contain at least one sample")
    if patch_size > original_length and not allow_padding:
        raise ValueError(
            "'patch_size' cannot exceed the signal length unless "
            "'allow_padding' is True"
        )

    if limits is not None:
        limits = np.asarray(limits)
        if limits.shape != (n_signals, 2):
            raise ValueError(
                f"'limits' must have shape ({n_signals}, 2); got {limits.shape}"
            )
        if not np.issubdtype(limits.dtype, np.integer):
            raise TypeError("'limits' must contain integer indices")
        if np.any(limits[:, 0] < 0) or np.any(limits[:, 1] > original_length):
            raise ValueError("'limits' indices must lie within each signal")
        if np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("each lower limit must be smaller than its upper limit")
        if patch_min > np.min(np.diff(limits, axis=1)):
            raise ValueError(
                "there is at least one signal according to its 'limits' shorter"
                " than 'patch_min'"
            )
    if not allow_allzeros and not signals.any():
        raise ValueError(
            "'allow_allzeros' is False, but 'signals' contains only zeros. "
            "Random patch extraction would result in an infinite loop."
        )

    # Compute the maximum patches per signal that can be obtained with the
    # given 'step' ignoring the limits.

    rng = np.random.Generator(np.random.PCG64(random_state))
    if padding:
        signals = np.pad(signals, ((0, 0), (0, padding)))
    elif not allow_padding and limits is None and n_signals == 1:
        trailing = (original_length - int(patch_size)) % int(step)
        if trailing:
            warnings.warn(
                "'signals' cannot be fully divided into patches, the last"
                f" {trailing} bins of each signal will be left out",
                RuntimeWarning
            )
    l_signals = signals.shape[1]

    # Compute the maximum TOTAL number of patches and the limits from where to
    # extract patches for each signal.

    if limits is None:
        window_limits = [(0, l_signals-patch_size+1)] * n_signals
        max_patches = max_pps * n_signals
    
    else:
        window_limits = []
        max_patches = 0
        for p0, p1 in limits:
            p0 += patch_min - patch_size
            # The last eligible start is included, so use an exclusive stop.
            p1 -= patch_min - 1
            p0 = max(p0, 0)
            p1 = min(p1, l_signals - patch_size + 1)
            
            window_limits.append((p0, p1))
            max_patches += len(range(p0, p1, step))

    if n_patches is None:
        n_patches = max_patches
    
    elif n_patches > max_patches:
        raise ValueError(
            f"the keyword argument 'n_patches' ({n_patches}) exceeds"
            f" the maximum number of patches that can be extracted ({max_patches})."
        )
    
    
    
    patches = np.empty((n_patches, patch_size), dtype=signals.dtype)

    # Extract all possible patches.
    if n_patches == max_patches:
        if allow_allzeros:
            k = 0
            for i in range(n_signals):
                p0, p1 = window_limits[i]
                for j in range(p0, p1, step):
                    patches[k] = signals[i, j:j+patch_size]
                    k += 1
        else:
            # Discard all-zero patches; shrink output accordingly.
            collected = []
            for i in range(n_signals):
                p0, p1 = window_limits[i]
                for j in range(p0, p1, step):
                    patch = signals[i, j:j+patch_size]
                    if patch.any():
                        collected.append(patch)
            if collected:
                patches = np.vstack(collected).astype(signals.dtype, copy=False)
            else:
                raise ValueError(
                    "no non-zero patches could be extracted with the given "
                    "signals, limits and parameters (all patches are all-zero)"
                )
            n_patches = patches.shape[0]
    
    # Extract a limited number of patches randomly selected.
    elif n_patches:
        eligible_signals = range(n_signals)
        if not allow_allzeros:
            # The possible windows jointly cover the samples from the first
            # window's start to the last window's end.
            eligible_signals = [
                i for i, (start, stop) in enumerate(window_limits)
                if start < stop and signals[i, start:stop + patch_size - 1].any()
            ]
            if not eligible_signals:
                raise ValueError(
                    "no non-zero patches could be extracted with the given "
                    "signals, limits and parameters (all patches are all-zero)"
                )
        for k in range(n_patches):
            i = eligible_signals[rng.integers(0, len(eligible_signals))]
            j = rng.integers(*window_limits[i])
            signal_aux = signals[i, j:j+patch_size]
            if not allow_allzeros:
                while not signal_aux.any():
                    j = rng.integers(*window_limits[i])
                    signal_aux = signals[i, j:j+patch_size]
            patches[k] = signal_aux

    if l2_normed:
        coefs = _l2_normalise_with_norms(patches, axis=1).ravel()
    elif return_norm_coefs:
        coefs = np.ones(n_patches)

    return (patches, coefs) if return_norm_coefs else patches


def merge_patches(patches, step):
    """Reassemble a signal by averaging overlapping patches.

    Parameters
    ----------
    patches : array_like of shape (n_patches, patch_size)
        Nonempty sequence of patches in start order, with a floating or
        complex dtype.
    step : int
        Spacing in samples between consecutive patches. Must be between one
        and the patch length, inclusive.

    Returns
    -------
    ndarray
        Merged signal of length ``(n_patches - 1) * step + patch_size``.

    See Also
    --------
    extract_patches : Extract patches from a signal.
    """
    patches = np.asarray(patches)
    if patches.ndim != 2 or patches.shape[0] == 0 or patches.shape[1] == 0:
        raise ValueError("'patches' must be a non-empty 2d-array")
    if isinstance(step, (bool, np.bool_)) or not isinstance(
        step, (int, np.integer)
    ) or not 1 <= step <= patches.shape[1]:
        raise ValueError(
            "'step' must be a positive integer no larger than the patch length"
        )

    n_patches, l_patches = patches.shape
    total_len = (n_patches - 1) * step + l_patches

    reconstructed = np.zeros(total_len, dtype=patches.dtype)
    normaliser = np.zeros_like(reconstructed)
    for i in range(n_patches):
        reconstructed[i*step:i*step+l_patches] += patches[i]
        normaliser[i*step:i*step+l_patches] += 1
    reconstructed /= normaliser

    return reconstructed
