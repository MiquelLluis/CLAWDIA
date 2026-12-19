"""General-purpose utilities for CLAWDIA."""

import warnings
from collections.abc import Callable
from typing import Any, Literal, TypeAlias, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

PCG64Seed: TypeAlias = (
    int
    | list[int]
    | tuple[int, ...]
    | NDArray[np.integer[Any]]
    | np.random.SeedSequence
    | None
)

# Default values same as Scipy's `optimize._zeros_py.py` module.
# Ref: https://github.com/scipy/scipy/blob/v1.15.0/scipy/optimize/_zeros_py.py
_XTOL = 2e-12
_RTOL = 4 * float(np.finfo(float).eps)


class BoundaryError(ValueError):
    """Indicate an interval that fails to bracket a zero boundary."""


def abs_normalise(array: NDArray, *, axis: int | tuple[int, ...] | None = -1) -> None:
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
    with np.errstate(divide="ignore", invalid="ignore"):
        array /= np.max(np.abs(array), axis=axis, keepdims=True)
        np.nan_to_num(array, copy=False)


def confusion_percent_int(C: ArrayLike) -> NDArray[np.int_]:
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


def l2_normalise(array: NDArray, *, axis: int | tuple[int, ...] | None = -1) -> None:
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
    _l2_normalise_with_norms(array, axis=axis)


def _l2_normalise_with_norms(
    array: NDArray, *, axis: int | tuple[int, ...] | None
) -> NDArray[np.floating]:
    """Normalise in place and return the original L2 norms with axes retained."""
    with np.errstate(divide="ignore", invalid="ignore"):
        norms = np.asarray(np.linalg.norm(array, axis=axis, keepdims=True))
        array /= norms
        np.nan_to_num(array, copy=False)
    return norms


def semibool_bisect(
    f: Callable[..., float],
    a: float,
    b: float,
    *,
    args: tuple[Any, ...] = (),
    xtol: float = _XTOL,
    rtol: float = _RTOL,
    maxiter: int = 100,
    verbose: bool = False,
) -> dict[str, float | int | bool]:
    """Locate the edge of a function's zero plateau by bisection.

    The function `f` is zero across one side of the boundary and nonzero in the
    other. The zero plateau can lie at either end of the interval.

    At each midpoint, the binary search uses only the result of ``f(x) == 0``
    to select the half containing the boundary. It returns the last point
    evaluated on the nonzero side and its function value below the specified
    tolerance values.

    Parameters
    ----------
    f : callable
        Function with signature ``f(x, *args)``. The function must have a
        single zero-to-nonzero or nonzero-to-zero transition in the interval.
    a, b : float
        Endpoints of the search interval. Exactly one must evaluate to zero.
    args : tuple, optional
        Extra positional arguments passed to the function.
    xtol : float, optional
        Absolute tolerance. The default is ``2e-12``.
    rtol : float, optional
        Relative tolerance. The default is four times the machine epsilon
        for double precision.
    maxiter : int, optional
        Maximum number of iterations, at least one. The default is 100.
    verbose : bool, optional
        If True, print each iteration and its midpoint.

    Returns
    -------
    dict
        The solution and diagnostics.

        * ``x`` (float) is the last tested point with a nonzero value.
        * ``f`` (float) is the function value at that point.
        * ``converged`` (bool) indicates whether the tolerance was met.
        * ``niters`` (int) counts the bisection iterations.
        * ``funcalls`` (int) counts evaluations, including the endpoints.

    Raises
    ------
    BoundaryError
        If both endpoints evaluate to zero or nonzero values at the same time,
        respectively.

    Notes
    -----
    The solver stops when the interval half-width is less than
    ``xtol + rtol * abs(midpoint)``, or when `maxiter` is reached.

    Examples
    --------
    >>> from clawdia.lib import semibool_bisect
    >>> def f(x):
    ...     return 0 if x < 2 else x
    >>> result = semibool_bisect(f, 0, 4)
    >>> result['x']
    2.0
    >>> result['converged']
    True
    """
    if maxiter < 1:
        raise ValueError("`maxiter` must be > 0")

    fa = f(a, *args)
    fb = f(b, *args)
    solver_stats: dict[str, float | int | bool] = {"funcalls": 2}
    if (fa == 0) == (fb == 0):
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
        solver_stats["funcalls"] += 1
        if fm != 0:
            a = xm
            fa = fm
        if abs(dm) < xtol + rtol * abs(xm):
            solver_stats["converged"] = True
            solver_stats["niters"] = i + 1
            solver_stats["x"] = a  # Last point where f(x) != 0
            solver_stats["f"] = fa
            return solver_stats

    # Not converged
    solver_stats["converged"] = False
    solver_stats["niters"] = int(maxiter)
    solver_stats["x"] = a
    solver_stats["f"] = fa

    return solver_stats


def _patch_grid(
    signal_length: int, *, patch_size: int, step: int, allow_padding: bool
) -> tuple[int, int]:
    """Return the number of regularly spaced patches and the right padding.

    Returns
    -------
    n_patches : int
        Number of patches per signal before applying any extraction limits.
    padding : int
        Number of zero samples to append to the right of each signal.
    """
    if (
        isinstance(patch_size, (bool, np.bool_))
        or not isinstance(patch_size, (int, np.integer))
        or patch_size <= 0
    ):
        raise ValueError("'patch_size' must be a positive integer")
    if (
        isinstance(step, (bool, np.bool_))
        or not isinstance(step, (int, np.integer))
        or step <= 0
    ):
        raise ValueError("'step' must be a positive integer")

    patch_size = int(patch_size)
    step = int(step)
    span = signal_length - patch_size
    if allow_padding:
        n_steps = (max(span, 0) + step - 1) // step
        padded_length = patch_size + n_steps * step
        return n_steps + 1, padded_length - signal_length
    return span // step + 1, 0


def _patch_arithmetic_dtype(dtype: np.dtype) -> np.dtype:
    """Promote integer samples for normalisation and overlap averaging."""
    if np.issubdtype(dtype, np.integer):
        return np.dtype(float)
    return dtype


@overload
def extract_patches(
    signals: ArrayLike,
    *,
    patch_size: int,
    n_patches: int | None = ...,
    random_state: PCG64Seed = ...,
    step: int = ...,
    limits: ArrayLike | None = ...,
    patch_min: int = ...,
    l2_normed: bool = ...,
    return_norm_coefs: Literal[False] = False,
    allow_allzeros: bool = ...,
    allow_padding: bool = ...,
) -> NDArray: ...


@overload
def extract_patches(
    signals: ArrayLike,
    *,
    patch_size: int,
    n_patches: int | None = ...,
    random_state: PCG64Seed = ...,
    step: int = ...,
    limits: ArrayLike | None = ...,
    patch_min: int = ...,
    l2_normed: bool = ...,
    return_norm_coefs: Literal[True],
    allow_allzeros: bool = ...,
    allow_padding: bool = ...,
) -> tuple[NDArray, NDArray[np.floating]]: ...


def extract_patches(
    signals: ArrayLike,
    *,
    patch_size: int,
    n_patches: int | None = None,
    random_state: PCG64Seed = None,
    step: int = 1,
    limits: ArrayLike | None = None,
    patch_min: int = 1,
    l2_normed: bool = False,
    return_norm_coefs: bool = False,
    allow_allzeros: bool = True,
    allow_padding: bool = False,
) -> NDArray | tuple[NDArray, NDArray[np.floating]]:
    """Extract fixed-length patches from one or more signals.

    Parameters
    ----------
    signals : array_like of shape (n_samples,) or (n_signals, n_samples)
        A single signal or a batch with one signal per row.
    patch_size : int
        Number of samples in each patch. May exceed the signal length only when
        `allow_padding` is True.
    n_patches : int or None, optional
        Number of patches to extract. By default, extract all eligible patches
        sequentially, with consecutive starts separated by `step` samples. If
        fewer patches are requested, sample start positions randomly with
        replacement.
    random_state : {None, int, array_like of int, SeedSequence}, optional
        Seed passed to :class:`numpy.random.PCG64`. Specifying the bit
        generator explicitly improves reproducibility across NumPy versions.
    step : int, optional
        Positive spacing in samples between consecutive starts during
        exhaustive extraction. It also determines the maximum patch count.
        Random starts can occur at any eligible sample index. The default is 1.
    limits : array_like of shape (n_signals, 2), optional
        Integer start and exclusive stop of the region of interest for each
        signal, with ``0 <= start < stop <= n_samples``. Patches may extend
        beyond this region.
    patch_min : int, optional
        Minimum number of samples a patch must take from the region in
        `limits`. Must be at least one and no greater than the patch length or
        the length of any specified region. The default is 1.
    l2_normed : bool, optional
        If True, divide each nonzero patch by its L2 norm.
    return_norm_coefs : bool, optional
        If True, also return the normalisation coefficients.
    allow_allzeros : bool, optional
        Whether to allow all-zero patches. If False, exhaustive extraction
        discards all-zero patches, potentially returning fewer patches than
        requested. Random extraction resamples until the requested number of
        nonzero patches is obtained. The default is True.
    allow_padding : bool, optional
        If True, pad signals on the right with zeros as needed to fit the last
        patch on the extraction grid. By default, incomplete trailing patches
        are omitted.

    Returns
    -------
    patches : ndarray of shape (n_extracted, patch_size)
        Extracted patches. Exhaustive extraction orders them by signal and
        then start position. Normalisation promotes integer samples to
        ``float64``. Otherwise, the input dtype is preserved.
    norm_coefs : ndarray of shape (n_extracted,)
        Original L2 norms, or ones when `l2_normed` is False. Returned only
        when `return_norm_coefs` is True.

    Raises
    ------
    ValueError
        If the requested patch count exceeds the grid count, or if no eligible
        nonzero patches exist when all-zero patches are excluded.

    Warns
    -----
    RuntimeWarning
        If a single signal has trailing samples outside the extraction grid
        and neither padding nor limits are specified.
        Also raised if `allow_allzeros` is False and exhaustive extraction
        returns fewer patches than the grid count after discarding all-zero
        patches, even when `n_patches` is None.

    See Also
    --------
    merge_patches : Reassemble an evenly spaced patch sequence.

    Notes
    -----
    When extracting consecutive patches for reassembly with
    :func:`merge_patches`, keep `allow_allzeros` set to True to preserve their
    temporal alignment. Excluding all-zero patches can be useful when sampling
    training data or initial dictionary atoms.
    """
    signals = np.asarray(signals)
    if signals.ndim not in (1, 2):
        raise ValueError("'signals' must be a 1d- or 2d-array")
    max_pps, padding = _patch_grid(
        signals.shape[-1], patch_size=patch_size, step=step, allow_padding=allow_padding
    )
    if n_patches is not None and (
        isinstance(n_patches, (bool, np.bool_))
        or not isinstance(n_patches, (int, np.integer))
        or n_patches < 0
    ):
        raise ValueError("'n_patches' must be a non-negative integer or None")
    if (
        isinstance(patch_min, (bool, np.bool_))
        or not isinstance(patch_min, (int, np.integer))
        or not 1 <= patch_min <= patch_size
    ):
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
                RuntimeWarning,
            )
    l_signals = signals.shape[1]

    # Compute the maximum TOTAL number of patches and the limits from where to
    # extract patches for each signal.

    if limits is None:
        window_limits = [(0, l_signals - patch_size + 1)] * n_signals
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

    dtype = _patch_arithmetic_dtype(signals.dtype) if l2_normed else signals.dtype
    patches = np.empty((n_patches, patch_size), dtype=dtype)

    # Extract all possible patches.
    if n_patches == max_patches:
        if allow_allzeros:
            k = 0
            for i in range(n_signals):
                p0, p1 = window_limits[i]
                for j in range(p0, p1, step):
                    patches[k] = signals[i, j : j + patch_size]
                    k += 1
        else:
            # Discard all-zero patches; shrink output accordingly.
            collected = []
            for i in range(n_signals):
                p0, p1 = window_limits[i]
                for j in range(p0, p1, step):
                    patch = signals[i, j : j + patch_size]
                    if patch.any():
                        collected.append(patch)
            if collected:
                patches = np.asarray(collected, dtype=dtype)
            else:
                raise ValueError(
                    "no non-zero patches could be extracted with the given "
                    "signals, limits and parameters (all patches are all-zero)"
                )
            n_patches = patches.shape[0]
            if n_patches < max_patches:
                warnings.warn(
                    f"Returning {n_patches} of {max_patches} patches after "
                    "discarding all-zero patches.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    # Extract a limited number of patches randomly selected.
    elif n_patches:
        eligible_signals = range(n_signals)
        if not allow_allzeros:
            # The possible windows jointly cover the samples from the first
            # window's start to the last window's end.
            eligible_signals = [
                i
                for i, (start, stop) in enumerate(window_limits)
                if start < stop and signals[i, start : stop + patch_size - 1].any()
            ]
            if not eligible_signals:
                raise ValueError(
                    "no non-zero patches could be extracted with the given "
                    "signals, limits and parameters (all patches are all-zero)"
                )
        for k in range(n_patches):
            i = eligible_signals[rng.integers(0, len(eligible_signals))]
            j = rng.integers(*window_limits[i])
            signal_aux = signals[i, j : j + patch_size]
            if not allow_allzeros:
                while not signal_aux.any():
                    j = rng.integers(*window_limits[i])
                    signal_aux = signals[i, j : j + patch_size]
            patches[k] = signal_aux

    if l2_normed:
        coefs = _l2_normalise_with_norms(patches, axis=1).ravel()
        if return_norm_coefs:
            return patches, coefs
    elif return_norm_coefs:
        return patches, np.ones(n_patches)

    return patches


def merge_patches(patches: ArrayLike, *, step: int) -> NDArray:
    """Reassemble a signal by averaging overlapping patches.

    Parameters
    ----------
    patches : array_like of shape (n_patches, patch_size)
        Nonempty sequence of patches in start order, with an integer,
        floating-point or complex dtype.
    step : int
        Spacing in samples between consecutive patches. Must be between one
        and the patch length, inclusive.

    Returns
    -------
    ndarray
        Merged signal of length ``(n_patches - 1) * step + patch_size``.
        Integer samples are accumulated and averaged in ``float64``.
        Floating-point and complex inputs retain their dtype.

    See Also
    --------
    extract_patches : Extract patches from a signal.
    """
    patches = np.asarray(patches)
    if patches.ndim != 2 or patches.shape[0] == 0 or patches.shape[1] == 0:
        raise ValueError("'patches' must be a non-empty 2d-array")
    if (
        isinstance(step, (bool, np.bool_))
        or not isinstance(step, (int, np.integer))
        or not 1 <= step <= patches.shape[1]
    ):
        raise ValueError(
            "'step' must be a positive integer no larger than the patch length"
        )

    n_patches, l_patches = patches.shape
    total_len = (n_patches - 1) * step + l_patches

    reconstructed = np.zeros(total_len, dtype=_patch_arithmetic_dtype(patches.dtype))
    normaliser = np.zeros_like(reconstructed)
    for i in range(n_patches):
        reconstructed[i * step : i * step + l_patches] += patches[i]
        normaliser[i * step : i * step + l_patches] += 1
    reconstructed /= normaliser

    return reconstructed
