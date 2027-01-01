"""Plot confusion matrices and sparse dictionary atoms."""

import itertools as it
from collections.abc import Sequence
from colorsys import hls_to_rgb, rgb_to_hls
from typing import Any, Literal, TypeAlias, overload

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, LinearSegmentedColormap
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from . import lib

_ConfusionMode: TypeAlias = Literal["both", "absolute", "percent"]


@overload
def plot_confusion(
    cmat: ArrayLike,
    *,
    ax: None = None,
    labels: Sequence[str] | None = ...,
    mode: _ConfusionMode = ...,
    vmin: float | None = ...,
    vmax: float | None = ...,
    cmap: str | Colormap = ...,
    **kwargs: Any,
) -> Figure: ...


@overload
def plot_confusion(
    cmat: ArrayLike,
    *,
    ax: Axes,
    labels: Sequence[str] | None = ...,
    mode: _ConfusionMode = ...,
    vmin: float | None = ...,
    vmax: float | None = ...,
    cmap: str | Colormap = ...,
    **kwargs: Any,
) -> None: ...


def plot_confusion(
    cmat: ArrayLike,
    *,
    ax: Axes | None = None,
    labels: Sequence[str] | None = None,
    mode: _ConfusionMode = "both",
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str | Colormap = "PaleBlues",
    **kwargs: Any,
) -> Figure | None:
    """Plot a confusion matrix annotated with counts, percentages or both.

    Cell colours show the fraction of samples in each true class assigned
    to each predicted class. Rows with no samples are displayed as zeros.

    Parameters
    ----------
    cmat : array_like of shape (n_classes, n_classes)
        Confusion matrix of non-negative counts. Rows are true classes and
        columns are predicted classes.
    ax : matplotlib.axes.Axes, optional
        Axes on which to plot. By default, create a figure and axes.
    labels : sequence of str, optional
        Class labels in matrix order. By default, use integer indices starting
        at zero.
    mode : {'both', 'absolute', 'percent'}, optional
        Show counts (``'absolute'``), integer row-wise percentages
        (``'percent'``) or both (default). This only affects the annotations.
    vmin, vmax : float, optional
        Lower and upper colour scale limits, expressed as fractions even
        when displaying percentages. Set ``vmin=0`` and ``vmax=1`` for the
        full range. By default, Matplotlib uses the minimum and maximum
        fractions in the matrix.
    cmap : str or matplotlib.colors.Colormap, optional
        Matplotlib colormap name or instance. The default,
        ``'PaleBlues'``, is a lightened and desaturated version of Matplotlib's
        ``'Blues'``.
    **kwargs
        Extra arguments to :func:`matplotlib.pyplot.subplots` when creating
        a figure. Ignored if `ax` is supplied.

    Returns
    -------
    matplotlib.figure.Figure or None
        New figure, or None if `ax` was supplied.

    See Also
    --------
    clawdia.lib.confusion_percent_int : Round percentages for annotations.

    Notes
    -----
    For binary classification with the first class (C1) treated as
    positive, the matrix entries are arranged as follows.

    +---------+---------+---------+
    |         | Pred C1 | Pred C2 |
    +=========+=========+=========+
    | True C1 | TP      | FN      |
    +---------+---------+---------+
    | True C2 | FP      | TN      |
    +---------+---------+---------+

    TP and TN denote true positives and true negatives. FP and FN denote
    false positives and false negatives.
    """
    cmat = np.asarray(cmat)
    with np.errstate(divide="ignore", invalid="ignore"):
        cmat_perc = np.nan_to_num(cmat / np.sum(cmat, axis=1, keepdims=True))
        cmat_perc_rounded = lib.confusion_percent_int(cmat)

    if mode == "both":
        if plt.rcParams["text.usetex"]:
            format_str = lambda *args: "{}\n{:d}%".format(*args).replace("%", r"\,\%")
        else:
            format_str = lambda *args: "{}\n{:d}%".format(*args)
    elif mode == "percent":
        if plt.rcParams["text.usetex"]:
            format_str = lambda *args: f"{args[1]:d}%".replace("%", r"\,\%")
        else:
            format_str = lambda *args: f"{args[1]:d}%"
    elif mode == "absolute":
        format_str = lambda *args: str(args[0])
    else:
        raise ValueError("mode can only be 'absolute', 'percent' or 'both'")

    if not callable(cmap):
        if cmap == "PaleBlues":
            cmap = _desaturate_cmap(
                plt.cm.Blues, desaturation_factor=0.8, brightness_boost=0.2
            )
        elif isinstance(cmap, str):
            cmap = plt.get_cmap(cmap)
        else:
            raise TypeError("Colormap not recognized")

    n_classes = len(cmat)

    cmat_str = np.empty_like(cmat_perc, dtype=object)
    for i_true, i_pred in it.product(range(n_classes), repeat=2):
        cmat_str[i_true, i_pred] = format_str(
            cmat[i_true, i_pred], cmat_perc_rounded[i_true, i_pred]
        )

    if ax is None:
        fig, _ax = plt.subplots(**kwargs)
    else:
        fig, _ax = None, ax

    _ax.imshow(cmat_perc, cmap=cmap, vmin=vmin, vmax=vmax)

    for i_true, i_pred in it.product(range(n_classes), repeat=2):
        _ax.annotate(
            cmat_str[i_true, i_pred], xy=(i_pred, i_true), ha="center", va="center"
        )

    _ax.grid(False)

    # Change the frame (axes spines) color to gray
    for spine in _ax.spines.values():
        spine.set_edgecolor("gray")

    # Set X and Y labels
    _ax.set_xlabel("Predicted")
    _ax.set_ylabel("True")

    # Set ticks
    _ax.set_xticks(range(n_classes))
    _ax.set_yticks(range(n_classes))

    _ax.set_xlim(-0.5, n_classes - 0.5)
    _ax.set_ylim(n_classes - 0.5, -0.5)  # Invert Y-axis

    if labels is not None:
        _ax.set_xticklabels(labels, rotation=45)
        _ax.set_yticklabels(labels, rotation=45)

    # Move X-axis ticks and label to the top
    _ax.xaxis.tick_top()
    _ax.xaxis.set_label_position("top")

    return fig


def plot_dictionary(
    atoms: ArrayLike,
    *,
    c: int | None = None,
    ylim: tuple[float, float] | None = None,
    **plot_kw: Any,
) -> Figure:
    """Plot dictionary atoms in a square grid.

    Parameters
    ----------
    atoms : array_like of shape (n_atoms, atom_length)
        Dictionary matrix with one atom per row.
    c : int, optional
        Number of rows and columns. Plot the first ``c ** 2`` atoms. Must
        satisfy ``1 <= c <= floor(sqrt(n_atoms))``. The default is
        ``floor(sqrt(n_atoms))``.
    ylim : tuple of (float, float), optional
        Lower and upper limits for the vertical axis of every subplot. By
        default, autoscale each subplot.
    **plot_kw
        Extra arguments to :func:`matplotlib.pyplot.subplots`.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the plotted atoms.
    """
    atoms = np.asarray(atoms)
    if atoms.ndim != 2 or atoms.shape[0] == 0:
        raise ValueError("'array' must be a non-empty 2d-array")
    if c is None:
        c = int(np.sqrt(atoms.shape[0]))
    if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)):
        raise TypeError("'c' must be an integer")
    if c <= 0:
        raise ValueError("'c' must be positive")
    if c**2 > atoms.shape[0]:
        raise ValueError("there are not enough atoms for the requested grid")

    fig, axs = plt.subplots(ncols=c, nrows=c, **plot_kw)
    if c == 1:
        axs = np.asarray(axs).reshape(1, 1)
    for i in range(c**2):
        ax = axs[i // c, i % c]
        ax.plot(atoms[i], lw=1)
        ax.set_ylim(ylim)
        ax.axis("off")
    fig.tight_layout()
    fig.subplots_adjust(wspace=0, hspace=0)

    return fig


def _desaturate_cmap(
    cmap: Colormap, *, desaturation_factor: float, brightness_boost: float
) -> LinearSegmentedColormap:
    """Reduce saturation and increase lightness in a colormap.

    Parameters
    ----------
    cmap : matplotlib.colors.Colormap
        Colormap to sample.
    desaturation_factor : float
        Saturation multiplier between 0 (grayscale) and 1 (unchanged).
    brightness_boost : float
        Fraction of the remaining lightness to add. Use 0 for no change.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        Modified colormap with the original alpha values.
    """
    colors = cmap(np.linspace(0, 1, 256))  # Extract RGB colors
    modified_colors = []

    for r, g, b, a in colors:  # Process each RGBA color
        h, l, s = rgb_to_hls(r, g, b)  # Convert to HLS
        s *= desaturation_factor  # Reduce saturation
        l = min(
            l + brightness_boost * (1 - l), 1.0
        )  # Adjust brightness, ensure no overflow
        r, g, b = hls_to_rgb(h, l, s)  # Convert back to RGB
        modified_colors.append((r, g, b, a))  # Add the alpha channel back

    return LinearSegmentedColormap.from_list(
        "DesaturatedBrightenedBlues", modified_colors
    )
