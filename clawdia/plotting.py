"""Plot confusion matrices and sparse dictionary atoms."""

import itertools as it
from colorsys import hls_to_rgb, rgb_to_hls

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import lib


def plot_confusion(cmat, ax=None, labels=None, mode='both', vmin=None, vmax=None,
                   cmap="PaleBlues", **kwargs):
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
    with np.errstate(divide='ignore', invalid='ignore'):
        cmat_perc = np.nan_to_num(cmat / np.sum(cmat, axis=1, keepdims=True))
        cmat_perc_rounded = lib.confusion_percent_int(cmat)
    
    if mode == 'both':
        if plt.rcParams["text.usetex"]:
            format_str = lambda *args: '{}\n{:d}%'.format(*args).replace('%', r'\,\%')
        else:
            format_str = lambda *args: '{}\n{:d}%'.format(*args)
    elif mode == 'percent':
        if plt.rcParams["text.usetex"]:
            format_str = lambda *args: f'{args[1]:d}%'.replace('%', r'\,\%')
        else:
            format_str = lambda *args: f'{args[1]:d}%'
    elif mode == 'absolute':
        format_str = lambda *args: str(args[0])
    else:
        raise ValueError("mode can only be 'absolute', 'percent' or 'both'")
    
    if not callable(cmap):
        if cmap == "PaleBlues":
            cmap = _desaturate_cmap(plt.cm.Blues, desaturation_factor=0.8, brightness_boost=0.2)
        elif isinstance(cmap, str):
            cmap = plt.get_cmap(cmap)
        else:
            raise TypeError("Colormap not recognized")

    n_classes = len(cmat)

    cmat_str = np.empty_like(cmat_perc, dtype=object)
    for i_true, i_pred in it.product(range(n_classes), repeat=2):
        cmat_str[i_true, i_pred] = format_str(cmat[i_true, i_pred], cmat_perc_rounded[i_true, i_pred])

    if ax is None:
        fig, ax = plt.subplots(**kwargs)

    ax.imshow(cmat_perc, cmap=cmap, vmin=vmin, vmax=vmax)
    
    for i_true, i_pred in it.product(range(n_classes), repeat=2):
        ax.annotate(
            cmat_str[i_true, i_pred],
            xy=(i_pred, i_true),
            ha='center',
            va='center'
        )
    
    ax.grid(False)

    # Change the frame (axes spines) color to gray
    for spine in ax.spines.values():
        spine.set_edgecolor('gray')

    # Set X and Y labels
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    # Set ticks
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    
    ax.set_xlim([-0.5, n_classes-0.5])
    ax.set_ylim([n_classes-0.5, -0.5])  # Invert Y-axis

    if labels is not None:
        ax.set_xticklabels(labels, rotation=45)
        ax.set_yticklabels(labels, rotation=45)

    # Move X-axis ticks and label to the top
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')

    try:
        return fig
    except NameError:
        return None


def plot_dictionary(array, c=None, ylim=None, **plot_kw):
    """Plot atoms from a dictionary in a squared matrix.
    
    Parameters
    ----------
    array : 2d-array
        Dictionary matrix with shape (a, l).
    
    c : int, optional
        Number of atoms at each side of the squared matrix of plots; the total
        number of plotted atoms will be `c ** 2`.
        If not given, it is computed as `int(np.sqrt(a))`.
    
    **plot_kw : optional
        Passed to pyplot.subplots().
    
    """
    array = np.asarray(array)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError("'array' must be a non-empty 2d-array")
    if c is None:
        c = int(np.sqrt(array.shape[0]))
    if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)):
        raise TypeError("'c' must be an integer")
    if c <= 0:
        raise ValueError("'c' must be positive")
    if c ** 2 > array.shape[0]:
        raise ValueError("'array' does not contain enough atoms for the requested grid")

    fig, axs = plt.subplots(ncols=c, nrows=c, **plot_kw)
    if c == 1:
        axs = np.asarray(axs).reshape(1, 1)
    for i in range(c**2):
        ax = axs[i//c,i%c]
        ax.plot(array[i], lw=1)
        ax.set_ylim(ylim)
        ax.axis('off')
    fig.tight_layout()
    fig.subplots_adjust(wspace=0, hspace=0)
    
    return fig


def _desaturate_cmap(cmap, *, desaturation_factor, brightness_boost):
    """
    Desaturate and brighten a colormap.

    Parameters
    ----------
    cmap : matplotlib.colors.Colormap
        The original colormap to modify.
    desaturation_factor : float
        The factor by which to reduce the saturation (0 = grayscale, 1 = no change).
    brightness_boost : float
        The amount to increase the brightness (lightness) (0 = no change).

    Returns
    -------
    LinearSegmentedColormap
        The modified colormap with reduced saturation and increased brightness.
    """
    colors = cmap(np.linspace(0, 1, 256))  # Extract RGB colors
    modified_colors = []

    for r, g, b, a in colors:  # Process each RGBA color
        h, l, s = rgb_to_hls(r, g, b)  # Convert to HLS
        s *= desaturation_factor  # Reduce saturation
        l = min(l + brightness_boost * (1 - l), 1.0)  # Adjust brightness, ensure no overflow
        r, g, b = hls_to_rgb(h, l, s)  # Convert back to RGB
        modified_colors.append((r, g, b, a))  # Add the alpha channel back

    return mpl.colors.LinearSegmentedColormap.from_list("DesaturatedBrightenedBlues", modified_colors)
