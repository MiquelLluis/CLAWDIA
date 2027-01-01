"""Low-rank shared dictionaries for signal classification."""

import time
from copy import copy
from os import PathLike
from typing import Any, BinaryIO, Literal, overload

import dictol.LRSDL
import dictol.optimize
import dictol.utils
import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import lib
from ._dictionary_io import save_state


def _discard_unused_lrsdl_settings(state: dict[str, Any]) -> None:
    """Drop unused settings added by Dictol or stored in older archives."""
    state.pop("updateX_iters", None)
    state.pop("updateD_iters", None)


class DictionaryLRSDL(dictol.LRSDL.LRSDL):
    r"""Learn class-specific and shared dictionaries for classification.

    The model uses Low-Rank Shared Dictionary Learning (LRSDL) [1]_.

    Parameters
    ----------
    lambd : float
        Weight of the sparsity penalty :math:`\lambda \|X\|_1`.
    lambd2 : float
        Weight of the shared-code similarity penalty
        :math:`(\lambda_2 / 2) \|X^0 - M^0\|^2`, which encourages the
        shared coefficients to be close to their mean.
    eta : float, optional
        Weight of the nuclear-norm penalty :math:`\eta \|D^0\|_*`, which
        promotes low rank in the shared dictionary. The default is 0.0001.
    k : int
        Number of atoms for each class.
    k0 : int
        Number of shared atoms. Use 0 to train without a shared dictionary.

    Attributes
    ----------
    lambd, lambd2, eta : float
        Weights of the sparsity, shared-code similarity, and low-rank
        penalties, respectively.
    k, k0 : int
        Number of atoms per class and number of shared atoms, respectively.
    t_train : float or None
        Time spent training with Dictol, in seconds. None before training.
    training_loss : float or None
        Value of the LRSDL objective at the end of the last training run.
        None before training or if the archive did not record it.
    num_classes : int
        Number of classes inferred during training.
    D : ndarray of shape (atom_length, n_classes * k) or None
        Class-specific atoms, stored as columns grouped by class.
    D0 : ndarray of shape (atom_length, k0) or None
        Shared atoms, stored as columns. None if `k0` is zero.
    X : ndarray of shape (n_classes * k, n_windows) or None
        Class-specific coefficients of the training windows. None unless
        training data were retained.
    X0 : ndarray of shape (k0, n_windows) or None
        Shared coefficients of the training windows. None if `k0` is zero
        or training data were discarded.
    Y : ndarray of shape (atom_length, n_windows) or None
        Training windows stored as columns grouped by class. None unless
        training data were retained.
    D_range : list of int or None
        Column boundaries of the class blocks in `D`, beginning at zero
        and ending at the total number of class-specific atoms.
    Y_range : list of int or None
        Class boundaries in the training windows, kept even when `Y` is
        discarded. The list starts at zero and ends at the total number
        of windows. For example,
        four windows for class 1 and six for class 2 give ``[0, 4, 10]``.

    See Also
    --------
    clawdia.dictionaries.DictionarySpams : Reconstruct signals with SPAMS.

    Notes
    -----
    The learned arrays use Dictol's column-atom convention. Training
    temporarily seeds NumPy's global random generator and restores its
    previous state afterwards. Pass `random_seed` to `train` for reproducible
    initialisation.

    References
    ----------
    .. [1] Vu, T. H. and Monga, V. (2017). Fast low-rank shared dictionary
           learning for image classification. IEEE Transactions on Image
           Processing, 26(11), 5160–5175.
           https://doi.org/10.1109/TIP.2017.2729885
    """

    def __init__(
        self,
        *,
        lambd: float,
        lambd2: float,
        eta: float = 0.0001,
        k: int,
        k0: int,
    ) -> None:
        super().__init__(lambd=lambd, lambd2=lambd2, eta=eta, k=k, k0=k0)
        _discard_unused_lrsdl_settings(vars(self))
        self.t_train: float | None = None
        self.training_loss: float | None = None

    def __str__(self) -> str:
        params = [
            f"lambd={self.lambd}",
            f"lambd2={self.lambd2}",
            f"eta={self.eta}",
            f"k={self.k}",
            f"k0={self.k0}",
        ]
        params_str = ", ".join(params)
        state = []

        # Training time
        if self.t_train is not None:
            state.append(f"Training time: {self.t_train:.2f} sec")
        else:
            state.append("Not trained")
        if self.training_loss is not None:
            state.append(f"Training loss: {self.training_loss:.6g}")

        # Dictionary and coefficients
        state_attrs = [
            ("D", "D"),
            ("D0", "D0"),
            ("X", "X"),
            ("X0", "X0"),
            ("Y", "Y"),
            ("Y_range", "Y_range"),
            ("D_range", "D_range"),
        ]
        for attr_name, display_name in state_attrs:
            if (
                self.t_train is not None
                and self.Y is None
                and attr_name in ("X", "X0", "Y")
            ):
                continue
            attr = getattr(self, attr_name, None)
            if attr is not None:
                if isinstance(attr, np.ndarray):
                    if attr_name in ("Y_range", "D_range"):
                        state.append(f"{display_name}: {attr}")
                    else:
                        state.append(f"{display_name}: shape={attr.shape}")
                elif isinstance(attr, list):
                    state.append(f"{display_name}: length={len(attr)}")
                else:
                    state.append(f"{display_name}: {attr}")
            else:
                state.append(f"{display_name}: Not initialised")

        state_str = "\n  ".join(state)

        return f"DictionaryLRSDL({params_str})\n  {state_str}"

    def train(
        self,
        X: ArrayLike,
        *,
        y_true: NDArray[np.integer],
        l_atoms: int,
        iterations: int,
        step: int | None = None,
        threshold: float = 0,
        random_seed: int | None = None,
        retain_training_data: bool = False,
        verbose: bool = False,
        show_after: int = 5,
    ) -> None:
        """Train the dictionary on labelled signal windows in place.

        Split each signal into windows of atom length, then discard windows
        whose L2 norm is at or below the per-signal cutoff. Train the
        dictionary on the remaining windows and store the final LRSDL
        objective in `training_loss`.

        Parameters
        ----------
        X : array_like of shape (n_signals, n_samples)
            Batch of training signals, each containing at least `l_atoms`
            samples.
        y_true : ndarray of shape (n_signals,)
            One integer label per signal. Classes must be numbered
            consecutively starting at 1.
        l_atoms : int
            Number of samples in each atom and training window.
        iterations : int
            Number of dictionary-learning iterations.
        step : int or None, optional
            Spacing in samples between consecutive windows. By default, use
            `l_atoms`, which gives non-overlapping windows.
        threshold : float, optional
            Fraction of the maximum window L2 norm within each signal.
            Discard windows at or below that signal's cutoff. The default
            is 0, which only discards all-zero windows.
        random_seed : int or None, optional
            Seed for Dictol's random initialisation.
        retain_training_data : bool, optional
            If True, keep the training windows (`Y`) and their coefficients
            (`X` and, when `k0` is positive, `X0`) for later analysis. By
            default, set these attributes to None after computing the final
            loss. Prediction does not require these matrices.
        verbose : bool, optional
            If True, print training progress.
        show_after : int, optional
            When verbose, report the first iteration and each multiple of this
            interval. The default is 5.

        Raises
        ------
        ValueError
            If too few windows remain after patching and thresholding to train
            the configured atoms.

        See Also
        --------
        loss : Evaluate the training objective or return its stored value.
        predict : Classify new signals with the trained dictionary.

        Notes
        -----
        After filtering, there must be at least `k` windows for each class and
        at least ``n_classes * k + k0`` across all classes.

        Retaining the matrices adds ``l_atoms + n_classes * k + k0``
        floating-point values per training window to the trained model
        and its saved archive. Both modes use these matrices during training.
        """
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("'X' must be a 2d-array")
        if not isinstance(y_true, np.ndarray):
            raise TypeError("'y_true' must be a numpy array.")
        if y_true.ndim != 1 or len(y_true) != len(X):
            raise ValueError("'y_true' must be a 1d-array with one label per sample")
        if len(y_true) == 0:
            raise ValueError("'X' and 'y_true' must not be empty")
        if not np.issubdtype(y_true.dtype, np.integer):
            raise TypeError("'y_true' labels must be integers")

        if X.shape[1] < l_atoms:
            raise ValueError("X must have at least 'l_atoms' features.")

        # Sort `X` and `y_true` so that labels are consecutive and begin with 1.
        i_sorted = np.argsort(y_true)
        y_true = y_true[i_sorted]
        X = X[i_sorted]

        classes = np.unique(y_true)
        expected_classes = np.arange(1, len(classes) + 1)
        if not np.array_equal(classes, expected_classes):
            raise ValueError(
                "labels in 'y_true' must be consecutive integers starting from 1"
            )
        # Validated labels fit in np.intp, the index dtype used by np.bincount.
        y_true = y_true.astype(np.intp, copy=False)

        if step is None:
            step = l_atoms

        n_x, l_x = X.shape
        n_wps = int((l_x - l_atoms) / step + 1)  # Number of windows per strain
        if n_wps <= 0:
            raise ValueError(
                "No windows can be extracted with the given 'l_atoms' and 'step'."
            )
        y_windowed = np.repeat(y_true, n_wps).reshape(n_x, n_wps)

        # Split X -> X_windowed:
        X_windowed = np.empty((n_x, n_wps, l_atoms), dtype=float)
        for ix in range(n_x):
            X_windowed[ix] = lib.extract_patches(X[ix], patch_size=l_atoms, step=step)

        # Filter windows: Discard those which their L2-norm is lower than the
        # specified by the relative threshold:
        norms = np.linalg.norm(X_windowed, axis=2)  # (n_x, n_wps)
        l2_maxs = np.max(norms, axis=1, keepdims=True)  # (n_x, 1)
        m_keep = (
            norms > l2_maxs * threshold
        )  # (n_x, n_wps)  Mask of windows to keep per signal

        X_filtered = X_windowed[m_keep]  # (n_filtered, l_atoms)
        y_filtered = y_windowed[m_keep]  # (n_filtered)
        del X_windowed

        if verbose:
            n_keep = np.sum(m_keep)
            n_out = m_keep.size - n_keep
            frac_keep = n_keep / m_keep.size
            print(f"filtered: {n_out}\t kept: {n_keep} ({frac_keep:.1%})")

        # ---- Check: enough windows to build the dictionary ----
        n_classes = len(set(y_true))
        # Ensure all classes are represented with minlength.
        per_class_counts = np.bincount(y_filtered, minlength=n_classes + 1)[1:]  # drop 0-bin
        least_eff = int(np.min(per_class_counts))
        if least_eff < self.k:
            i_class = int(np.argmin(per_class_counts) + 1)
            raise ValueError(
                "insufficient effective training windows after patching/thresholding: "
                f"class {i_class} has {per_class_counts[i_class - 1]} < k={self.k}. "
                "Consider lowering 'threshold', using a smaller 'step' (more overlap), "
                "or providing more training data."
            )
        # Also ensure global sufficiency for class-specific + shared atoms:
        minimum_windows = self.k * n_classes + self.k0
        if X_filtered.shape[0] < minimum_windows:
            raise ValueError(
                "there are not enough training samples for the requested "
                "dimensions of the dictionary. Either try to lower the 'threshold' "
                "parameter, reduce 'step' to extract more patches, or provide "
                "more training samples."
            )

        # Train the dictionary
        random_state = np.random.get_state()
        try:
            np.random.seed(random_seed)
            self.training_loss = None
            tic = time.perf_counter()
            super().fit(
                X_filtered.T,
                y_filtered,
                iterations=iterations,
                verbose=verbose,
                show_after=show_after,
            )
            tac = time.perf_counter()
        finally:
            np.random.set_state(random_state)

        self.t_train = tac - tic
        self.training_loss = self.loss()
        if not retain_training_data:
            self.X = self.X0 = self.Y = None
        elif self.k0 == 0:
            # Dictol uses a placeholder for absent shared coefficients.
            self.X0 = None

    def loss(self) -> float:
        """Return the LRSDL training objective.

        Recompute the objective from the current dictionary and coefficients
        when the training matrices are available. Otherwise, return the final
        value recorded by `train`.

        Returns
        -------
        float
            Objective over all windows used for training.

        Raises
        ------
        RuntimeError
            If neither a stored loss nor usable training data are available.
        """
        if (
            self.D is None
            or self.Y is None
            or self.X is None
            or (self.k0 and (self.D0 is None or self.X0 is None))
        ):
            if self.training_loss is None:
                raise RuntimeError(
                    "No training data or stored training loss available."
                )
            return self.training_loss

        expected_shape = (self.D.shape[0], self.X.shape[1])
        if self.Y.shape != expected_shape and self.Y.T.shape == expected_shape:
            # Some legacy archives store windows as rows. Give Dictol a
            # transposed view without changing the loaded model.
            model = copy(self)
            model.Y = self.Y.T
            return float(dictol.LRSDL.LRSDL.loss(model))
        return float(super().loss())

    @overload
    def _predict(
        self, Y: NDArray, *, loss_mat: Literal[False] = False
    ) -> NDArray[np.intp]: ...

    @overload
    def _predict(
        self, Y: NDArray, *, loss_mat: Literal[True]
    ) -> tuple[NDArray[np.intp], NDArray[np.float64]]: ...

    @overload
    def _predict(
        self, Y: NDArray, *, loss_mat: bool
    ) -> NDArray[np.intp] | tuple[NDArray[np.intp], NDArray[np.float64]]: ...

    def _predict(
        self, Y: NDArray, *, loss_mat: bool = False
    ) -> NDArray[np.intp] | tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Classify windows by minimum sparse-coding loss.

        Parameters
        ----------
        Y : ndarray of shape (atom_length, n_windows)
            Windows to classify.
        loss_mat : bool, optional
            If True, also return the class-by-window loss matrix.

        Returns
        -------
        pred : ndarray of shape (n_windows,)
            Predicted labels starting at 1.
        E : ndarray of shape (n_classes, n_windows)
            Sparse-coding losses for all classes. Returned only when
            `loss_mat` is True.
        """
        shared_atoms = None
        if self.k0 > 0:
            shared_atoms = self.D0
            if shared_atoms is None:
                raise RuntimeError(
                    "The trained dictionary is missing its shared atoms."
                )

        N = Y.shape[1]
        E = np.zeros((self.num_classes, N))
        for c in range(self.num_classes):
            Dc = dictol.utils.get_block_col(self.D, c, self.D_range)
            if shared_atoms is not None:
                Dc = np.hstack((Dc, shared_atoms))
            lasso = dictol.optimize.Lasso(Dc, lambd=self.lambd)
            lasso.fit(Y)
            Xc = lasso.solve()
            residual_matrix = Y - np.dot(Dc, Xc)
            E[c, :] = 0.5 * np.sum(
                residual_matrix * residual_matrix, axis=0
            ) + self.lambd * np.sum(np.abs(Xc), axis=0)
        pred = np.argmin(E, axis=0) + 1

        return (pred, E) if loss_mat else pred

    @overload
    def predict(
        self,
        X: ArrayLike,
        *,
        threshold: float = ...,
        offset: int = ...,
        with_losses: Literal[False] = False,
    ) -> NDArray[np.intp]: ...

    @overload
    def predict(
        self,
        X: ArrayLike,
        *,
        threshold: float = ...,
        offset: int = ...,
        with_losses: Literal[True],
    ) -> tuple[NDArray[np.intp], NDArray[np.float64]]: ...

    @overload
    def predict(
        self,
        X: ArrayLike,
        *,
        threshold: float = ...,
        offset: int = ...,
        with_losses: bool,
    ) -> NDArray[np.intp] | tuple[NDArray[np.intp], NDArray[np.float64]]: ...

    # CLAWDIA returns per-signal minimum losses in place of Dictol's loss matrix.
    def predict(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        X: ArrayLike,
        *,
        threshold: float = 0,
        offset: int = 0,
        with_losses: bool = False,
    ) -> NDArray[np.intp] | tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Classify signals by minimising the sparse-coding loss.

        Each signal should match the atom length. For longer signals, only
        one window of that length, starting at `offset`, is classified.
        Normalise the input to unit L2 norm, then evaluate each class
        dictionary together with any shared atoms. The class with the
        lowest loss wins.

        Parameters
        ----------
        X : array_like of shape (n_signals, n_samples)
            Signals with at least the atom length plus `offset` samples.
            Each selected window must have a finite, nonzero L2 norm.
            Normalisation promotes integer samples to floating point and
            leaves the input unchanged.
        threshold : float, optional
            Assign label -1 to signals whose minimum loss is at or above this
            threshold. The default of 0 disables rejection.
        offset : int, optional
            Start index of the window in each signal. The default is 0.
        with_losses : bool, optional
            If True, also return the minimum loss for each signal.

        Returns
        -------
        y_pred : ndarray of shape (n_signals,)
            Predicted labels. Known class labels start at 1.
        losses : ndarray of shape (n_signals,)
            Minimum sparse-coding loss for each signal, including rejected
            signals. Returned only when `with_losses` is True.

        Raises
        ------
        RuntimeError
            If the dictionary has not been trained or its configured shared
            atoms are missing.
        ValueError
            If a selected window has zero or non-finite L2 norm.

        See Also
        --------
        train : Learn the class-specific and shared atoms.
        """
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("'X' must be a 2d-array")
        if self.D is None:
            raise RuntimeError("the dictionary must be trained before prediction")
        if (
            isinstance(offset, (bool, np.bool_))
            or not isinstance(offset, (int, np.integer))
            or offset < 0
        ):
            raise ValueError("'offset' must be a non-negative integer")

        # Cut signals to dico's length and discard the rest:
        i0 = int(offset)
        i1 = i0 + self.D.shape[0]
        if i1 > X.shape[1]:
            raise ValueError(
                "'X' does not contain enough samples for the requested offset"
            )
        windows = X[:, i0:i1]
        norms = np.linalg.norm(windows, axis=1, keepdims=True)
        if np.any(~np.isfinite(norms) | (norms == 0)):
            raise ValueError("prediction windows must have finite, non-zero L2 norms")
        normalised = windows / norms

        # E: losses of all strains, shape: (class, strain)
        y_pred, E = self._predict(normalised.T, loss_mat=True)

        losses = np.min(E, axis=0)
        if not losses.any(): print("".join(chr(x)for x in(9995,128524,128076))) # fmt: skip
        
        if threshold != 0:
            discarded = losses >= threshold
            y_pred[discarded] = -1

        return (y_pred, losses) if with_losses else y_pred

    def save(self, file: str | PathLike[str] | BinaryIO) -> None:
        """Save the dictionary state to a NumPy archive.

        The archive includes the final `training_loss` and any training
        matrices retained by `train`. Discarded matrices are omitted.

        As a safety measure, pickle is disabled in `numpy.savez`.

        Parameters
        ----------
        file : str or path-like or file-like
            Destination path or writable binary file object. For paths,
            `numpy.savez` appends the ``.npz`` suffix if needed.

        See Also
        --------
        clawdia.dictionaries.load : Restore the saved dictionary.
        """
        save_state(file, vars(self), dictionary_type="DictionaryLRSDL")
