"""SPAMS-based sparse dictionary for waveform reconstruction."""

import hashlib
import inspect
import time
import warnings
from collections.abc import Callable
from copy import deepcopy
from os import PathLike
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Literal,
    Self,
    TypeAlias,
    cast,
    overload,
)

import numpy as np
import scipy.optimize
import spams
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csc_matrix
from tqdm import tqdm

from . import estimators, lib
from ._dictionary_io import save_state

_Reconstruction: TypeAlias = (
    NDArray
    | tuple[NDArray, csc_matrix]
    | tuple[NDArray, NDArray]
    | tuple[NDArray, csc_matrix, NDArray]
)

_RECONSTRUCTION_PATCH_TARGET_BYTES = 16 * 1024**2
"""Memory target for one dense reconstruction patch array.

Benchmarked on a Linux laptop (Intel Core i5-8365U, spams-bin 2.6.14) with 64
signals of 4,096 float64 samples, 192 atoms of length 128, and
``sc_lambda=0.2``. At ``step=1``, four signals used 15.5 MiB for their patches
and were fastest among batch sizes 4, 8, 16, 32, and 64. The 16 MiB target
selects four signals in that case and lets all 64 fit in one call at
``step=16`` or ``step=64``, where that was faster.

We chose 16 MiB as a conservative default to limit peak memory when patch
overlap is high. The best target can vary with hardware and workload.
"""

# Remove warning from OpenMP, present in older versions of python-spams.
if not "__version__" in dir(spams) or spams.__version__ <= "2.6.5.4":  # pyright: ignore[reportAttributeAccessIssue]
    import os

    os.environ["KMP_WARNINGS"] = "FALSE"


# Capture the installed wrapper's defaults, including optional learning parameters.
_TRAIN_DL_SIGNATURE = inspect.signature(spams.trainDL)


def _gen_patches_id(patches: NDArray) -> str:
    """Hash dtype, shape and all patch bytes in row order with bounded memory."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(f"{patches.dtype.str}:{patches.shape}:".encode("ascii"))
    if patches.flags.c_contiguous:
        digest.update(patches.data.cast("B"))
    else:
        with np.nditer(
            patches,
            order="C",
            flags=["external_loop", "buffered"],
            op_flags=["readonly", "contig"],  # pyright: ignore[reportArgumentType]
            buffersize=65536,
        ) as chunks:
            for chunk in chunks:
                digest.update(cast(NDArray, chunk).data.cast("B"))
    return "blake2b:" + digest.hexdigest()


def _solver_settings(options: dict[str, Any]) -> dict[str, Any]:
    """Return the SPAMS learning settings with omitted defaults filled in.

    Training records these settings in the history and compares them with
    the previous call's settings to decide whether to reuse the solver state.
    """
    execution_options = {"verbose", "numThreads", "log_deprecated", "logName"}
    bound = _TRAIN_DL_SIGNATURE.bind(None, **options)
    bound.apply_defaults()
    settings = {}
    for key, value in bound.arguments.items():
        # train() records lambda1 as a top-level history field and compares it
        # separately.
        if key in execution_options or key in {
            "X",
            "D",
            "model",
            "return_model",
            "iter",
            "lambda1",
        }:
            continue
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError(f"Expected a finite SPAMS setting for {key!r}")
        if not isinstance(value, (int, float, bool, str, type(None))):
            raise TypeError(f"Expected a scalar SPAMS setting for {key!r}")
        settings[key] = value
    # SPAMS resolves this default inside trainDL, after argument binding.
    if settings["iter_updateD"] is None:
        settings["iter_updateD"] = 5 if settings["batch"] else 1
    return settings


def _validate_model_and_get_iters(model: dict[str, Any], atoms: NDArray) -> int:
    """Validate solver statistics against the atoms and return total iterations.

    The returned counter includes earlier calls when SPAMS reused a solver
    model. Training subtracts the previous counter to get this call's iterations.
    """
    k, length = atoms.shape
    if not isinstance(model, dict) or model.keys() != {"A", "B", "iter"}:
        raise ValueError("Invalid SPAMS model fields")
    for key, shape in (("A", (k, k)), ("B", (length, k))):
        matrix = model[key]
        if (
            not isinstance(matrix, np.ndarray)
            or matrix.shape != shape
            or matrix.dtype != atoms.dtype
            or not np.isfinite(matrix).all()
        ):
            raise ValueError(f"Invalid SPAMS model matrix {key}")
    count = model["iter"]
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("Invalid SPAMS iteration counter")
    return int(count)


class DictionarySpams:
    """Learn a sparse dictionary for waveform reconstruction.

    Choose one of two ways to initialise the atoms.

    * **From existing atoms.** Provide `dict_init`. The array determines the
      atom length and dictionary size.
    * **From a signal pool.** Provide `signal_pool`, `a_length`, and
      `d_size` together.

    The dictionary can reconstruct signals of arbitrary length using sliding
    patches and can process multiple signals in minibatches. Use `train` to
    learn the atoms.

    Parameters
    ----------
    dict_init : ndarray of shape (d_size, a_length), optional
        C-contiguous array of initial atoms. Required when `signal_pool` is
        None. If both are supplied, `dict_init` takes precedence.
    model : dict, optional
        SPAMS training state containing ``'A'``, ``'B'``, and ``'iter'``.
        Supplying a model marks the atoms as trained. Set ``reuse_model=True``
        on the next call to resume from this state, since its previous learning
        settings are unknown.
    signal_pool : ndarray, optional
        C-contiguous signal or batch of signals with one signal per row.
        Required when `dict_init` is None.
    d_size : int, optional
        Number of atoms to initialise. Required when sampling initial atoms
        from `signal_pool`.
    a_length : int, optional
        Atom length in samples. Required when sampling initial atoms from
        `signal_pool`.
    wave_pos : array_like of shape (n_signals, 2), optional
        Start index and exclusive stop index of the region of interest in
        each signal from `signal_pool`.
    patch_min : int, optional
        Minimum number of samples a patch must take from the region in
        `wave_pos`. The default is 1.
    l2_normed : bool, optional
        If True (default), divide each nonzero extracted atom by its L2 norm.
    allow_allzeros : bool, optional
        If True, allow all-zero extracted atoms. The default is False.
    random_state : {None, int, array_like of int, SeedSequence}, optional
        Seed passed to :func:`clawdia.lib.extract_patches` when initialising
        the dictionary from random patches of `signal_pool`.
    ignore_completeness : bool, optional
        If False (default), require strictly more atoms than samples per atom.
    batch_size : int, optional
        Training minibatch size. The default is 64.
    n_train : int, optional
        Number of patches used by a previous training run.
    trained : bool, optional
        Whether the supplied state represents a trained dictionary. The default
        is False. Supplying a model sets this to True.
    mode_traindl : int, optional
        Sparse-coding mode passed to ``spams.trainDL``. The default is 0.
    modeD_traindl : int, optional
        Dictionary constraint mode passed to ``spams.trainDL``. The default is
        0.
    mode_lasso : int, optional
        Sparse-coding mode passed to ``spams.lasso``. The default is 2.
    identifier : str, optional
        Label for identifying the dictionary. The default is empty.

    Attributes
    ----------
    dict_init : ndarray of shape (n_initial_atoms, a_length)
        Initial atoms, stored as rows.
    components : ndarray of shape (n_atoms, a_length)
        Current atoms, stored as rows.
    d_size, a_length : int
        Configured number of atoms and length of each atom, respectively.
    lambda1 : float or None
        Regularisation parameter used in the latest successful training call.
    batch_size : int
        Training minibatch size.
    trained : bool
        Whether the dictionary has been trained.
    n_iter : int or None
        Iterations completed in the latest call. The SPAMS counter in
        ``model["iter"]`` includes earlier calls that share solver state.
    t_train : float or None
        Measured duration of the latest SPAMS training call in seconds.
    n_train : int or None
        Number of patches supplied in the latest call.
    training_history : list of dict
        One record per successful call since initialisation or reset.
        Each record contains ``train_set_id``, ``lambda1``,
        ``same_population``, ``reused_model``, ``n_train``, ``n_iter``,
        ``t_train`` and ``solver_settings``.
        Automatic solver reuse compares the next call with the learning
        settings in the latest record, so avoid editing the history.
    identifier : str
        Dictionary label.
    model : dict or None
        SPAMS training state, if available.
    mode_traindl, modeD_traindl, mode_lasso : int
        Solver modes passed to SPAMS.

    See Also
    --------
    clawdia.lib.extract_patches : Extract initial atoms from a signal pool.

    Notes
    -----
    - CLAWDIA's public arrays use row-oriented atoms and patches. The
      training and sparse-coding calls transpose those arrays for SPAMS,
      which expects column-oriented, Fortran-contiguous input [1]_.

    - For a discussion of the relationship between training and reconstruction
      regularisation, see :ref:`regularisation-parameter-coupling`.

    References
    ----------
    .. [1] SPAMS for Python documentation.
           https://thoth.inrialpes.fr/people/mairal/spams/doc-python/html/
    """

    def __init__(
        self,
        *,
        dict_init: NDArray | None = None,
        model: dict[str, Any] | None = None,
        signal_pool: NDArray | None = None,
        a_length: int | None = None,
        d_size: int | None = None,
        wave_pos: ArrayLike | None = None,
        patch_min: int = 1,
        l2_normed: bool = True,
        allow_allzeros: bool = False,
        random_state: lib.PCG64Seed = None,
        ignore_completeness: bool = False,
        batch_size: int = 64,
        n_train: int | None = None,
        trained: bool = False,
        mode_traindl: int = 0,
        modeD_traindl: int = 0,
        mode_lasso: int = 2,
        identifier: str = "",
    ) -> None:
        self.model = model
        self.dict_init = dict_init
        self.a_length = a_length
        self.d_size = d_size
        self.lambda1: float | None = None
        self.batch_size = batch_size
        self.n_iter: int | None = None
        self.t_train: float | None = None
        self.training_history: list[dict[str, Any]] = []
        self.trained = trained or (model is not None)
        self.n_train = n_train
        self.mode_traindl = mode_traindl
        self.modeD_traindl = modeD_traindl
        self.mode_lasso = mode_lasso
        self.identifier = identifier

        self._check_initial_parameters(
            signal_pool, ignore_completeness=ignore_completeness
        )

        # Explicit initial dictionary (trained or not).
        if self.dict_init is not None:
            self.d_size, self.a_length = self.dict_init.shape
            self.components = self.dict_init

        # Get the initial atoms from a set of signals.
        else:
            if TYPE_CHECKING:
                assert signal_pool is not None and self.a_length is not None
            self.dict_init = lib.extract_patches(
                signal_pool,
                patch_size=self.a_length,
                limits=wave_pos,
                n_patches=self.d_size,
                l2_normed=l2_normed,
                allow_allzeros=allow_allzeros,
                patch_min=patch_min,
                random_state=random_state,
            )
            self.components = self.dict_init

    def _prepare_training_options(
        self,
        patches: NDArray,
        *,
        lambda1: float,
        n_iter: int,
        same_population: bool | None,
        reuse_model: bool | None,
        verbose: bool,
        threads: int,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate training inputs and build the SPAMS call options."""
        if "warm_start" in kwargs:
            raise TypeError(
                "warm_start was removed. Use same_population=True to continue "
                "training and reuse_model to override solver state selection."
            )
        if isinstance(n_iter, bool) or not isinstance(n_iter, (int, np.integer)):
            raise TypeError("n_iter must be an integer")
        if n_iter == 0:
            raise ValueError("n_iter must be nonzero")
        if isinstance(lambda1, bool) or not isinstance(
            lambda1, (int, float, np.integer, np.floating)
        ):
            raise TypeError("lambda1 must be a real number")
        lambda1 = float(lambda1)
        if not np.isfinite(lambda1):
            raise ValueError("lambda1 must be finite")
        if patches.ndim != 2 or not len(patches) or patches.shape[1] == 0:
            raise ValueError("Expected nonempty two-dimensional patches")
        if patches.dtype not in (np.float32, np.float64):
            raise TypeError("Training patches must have dtype float32 or float64")
        if patches.shape[1] != self.a_length:
            raise ValueError("The length of 'patches' must match the atom length.")
        if self.trained:
            if not isinstance(same_population, bool):
                raise ValueError("Retraining requires same_population=True or False")
        elif same_population is not None:
            raise ValueError("Omit same_population for initial training")
        if reuse_model is not None and not isinstance(reuse_model, bool):
            raise TypeError("reuse_model must be a boolean or None")
        if "model" in kwargs or "D" in kwargs:
            raise TypeError("DictionarySpams supplies D and model")

        options = dict(
            batchsize=self.batch_size,
            K=self.d_size,
            lambda1=lambda1,
            iter=int(n_iter),
            mode=self.mode_traindl,
            modeD=self.modeD_traindl,
            verbose=verbose,
            numThreads=threads,
            return_model=True,
            **kwargs,
        )
        return {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in options.items()
        }

    def train(
        self,
        patches: NDArray,
        *,
        lambda1: float,
        n_iter: int,
        same_population: bool | None = None,
        reuse_model: bool | None = None,
        train_set_id: str | None = None,
        verbose: bool = False,
        threads: int = -1,
        **kwargs: Any,
    ) -> None:
        """Train the dictionary on fixed-length patches in place.

        Each call starts from the current atoms. Reusing the SPAMS model
        lets statistics from earlier patches influence subsequent updates.
        Call `reset` to restore the initial atoms.

        Parameters
        ----------
        patches : ndarray of shape (n_patches, a_length)
            Nonempty array of dtype ``float32`` or ``float64`` with one patch per
            row. Each patch must have the same length as the dictionary atoms.
        lambda1 : float
            Regularisation parameter for this call.
        n_iter : int
            Positive iteration count or negative duration in seconds.
            For example, ``-5`` requests five seconds of training.
        same_population : bool, optional
            Omit for initial training and after `reset`. When retraining,
            specify True for patches drawn from the same population as in
            the previous call or False for a different population.
        reuse_model : bool, optional
            Set True to reuse the saved SPAMS statistics and iteration
            counter, or False to start with fresh statistics. The default
            None selects automatically according to the rules in Notes.
        train_set_id : str, optional
            Nonempty label for the training patches. If omitted, compute a
            128-bit BLAKE2b hash of the array dtype, shape and contents in
            row order. The label has no effect on solver state reuse.
        verbose : bool, optional
            If True, enable SPAMS training output.
        threads : int, optional
            Number of SPAMS worker threads. The default, -1, uses all
            available processors.
        **kwargs
            Extra arguments passed to ``spams.trainDL``.

        Raises
        ------
        ValueError
            If the patches, `train_set_id` or population declaration are invalid,
            `lambda1` is nonfinite, `n_iter` is zero, or the requested solver
            state is missing or invalid.
        TypeError
            If `lambda1` or `n_iter` is missing, an argument has an invalid
            type, or the removed ``warm_start`` keyword is supplied.
        RuntimeError
            If SPAMS returns invalid atoms, an invalid solver state or a
            decreased iteration counter.

        See Also
        --------
        reset : Restore the initial atoms and clear training history.
        clawdia.lib.extract_patches : Generate training patches.

        Notes
        -----
        With ``reuse_model=None``, reuse requires a saved model and matching
        learning settings from the previous call. The requested iteration count
        or training duration, thread count, verbosity and logging can change.

        Each retraining call starts from the learned atoms. Use `reset` to
        restore the initial atoms. The table assumes a valid saved model,
        known previous settings and no changes to learning parameters other
        than ``lambda1``.

        .. list-table:: Atom and solver state reuse during retraining
            :header-rows: 1

            * - ``same_population``
              - ``lambda1``
              - ``reuse_model``
              - Start from learned atoms
              - Reuse solver state
            * - ``True``
              - Same
              - ``None``
              - Yes
              - Yes
            * - ``False``
              - Same
              - ``None``
              - Yes
              - No
            * - ``False``
              - Same
              - ``True``
              - Yes
              - Yes
            * - ``True``
              - Changed
              - ``None``
              - Yes
              - No
            * - ``True``
              - Changed
              - ``True``
              - Yes
              - Yes
            * - ``True``
              - Same
              - ``False``
              - Yes
              - No

        Explicit ``reuse_model=True`` allows reuse across changes in population
        or regularisation. You must still specify `same_population` when
        retraining, including when you supply a model to the constructor.
        """
        options = self._prepare_training_options(
            patches,
            lambda1=lambda1,
            n_iter=n_iter,
            same_population=same_population,
            reuse_model=reuse_model,
            verbose=verbose,
            threads=threads,
            kwargs=kwargs,
        )
        lambda1 = options["lambda1"]
        settings = _solver_settings(options)
        if reuse_model is None:
            reuse_model = bool(
                same_population
                and self.model is not None
                and self.training_history
                and self.training_history[-1]["lambda1"] == lambda1
                and self.training_history[-1]["solver_settings"] == settings
            )

        previous_iter = 0
        previous_model = None
        if reuse_model:
            if self.model is None:
                raise ValueError("reuse_model=True requires a saved SPAMS model")
            previous_iter = _validate_model_and_get_iters(self.model, self.components)
            previous_model = deepcopy(self.model)

        if train_set_id is None:
            train_set_id = _gen_patches_id(patches)
        elif not isinstance(train_set_id, str) or not train_set_id:
            raise ValueError("train_set_id must be a nonempty string")

        # Isolate native writes from the current state, including the initial atoms.
        atoms = self.components.T.copy(order="F")
        tic = time.perf_counter()
        components, model = spams.trainDL(
            patches.T, D=atoms, model=previous_model, **options
        )
        elapsed = time.perf_counter() - tic
        if components.shape != atoms.shape or not np.isfinite(components).all():
            raise RuntimeError("Invalid SPAMS dictionary")
        try:
            current_iter = _validate_model_and_get_iters(model, components.T)
        except ValueError as exc:
            raise RuntimeError("SPAMS returned an invalid solver state") from exc
        completed = current_iter - previous_iter
        if completed < 0:
            raise RuntimeError("SPAMS iteration counter decreased")

        self.components = components.T
        self.model = model
        self.trained = True
        self.lambda1 = lambda1
        self.n_train = len(patches)
        self.n_iter = completed
        self.t_train = elapsed
        self.training_history.append(
            {
                "train_set_id": train_set_id,
                "lambda1": lambda1,
                "same_population": same_population,
                "reused_model": reuse_model,
                "n_train": self.n_train,
                "n_iter": completed,
                "t_train": elapsed,
                "solver_settings": settings,
            }
        )

    def _reconstruct_single(
        self,
        signal: NDArray,
        sc_lambda: float,
        *,
        step: int = 1,
        normed_windows: bool = True,
        return_reg_path: bool = False,
        **kwargs_lasso: Any,
    ) -> tuple[NDArray, csc_matrix, NDArray | None]:
        if TYPE_CHECKING:
            assert self.a_length is not None
        patches, norms = lib.extract_patches(
            signal,
            patch_size=self.a_length,
            step=step,
            l2_normed=normed_windows,
            return_norm_coefs=True,
            allow_padding=True,
        )
        result = spams.lasso(
            patches.T,  # SPAMS works with Fortran order.
            D=self.components.T,  # ↑
            lambda1=sc_lambda,
            mode=self.mode_lasso,
            return_reg_path=return_reg_path,
            **kwargs_lasso,
        )
        if isinstance(result, tuple):
            code, path = result
        else:
            code, path = result, None

        patches = (self.components.T @ code).T
        if normed_windows:
            patches = patches * norms[:, None]

        signal_rec = lib.merge_patches(patches, step=step)[: signal.size]

        return signal_rec, code, path

    @overload
    def reconstruct(
        self,
        signal: NDArray,
        sc_lambda: float,
        *,
        step: int = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        with_code: Literal[False] = False,
        return_reg_path: Literal[False] = False,
        **kwargs: Any,
    ) -> NDArray: ...

    @overload
    def reconstruct(
        self,
        signal: NDArray,
        sc_lambda: float,
        *,
        step: int = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        with_code: Literal[True],
        return_reg_path: Literal[False] = False,
        **kwargs: Any,
    ) -> tuple[NDArray, csc_matrix]: ...

    @overload
    def reconstruct(
        self,
        signal: NDArray,
        sc_lambda: float,
        *,
        step: int = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        with_code: Literal[False] = False,
        return_reg_path: Literal[True],
        **kwargs: Any,
    ) -> tuple[NDArray, NDArray]: ...

    @overload
    def reconstruct(
        self,
        signal: NDArray,
        sc_lambda: float,
        *,
        step: int = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        with_code: Literal[True],
        return_reg_path: Literal[True],
        **kwargs: Any,
    ) -> tuple[NDArray, csc_matrix, NDArray]: ...

    @overload
    def reconstruct(
        self,
        signal: NDArray,
        sc_lambda: float,
        *,
        step: int = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        with_code: bool = ...,
        return_reg_path: bool = ...,
        **kwargs: Any,
    ) -> _Reconstruction: ...

    def reconstruct(
        self,
        signal: NDArray,
        sc_lambda: float,
        *,
        step: int = 1,
        normed: bool = True,
        normed_windows: bool = True,
        with_code: bool = False,
        return_reg_path: bool = False,
        **kwargs: Any,
    ) -> _Reconstruction:
        """Reconstruct a signal as a sparse combination of dictionary atoms.

        Parameters
        ----------
        signal : ndarray of shape (n_samples,)
            Signal to reconstruct.
        sc_lambda : float
            Regularisation parameter for sparse coding.
        step : int, optional
            Spacing in samples between consecutive patches. The default is 1.
        normed : bool, optional
            If True (default), normalise the reconstruction to the peak
            absolute amplitude of the reconstruction. The normalisation factor
            is also applied to the reconstruction coefficients.
        normed_windows : bool, optional
            If True (default), L2-normalise patches before sparse coding and
            restore their scale before reassembling the signal.
        with_code : bool, optional
            If True, also return the sparse coding coefficients.
        return_reg_path : bool, optional
            If True, append the LASSO regularisation path for the first patch.
            The default is False.
        **kwargs
            Extra arguments passed to ``spams.lasso``.

        Returns
        -------
        signal_rec : ndarray of shape (n_samples,)
            Reconstructed signal.
        code : scipy.sparse.csc_matrix of shape (d_size, n_patches)
            Sparse coefficients, with one row per atom and one column per
            patch. Returned only when `with_code` is True.
        path : ndarray of shape (d_size, max_length_path)
            Raw regularisation path returned by ``spams.lasso`` for the first
            patch, L2-normalised if `normed_windows` is True. Each row
            corresponds to an atom and
            successive columns contain the coefficient vectors along the path.
            Returned last when `return_reg_path` is True. The `normed` option
            does not rescale this array.

        See Also
        --------
        reconstruct_minibatch : Reconstruct multiple signals in minibatches.

        Notes
        -----
        A signal of at most `a_length` samples fits in one patch. Shorter
        signals are zero-padded on the right. For longer signals, all patches
        are coded in one call to ``spams.lasso``. The reconstruction and
        `code` cover all patches, but `path` describes only the first patch.
        This limitation is intrinsic to `spams.lasso()`.
        """
        if not isinstance(signal, np.ndarray):
            raise TypeError("'signal' must be a numpy array")

        signal_rec, code, path = self._reconstruct_single(
            signal,
            sc_lambda,
            step=step,
            normed_windows=normed_windows,
            return_reg_path=return_reg_path,
            **kwargs,
        )

        if normed and signal_rec.any():
            norm = np.max(np.abs(signal_rec))
            signal_rec /= norm
            code /= norm

        if path is not None:
            return (signal_rec, code, path) if with_code else (signal_rec, path)
        return (signal_rec, code) if with_code else signal_rec

    def _reconstruct_batch(
        self,
        strains: NDArray,
        *,
        sc_lambda: float,
        step: int = 1,
        normed_windows: bool = True,
        **kwargs: Any,
    ) -> NDArray:
        ns = strains.shape[0]

        if TYPE_CHECKING:
            assert self.a_length is not None
        patches, norms = lib.extract_patches(
            strains,
            patch_size=self.a_length,
            step=step,
            l2_normed=normed_windows,
            return_norm_coefs=True,
            allow_padding=True,
        )
        kwargs.pop("return_reg_path", None)
        codes = spams.lasso(
            patches.T,  # SPAMS works with Fortran order.
            D=self.components.T,  # ↑
            lambda1=sc_lambda,
            mode=self.mode_lasso,
            **kwargs,
        )

        patches = ((self.components.T @ codes) * norms).T
        lp = patches.shape[1]
        np_ = patches.shape[0] // ns  # Number of patches per strain
        patches = patches.reshape(ns, np_, lp, order="C")

        reconstructions = np.empty_like(strains)
        for i in range(ns):
            reconstruction = lib.merge_patches(patches[i], step=step)
            reconstructions[i] = reconstruction[: strains.shape[1]]

        return reconstructions

    def reconstruct_batch(
        self,
        signals: NDArray,
        sc_lambda: float,
        *,
        out: NDArray | None = None,
        step: int = 1,
        normed: bool = True,
        normed_windows: bool = True,
        **kwargs: Any,
    ) -> NDArray:
        """Reconstruct a batch of signals in a single sparse-coding call.

        Reassemble each signal by averaging its overlapping reconstructed
        patches. Use this method when the temporary arrays for the entire
        batch fit comfortably in memory.

        Parameters
        ----------
        signals : ndarray of shape (n_signals, n_samples)
            Signals to reconstruct, with one signal per row.
        sc_lambda : float
            Regularisation parameter for sparse coding.
        out : ndarray, optional
            Deprecated argument retained for compatibility. Its value is
            ignored.
        step : int, optional
            Spacing in samples between consecutive patches. The default is 1.
        normed : bool, optional
            If True (default), normalise each nonzero reconstruction by its
            peak absolute amplitude.
        normed_windows : bool, optional
            If True (default), L2-normalise patches before sparse coding and
            restore their scale before reassembling the signal.
        **kwargs
            Extra arguments passed to ``spams.lasso``.
            The flag `return_reg_path` is ignored.

        Returns
        -------
        ndarray of shape (n_signals, n_samples)
            Reconstructed signals.

        Warns
        -----
        UserWarning
            If `return_reg_path` is supplied. SPAMS returns a LASSO path only
            for the first patch in a batch. To obtain the path for the first
            patch of each signal, call :meth:`reconstruct` separately for each
            signal with ``return_reg_path=True``.

        See Also
        --------
        reconstruct_minibatch : Process large batches in smaller groups.

        Notes
        -----
        For signals much longer than an atom, one dense patch array takes
        roughly ``a_length / step`` times as much memory as the input. Small
        steps relative to the atom length cause many windows to overlap, so
        most input samples are copied into multiple patches. Patch
        normalisation, sparse coding and patch reconstruction can add further
        temporary allocations.

        For example, 1,000 signals of 4,096 ``float64`` samples each occupy
        about 31 MiB, and the final output occupies another 31 MiB. With
        256-sample atoms and ``step=1``, one dense patch array alone takes
        about 7.3 GiB. With ``step=128`` (50% overlap), the same patch array
        takes about 61 MiB. With modest batches or little overlap, the memory
        savings from :meth:`reconstruct_minibatch` can be small.
        """
        if "return_reg_path" in kwargs:
            warnings.warn(
                "reconstruct_batch ignores 'return_reg_path'. Use "
                "reconstruct(signal, sc_lambda, return_reg_path=True) to obtain "
                "the LASSO path for the first patch of a single signal.",
                UserWarning,
                stacklevel=2,
            )
        out = self._reconstruct_batch(
            signals,
            sc_lambda=sc_lambda,
            step=step,
            normed_windows=normed_windows,
            **kwargs,
        )

        if normed and out.any():
            lib.abs_normalise(out, axis=1)

        return out

    def reconstruct_minibatch(
        self,
        signals: NDArray,
        *,
        sc_lambda: float,
        step: int = 1,
        batchsize: int | None = None,
        normed: bool = True,
        normed_windows: bool = True,
        verbose: bool = True,
        **kwargs: Any,
    ) -> NDArray:
        """Reconstruct signals with sparse coding in minibatches.

        Apply the same reconstruction as :meth:`reconstruct_batch` to groups
        of signals. Write each group's reconstruction into a full-sized
        output array before processing the next group.

        Parameters
        ----------
        signals : ndarray of shape (n_signals, n_samples)
            Signals to reconstruct, with one signal per row.
        sc_lambda : float
            Regularisation parameter for sparse coding.
        step : int, optional
            Spacing in samples between consecutive patches. The default is 1.
        batchsize : int or None, optional
            Number of signals per minibatch. If None (default), choose the
            largest group whose extracted patch array fits within 16 MiB, using
            at least one signal per group. The estimate includes padding and
            uses the input dtype.
        normed : bool, optional
            If True (default), normalise each nonzero reconstruction by its
            peak absolute amplitude.
        normed_windows : bool, optional
            If True (default), L2-normalise patches before sparse coding and
            restore their scale before reassembling each signal.
        verbose : bool, optional
            If True (default), display a progress bar for all minibatches.
        **kwargs
            Extra arguments passed to ``spams.lasso``. The flag
            `return_reg_path` is ignored.

        Returns
        -------
        ndarray of shape (n_signals, n_samples)
            Reconstructed signals.

        See Also
        --------
        reconstruct_batch : Reconstruct all signals in one sparse-coding call.

        Notes
        -----
        The input and output arrays cover all signals. Temporary patch arrays
        and sparse codes cover only the current minibatch. This saves the most
        memory when `step` is small relative to the atom length. The 16 MiB
        target applies to the extracted patch array alone. Sparse coding and
        reconstruction use additional memory. Smaller minibatches also make
        more calls to SPAMS, so `batchsize` can affect runtime.
        """
        n_signals = signals.shape[0]
        if n_signals == 0:
            return np.empty_like(signals)

        if batchsize is None:
            if TYPE_CHECKING:
                assert self.a_length is not None
            patches_per_signal, _ = lib._patch_grid(
                signals.shape[1],
                patch_size=self.a_length,
                step=step,
                allow_padding=True,
            )
            bytes_per_signal = (
                patches_per_signal * int(self.a_length) * signals.itemsize
            )
            signals_in_budget = _RECONSTRUCTION_PATCH_TARGET_BYTES // bytes_per_signal
            batchsize = min(n_signals, max(1, signals_in_budget))
        elif batchsize <= 0:
            raise ValueError("'batchsize' must be positive")

        out = np.empty_like(signals)
        loop = range(0, n_signals, batchsize)
        if verbose:
            loop = tqdm(loop)

        for i0 in loop:
            i1 = i0 + batchsize
            minibatch = signals[i0:i1]
            out[i0:i1] = self._reconstruct_batch(
                minibatch,
                sc_lambda=sc_lambda,
                step=step,
                normed_windows=normed_windows,
                **kwargs,
            )

        if normed and out.any():
            lib.abs_normalise(out, axis=1)

        return out

    @overload
    def reconstruct_margin_constrained(
        self,
        signal: NDArray,
        *,
        margin: int | tuple[int, int] | list[int] | NDArray,
        lambda_lims: tuple[float, float] | list[float],
        step: int = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        full_output: Literal[False] = False,
        kwargs_bisect: dict[str, Any] | None = ...,
        kwargs_lasso: dict[str, Any] | None = ...,
    ) -> NDArray: ...

    @overload
    def reconstruct_margin_constrained(
        self,
        signal: NDArray,
        *,
        margin: int | tuple[int, int] | list[int] | NDArray,
        lambda_lims: tuple[float, float] | list[float],
        step: int = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        full_output: Literal[True],
        kwargs_bisect: dict[str, Any] | None = ...,
        kwargs_lasso: dict[str, Any] | None = ...,
    ) -> tuple[NDArray, csc_matrix | None, dict[str, Any]]: ...

    @overload
    def reconstruct_margin_constrained(
        self,
        signal: NDArray,
        *,
        margin: int | tuple[int, int] | list[int] | NDArray,
        lambda_lims: tuple[float, float] | list[float],
        step: int = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        full_output: bool,
        kwargs_bisect: dict[str, Any] | None = ...,
        kwargs_lasso: dict[str, Any] | None = ...,
    ) -> NDArray | tuple[NDArray, csc_matrix | None, dict[str, Any]]: ...

    def reconstruct_margin_constrained(
        self,
        signal: NDArray,
        *,
        margin: int | tuple[int, int] | list[int] | NDArray,
        lambda_lims: tuple[float, float] | list[float],
        step: int = 1,
        normed: bool = True,
        normed_windows: bool = True,
        full_output: bool = False,
        kwargs_bisect: dict[str, Any] | None = None,
        kwargs_lasso: dict[str, Any] | None = None,
    ) -> NDArray | tuple[NDArray, csc_matrix | None, dict[str, Any]]:
        """Reconstruct a signal with background noise suppression as the priority.

        Choose the sparse-coding regularisation parameter automatically from
        a segment expected to contain only background noise. Then use that
        parameter to reconstruct the full signal.

        Parameters
        ----------
        signal : ndarray of shape (n_samples,)
            Signal to reconstruct.
        margin : int or tuple or list or ndarray
            Samples expected to represent the background noise in `signal`.
            An integer selects the leading samples as ``signal[:margin]``.
            A pair selects the start and exclusive stop. An array supplies
            the margin samples directly.
        lambda_lims : tuple or list of (float, float)
            Search endpoints. The margin reconstruction should be zero at
            exactly one endpoint.
        step : int, optional
            Spacing in samples between consecutive patches. The default is 1.
        normed : bool, optional
            If True (default), normalise the reconstruction and coefficients by
            the peak absolute amplitude of the reconstruction.
        normed_windows : bool, optional
            If True (default), L2-normalise patches before sparse coding and
            restore their scale before reassembling the signal.
        full_output : bool, optional
            If True, also return sparse coefficients and solver results.
        kwargs_bisect : dict, optional
            Extra keyword arguments for `clawdia.lib.semibool_bisect`.
        kwargs_lasso : dict, optional
            Extra keyword arguments for ``spams.lasso``.
            The flag `return_reg_path` is ignored.

        Returns
        -------
        rec : ndarray of shape (n_samples,)
            Reconstructed signal. All zeros if the endpoints fail to bracket
            the transition.
        code : scipy.sparse.csc_matrix or None
            Sparse coefficients of shape ``(d_size, n_patches)``, or None if
            the transition was not bracketed. Returned only when `full_output`
            is True.
        result : dict
            Bisection results in the format returned by
            `clawdia.lib.semibool_bisect`. If the transition was not bracketed,
            ``'converged'`` is False and ``'x'`` is the smaller endpoint.
            Returned only when `full_output` is True.

        See Also
        --------
        reconstruct : Reconstruct a signal at a fixed regularisation value.
        clawdia.lib.semibool_bisect : Locate a zero-to-nonzero boundary.

        Notes
        -----
        The search uses the L1 norm of the reconstructed margin (the sum of the
        absolute sample values) as a measure of recovered noise [1]_. Bisection
        assumes a single transition to an all-zero reconstruction within
        `lambda_lims`. The full signal is reconstructed using the last tested
        parameter on the nonzero side of the bracket, keeping the
        regularisation close to the point where the reconstructed margin drops
        to zero. Each bisection step depends on the previous result and
        requires a separate margin reconstruction, adding cost compared with a
        fixed parameter.

        This method can be particularly useful for short transients with power
        well above the background. Faint parts of the target waveform can be
        suppressed along with the noise. In the GW170817 example [1]_, a 0.5 s
        segment starting 0.2 s after merger served as the margin. The
        reconstruction suppressed most of the background and recovered only
        part of the waveform.

        References
        ----------
        .. [1] M. Llorens-Monteagudo, A. Torres-Forné, and J. A. Font (2026).
               CLAWDIA: a dictionary learning framework for gravitational-wave
               data analysis. Machine Learning: Science and Technology 7(4),
               045014, sections 3.1.2 and 5.1.
               https://doi.org/10.1088/2632-2153/ae7e3a
        """
        kwargs_bisect = {} if kwargs_bisect is None else dict(kwargs_bisect)
        kwargs_lasso = {} if kwargs_lasso is None else dict(kwargs_lasso)
        kwargs_lasso.pop("return_reg_path", None)

        if isinstance(margin, int):
            margin = signal[:margin]
        elif isinstance(margin, (tuple, list)):
            if len(margin) != 2:
                raise ValueError(
                    "'margin': when given 'tuple' or 'list', it can contain "
                    "only 2 integers."
                )
            margin = signal[slice(*margin)]
        elif isinstance(margin, np.ndarray):
            pass
        else:
            raise TypeError(
                "'margin': expected types 'int', 'tuple' or 'NDArray'; "
                f"got '{type(margin).__name__}'."
            )

        # Function to be bisected.
        def fun(sc_lambda: float) -> float:
            rec, _, _ = self._reconstruct_single(
                margin,
                sc_lambda,
                step=step,
                normed_windows=normed_windows,
                **kwargs_lasso,
            )
            return np.sum(np.abs(rec))

        try:
            with warnings.catch_warnings():
                # Ignore specific warning from extract_patches since here we do
                # not care about reconstructing the entire strain (margin).
                warnings.filterwarnings(
                    "ignore", message="'signals' cannot be fully divided into patches.*"
                )
                result = lib.semibool_bisect(fun, *lambda_lims, **kwargs_bisect)

        except lib.BoundaryError:
            rec = np.zeros_like(signal)
            code = None
            result = {
                "x": np.min(lambda_lims),
                "f": 0.0,
                "converged": False,
                "niters": 0,
                "funcalls": 2,
            }

        else:
            rec, code = self.reconstruct(
                signal,
                result["x"],
                step=step,
                normed=normed,
                normed_windows=normed_windows,
                with_code=True,
                **kwargs_lasso,
            )

        return (rec, code, result) if full_output else rec

    @overload
    def reconstruct_iterative(
        self,
        signals: NDArray,
        *,
        sc_lambda: float = ...,
        step: int = ...,
        batchsize: int | None = ...,
        max_iter: int = ...,
        threshold: float = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        full_output: Literal[False] = False,
        verbose: bool = ...,
        kwargs_lasso: dict[str, Any] | None = ...,
    ) -> NDArray: ...

    @overload
    def reconstruct_iterative(
        self,
        signals: NDArray,
        *,
        sc_lambda: float = ...,
        step: int = ...,
        batchsize: int | None = ...,
        max_iter: int = ...,
        threshold: float = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        full_output: Literal[True],
        verbose: bool = ...,
        kwargs_lasso: dict[str, Any] | None = ...,
    ) -> tuple[NDArray, NDArray, NDArray[np.int_]]: ...

    @overload
    def reconstruct_iterative(
        self,
        signals: NDArray,
        *,
        sc_lambda: float = ...,
        step: int = ...,
        batchsize: int | None = ...,
        max_iter: int = ...,
        threshold: float = ...,
        normed: bool = ...,
        normed_windows: bool = ...,
        full_output: bool,
        verbose: bool = ...,
        kwargs_lasso: dict[str, Any] | None = ...,
    ) -> NDArray | tuple[NDArray, NDArray, NDArray[np.int_]]: ...

    def reconstruct_iterative(
        self,
        signals: NDArray,
        *,
        sc_lambda: float = 0.01,
        step: int = 1,
        batchsize: int | None = None,
        max_iter: int = 100,
        threshold: float = 0.001,
        normed: bool = True,
        normed_windows: bool = False,
        full_output: bool = False,
        verbose: bool = True,
        kwargs_lasso: dict[str, Any] | None = None,
    ) -> NDArray | tuple[NDArray, NDArray, NDArray[np.int_]]:
        """Reconstruct a signal by repeatedly sparse-coding its residual.

        Build up the reconstruction by repeatedly reconstructing what
        remains of the signal. A single call can process several signals,
        each with its own stopping point.

        Parameters
        ----------
        signals : ndarray of shape (n_samples,) or (n_signals, n_samples)
            A single signal or a batch with one signal per row.
        sc_lambda : float, optional
            Regularisation parameter for sparse coding. The default is 0.01.
        step : int, optional
            Spacing in samples between consecutive patches. The default is 1.
        batchsize : int or None, optional
            Number of signals per minibatch. If None (default),
            :meth:`reconstruct_minibatch` sizes each group to target 16 MiB
            for one dense patch array.
        max_iter : int, optional
            Maximum number of iterations, including the initial
            reconstruction. The default is 100.
        threshold : float, optional
            Stop processing a signal when the L2 norm of the change in
            its residual falls below this value. The default is 0.001.
        normed : bool, optional
            If True (default), scale each nonzero final reconstruction by
            its peak absolute amplitude.
        normed_windows : bool, optional
            If True, L2-normalise patches before sparse coding and restore
            their scale on every pass, including residual updates. The
            default is False to avoid amplifying small residuals during
            sparse coding.
        full_output : bool, optional
            If True, also return the residuals and per-signal iteration counts.
        verbose : bool, optional
            If True (default), display minibatch and iteration progress.
        kwargs_lasso : dict, optional
            Extra arguments passed to ``spams.lasso``.
            The flag `return_reg_path` is ignored.

        Returns
        -------
        reconstructions : ndarray of shape (n_signals, n_samples)
            Final accumulated reconstructions. A one-dimensional input
            yields a single row.
        residuals : ndarray of shape (n_signals, n_samples)
            Input signals minus the unnormalised reconstructions. Returned
            only when `full_output` is True.
        iters : ndarray of shape (n_signals,)
            Iteration count for each signal. Returned only when
            `full_output` is True.

        See Also
        --------
        reconstruct_minibatch : Reconstruct signals in minibatches.

        Notes
        -----
        Subtract the initial reconstruction from the input to obtain a
        residual. At each subsequent step, reconstruct the residual, add
        the result to the accumulated reconstruction, and subtract it from
        the residual. A zero initial reconstruction stops the process
        immediately for that signal.
        """
        if signals.ndim == 1:
            signals = signals[np.newaxis, :]
        kwargs_lasso = {} if kwargs_lasso is None else dict(kwargs_lasso)
        n_signals = signals.shape[0]

        # First iteration outside:
        if verbose:
            print("\nIteration 0")
            print(f"Signals remaining: {n_signals}")

        step_reconstructions = self.reconstruct_minibatch(
            signals,
            sc_lambda=sc_lambda,
            step=step,
            batchsize=batchsize,
            normed=False,  # Normalisation is (optionally) applied at the END.
            normed_windows=normed_windows,
            verbose=verbose,
            **kwargs_lasso,
        )
        final_reconstructions = step_reconstructions.copy()
        residuals = signals - step_reconstructions

        # Stop conditions
        iters = np.ones(n_signals, dtype=int)
        finished = ~step_reconstructions.any(
            axis=1
        )  # In case any reconstructions are 0 already.
        residuals_old = residuals.copy()

        while not np.all(finished) and iters.max() < max_iter:
            if verbose:
                print(f"\nIteration {iters.max():3d}")
                print(f"Signals remaining: {(~finished).sum():^13d}")

            step_reconstructions = self.reconstruct_minibatch(
                residuals[~finished],
                sc_lambda=sc_lambda,
                step=step,
                batchsize=batchsize,
                normed=False,  # Normalisation is (optionally) applied at the END.
                normed_windows=normed_windows,
                verbose=verbose,
                **kwargs_lasso,
            )
            final_reconstructions[~finished] += step_reconstructions
            residuals[~finished] -= step_reconstructions

            # Stop conditions
            iters[~finished] += 1
            residual_decrease = np.linalg.norm(
                residuals[~finished] - residuals_old[~finished], axis=1
            )
            finished[~finished] = residual_decrease < threshold
            residuals_old = residuals.copy()

            if verbose:
                print(
                    "CURRENT RESIDUAL DECREASE:\n"
                    f"Max: {residual_decrease.max()}\n"
                    f"Mean: {residual_decrease.mean()}\n"
                    f"Min: {residual_decrease.min()}\n"
                )

        if not np.all(finished):
            print("WARNING: reached max_iter before finishing all the reconstructions")

        if normed:
            lib.abs_normalise(final_reconstructions, axis=1)

        return (
            (final_reconstructions, residuals, iters)
            if full_output
            else final_reconstructions
        )

    def reconstruct_loss_optimised(
        self,
        strain: NDArray,
        *,
        reference: NDArray,
        step: int = 1,
        limits: tuple[int, ...] | list[int] | NDArray[np.integer[Any]] | None = None,
        loss_func: (
            Literal["overlap", "match", "ssim"] | Callable[[NDArray, NDArray], float]
        ) = "overlap",
        normed: bool = True,
        normed_windows: bool = True,
        kwargs_minimize: dict[str, Any] | None = None,
        kwargs_lasso: dict[str, Any] | None = None,
        verbose: bool = False,
    ) -> tuple[NDArray, float, float]:
        """Optimise a signal reconstruction against a reference.

        Choose the sparse-coding regularisation parameter by minimising a loss
        between the reconstruction and the reference waveform. The comparison
        can focus on a selected interval, and the chosen parameter is used to
        reconstruct the full signal.

        Parameters
        ----------
        strain : ndarray of shape (n_samples,)
            Signal to reconstruct.
        reference : ndarray of shape (n_samples,)
            Reference signal to compare with the reconstruction.
        step : int, optional
            Spacing in samples between consecutive patches. The default is 1.
        limits : sequence of int, optional
            Slice arguments for the interval on which to minimise the loss.
            Typically a start and exclusive stop. By default, use the whole
            signal.
        loss_func : {'overlap', 'match', 'ssim'} or callable, optional
            The default, ``'overlap'``, minimises
            :func:`~clawdia.estimators.doverlap` at fixed time and phase
            alignment. Use ``'match'`` to minimise
            :func:`~clawdia.estimators.imatch` when time and phase shifts
            are allowed, or ``'ssim'`` to minimise
            :func:`~clawdia.estimators.dssim`. A custom function accepts the
            reconstruction and reference, in that order, and returns a
            distance-like value with zero as the best score and one as the
            worst.
        normed : bool, optional
            If True (default), scale nonzero reconstructions by their peak
            absolute amplitude before comparison and on return.
        normed_windows : bool, optional
            If True (default), L2-normalise patches before sparse coding and
            restore their scale before reassembling the signal.
        kwargs_minimize : dict, optional
            Extra arguments for :func:`scipy.optimize.minimize_scalar`.
            Specify brackets or bounds in base-10 log space. By default,
            bounded minimisation uses log bounds ``(-2, 1)``, 100 iterations,
            and an absolute tolerance of 0.04 in log space.
        kwargs_lasso : dict, optional
            Extra arguments passed to ``spams.lasso``.
            The flag `return_reg_path` is ignored.
        verbose : bool, optional
            If True, print optimisation results and set the optimiser's
            display level to 3 unless one was supplied.

        Returns
        -------
        rec : ndarray of shape (n_samples,)
            Full signal reconstructed using the selected parameter.
        l_opt : float
            Selected regularisation parameter in linear units.
        loss : float
            Loss at the selected parameter, computed on the interval
            specified by `limits` if given. Includes the penalty if the
            reconstruction on that interval is all zero.

        Notes
        -----
        :func:`scipy.optimize.minimize_scalar` searches over the base-10
        logarithm of the regularisation parameter. When the reconstruction on
        the comparison interval is all zero, the loss is replaced by a penalty
        that increases with the regularisation parameter. This moves the search
        away from all-zero reconstructions.
        """
        if kwargs_minimize is None:
            kwargs_minimize = {
                "method": "bounded",
                "bounds": (-2, 1),
                "options": {"maxiter": 100, "xatol": 0.04},
            }
        else:
            kwargs_minimize = dict(kwargs_minimize)
            if "options" in kwargs_minimize:
                kwargs_minimize["options"] = dict(kwargs_minimize["options"])
        kwargs_lasso = {} if kwargs_lasso is None else dict(kwargs_lasso)
        kwargs_lasso.pop("return_reg_path", None)

        # Trim strain and reference if limits are specified.
        sl = slice(None) if limits is None else slice(*limits)
        reference_ = reference[sl]
        strain_ = strain[sl]

        # Set the loss function:
        if loss_func == "match":
            lossf = lambda x: estimators.imatch(x, reference_)
            _worst = 1.0
            _eps = 1e-2  # start a hair above worst
        elif loss_func == "ssim":
            lossf = lambda x: estimators.dssim(x, reference_)
            _worst = 0.5
            _eps = 1e-2  # start a hair above worst
        elif loss_func == "overlap":
            # The closure inside `_doverlap_loss` reuses the FFT of the
            # reference.
            lossf = estimators._doverlap_loss(reference_, at=1)
            _worst = 0.5  # dOverlap ϵ [0, ~0.5] in practice; theoretical worst = 1.0 for full anticorrelation
            _eps = 1e-3  # keep this very close to 0.5
        elif callable(loss_func):
            lossf = lambda x: loss_func(x, reference_)
            _worst = 1.0  # conservative default
            _eps = 1e-2
        else:
            raise ValueError(f"loss function '{loss_func}' not implemented")

        # Extract log10-lambda search bounds if provided; else default to [0.01, 10] => [-2, 1]
        log_bounds = kwargs_minimize.get("bounds", (np.log10(0.01), np.log10(10.0)))
        if log_bounds[0] > log_bounds[1]:
            log_bounds = log_bounds[::-1]
        log_l_min, log_l_max = float(log_bounds[0]), float(log_bounds[1])
        if not np.isfinite(log_l_min) or not np.isfinite(log_l_max):
            # Fall back
            log_l_min, log_l_max = -2.0, 1.0
        if log_l_min == log_l_max:
            raise ValueError("'bounds' must contain two distinct values")

        # Build a gentle positive slope so the penalty increases with
        # log10(lambda). Make it span a modest delta across the search range;
        # this keeps it dominant only when rec==0. For dOverlap keep the rise
        # small; for DSSIM allow a bit more headroom.
        span = 0.10 if loss_func == "overlap" else 0.25
        slope = span / (log_l_max - log_l_min)
        intercept = _worst + _eps  # start just above the worst value

        def _null_penalty(l_rec_log: float) -> float:
            # Affine function in log-space: at log_l_min it's ~worst+eps and
            # then rises linearly
            return intercept + slope * (l_rec_log - log_l_min)

        best_evaluation: tuple[float, float, NDArray] | None = None

        def reconstruct_at(signal: NDArray, sc_lambda: float) -> NDArray:
            return self.reconstruct(
                signal,
                sc_lambda,
                step=step,
                normed=normed,
                normed_windows=normed_windows,
                **kwargs_lasso,
            )

        def cost_function(l_rec_log: float) -> float:
            nonlocal best_evaluation
            l_rec = 10**l_rec_log  # Opitimizes lambda in log. space!
            rec = reconstruct_at(strain_, l_rec)
            if rec.any():
                candidate_loss = lossf(rec)
            else:
                # If reconstruction is identically zero, go away from larger lambda:
                candidate_loss = _null_penalty(l_rec_log)

            # Keep the best reconstruction
            if best_evaluation is None or candidate_loss <= best_evaluation[1]:
                best_evaluation = (l_rec_log, candidate_loss, rec)

            return candidate_loss

        if verbose:
            # Add maximum verbosity to `scipy.optimize.minimize_scalar`, unless
            # the `disp` option is present.
            if "options" in kwargs_minimize:
                if "disp" not in kwargs_minimize["options"]:
                    kwargs_minimize["options"]["disp"] = 3
            else:
                kwargs_minimize["options"] = {"disp": 3}

        # Current tested version of SciPy (1.17.1) lacks type annotations for
        # `minimize_scalar()`.
        result = cast(
            scipy.optimize.OptimizeResult,
            scipy.optimize.minimize_scalar(cost_function, **kwargs_minimize),
        )
        l_opt = 10 ** result["x"]
        if best_evaluation is not None and best_evaluation[0] == result["x"]:
            _, loss, rec_optimised = best_evaluation
        else:
            # Custom optimisers may report a point they did not evaluate.
            rec_optimised = reconstruct_at(strain_, l_opt)
            loss = (
                lossf(rec_optimised)
                if rec_optimised.any()
                else _null_penalty(result["x"])
            )

        # If the section to be optimised was shorter than the whole strain,
        # we need to reconstruct the whole strain with the found lambda.
        # Otherwise, we keep the `rec` value directly from the cost function.
        if limits is not None:
            if verbose:
                print("Reconstructing the whole strain with the optimal lambda found.")
            rec = reconstruct_at(strain, l_opt)
        else:
            rec = rec_optimised

        if verbose:
            success = result["success"]
            print(f"Optimisation results:\n> Minimisation success: {success}")
            if not success:
                print("  Reason\n  ------\n" + result["message"] + "\n  ------")
            print(
                f"> Lambda optimized: {l_opt}\n"
                f"> Iterations performed: {result['nit']}\n"
                f"> Final loss: {loss}"
            )

        return rec, l_opt, loss

    def save(self, file: str | PathLike[str] | BinaryIO) -> None:
        """Save the dictionary state to a NumPy archive.

        Store the SPAMS training state as separate arrays and an iteration
        count so that training can resume after loading.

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
        save_state(file, vars(self), dictionary_type="DictionarySpams")

    def copy(self) -> Self:
        """Create an independent copy of the dictionary.

        Returns
        -------
        DictionarySpams
            Deep copy of the dictionary and its training state.
        """
        return deepcopy(self)

    def reset(self) -> None:
        """Restore the initial atoms and clear the training state.

        Clear the solver model, training history, regularisation parameter
        and latest training measurements.

        Raises
        ------
        RuntimeError
            If the initial atoms are unavailable.
        """
        if self.dict_init is None:
            raise RuntimeError("the initial dictionary is not available")

        self.components = self.dict_init
        self.model = None
        self.trained = False
        self.lambda1 = None
        self.n_iter = None
        self.training_history.clear()
        self.n_train = None
        self.t_train = None

    def _check_initial_parameters(
        self, signal_pool: NDArray | None, *, ignore_completeness: bool
    ) -> None:
        # Explicit initial dictionary.
        if self.dict_init is not None:
            if not isinstance(self.dict_init, np.ndarray):
                raise TypeError(
                    f"'{type(self.dict_init).__name__}' is not a valid 'dict_init'"
                )

            if not self.dict_init.flags.c_contiguous:
                raise ValueError("'dict_init' must be a C-contiguous array")

            if (
                self.dict_init.shape[1] >= self.dict_init.shape[0]
                and not ignore_completeness
            ):
                raise ValueError(
                    "the dictionary must be overcomplete (d_size > a_length)"
                )

        # Signal pool from where to extract the initial dictionary.
        elif signal_pool is not None:
            if not isinstance(signal_pool, np.ndarray):
                raise TypeError(
                    f"'{type(signal_pool).__name__}' is not a valid 'signal_pool'"
                )

            if not signal_pool.flags.c_contiguous:
                raise ValueError("'signal_pool' must be a C-contiguous array")

            if self.a_length is None or self.d_size is None:
                raise TypeError(
                    "'a_length' and 'd_size' must be explicitly provided along 'signal_pool'"
                )

            if (self.a_length >= self.d_size) and not ignore_completeness:
                raise ValueError(
                    "the dictionary must be overcomplete (d_size > a_length)"
                )

        else:
            raise ValueError("either 'dict_init' or 'signal_pool' must be provided")
