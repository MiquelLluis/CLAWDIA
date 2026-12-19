"""Combine trained dictionaries for signal classification.

The example pipeline denoises and normalises strain data before
passing it to a classifier.

.. warning::

   This module is under development. The interface and behaviour may
   change in future releases.
"""

from typing import Any, Literal, TypeAlias, overload

import numpy as np
from numpy.typing import NDArray

from .dictionaries import DictionaryLRSDL, DictionarySpams

_Labels: TypeAlias = NDArray[np.intp]
_LabelsAndLosses: TypeAlias = tuple[_Labels, NDArray[np.float64]]
_FullResult: TypeAlias = tuple[_Labels, NDArray[np.float64], NDArray]


class Pipeline:
    """Denoise and classify gravitational-wave strains.

    Call the instance with a batch of strains to reconstruct and normalise
    each strain before classification.

    Each constructor argument is stored as a public attribute of the same
    name.

    Parameters
    ----------
    dico_den : DictionarySpams
        Trained dictionary for denoising.
    dico_den_params : dict
        Keyword arguments for
        :meth:`~clawdia.dictionaries.DictionarySpams.reconstruct_minibatch`,
        including `sc_lambda`.
    dico_clas : DictionaryLRSDL
        Trained dictionary for classification.
    dico_clas_params : dict
        Keyword arguments for
        :meth:`~clawdia.dictionaries.DictionaryLRSDL.predict`.

    Raises
    ------
    ValueError
        If the classifier has no learned atoms or the denoising atoms are
        longer than the classification atoms.
    """

    def __init__(
        self,
        *,
        dico_den: DictionarySpams,
        dico_den_params: dict[str, Any],
        dico_clas: DictionaryLRSDL,
        dico_clas_params: dict[str, Any],
    ) -> None:
        if dico_clas.D is None:
            raise ValueError("the classification dictionary must be trained first")
        if dico_den.components.shape[1] > dico_clas.D.shape[0]:
            raise ValueError(
                "the length of the atoms of the denoising dictionary must be shorter"
                " or equal to the length of the atoms of the classification dictionary"
            )

        # Load settings and dictionaries.
        self.dico_den = dico_den
        self.dico_den_params = dico_den_params
        self.dico_clas = dico_clas
        self.dico_clas_params = dico_clas_params

    @overload
    def __call__(
        self, strains: NDArray, *, full_output: Literal[False] = False
    ) -> _Labels: ...

    @overload
    def __call__(
        self, strains: NDArray, *, full_output: Literal[True]
    ) -> _FullResult: ...

    def __call__(
        self, strains: NDArray, *, full_output: bool = False
    ) -> _Labels | _FullResult:
        """Denoise and classify a batch of strains.

        Parameters
        ----------
        strains : ndarray of shape (n_signals, n_samples)
            Input strains, with one strain per row.
        full_output : bool, optional
            If True, also return classification losses and preprocessed
            strains. By default, return only the predicted labels.

        Returns
        -------
        y_pred : ndarray of shape (n_signals,)
            Predicted labels.
        losses : ndarray of shape (n_signals,)
            Minimum classification losses. Returned only when `full_output`
            is True.
        preprocessed : ndarray of shape (n_signals, n_samples)
            Denoised and normalised strains. Returned only when
            `full_output` is True.
        """
        preprocessed = self._preprocess(strains)
        labels, losses = self._predict(preprocessed)
        return (labels, losses, preprocessed) if full_output else labels

    def _preprocess(self, strains: NDArray) -> NDArray:
        return self.dico_den.reconstruct_minibatch(
            strains, normed=True, **self.dico_den_params
        )

    def _predict(self, strains: NDArray) -> _LabelsAndLosses:
        return self.dico_clas.predict(
            strains, with_losses=True, **self.dico_clas_params
        )
