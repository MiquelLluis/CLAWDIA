"""Combine trained dictionaries for signal classification.

The example pipeline denoises and normalises strain data before
passing it to a classifier.

.. warning::

   This module is under development. The interface and behaviour may
   change in future releases.
"""

from typing import Any

from .dictionaries import DictionaryLRSDL, DictionarySpams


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
            raise ValueError("the classification dictionary must be fitted first")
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

    def __call__(self, strains, with_losses=False, with_preprocessed=False):
        """Denoise and classify a batch of strains.

        Parameters
        ----------
        strains : ndarray of shape (n_signals, n_samples)
            Input strains, with one strain per row.
        with_losses : bool, optional
            If True, also return the classification loss for each strain.
        with_preprocessed : bool, optional
            If True, append the denoised and normalised strains to the result.

        Returns
        -------
        y_pred : ndarray of shape (n_signals,)
            Predicted labels.
        losses : ndarray of shape (n_signals,)
            Minimum classification losses. Returned only when `with_losses`
            is True.
        preprocessed : ndarray of shape (n_signals, n_samples)
            Denoised and normalised strains. Returned only when
            `with_preprocessed` is True.
        """
        chewed = self._preprocess(strains)
        results = self._predict(chewed, with_losses=with_losses)
        if with_preprocessed:
            if not isinstance(results, tuple):
                results = (results,)
            results = results + (chewed,)
        return results

    def _preprocess(self, strains):
        # Denoise + norm
        pps = self.dico_den.reconstruct_minibatch(strains, normed=True, **self.dico_den_params)
        return pps

    def _predict(self, strains, with_losses=False):
        results = self.dico_clas.predict(strains, with_losses=with_losses, **self.dico_clas_params)
        return results
