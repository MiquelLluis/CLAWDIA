"""Main module for managing all SDL models.

This module serves as the central interface for handling dictionary models 
included in the CLAWDIA pipeline. It provides classes and functions to load, 
save, and manage different types of dictionary models used in Sparse Dictionary 
Learning (SDL). Support is included for both SPAMS-based dictionaries and 
Low-Rank Sparse Dictionary Learning (LRSDL) models, ensuring compatibility and 
ease of use.

"""
import numpy as np

from ._dictionary_spams import DictionarySpams
from ._dictionary_lrsdl import DictionaryLRSDL


__all__ = ['DictionarySpams', 'DictionaryLRSDL', 'load', 'save']


def load(file):
    """Load a trusted dictionary archive and restore its model state."""
    with np.load(file, allow_pickle=True) as archive:
        dico_raw = {
            key: value.item() if value.ndim == 0 else value
            for key, value in archive.items()
        }
    is_legacy = dico_raw.pop('_clawdia_format_version', None) is None

    # Initialize the correct dictionary instance.
    if 'lambd2' in dico_raw:  # LRSDL
        dico = DictionaryLRSDL(
            lambd=dico_raw.pop('lambd'), lambd2=dico_raw.pop('lambd2'), eta=dico_raw.pop('eta'),
            k=dico_raw.pop('k'), k0=dico_raw.pop('k0'), updateX_iters=dico_raw.pop('updateX_iters'),
            updateD_iters=dico_raw.pop('updateD_iters')
        )
    
    else:  # SPAMS
        dict_init = dico_raw.pop('dict_init')
        if is_legacy:
            # Pre-0.4 SPAMS archives store atoms as columns. Use the saved
            # dimensions when possible because singleton axes have both flags.
            atom_shape = (
                dico_raw.get('d_size'),
                dico_raw.get('a_length', dico_raw.get('p_size')),
            )
            transposed = dict_init.flags.f_contiguous and not dict_init.flags.c_contiguous
            if atom_shape != atom_shape[::-1]:
                if dict_init.shape == atom_shape:
                    transposed = False
                elif dict_init.shape == atom_shape[::-1]:
                    transposed = True
            if transposed:
                dict_init = dict_init.T
                if 'components' in dico_raw:
                    dico_raw['components'] = dico_raw['components'].T

        # A saved model may have been constructed with ignore_completeness=True.
        dico = DictionarySpams(
            dict_init=np.ascontiguousarray(dict_init), ignore_completeness=True
        )

    if isinstance(dico, DictionaryLRSDL):
        # Dictol's arrays already have the backend's layout on disk.
        for key in ('D_range', 'Y_range'):
            if isinstance(dico_raw.get(key), np.ndarray):
                dico_raw[key] = dico_raw[key].tolist()
    vars(dico).update(dico_raw)

    return dico


def save(file, dico):
    """Same as using the dictionary's save method."""
    dico.save(file)
