"""Sparse dictionary models and functions for saving and loading them.

The same dictionary learning method can support several tasks. For example,
:class:`DictionarySpams` provides methods for reconstructing waveforms. To
build a classifier, you can train a separate dictionary for each class,
reconstruct a new signal with each dictionary and assign it to the class with
the smallest reconstruction error.

:class:`DictionaryLRSDL` provides a built-in classifier. It learns
class-specific atoms and, optionally, shared atoms jointly from labelled
signals. Its :meth:`~DictionaryLRSDL.predict` method compares the sparse-coding
losses across classes.
"""

from os import PathLike
from typing import BinaryIO

import numpy as np

from ._dictionary_io import load_state
from ._dictionary_lrsdl import DictionaryLRSDL, _discard_unused_lrsdl_settings
from ._dictionary_spams import DictionarySpams

__all__ = ['DictionaryLRSDL', 'DictionarySpams', 'load', 'save']


def load(
    file: str | PathLike[str] | BinaryIO,
    *,
    allow_pickle: bool = False,
) -> DictionaryLRSDL | DictionarySpams:
    """Load a saved dictionary and restore its state.

    Parameters
    ----------
    file : str or path-like or file-like
        Path to a saved ``.npz`` archive, or a binary file object.
    allow_pickle : bool, optional
        Allow loading pickled objects from older archives that used it. The
        default is False. Dictionaries saved in format version 2 do not require
        pickle.

    Returns
    -------
    DictionaryLRSDL or DictionarySpams
        Dictionary with its stored attributes restored.

    Raises
    ------
    ValueError
        If the dictionary type is unknown or the archive contains pickled
        objects and `allow_pickle` is False.

    See Also
    --------
    save : Save a dictionary to an archive.

    Notes
    -----
    For older archives without an explicit dictionary type, including those
    from before version 0.4, infer it from the stored attributes.

    For LRSDL dictionaries, restore any saved training matrices and the final
    `training_loss`. Each missing attribute defaults to None.

    .. warning::

       Unpickling can execute arbitrary code. Set ``allow_pickle=True`` only
       for archives from a trusted source. To convert an older archive, load it
       once and use :func:`save` to write a new file.
    """
    dico_raw, is_legacy = load_state(file, allow_pickle=allow_pickle)

    if '_dictionary_type' in dico_raw:
        dictionary_type = dico_raw.pop('_dictionary_type')
        if not isinstance(dictionary_type, str):
            raise ValueError("The stored dictionary type must be a string.")
    else:
        # Older archives predate the explicit type field.
        dictionary_type = 'DictionaryLRSDL' if 'lambd2' in dico_raw else 'DictionarySpams'

    if dictionary_type == 'DictionaryLRSDL':
        _discard_unused_lrsdl_settings(dico_raw)
        if dico_raw['k0'] == 0:
            # Older archives can contain Dictol's zero placeholder.
            dico_raw.pop('X0', None)
        dico = DictionaryLRSDL(
            lambd=dico_raw.pop('lambd'),
            lambd2=dico_raw.pop('lambd2'),
            k=dico_raw.pop('k'),
            k0=dico_raw.pop('k0'),
            eta=dico_raw.pop('eta'),
        )
    
    elif dictionary_type == 'DictionarySpams':
        dict_init = dico_raw.pop('dict_init')
        
        # For backwards compatibility with versions previous to v0.4,
        # transpose it from Fortran to C order.
        if is_legacy and dict_init.flags.f_contiguous:
            dict_init = dict_init.T
        
        # A saved dictionary can have been initialised with ignore_completeness=True.
        dico = DictionarySpams(dict_init=dict_init, ignore_completeness=True)
    else:
        raise ValueError(f"Unknown dictionary type {dictionary_type!r}.")

    # Restore the state of the dictionary
    for key, value in dico_raw.items():
        # For backwards compatibility with versions previous to v0.4,
        # transpose all dictionary components from Fortran to C order.
        if (
            is_legacy
            and isinstance(value, np.ndarray)
            and value.ndim == 2
            and value.flags.f_contiguous
        ):
            value = value.T

        if (
            isinstance(dico, DictionaryLRSDL)
            and key in {'D_range', 'Y_range'}
            and isinstance(value, np.ndarray)
        ):
            value = value.tolist()

        setattr(dico, key, value)
    
    return dico


def save(
    file: str | PathLike[str] | BinaryIO,
    dico: DictionaryLRSDL | DictionarySpams,
) -> None:
    """Save a dictionary to a NumPy archive.

    The archive records its format version in ``_format_version``, the
    dictionary type in ``_dictionary_type`` and the version of CLAWDIA used to
    save it in ``_clawdia_version``.

    For LRSDL dictionaries, it also includes the final training loss and any
    training matrices retained during fitting.

    As a safety measure, pickle is disabled in `numpy.savez`.

    Parameters
    ----------
    file : str or path-like or file-like
        Destination path or writable binary file object. For paths,
        `numpy.savez` appends the ``.npz`` suffix if needed.
    dico : DictionaryLRSDL or DictionarySpams
        Dictionary to save.

    Raises
    ------
    ValueError
        If a stored attribute requires pickling.

    See Also
    --------
    load : Restore a dictionary from an archive.
    """
    dico.save(file)
