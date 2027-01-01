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
from typing import Any, BinaryIO

import numpy as np

from ._dictionary_io import load_state
from ._dictionary_lrsdl import DictionaryLRSDL, _discard_unused_lrsdl_settings
from ._dictionary_spams import DictionarySpams

__all__ = ["DictionaryLRSDL", "DictionarySpams", "load", "save"]


def _restore_legacy_spams_atoms(state: dict[str, Any]) -> None:
    """Restore row-oriented atoms in an unversioned SPAMS archive."""
    initial = state["dict_init"]
    # Before v0.4, each column held one atom of length p_size. Since v0.4, each
    # row holds one atom of length a_length. In both formats, d_size counts the
    # atoms. Use the saved atom count and length to decide which axis holds the
    # samples.
    row_shape = (state.get("d_size"), state.get("a_length", state.get("p_size")))
    column_shape = row_shape[::-1]
    if row_shape != column_shape and initial.shape in (row_shape, column_shape):
        transpose = initial.shape == column_shape
    else:
        # Square matrices and archives without dimensions need a layout hint.
        transpose = initial.flags.f_contiguous and not initial.flags.c_contiguous

    for key in ("dict_init", "components"):
        if key in state:
            atoms = state[key]
            state[key] = np.ascontiguousarray(atoms.T if transpose else atoms)


def _restore_legacy_lrsdl_axes(state: dict[str, Any]) -> None:
    """Undo transposes introduced by loading and re-saving a model in v0.5.
    
    Dictol stores atoms and windows in columns, with one coefficient row per
    atom. The v0.5 loader transposed Fortran-contiguous matrices, which
    includes both row and column vectors when there is a single shared atom.
    """
    n_atoms = state["D_range"][-1] if state.get("D_range") else None
    n_windows = state["Y_range"][-1] if state.get("Y_range") else None
    for key, axis, count in (
        ("D", 1, n_atoms),
        ("D0", 1, state["k0"]),
        ("X", 0, n_atoms),
        ("X0", 0, state["k0"]),
        ("Y", 1, n_windows),
    ):
        matrix = state.get(key)
        if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
            continue
        # Preserve the saved axes when the dimensions are ambiguous.
        if matrix.shape[axis] != count and matrix.shape[1 - axis] == count:
            state[key] = matrix.T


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

    SPAMS training history is restored as a list of dictionaries. Older
    archives without history retain any recorded training results, which may be
    cumulative. Their history starts empty. To continue with saved statistics
    when previous settings are unknown, set ``reuse_model=True``.

    For unversioned SPAMS archives, use the saved dictionary size and atom
    length to restore atoms as rows. Fall back to the initial dictionary's
    memory order when the dimensions do not determine the orientation.

    For LRSDL dictionaries, restore any saved training matrices and the final
    `training_loss`. Each missing attribute defaults to None. For unversioned
    archives, use the saved atom and window counts to recover Dictol's layout.

    .. warning::

       Unpickling can execute arbitrary code. Set ``allow_pickle=True`` only
       for archives from a trusted source. To convert an older archive, load it
       once and use :func:`save` to write a new file.
    """
    dico_raw, is_legacy = load_state(file, allow_pickle=allow_pickle)

    if "_dictionary_type" in dico_raw:
        dictionary_type = dico_raw.pop("_dictionary_type")
        if not isinstance(dictionary_type, str):
            raise ValueError("The stored dictionary type must be a string.")
    else:
        # Older archives predate the explicit type field.
        dictionary_type = (
            "DictionaryLRSDL" if "lambd2" in dico_raw else "DictionarySpams"
        )

    if dictionary_type == "DictionaryLRSDL":
        _discard_unused_lrsdl_settings(dico_raw)
        if dico_raw["k0"] == 0:
            # Older archives can contain Dictol's zero placeholder.
            dico_raw.pop("X0", None)
        for key in ("D_range", "Y_range"):
            if isinstance(dico_raw.get(key), np.ndarray):
                dico_raw[key] = dico_raw[key].tolist()
        if is_legacy:
            _restore_legacy_lrsdl_axes(dico_raw)
        dico = DictionaryLRSDL(
            lambd=dico_raw.pop("lambd"),
            lambd2=dico_raw.pop("lambd2"),
            k=dico_raw.pop("k"),
            k0=dico_raw.pop("k0"),
            eta=dico_raw.pop("eta"),
        )

    elif dictionary_type == "DictionarySpams":
        if is_legacy:
            _restore_legacy_spams_atoms(dico_raw)

        # Before history was recorded, untrained dictionaries could store
        # constructor defaults in the same fields as measured training results.
        if "training_history" not in dico_raw and not dico_raw.get("trained"):
            for key in ("lambda1", "n_iter", "t_train", "n_train"):
                dico_raw.pop(key, None)

        # A saved dictionary can have been initialised with ignore_completeness=True.
        dico = DictionarySpams(
            dict_init=dico_raw.pop("dict_init"), ignore_completeness=True
        )
    else:
        raise ValueError(f"Unknown dictionary type {dictionary_type!r}.")

    # Restore the state of the dictionary
    for key, value in dico_raw.items():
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
    matrices retained during training.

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
