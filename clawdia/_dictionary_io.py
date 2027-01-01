"""Encode and decode dictionary state in NumPy archives."""

import json
from os import PathLike
from typing import Any, BinaryIO

import numpy as np

import clawdia

_FORMAT_VERSION = 2
_MODEL_FIELDS = {"A": "model_A", "B": "model_B", "iter": "model_iter"}


def save_state(
    file: str | PathLike[str] | BinaryIO,
    state: dict[str, Any],
    *,
    dictionary_type: str,
) -> None:
    """Write dictionary attributes without pickling Python objects."""
    # The constructors initialise absent training state to None.
    fields = {key: value for key, value in state.items() if value is not None}
    if dictionary_type == "DictionarySpams" and "training_history" in fields:
        fields["training_history"] = json.dumps(
            fields["training_history"], allow_nan=False
        )
    if any(name in fields for name in _MODEL_FIELDS.values()):
        raise ValueError("Archive fields model_A, model_B and model_iter are reserved.")
    model = fields.pop("model", None)
    if model is not None:
        if not isinstance(model, dict) or model.keys() != _MODEL_FIELDS.keys():
            raise ValueError("SPAMS model must contain exactly 'A', 'B' and 'iter'.")
        for key, name in _MODEL_FIELDS.items():
            fields[name] = model[key]

    # NumPy 1.x treats allow_pickle as another field in savez. Validate
    # the actual arrays before opening (and possibly overwriting) the file.
    arrays = {}
    for key, value in fields.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError(f"Cannot save {key!r} without pickle.")
        arrays[key] = array
    np.savez(
        file,
        _format_version=_FORMAT_VERSION,
        _dictionary_type=dictionary_type,
        _clawdia_version=clawdia.__version__,
        **arrays,
    )


def load_state(
    file: str | PathLike[str] | BinaryIO,
    *,
    allow_pickle: bool,
) -> tuple[dict[str, Any], bool]:
    """Return decoded attributes and whether the archive predates versioning."""
    if not isinstance(allow_pickle, (bool, np.bool_)):
        raise TypeError("'allow_pickle' must be a boolean")

    with np.load(file, allow_pickle=allow_pickle) as archive:
        try:
            fields = dict(archive.items())
        except ValueError as exc:
            if not allow_pickle and "Object arrays cannot be loaded" in str(exc):
                raise ValueError(
                    "This archive contains pickled objects. Use allow_pickle=True "
                    "only if you trust the source."
                ) from exc
            raise

    # The package version identifies the writer, independently of the format.
    fields.pop("_clawdia_version", None)
    old_version = fields.pop("_clawdia_format_version", None)
    version = fields.pop("_format_version", old_version)
    if version is not None:
        version = version.item()
        if version not in (1, _FORMAT_VERSION):
            raise ValueError(f"Unsupported dictionary archive version {version!r}.")

    if version == 2 and any(name in fields for name in _MODEL_FIELDS.values()):
        if not all(name in fields for name in _MODEL_FIELDS.values()):
            raise ValueError("Incomplete SPAMS training state in dictionary archive.")
        # Indexing with () preserves the NumPy integer dtype of the counter.
        fields["model"] = {
            key: fields.pop(name)[()] for key, name in _MODEL_FIELDS.items()
        }

    state = {
        key: value.item()
        if isinstance(value, np.ndarray) and value.ndim == 0
        else value
        for key, value in fields.items()
    }
    if version == 2 and "training_history" in state:
        encoded = state["training_history"]
        if not isinstance(encoded, str):
            raise ValueError("Expected JSON text for SPAMS training history")
        history = json.loads(encoded)
        if not isinstance(history, list) or not all(
            isinstance(record, dict)
            and "lambda1" in record
            and isinstance(record.get("solver_settings"), dict)
            for record in history
        ):
            raise ValueError("Invalid SPAMS training history")
        state["training_history"] = history
    return state, version is None
