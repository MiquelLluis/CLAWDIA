from pathlib import Path

import numpy as np
import pytest

from clawdia import dictionaries


@pytest.mark.parametrize("shape", [(4, 3), (3, 3), (2, 3), (1, 3)])
def test_untrained_spams_round_trip_preserves_state(tmp_path, shape):
    atoms = np.arange(np.prod(shape), dtype=float).reshape(shape)
    original = dictionaries.DictionarySpams(
        dict_init=atoms, ignore_completeness=True, lambda1=0.25, n_iter=2
    )
    archive = tmp_path / "spams.npz"
    original.save(archive)
    restored = dictionaries.load(archive)

    for model in (original, restored):
        np.testing.assert_array_equal(model.dict_init, atoms)
        np.testing.assert_array_equal(model.components, atoms)
        assert model.lambda1 == 0.25
        assert model.n_iter == 2
        assert model.n_train is None
        assert model.t_train is None
        assert not model.trained


def test_trained_spams_can_resume_after_loading(tmp_path):
    atoms = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    patches = np.array([[0.8, 0.6], [0.6, 0.8], [0.0, 1.0], [1.0, 0.0]])
    original = dictionaries.DictionarySpams(dict_init=atoms, lambda1=0.1)
    original.train(patches, n_iter=2, threads=1)
    archive = tmp_path / "trained-spams.npz"
    original.save(archive)
    restored = dictionaries.load(archive)

    for model in (original, restored):
        model.train(patches, n_iter=1, warm_start=True, threads=1)
        assert model.n_iter == model.model["iter"] == 3
    np.testing.assert_array_equal(restored.components, original.components)


@pytest.mark.parametrize("column_atoms", [False, True])
@pytest.mark.parametrize("shape", [(4, 3), (1, 3)])
def test_unmarked_spams_archives_use_the_saved_atom_dimensions(
    tmp_path, column_atoms, shape
):
    atoms = np.arange(np.prod(shape), dtype=float).reshape(shape)
    archived_atoms = np.asfortranarray(atoms.T) if column_atoms else atoms
    length_key = "p_size" if column_atoms else "a_length"
    archive = tmp_path / "legacy-spams.npz"
    np.savez(
        archive, dict_init=archived_atoms, components=archived_atoms,
        d_size=shape[0], **{length_key: shape[1]},
    )
    restored = dictionaries.load(archive)

    np.testing.assert_array_equal(restored.dict_init, atoms)
    np.testing.assert_array_equal(restored.components, atoms)
    assert restored.modeD_traindl == 0


def test_lrsdl_archives_preserve_dictol_axes_and_range_types(tmp_path):
    legacy = Path(__file__).parent / "data/_dictionary_lrsdl/LRSDL_reference_model.npz"
    original = dictionaries.load(legacy)
    archive = tmp_path / "lrsdl.npz"
    original.save(archive)
    restored = dictionaries.load(archive)

    with np.load(legacy) as expected:
        for model in (original, restored):
            for key in ("D", "D0", "Y"):
                np.testing.assert_array_equal(getattr(model, key), expected[key])
            assert model.D_range == expected["D_range"].tolist()
            assert model.Y_range == expected["Y_range"].tolist()
