import copy
from io import BytesIO

import numpy as np
import pytest

import clawdia
from clawdia import dictionaries


@pytest.fixture
def spams_model(request):
    """Build a SPAMS model for the requested atom source and dictionary shape.

    Supported values for `request.param` are

    - `"overcomplete_atoms"` for three supplied atoms of length two.
    - `"overcomplete_pool"` for three atoms of length two sampled from a signal
      pool.
    - `"square_atoms"` for two supplied atoms of length two.
    - `"undercomplete_atoms"` for two supplied atoms of length three.

    The fixture defaults to `"overcomplete_atoms"` for unparametrized tests.
    """
    case = getattr(request, "param", "overcomplete_atoms")
    kwargs = {
        "batch_size": 2,
        "identifier": f"round-trip-{case}",
    }
    if case == "overcomplete_pool":
        signal_pool = np.array(
            [
                [1.0, 0.2, 0.8, 0.4, 0.6, 0.3],
                [0.1, 1.0, 0.3, 0.9, 0.5, 0.7],
            ]
        )
        return dictionaries.DictionarySpams(
            signal_pool=signal_pool,
            a_length=2,
            d_size=3,
            random_state=17,
            **kwargs,
        )
    # The last atom still has unit 1 and makes the square matrix formed by it
    # and the second atom nonsymmetric, useful for detecting accidental
    # transposes and such.
    overcomplete_atoms = [[1.0, 0.0], [0.0, 1.0], [2**-0.5, 2**-0.5]]
    initial_atoms = {
        "overcomplete_atoms": overcomplete_atoms,
        "square_atoms": overcomplete_atoms[1:],
        "undercomplete_atoms": [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]],
    }
    return dictionaries.DictionarySpams(
        dict_init=np.array(initial_atoms[case]),
        ignore_completeness=case in ("square_atoms", "undercomplete_atoms"),
        **kwargs,
    )


@pytest.fixture
def spams_training_patches():
    """Provide fresh copies of the same training data to the SPAMS persistence tests."""
    return np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.6, 0.4],
            [0.4, 0.6],
        ]
    )


@pytest.fixture(params=[0, 1])
def lrsdl_model(request):
    """Build a new LRSDL model with or without shared atoms."""
    return dictionaries.DictionaryLRSDL(
        lambd=0.02,
        lambd2=0.03,
        eta=0.0002,
        k=1,
        k0=request.param,
    )


def _assert_state_value_equal(expected, actual):
    """Compare two model-state values recursively.

    NumPy integer scalars must have matching dtypes and values. Other values
    must have identical types.

    NumPy arrays must match in
    - shape,
    - dtype,
    - C- and Fortran-contiguity flags, and
    - element values.
    
    Dictionaries must have the same keys, and their corresponding values are
    checked recursively.
    
    Lists and tuples must have the same length, and their items are checked
    recursively in order.
    
    Other values are compared with ordinary equality.
    """
    if isinstance(expected, np.integer) and isinstance(actual, np.integer):
        assert actual.dtype == expected.dtype
    else:
        assert type(actual) is type(expected)

    if isinstance(expected, np.ndarray):
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.flags.c_contiguous == expected.flags.c_contiguous
        assert actual.flags.f_contiguous == expected.flags.f_contiguous
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_state_value_equal(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for expected_item, actual_item in zip(expected, actual):
            _assert_state_value_equal(expected_item, actual_item)
    else:
        assert actual == expected


def _assert_attribute_state_equal(expected, actual):
    """Compare two instance dictionaries from vars(), key by key.

    The keys are attribute names. Compare the value at each key with
    the recursive helper, which handles it according to its type.
    """
    assert actual.keys() == expected.keys()
    for key in expected:
        _assert_state_value_equal(expected[key], actual[key])


def _round_trip(model, destination):
    """Save and reload a model, then return the restored instance.

    Copy the source attributes before saving to check that saving leaves them
    intact. Verify that loading restores the exact model type and complete
    attribute state.
    """
    before_save = copy.deepcopy(vars(model))
    dictionaries.save(destination, model)
    _assert_attribute_state_equal(before_save, vars(model))

    # NumPy checks for pickled objects only when each member is read.
    with np.load(destination, allow_pickle=False) as archive:
        assert archive["_format_version"].item() == 2
        assert archive["_clawdia_version"].item() == clawdia.__version__
        assert "_clawdia_format_version" not in archive.files
        assert archive["_dictionary_type"].item() == type(model).__name__
        assert "allow_pickle" not in archive.files
        assert all(not value.dtype.hasobject for value in archive.values())

    restored = dictionaries.load(destination)
    assert type(restored) is type(model)
    _assert_attribute_state_equal(vars(model), vars(restored))
    return restored


class TestRoundTrip:
    def test_explicit_type_takes_precedence_over_attributes(self, tmp_path, spams_model):
        # Older archives use the presence of lambd2 to identify LRSDL.
        # The attribute `lambd2` should not exist in a SPAMS model, and
        # therefore be ignored.
        spams_model.lambd2 = 0.1
        _round_trip(spams_model, tmp_path / "spams.npz")

    def test_rejects_unknown_dictionary_type(self, tmp_path, spams_model):
        destination = tmp_path / "unknown.npz"
        np.savez(
            destination,
            _format_version=2,
            _dictionary_type="UnknownModel",
            dict_init=spams_model.dict_init,
        )
        with pytest.raises(ValueError, match="Unknown dictionary type.*UnknownModel"):
            dictionaries.load(destination)

    def test_rejects_object_arrays_before_overwriting(self, tmp_path, spams_model):
        """Verify that rejecting an object array leaves the existing archive intact."""
        destination = tmp_path / "existing.npz"
        spams_model.save(destination)
        spams_model.extra = np.array([None], dtype=object)
        with pytest.raises(ValueError, match="extra"):
            spams_model.save(destination)
        assert dictionaries.load(destination).identifier == spams_model.identifier

    def test_rejects_invalid_pickle_flag(self, tmp_path, spams_model):
        destination = tmp_path / "spams.npz"
        spams_model.save(destination)
        with pytest.raises(TypeError, match="allow_pickle"):
            # For those with tired eyes: "False" != False
            dictionaries.load(destination, allow_pickle="False")

    def test_rejects_incomplete_solver_state(self, tmp_path, spams_model):
        destination = tmp_path / "incomplete.npz"
        np.savez(
            destination,
            _format_version=2,
            dict_init=spams_model.dict_init,
            model_iter=2,
        )
        with pytest.raises(ValueError, match="Incomplete SPAMS"):
            dictionaries.load(destination)

    @pytest.mark.parametrize(
        "spams_model",
        [
            "overcomplete_atoms",
            "overcomplete_pool",
            "square_atoms",
            "undercomplete_atoms",
        ],
        indirect=True,
    )
    def test_preserves_untrained_spams_state(self, tmp_path, spams_model):
        """Preserve both initialisation paths and round-trip non-overcomplete dictionaries."""
        restored = _round_trip(spams_model, tmp_path / "spams.npz")

        assert restored.trained is False
        assert restored.model is None
        assert restored.lambda1 is None
        assert restored.n_iter is None
        assert restored.n_train is None
        assert restored.t_train is None


    @pytest.mark.integration
    @pytest.mark.parametrize(
        "spams_model", ["overcomplete_atoms", "overcomplete_pool"], indirect=True
    )
    def test_preserves_spams_continuation_state(
        self, tmp_path, spams_model, spams_training_patches
    ):
        """Resume SPAMS training with the same numerical result after loading."""
        spams_model.train(spams_training_patches, lambda1=0.1, n_iter=2, threads=1)

        restored = _round_trip(spams_model, tmp_path / "spams-trained.npz")

        assert restored.trained is True
        assert restored.n_train == len(spams_training_patches)
        assert restored.t_train > 0
        assert restored.model.keys() == {"A", "B", "iter"}

        expected_iterations = spams_model.n_iter + 1
        # SPAMS seeds training internally. One thread keeps the updates deterministic.
        for candidate in (spams_model, restored):
            candidate.train(
                spams_training_patches,
                n_iter=1,
                lambda1=0.1,
                same_population=True,
                verbose=False,
                threads=1,
            )
            assert candidate.n_iter == 1
            assert candidate.model["iter"] == expected_iterations
        _assert_state_value_equal(spams_model.components, restored.components)
        _assert_state_value_equal(spams_model.model, restored.model)


    @pytest.mark.integration
    def test_spams_history_across_populations(self, tmp_path, spams_model, spams_training_patches):
        spams_model.train(
            spams_training_patches, lambda1=np.float64(0.1), n_iter=2, threads=1,
            lambda2=np.float32(0.01), train_set_id="population A",
        )
        spams_model.train(
            spams_training_patches[:2], lambda1=0.2, n_iter=1, threads=1,
            same_population=False,
        )
        restored = _round_trip(spams_model, tmp_path / "history.npz")
        assert len(restored.training_history) == 2
        assert restored.training_history[0]["train_set_id"] == "population A"
        assert restored.n_iter == 1 and restored.n_train == 2

    @pytest.mark.parametrize("reuse", [None, True])
    def test_version_2_without_history(
        self, tmp_path, spams_model, spams_training_patches, reuse
    ):
        """Check version 2's archives created before training history were stored."""
        spams_model.train(spams_training_patches, lambda1=0.1, n_iter=2, threads=1)
        destination = tmp_path / "older.npz"
        spams_model.save(destination)
        with np.load(destination) as archive:
            state = dict(archive)
        state.pop("training_history")
        np.savez(destination, **state)
        restored = dictionaries.load(destination)
        assert restored.training_history == []
        assert restored.n_iter == 2 and restored.lambda1 == 0.1
        restored.train(
            spams_training_patches, lambda1=0.1, n_iter=1, threads=1,
            same_population=True, reuse_model=reuse,
        )
        assert restored.training_history[0]["reused_model"] is bool(reuse)
        assert restored.model["iter"] == (3 if reuse else 1)

    def test_preserves_untrained_lrsdl_state(self, tmp_path, lrsdl_model):
        """Preserve LRSDL parameters before training, with and without shared atoms."""
        destination = tmp_path / "lrsdl.npz"
        restored = _round_trip(lrsdl_model, destination)

        with np.load(destination) as archive:
            assert "updateX_iters" not in archive.files
            assert "updateD_iters" not in archive.files
        assert restored.t_train is None
        assert restored.training_loss is None
        for attribute in ("D", "D0", "X", "X0", "Y", "D_range", "Y_range"):
            assert getattr(restored, attribute) is None


    @pytest.mark.integration
    @pytest.mark.parametrize("retain", [False, True])
    def test_preserves_trained_lrsdl_state_and_predictions(self, tmp_path, lrsdl_model, retain):
        """Preserve trained LRSDL state and predictions for both dictionary forms."""
        signals = np.array(
            [
                [1.0, 0.0, 0.5, 0.0, 0.25, 0.0],
                [0.8, 0.0, 0.4, 0.0, 0.2,  0.0],
                [0.0, 1.0, 0.0, 0.5, 0.0,  0.25],
                [0.0, 0.8, 0.0, 0.4, 0.0,  0.2],
            ]
        )  # fmt: skip
        labels = np.array([1, 1, 2, 2])
        lrsdl_model.train(
            signals,
            y_true=labels,
            l_atoms=2,
            iterations=1,
            step=2,
            random_seed=7,
            retain_training_data=retain,
        )
        predictions, losses = lrsdl_model.predict(signals, with_losses=True)

        destination = tmp_path / "lrsdl-trained.npz"
        restored = _round_trip(lrsdl_model, destination)
        with np.load(destination) as archive:
            assert ("Y" in archive.files) == retain
            assert ("X" in archive.files) == retain
            assert ("X0" in archive.files) == (retain and lrsdl_model.k0 > 0)
            assert archive["training_loss"].item() == lrsdl_model.training_loss
        restored_predictions, restored_losses = restored.predict(signals, with_losses=True)

        assert restored.loss() == restored.training_loss == lrsdl_model.training_loss
        assert restored.t_train > 0
        assert isinstance(restored.D_range, list)
        assert isinstance(restored.Y_range, list)
        np.testing.assert_array_equal(restored_predictions, predictions)
        # The same solver receives identical inputs and trained state after
        # loading.
        np.testing.assert_array_equal(restored_losses, losses)


class TestLegacyLoad:
    @pytest.mark.parametrize(
        "shape, column_atoms, order",
        [
            pytest.param((1, 3), False, "C", id="single-row"),
            pytest.param((1, 3), True, "F", id="single-column"),
            pytest.param((4, 3), False, "C", id="rows"),
            pytest.param((4, 3), True, "F", id="columns"),
            pytest.param((4, 3), False, "F", id="rows-in-fortran-order"),
            pytest.param((4, 3), True, "C", id="columns-in-c-order"),
        ],
    )
    def test_spams_uses_saved_atom_dimensions(
        self, tmp_path, shape, column_atoms, order
    ):
        """Saved dimensions take precedence over ambiguous or misleading array flags."""
        atoms = np.arange(np.prod(shape), dtype=float).reshape(shape)
        components = atoms + 1
        length_key = "p_size" if column_atoms else "a_length"
        destination = tmp_path / "legacy-spams.npz"
        np.savez(
            destination,
            dict_init=np.array(atoms.T if column_atoms else atoms, order=order),
            components=np.array(components.T if column_atoms else components, order=order),
            d_size=shape[0],
            **{length_key: shape[1]},
        )

        restored = dictionaries.load(destination)

        _assert_state_value_equal(atoms, restored.dict_init)
        _assert_state_value_equal(components, restored.components)
        assert (restored.d_size, restored.a_length) == shape
        assert restored.modeD_traindl == 0

    def test_spams_square_atoms_follow_initial_layout(self, tmp_path):
        """For square matrices, only the initial layout reveals column atoms."""
        atoms = np.array([[1.0, 0.0], [0.6, 0.8]])
        components = np.array([[0.8, 0.6], [0.0, 1.0]])
        destination = tmp_path / "square-spams.npz"
        np.savez(
            destination,
            dict_init=atoms.T,
            components=components.T.copy(),
            d_size=2,
            p_size=2,
        )

        restored = dictionaries.load(destination)

        _assert_state_value_equal(atoms, restored.dict_init)
        _assert_state_value_equal(components, restored.components)

    def test_loads_untagged_version_2(self, tmp_path, spams_model):
        destination = tmp_path / "untagged.npz"
        state = {k: v for k, v in vars(spams_model).items() if v is not None}
        state.pop("training_history")
        state.update(lambda1=0.1, n_iter=-5, t_train=5)
        np.savez(destination, _clawdia_format_version=2, **state)
        restored = dictionaries.load(destination)
        _assert_attribute_state_equal(vars(spams_model), vars(restored))

    @pytest.mark.integration
    def test_converts_pickled_spams_state(self, spams_model, spams_training_patches):
        """Only explicit pickle can read a version 1 SPAMS model."""
        spams_model.train(spams_training_patches, lambda1=0.1, n_iter=2, threads=1)
        # Simulate saving and loading archives with an memory file.
        old = BytesIO()
        legacy = vars(spams_model).copy()
        legacy.pop("training_history")
        np.savez(old, _clawdia_format_version=1, **legacy)
        old.seek(0)
        with pytest.raises(ValueError, match="allow_pickle=True"):
            dictionaries.load(old)
        old.seek(0)
        restored = dictionaries.load(old, allow_pickle=True)
        _assert_attribute_state_equal(dict(vars(spams_model), training_history=[]), vars(restored))

        converted = BytesIO()
        restored.save(converted)
        converted.seek(0)
        migrated = dictionaries.load(converted)
        _assert_attribute_state_equal(vars(restored), vars(migrated))

    def test_restores_pickled_none_values(self, tmp_path, lrsdl_model):
        destination = tmp_path / "version-1-lrsdl.npz"
        np.savez(destination, _clawdia_format_version=1, **vars(lrsdl_model))
        with pytest.raises(ValueError, match="allow_pickle=True"):
            dictionaries.load(destination)
        restored = dictionaries.load(destination, allow_pickle=True)
        _assert_attribute_state_equal(vars(lrsdl_model), vars(restored))

    @pytest.mark.integration
    def test_restores_spams_orientation_and_defaults(
        self, tmp_path, capsys, spams_model, spams_training_patches
    ):
        """Restore the orientation and missing defaults of a legacy SPAMS archive."""
        spams_model.train(spams_training_patches, lambda1=0.1, n_iter=2, threads=1)

        legacy_state = vars(spams_model).copy()
        legacy_state["dict_init"] = np.asfortranarray(spams_model.dict_init.T)
        legacy_state["components"] = np.asfortranarray(spams_model.components.T)
        legacy_state.pop("modeD_traindl")
        legacy_state.pop("training_history")
        destination = tmp_path / "legacy-spams.npz"
        np.savez(destination, **legacy_state)
        capsys.readouterr()

        with pytest.raises(ValueError, match="allow_pickle=True"):
            dictionaries.load(destination)
        restored = dictionaries.load(destination, allow_pickle=True)

        assert capsys.readouterr().out == ""
        assert isinstance(restored, dictionaries.DictionarySpams)
        _assert_attribute_state_equal(dict(vars(spams_model), training_history=[]), vars(restored))
        assert restored.modeD_traindl == 0


    @pytest.mark.integration
    @pytest.mark.parametrize("resaved", [False, True], ids=["original", "resaved"])
    def test_restores_single_shared_lrsdl_atom(self, tmp_path, resaved):
        """Recover the same model before and after a v0.5 load/save cycle."""
        signals = np.array(
            [[1.0, 0.0, 0.5], [0.8, 0.0, 0.4], [0.0, 1.0, 0.5], [0.1, 0.8, 0.2]]
        )
        model = dictionaries.DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=1)
        model.train(
            signals,
            y_true=np.array([1, 1, 2, 2]),
            l_atoms=3,
            iterations=2,
            random_seed=7,
            retain_training_data=True,
        )
        state = vars(model).copy()
        state.pop("training_loss")
        if resaved:
            # The v0.5 loader transposed these three Fortran-contiguous arrays.
            for key in ("D0", "X0", "Y"):
                state[key] = state[key].T
        destination = tmp_path / "legacy-lrsdl.npz"
        np.savez(destination, **state)

        restored = dictionaries.load(destination)

        for key in ("D", "D0", "X", "X0", "Y"):
            np.testing.assert_array_equal(getattr(restored, key), getattr(model, key))
        assert restored.loss() == pytest.approx(model.loss())
        np.testing.assert_array_equal(restored.predict(signals), model.predict(signals))

    @pytest.mark.integration
    def test_restores_usable_lrsdl_state(self, data_dir, capsys):
        """Load and use the trusted trained LRSDL archive from the legacy format."""
        model = dictionaries.load(
            data_dir / "_dictionary_lrsdl" / "LRSDL_reference_model_legacy.npz"
        )

        assert capsys.readouterr().out == ""
        assert isinstance(model, dictionaries.DictionaryLRSDL)
        assert model.training_loss is None
        assert isinstance(model.lambd, float)
        assert isinstance(model.lambd2, float)
        assert isinstance(model.eta, float)
        assert isinstance(model.k, int)
        assert isinstance(model.k0, int)
        assert not hasattr(model, "updateX_iters")
        assert not hasattr(model, "updateD_iters")
        assert isinstance(model.D_range, list)
        assert isinstance(model.Y_range, list)
        assert model.D.shape == (15, 8)
        assert model.D0.shape == (15, 4)

        assert model.Y.shape == (15, 100)
        assert np.isfinite(model.loss())
        # Dictol stores windows in columns, while predict expects signals in rows.
        samples = model.Y[:, model.Y_range[:-1]].T
        predictions, losses = model.predict(samples, with_losses=True)
        np.testing.assert_array_equal(predictions, [1, 2])
        assert losses.shape == predictions.shape
        assert np.all(np.isfinite(losses))
