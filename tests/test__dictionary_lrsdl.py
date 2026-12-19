import json
from contextlib import nullcontext

import numpy as np
import pytest
from dictol.LRSDL import LRSDL

from clawdia.dictionaries import DictionaryLRSDL, load

# The analytical losses agreed within 3e-17, the trained atoms within 3e-15,
# and the stored losses within 4e-16 relative error.
# Measured on Linux x86_64 with NumPy 1.26.4, SciPy 1.16.0, and Dictol 0.1.1
# (Python 3.11.9).
ANALYTICAL_LOSS_ATOL = 1e-14
# Use an absolute margin for unit-norm atoms with near-zero entries.
REFERENCE_ATOM_ATOL = 1e-8
REFERENCE_LOSS_RTOL = 1e-12  # The stored losses are all between 0.011 and 0.042.


@pytest.fixture(scope="module")
def reference_config(data_dir):
    path = data_dir / "_dictionary_lrsdl" / "generate_LRSDL_reference_model.json"
    with path.open(encoding="utf-8") as config:
        cfg = json.load(config)
    cfg["files"] = {
        name: path.parent / filename for name, filename in cfg["files"].items()
    }
    return cfg


@pytest.fixture
def reference_populations(reference_config):
    """Load the archived training and held-out test signals."""
    with np.load(reference_config["files"]["populations"]) as populations:
        return populations["training"], populations["test"], populations["labels"]


@pytest.fixture(scope="module")
def reference_model(reference_config):
    return load(reference_config["files"]["model"])


@pytest.fixture
def minimal_model():
    """Provide orthogonal class atoms with analytical one-coordinate LASSO losses."""
    model = DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=0)
    model.D = np.eye(2)
    model.D0 = np.empty((2, 0))  # No shared dictionary.
    model.D_range = np.array([0, 1, 2])
    model.num_classes = 2
    return model


@pytest.fixture
def small_training_data():
    signals = np.array(
        [
            [1.0, 0.0, 0.5, 0.0, 0.25, 0.0],
            [0.8, 0.0, 0.4, 0.0, 0.2, 0.0],
            [0.0, 1.0, 0.0, 0.5, 0.0, 0.25],
            [0.0, 0.8, 0.0, 0.4, 0.0, 0.2],
        ]
    )
    labels = np.array([1, 1, 2, 2])
    return signals, labels


class TestTrain:
    @pytest.mark.parametrize("k0", [0, 1])
    def test_retention_preserves_loss_and_predictions(self, small_training_data, k0):
        signals, labels = small_training_data
        model = DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=k0)
        options = {"y_true": labels, "l_atoms": 2, "iterations": 2, "random_seed": 7}
        assert model.training_loss is None
        with pytest.raises(RuntimeError, match="training loss"):
            model.loss()

        model.train(signals, **options, retain_training_data=True)
        assert model.Y.shape == (2, 12)
        assert model.X.shape == (2, 12)
        if k0:
            assert model.X0.shape == (k0, 12)
        else:
            assert model.X0 is None
        expected_loss = LRSDL.loss(model)
        assert np.isfinite(expected_loss)
        assert model.training_loss == model.loss() == expected_loss
        expected = model.predict(signals, with_losses=True)

        # Retraining uses the new retention policy and replaces the previous loss.
        model.lambd *= 2
        assert model.loss() == LRSDL.loss(model) != model.training_loss
        model.lambd /= 2
        model.train(signals, **options, verbose=True)
        assert model.X is model.X0 is model.Y is None
        assert model.loss() == model.training_loss == expected_loss
        actual = model.predict(signals, with_losses=True)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])

    @pytest.mark.parametrize(
        "labels, error, message",
        [
            ([1, 1, 2, 2], TypeError, "numpy array"),
            (np.array([1.0, 1.0, 2.0, 2.0]), TypeError, "must be integers"),
            (np.array([0, 0, 1, 1]), ValueError, "starting from 1"),
            (np.array([1, 1, 3, 3]), ValueError, "consecutive integers"),
            (np.array([1, 2, 2]), ValueError, "one label per sample"),
        ],
        ids=["list", "non-integer", "zero-based", "gap", "too-few"],
    )
    def test_validates_labels(self, small_training_data, labels, error, message):
        signals, _ = small_training_data
        model = DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=0)
        with pytest.raises(error, match=message):
            model.train(signals, y_true=labels, l_atoms=2, iterations=1, step=2)


    def test_validates_signal_shape_and_atom_length(self):
        model = DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=0)
        with pytest.raises(ValueError, match="2d-array"):
            model.train(
                np.ones(4),
                y_true=np.array([1]),
                l_atoms=2,
                iterations=1,
            )
        with pytest.raises(ValueError, match="at least 'l_atoms'"):
            model.train(
                np.ones((2, 2)),
                y_true=np.array([1, 1]),
                l_atoms=3,
                iterations=1,
            )


    @pytest.mark.parametrize("label_dtype", [int, np.uint64])
    def test_extracts_exact_windows_and_labels(self, label_dtype):
        signals = np.array([[0.0, 1.0, 2.0, 3.0], [4.0, 3.0, 2.0, 1.0]])
        labels = np.array([2, 1], dtype=label_dtype)
        model = DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=0)
        model.train(
            signals,
            y_true=labels,
            l_atoms=2,
            iterations=1,
            step=1,
            random_seed=7,
            retain_training_data=True,
        )

        # The class-1 signal starts second but its overlapping windows come first.
        expected = [[4, 3], [3, 2], [2, 1], [0, 1], [1, 2], [2, 3]]
        np.testing.assert_array_equal(model.Y.T, expected)
        np.testing.assert_array_equal(model.Y_range, [0, 3, 6])


    def test_keeps_only_windows_above_per_signal_norm_cutoff(self):
        signals = np.array(
            [
                [100.0,  0.0, 51.0,  0.0, 50.0,  0.0, 49.0, 0.0],  # Max: 100
                [  0.0, 20.0,  0.0, 12.0,  0.0, 11.0,  0.0, 9.0],  # Max: 20
            ]
        )  # fmt: skip
        labels = np.array([1, 2])
        model = DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=0)
        model.train(
            signals,
            y_true=labels,
            l_atoms=2,
            iterations=1,  # no actual training
            step=2,
            threshold=0.5,
            random_seed=3,
            retain_training_data=True,
        )
        # The signals' cutoffs are 50 and 10 respectively.
        expected = [[100, 0], [51, 0], [0, 20], [0, 12], [0, 11]]
        np.testing.assert_array_equal(model.Y.T, expected)
        np.testing.assert_array_equal(model.Y_range, [0, 2, 5])


    @pytest.mark.parametrize(
        "class_2_signal, retained_count",
        [
            pytest.param([0, 4, 0, 1, 0, 2, 0, 1], 1, id="one-window-remains"),
            pytest.param(np.zeros(8), 0, id="class-disappears"),
        ],
    )
    def test_threshold_filtering_reports_effective_class_shortage(
        self, class_2_signal, retained_count
    ):
        signals = np.array(
            [[4.0, 0.0, 3.0, 0.0, 3.0, 1.0, 3.0, 2.0],  # Class 1 signal
             class_2_signal]
        )
        model = DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=2, k0=0)
        # Class 1 keeps all four windows.
        # Class 2 still needs two of its own windows after filtering.
        with pytest.raises(ValueError, match=rf"class 2 has {retained_count} < k=2"):
            model.train(
                signals,
                y_true=np.array([1, 2]),
                l_atoms=2,
                iterations=1,
                step=2,
                threshold=0.5,
            )


    @pytest.mark.parametrize("backend_fails", [False, True], ids=["success", "failure"])
    def test_restores_global_numpy_random_state_when_seeded(
        self, small_training_data, monkeypatch, backend_fails
    ):
        signals, labels = small_training_data

        def fail_training(*args, **kwargs):
            np.random.random()
            raise RuntimeError("Dictol training failed")

        if backend_fails:
            monkeypatch.setattr(LRSDL, "fit", fail_training)

        # Dictol uses NumPy's global RNG, so training must restore the caller's state
        # even if the backend draws random numbers and then raises.
        incoming_state = np.random.get_state()
        try:
            model = DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=0)
            training_options = {
                "y_true": labels,
                "l_atoms": 2,
                "iterations": 1,
                "step": 2,
                "random_seed": 99,
            }
            if backend_fails:
                with pytest.raises(RuntimeError, match="Dictol training failed"):
                    model.train(signals, **training_options)
            else:
                model.train(signals, **training_options)
            np.testing.assert_equal(np.random.get_state(), incoming_state)
        finally:
            np.random.set_state(incoming_state)

    @pytest.mark.integration
    @pytest.mark.reference
    def test_matches_reference_model_with_fixed_seed(
        self, reference_populations, reference_model, reference_config
    ):
        signals, test_signals, labels = reference_populations
        initialisation = reference_config["initialisation"]
        training = reference_config["training"]
        model = DictionaryLRSDL(**initialisation)

        # If the signal's length does not fit in an integuer number of windows
        # the `train` method should raise a warning. Since this behaviour depends
        # on the particular configuration in the corresponding JSON file, here
        # it's taken into account both possibilities.
        atom_length = training["l_atoms"]
        step = training["step"] if training["step"] is not None else atom_length
        trailing = (signals.shape[1] - atom_length) % step
        warning = (
            pytest.warns(RuntimeWarning, match=rf"last {trailing} bins")
            if trailing
            else nullcontext()
        )
        with warning:
            model.train(signals, y_true=labels, **training)

        expected_boundaries = np.arange(np.unique(labels).size + 1) * initialisation["k"]
        np.testing.assert_array_equal(model.D_range, expected_boundaries)
        np.testing.assert_allclose(
            model.D, reference_model.D, rtol=0, atol=REFERENCE_ATOM_ATOL
        )
        np.testing.assert_allclose(
            model.D0, reference_model.D0, rtol=0, atol=REFERENCE_ATOM_ATOL
        )
        predictions, _ = model.predict(test_signals, **reference_config["prediction"])
        assert predictions.shape == labels.shape
        minimum_accuracy = reference_config["acceptance"]["minimum_accuracy"]
        assert np.mean(predictions == labels) >= minimum_accuracy


class TestPredict:
    def test_rejects_missing_shared_atoms(self, minimal_model):
        minimal_model.k0 = 1
        minimal_model.D0 = None
        with pytest.raises(RuntimeError, match="missing its shared atoms"):
            minimal_model.predict(np.eye(2))

    @pytest.mark.parametrize("dtype", [float, np.int64])
    def test_classifies_controlled_atoms_and_does_not_mutate_input(
        self, minimal_model, dtype
    ):
        # Cropping at offset 1 leaves non-unit vectors aligned with the atoms.
        signals = np.array([[9, 2, 0], [9, 0, 3]], dtype=dtype)
        original = signals.copy()
        signals.flags.writeable = False

        predictions, losses = minimal_model.predict(signals, offset=1, with_losses=True)

        np.testing.assert_array_equal(predictions, [1, 2])
        assert np.issubdtype(predictions.dtype, np.integer)
        # A unit vector aligned with its class atom has optimal coefficient 1 - λ
        # and objective λ - λ²/2 = 0.00995 at λ = 0.01.
        np.testing.assert_allclose(
            losses, [0.00995, 0.00995], rtol=0, atol=ANALYTICAL_LOSS_ATOL
        )
        np.testing.assert_array_equal(signals, original)

    def test_normalises_only_the_requested_window(self, minimal_model):
        signals = np.array([[np.nan, 3.0, 4.0, np.inf]])
        predictions, losses = minimal_model.predict(
            signals, offset=np.uint64(1), with_losses=True
        )
        np.testing.assert_array_equal(predictions, [2])
        np.testing.assert_allclose(losses, [0.18795], rtol=0, atol=ANALYTICAL_LOSS_ATOL)

    def test_threshold_marks_unknown_class(self, minimal_model):
        """Keep predictions below the loss cutoff; reject losses at or above it.

        First verify the unthresholded labels and analytical losses for two
        signals. Then place the cutoff between the losses and exactly at the
        higher loss. In both cases, the lower-loss signal keeps its class and
        the higher-loss signal is labelled unknown (-1).
        """
        signals = np.array([[1.0, 0.0], [3.0, 4.0]])
        predictions, losses = minimal_model.predict(signals, with_losses=True)

        # The second signal normalises to (0.6, 0.8). For its best atom, the
        # objective is 0.5 * 0.6² + λ * 0.8 - λ²/2 = 0.18795 at λ = 0.01.
        np.testing.assert_array_equal(predictions, [1, 2])
        np.testing.assert_allclose(
            losses, [0.00995, 0.18795], rtol=0, atol=ANALYTICAL_LOSS_ATOL
        )
        # Use the computed loss for the equality case to avoid rounding the cutoff.
        for threshold in (0.1, losses[1]):
            predictions = minimal_model.predict(signals, threshold=threshold)
            np.testing.assert_array_equal(predictions, [1, -1])


    @pytest.mark.parametrize(
        "signals, offset, trained, error, message",
        [
            (np.ones(2), 0, True, ValueError, "2d-array"),
            (np.ones((1, 1)), 0, True, ValueError, "enough samples"),
            (np.zeros((1, 2)), 0, True, ValueError, "non-zero L2 norm"),
            ([[1.0, 0.0], [np.nan, 1.0]], 0, True, ValueError, "finite"),
            ([[np.inf, 1.0]], 0, True, ValueError, "finite"),
            (np.ones((1, 2)), -1, True, ValueError, "non-negative"),
            (np.ones((1, 2)), 0, False, RuntimeError, "must be trained"),
        ],
        ids=[
            "1d-input", "too-short", "zero-norm", "nan-in-batch", "infinite-norm",
            "negative-offset", "untrained",
        ],
    )
    def test_rejects_invalid_inputs(
        self, minimal_model, signals, offset, trained, error, message
    ):
        model = (
            minimal_model if trained else DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=0)
        )
        with pytest.raises(error, match=message):
            model.predict(signals, offset=offset)

    @pytest.mark.integration
    @pytest.mark.reference
    def test_reference_model_classifies_separated_frequency_population(
        self,
        reference_model, reference_populations, reference_config
    ):
        _, test_signals, labels = reference_populations
        original = test_signals.copy()
        expected = np.loadtxt(reference_config["files"]["predictions"])

        predictions, losses = reference_model.predict(
            test_signals, **reference_config["prediction"]
        )

        minimum_accuracy = reference_config["acceptance"]["minimum_accuracy"]
        assert np.mean(predictions == labels) >= minimum_accuracy
        np.testing.assert_array_equal(predictions, expected[:, 0])
        np.testing.assert_allclose(losses, expected[:, 1], rtol=REFERENCE_LOSS_RTOL, atol=0)
        np.testing.assert_array_equal(test_signals, original)
