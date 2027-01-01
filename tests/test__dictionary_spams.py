import json
import sys
from unittest.mock import patch

import numpy as np
import pytest

import clawdia._dictionary_spams as dictionary_spams_module
from clawdia import estimators, lib
from clawdia.dictionaries import DictionarySpams

# In the current analytical cases, the largest local error was 1e-10 at an
# expected value of 1, and expected zeros were exact (Linux x86_64, Python
# 3.11.13, NumPy 1.26.4, spams-bin 2.6.12).
# These values are empirical estimations that assume unchanged the
# underlying SPAMS implementation. If this were to be updated or changed,
# local errors will need to be measured again.
SPAMS_RTOL = 1e-9
SPAMS_ATOL = 1e-11

#------------------------------------------------------------------------------
# FIXTURES
#------------------------------------------------------------------------------

@pytest.fixture
def identity_dictionary():
    """Provide a four-sample identity dictionary for analytical LASSO tests.

    With D = I, LASSO acts independently on each sample x, giving
        sign(x) * max(abs(x) - sc_lambda, 0)
    in the units passed to the solver. When a window is L2-normalised before
    coding and rescaled afterwards, the threshold in the original units is
    sc_lambda times the window's L2 norm.
    """
    return DictionarySpams(
        dict_init=np.eye(4, dtype=float),
        ignore_completeness=True,
    )


@pytest.fixture(scope="module")
def spams_reference_config(data_dir):
    path = data_dir / "_dictionary_spams" / "generate_spams_references.json"
    with path.open(encoding="utf-8") as config:
        return json.load(config)


@pytest.fixture(scope="module")
def reference_signal_pool(data_dir):
    """Clean Gaussian, sine-Gaussian, and ring-down waveforms with sample limits."""
    with np.load(data_dir / "strains_clean.npz") as data:
        return data["strains"], data["wave_pos"]


@pytest.fixture(scope="module")
def reference_initial_components(data_dir):
    """Atoms sampled from the clean waveform pool."""
    return np.load(data_dir / "_dictionary_spams" / "dico_spams_initial.npy")


@pytest.fixture(scope="module")
def reference_trained_components(data_dir):
    """Atoms after the first training run, before warm-start continuation."""
    return np.load(data_dir / "_dictionary_spams" / "dico_spams_trained.npy")


@pytest.fixture(scope="module")
def untrained_reference_dictionary(reference_signal_pool, spams_reference_config):
    signals, limits = reference_signal_pool
    return DictionarySpams(
        signal_pool=signals,
        wave_pos=limits,
        **spams_reference_config["initialisation"],
    )


@pytest.fixture(scope="module")
def trained_reference_dictionary(
    reference_initial_components, reference_trained_components, spams_reference_config
):
    initialisation = spams_reference_config["initialisation"]
    model = DictionarySpams(
        dict_init=reference_initial_components.copy(),
        trained=True,
        n_train=spams_reference_config["training_patches"]["n_patches"],
        **initialisation,
    )
    model.components = reference_trained_components.copy()
    return model


@pytest.fixture
def minimal_dictionary():
    return DictionarySpams(
        dict_init=np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]),
        batch_size=2,
    )


@pytest.fixture
def minimal_training_patches():
    return np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2], [0.2, 0.8]])


@pytest.fixture
def trained_minimal_dictionary(minimal_dictionary, minimal_training_patches):
    """Provide a freshly trained dictionary with usable continuation state."""
    model = minimal_dictionary
    model.train(minimal_training_patches, lambda1=0.2, n_iter=2, threads=1)
    assert model.trained
    assert model.t_train is not None and model.t_train > 0
    assert model.model is not None and {"A", "B", "iter"} <= model.model.keys()
    return model


@pytest.fixture
def signal_pool_with_waveform_limits():
    """Two signals with large samples outside their waveform limits."""
    # fmt: off
    signals = np.array(
        [
            # Allowed segments by the limtis below:
            #--------------|               |---------------
            [ 100.0,  100.0, 3.0, 4.0,  0.0,  100.0,  100.0],
            [-100.0, -100.0, 0.0, 5.0, 12.0, -100.0, -100.0],
        ]
    )
    # fmt: on
    limits = np.array([[2, 5], [2, 5]])

    return signals, limits


#------------------------------------------------------------------------------
# TESTS
#------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "l2_normed, allowed_atoms",
    [
        pytest.param(
            False,
            [[3, 4], [4, 0],    # From 1st signal
             [0, 5], [5, 12]],  # From 2nd signal
            id="raw-atoms"
        ),
        pytest.param(
            True,
            [[0.6, 0.8], [     1,       0],   # From 1st signal
             [  0,   1], [5 / 13, 12 / 13]],  # From 2nd signal
            id="normalised-atoms",
        ),
    ],
)  # fmt: skip
def test_signal_pool_initialisation_selects_allowed_atoms_reproducibly(
    signal_pool_with_waveform_limits, l2_normed, allowed_atoms
):
    """Respect waveform limits, normalization, and the caller's sampling seed."""
    signals, limits = signal_pool_with_waveform_limits
    # Only the four listed windows lie entirely inside the waveform limits.
    # Sampling three atoms activates random extraction; repeats are permitted.
    kwargs = {
        "signal_pool": signals,
        "wave_pos": limits,
        "a_length": 2,
        "d_size": 3,
        "patch_min": 2,
        "l2_normed": l2_normed,
    }
    model = DictionarySpams(random_state=17, **kwargs)
    same_seed = DictionarySpams(random_state=17, **kwargs)
    different_seed = DictionarySpams(random_state=42, **kwargs)

    assert model.components.shape == (3, 2)
    for atom in model.components:
        matches = np.all(
            np.isclose(allowed_atoms, atom, rtol=1e-12, atol=1e-12), axis=1
        )
        assert matches.any(), f"Unexpected atom outside the allowed set: {atom}"
    np.testing.assert_array_equal(model.components, same_seed.components)
    assert not np.array_equal(
        model.components, different_seed.components
    )


@pytest.mark.parametrize("options, error", [
    ({"lambda1": 0.2}, TypeError),
    ({"n_iter": 2}, TypeError),
    ({"lambda1": 0.2, "n_iter": 0}, ValueError),
    ({"lambda1": 0.2, "n_iter": 1.5}, TypeError),
    ({"lambda1": 0.2, "n_iter": 2, "warm_start": True}, TypeError),
    ({"lambda1": 0.2, "n_iter": 2, "reuse_model": True}, ValueError),
    ({"lambda1": 0.2, "n_iter": 2, "same_population": True}, ValueError),
])
def test_invalid_initial_training(minimal_dictionary, minimal_training_patches, options, error):
    before = minimal_dictionary.copy()
    with patch("spams.trainDL") as train_dl, pytest.raises(error):
        minimal_dictionary.train(minimal_training_patches, **options)
    train_dl.assert_not_called()
    np.testing.assert_equal(vars(minimal_dictionary), vars(before))


@pytest.mark.parametrize("option", ["lambda1", "n_iter"])
def test_removed_constructor_options(option):
    with pytest.raises(TypeError, match=option):
        DictionarySpams(dict_init=np.ones((3, 2)), **{option: 1})


@pytest.mark.integration
def test_training_improves_held_out_reconstruction(minimal_dictionary):
    """Check that training improves reconstruction on patches kept out of training.

    Each patch has one positive and one negative sample. The starting
    dictionary has all its initial atoms with positive values, and therefore
    needs a combination of atoms to express that pattern. Training can learn an
    atom with opposite signs and represent the pattern with a single sparse
    coefficient.

    The initial training should substantially reduce reconstruction error on
    the held-out patches. Further training with a warm start should preserve
    that improvement.
    """
    model = minimal_dictionary
    # fmt: off
    patches = np.array(
        [
            [  0.7, -0.7],
            [  0.8, -0.6],
            [  0.6, -0.8],
            [-0.75, 0.65],
            [-0.65, 0.75],
            [-0.55, 0.85],
        ]
    )
    # fmt: on
    held_out = np.array([[0.75, -0.75], [-0.7, 0.8], [0.65, -0.85]])

    def reconstruction_error():
        reconstructed = model.reconstruct_batch(
            held_out, sc_lambda=0.2, normed=False, verbose=False, numThreads=1
        )
        return np.mean((held_out - reconstructed) ** 2)

    baseline_error = reconstruction_error()
    model.train(patches, lambda1=0.2, n_iter=2, threads=1)
    # The measured MSE drops from about 0.218 to 0.023. Require at least
    # a twofold improvement to allow variation across SPAMS builds.
    assert reconstruction_error() < baseline_error / 2

    model.train(patches, lambda1=0.2, n_iter=2, same_population=True, threads=1)
    assert model.n_iter == 2
    assert model.model["iter"] == 4
    assert reconstruction_error() < baseline_error / 2


@pytest.mark.integration
@pytest.mark.reference
@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the committed SPAMS training reference is Linux-specific",
)
def test_training_and_warm_start_match_reference(
    untrained_reference_dictionary,
    reference_signal_pool,
    reference_trained_components,
    spams_reference_config,
    data_dir,
):
    """Match accepted training and continuation results from synthetic waveforms."""
    signals, limits = reference_signal_pool
    patch_options = spams_reference_config["training_patches"]
    training_options = spams_reference_config["training"]
    warm_start_options = spams_reference_config["warm_start"]
    patches = lib.extract_patches(
        signals, limits=limits, **patch_options
    )
    model = untrained_reference_dictionary.copy()
    model.train(patches, **training_options)

    assert model.trained
    assert model.n_train == patch_options["n_patches"]
    assert model.n_iter == training_options["n_iter"]
    assert model.t_train > 0
    np.testing.assert_allclose(
        model.components, reference_trained_components, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
    )

    model.train(patches, **warm_start_options)
    warm_reference = np.load(
        data_dir / "_dictionary_spams" / "dico_spams_trained_warm.npy"
    )
    assert model.n_iter == warm_start_options["n_iter"]
    assert model.model["iter"] == training_options["n_iter"] + warm_start_options["n_iter"]
    np.testing.assert_allclose(
        model.components, warm_reference, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
    )


class TestReconstruct:
    def test_lasso_path_follows_first_patch(self, identity_dictionary):
        """Swapping two patches changes which regularisation path SPAMS returns."""
        a = np.array([0.8, -0.48, 0.36, 0.0])
        b = np.array([0.0, 0.6, 0.8, 0.0])
        options = {"step": 4, "return_reg_path": True, "max_length_path": 6, "numThreads": 1}
        _, path_a = identity_dictionary.reconstruct(a, 0.1, **options)
        _, path_b = identity_dictionary.reconstruct(b, 0.1, **options)
        assert not np.array_equal(path_a, path_b)

        for signal, expected in [
            (np.concatenate((a, b)), path_a),
            (np.concatenate((b, a)), path_b),
        ]:
            _, code, path = identity_dictionary.reconstruct(
                signal, 0.1, with_code=True, **options
            )
            assert code.shape == (4, 2)
            assert path.shape == (4, 6)
            np.testing.assert_allclose(path, expected)

    @pytest.mark.parametrize("with_code", [False, True])
    @pytest.mark.parametrize("normed", [False, True])
    def test_appends_raw_lasso_path(
        self, identity_dictionary, monkeypatch, with_code, normed
    ):
        """Return the original first-patch path without rescaling it."""
        signal = np.array([0.8, -0.48, 0.36, 0.0, 0.0, 0.6, 0.8, 0.0])
        options = {"step": 4, "normed": normed, "numThreads": 1}
        expected, expected_code = identity_dictionary.reconstruct(
            signal, 0.1, with_code=True, return_reg_path=False, **options
        )
        lasso = dictionary_spams_module.spams.lasso
        paths = []

        def record_path(*args, **kwargs):
            code, path = lasso(*args, **kwargs)
            paths.append((path, path.copy()))
            return code, path

        monkeypatch.setattr(dictionary_spams_module.spams, "lasso", record_path)
        result = identity_dictionary.reconstruct(
            signal, 0.1, with_code=with_code, return_reg_path=True, **options
        )
        if with_code:
            reconstruction, code, path = result
            np.testing.assert_allclose(code.toarray(), expected_code.toarray())
        else:
            reconstruction, path = result

        np.testing.assert_allclose(reconstruction, expected)
        assert len(paths) == 1
        assert path is paths[0][0]
        np.testing.assert_array_equal(path, paths[0][1])

    def test_identity_dictionary_soft_thresholds(self, identity_dictionary):
        """Check the LASSO reconstruction against the solution for D = I.

        The identity dictionary gives elementwise soft-thresholding. The
        signal is one unit-norm patch, so the threshold is `sc_lambda`.
        """
        signal = np.array([0.8, -0.48, 0.36, 0.0])
        reconstruction = identity_dictionary.reconstruct(
            signal, sc_lambda=0.4, normed=False
        )
        expected = np.array([0.4, -0.08, 0.0, 0.0])

        np.testing.assert_allclose(
            reconstruction, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )

    def test_preserves_nondivisible_signal_length(self, identity_dictionary):
        """Recover every input sample when the last window needs padding."""
        signal = np.array([1.0, 0.0, 0.5, 0.0, -0.25, 0.0, 0.125])
        reconstruction = identity_dictionary.reconstruct(
            signal, sc_lambda=0.0, step=2, normed=False
        )

        assert reconstruction.shape == signal.shape
        np.testing.assert_allclose(
            reconstruction, signal, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )

    def test_rejects_non_array(self, identity_dictionary):
        """Raise a type error when the signal is passed as a Python list."""
        with pytest.raises(TypeError, match="numpy array"):
            identity_dictionary.reconstruct([1.0, 0.0, 0.0, 0.0], 0.1)


class TestBatchAndMinibatchReconstruction:
    @pytest.mark.parametrize("batchsize", [0, -1])
    def test_rejects_nonpositive_batchsize(self, identity_dictionary, batchsize):
        with pytest.raises(ValueError, match="batchsize"):
            identity_dictionary.reconstruct_minibatch(
                np.ones((2, 4)), sc_lambda=0.1, batchsize=batchsize
            )

    @pytest.mark.parametrize("return_reg_path", [True, False])
    def test_batch_warns_and_ignores_reg_path(self, identity_dictionary, return_reg_path):
        signals = np.array([[0.8, -0.48, 0.36, 0.0], [0.0, 0.6, 0.8, 0.0]])
        expected = identity_dictionary.reconstruct_batch(signals, 0.1)
        with pytest.warns(UserWarning, match=r"ignores 'return_reg_path'.*reconstruct\("):
            result = identity_dictionary.reconstruct_batch(
                signals, 0.1, return_reg_path=return_reg_path
            )
        np.testing.assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "n_signals, n_samples, step, dtype, batchsize, expected_batches",
        [
            pytest.param(5,  7, 2, np.float64, None, [2, 2, 1], id="padded-overlap"),
            pytest.param(5,  7, 4, np.float64, None,    [3, 2], id="larger-step"),
            pytest.param(5,  7, 2, np.float32, None,    [4, 1], id="smaller-dtype"),
            pytest.param(5,  2, 2, np.float64, None,       [5], id="short-signal"),
            pytest.param(5, 32, 1, np.float64, None,   [1] * 5, id="over-budget"),
            pytest.param(5,  7, 2, np.float64,    4,    [4, 1], id="explicit-size"),
            pytest.param(5,  7, 2, np.float64,   10,       [5], id="oversized-batch"),
            pytest.param(0,  7, 2, np.float64, None,        [], id="empty-input"),
        ],
    )  # fmt: skip
    def test_minibatch_sizes_follow_patch_budget(
        self, identity_dictionary, monkeypatch,
        n_signals, n_samples, step, dtype, batchsize, expected_batches,
    ):
        """Size groups from the padded patch grid unless the caller overrides it."""
        monkeypatch.setattr(dictionary_spams_module, "_RECONSTRUCTION_PATCH_TARGET_BYTES", 192)
        signals = np.arange(n_signals * n_samples, dtype=dtype).reshape(n_signals, n_samples)
        batch_sizes = []

        def reconstruct_group(group, **kwargs):
            batch_sizes.append(len(group))
            return group

        monkeypatch.setattr(identity_dictionary, "_reconstruct_batch", reconstruct_group)
        options = {} if batchsize is None else {"batchsize": batchsize}
        reconstruction = identity_dictionary.reconstruct_minibatch(
            signals, sc_lambda=0.1, step=step, normed=False, verbose=False, **options
        )

        assert batch_sizes == expected_batches
        np.testing.assert_array_equal(reconstruction, signals)

    def test_agree_with_analytical_reconstruction(self, identity_dictionary):
        """Soft-threshold two windows per row, including each padded tail."""
        signals = np.array(
            [
                [0.8, -0.48, 0.36, 0.0, 0.0, 0.0, 2.0],
                [0.0, 0.0, 3.0, 0.0, -0.6, 0.8, 0.0],
                [0.0, -2.0, 0.0, 0.0, 0.0, -0.6, 0.8],
            ]
        )
        # Step four gives disjoint windows. In raw units the threshold is
        # 0.4 times the L2 norm of each window (1, 2, or 3 here).
        expected = np.array(
            [
                [0.4, -0.08, 0.0, 0.0, 0.0, 0.0, 1.2],
                [0.0, 0.0, 1.8, 0.0, -0.2, 0.4, 0.0],
                [0.0, -1.2, 0.0, 0.0, 0.0, -0.2, 0.4],
            ]
        )
        options = {"sc_lambda": 0.4, "step": 4, "normed": False}
        individual = np.stack(
            [identity_dictionary.reconstruct(signal, **options) for signal in signals]
        )
        batch = identity_dictionary.reconstruct_batch(
            signals, verbose=False, **options
        )
        minibatch = identity_dictionary.reconstruct_minibatch(
            signals, batchsize=2, verbose=False, **options
        )
        adaptive = identity_dictionary.reconstruct_minibatch(
            signals, verbose=False, **options
        )

        for reconstruction in (individual, batch, minibatch, adaptive):
            np.testing.assert_allclose(
                reconstruction, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
            )

    def test_normalises_nonzero_rows_and_preserves_zeros(self, identity_dictionary):
        """Scale each row by its absolute peak and preserve a zero row exactly."""
        signal = np.array([1.6, -0.96, 0.72, 0.0])
        zero_signal = np.zeros_like(signal)
        signals = np.stack([signal, zero_signal, -2 * signal])
        # Soft-thresholding the unit patch gives [0.4, -0.08, 0, 0].
        expected = [[1.0, -0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [-1.0, 0.2, 0.0, 0.0]]
        options = {"sc_lambda": 0.4, "normed": True}
        individual = np.stack(
            [identity_dictionary.reconstruct(row, **options) for row in signals]
        )
        batch = identity_dictionary.reconstruct_batch(
            signals, verbose=False, **options
        )
        minibatch = identity_dictionary.reconstruct_minibatch(
            signals, batchsize=2, verbose=False, **options
        )

        for reconstruction in (individual, batch, minibatch):
            np.testing.assert_allclose(
                reconstruction, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
            )
            np.testing.assert_array_equal(reconstruction[1], zero_signal)

    def test_partial_minibatch_forwards_window_normalisation(self, identity_dictionary):
        """Apply raw soft-thresholding even in the final incomplete minibatch."""
        signals = np.array(
            [
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 3.0, 0.0, 0.0],
                [0.0, 0.0, 4.0, 0.0],
            ]
        )
        expected = np.array(
            [
                [1.75, 0.0, 0.0, 0.0],
                [0.0, 2.75, 0.0, 0.0],
                [0.0, 0.0, 3.75, 0.0],
            ]
        )
        options = {"sc_lambda": 0.25, "normed": False, "normed_windows": False}
        single = np.stack(
            [identity_dictionary.reconstruct(signal, **options) for signal in signals]
        )
        batch = identity_dictionary.reconstruct_batch(
            signals, verbose=False, **options
        )
        minibatch = identity_dictionary.reconstruct_minibatch(
            signals, batchsize=2, verbose=False, **options
        )

        for reconstruction in (single, batch, minibatch):
            np.testing.assert_allclose(
                reconstruction, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
            )

    @pytest.mark.reference
    def test_match_reference(
        self, trained_reference_dictionary, spams_reference_config, data_dir
    ):
        """Compare signals from all three paths and codes from single reconstruction."""
        with np.load(
            data_dir / "_dictionary_spams" / "reconstructions_A.npz"
        ) as data:
            signals = data["input"]
            expected = data["target_reconstructions"]
            expected_codes = data["target_codes"]

        reconstruction_options = spams_reference_config["reconstruction"]
        reconstructions = []
        codes = []
        for signal in signals:
            reconstruction, code = trained_reference_dictionary.reconstruct(
                signal, **reconstruction_options
            )
            reconstructions.append(reconstruction)
            codes.append(code.toarray())

        np.testing.assert_allclose(
            reconstructions, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )
        np.testing.assert_allclose(
            codes, expected_codes, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )

        batch_options = reconstruction_options.copy()
        del batch_options["with_code"]
        batch = trained_reference_dictionary.reconstruct_batch(
            signals, verbose=False, **batch_options
        )
        minibatch = trained_reference_dictionary.reconstruct_minibatch(
            signals, batchsize=2, verbose=False, **batch_options
        )
        np.testing.assert_allclose(batch, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL)
        np.testing.assert_allclose(
            minibatch, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )


class TestReconstructMarginConstrained:
    def test_raw_patches_in_search_and_reconstruction(self, identity_dictionary):
        reconstruction, _, result = identity_dictionary.reconstruct_margin_constrained(
            np.array([4.0, 3.0, 12.0, 0.0]),
            margin=2,
            lambda_lims=(0.1, 5.0),
            normed=False,
            normed_windows=False,
            full_output=True,
        )
        assert result["x"] == pytest.approx(4.0)
        np.testing.assert_allclose(reconstruction, [0, 0, 8, 0], atol=SPAMS_ATOL)

    def test_ignores_reg_path_during_search_and_reconstruction(self, identity_dictionary):
        options = {"return_reg_path": True}
        reconstruction, code, result = identity_dictionary.reconstruct_margin_constrained(
            np.array([4.0, 3.0, 12.0, 0.0]), margin=2, lambda_lims=(0.1, 2.0),
            full_output=True, kwargs_lasso=options,
        )
        assert result["converged"]
        assert code is not None
        np.testing.assert_allclose(reconstruction, [0, 0, 1, 0], atol=SPAMS_ATOL)
        assert options == {"return_reg_path": True}

    @pytest.mark.parametrize(
        "signal, margin, expected",
        [
            #            |    |-------  margin
            pytest.param([4, 3, 12, 0],      2, [0, 0, 1.6, 0], id="prefix"),
            #            ---|     |---  margin
            pytest.param([12, 4, 3, 0], (1, 3), [1.6, 0, 0, 0], id="interval"),
        ],
    )  # fmt: skip
    def test_finds_suppression_boundary(self, identity_dictionary, signal, margin, expected):
        """Suppress the selected margin and retain the stronger feature outside it."""
        reconstruction, code, result = (
            identity_dictionary.reconstruct_margin_constrained(
                np.array(signal, dtype=float),
                margin=margin,
                lambda_lims=(0.1, 2.0),
                normed=False,
                full_output=True,
            )
        )

        assert code is not None
        assert result["converged"]
        # The cropped margin has norm 5 and its largest sample is 4. When
        # reconstructing the margin with the identity dictionary, it is zeroed
        # at lambda = 4/5 ± 2e-12.
        # The full patch has norm 13, so its peak shrinks from 12 to
        #   12 - (4 / 5) * 13 = 1.6 ,
        # thus the value of the expected arrays.
        assert result["x"] == pytest.approx(0.8, rel=0, abs=SPAMS_ATOL)
        np.testing.assert_allclose(
            reconstruction, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )

    @pytest.mark.reference
    def test_matches_reference(
        self, trained_reference_dictionary, spams_reference_config, data_dir
    ):
        """Compare the reconstruction, sparse code, and suppression boundary."""
        with np.load(
            data_dir / "_dictionary_spams" / "reconstruct_auto.npz",
            allow_pickle=True,
        ) as data:
            signal = data["input"]
            expected_reconstruction = data["reconstruction"]
            expected_code = data["code"]
            expected_result = data["result"].item()

        reconstruction, code, result = (
            trained_reference_dictionary.reconstruct_margin_constrained(
                signal, **spams_reference_config["margin_reconstruction"]
            )
        )

        assert reconstruction.shape == signal.shape
        np.testing.assert_allclose(
            reconstruction,
            expected_reconstruction,
            rtol=SPAMS_RTOL,
            atol=SPAMS_ATOL,
        )
        np.testing.assert_allclose(
            code.toarray(),
            expected_code,
            rtol=SPAMS_RTOL,
            atol=SPAMS_ATOL,
        )
        assert result["converged"]
        assert result["x"] == pytest.approx(expected_result["x"], rel=0, abs=1e-12)


class TestReconstructIterative:
    def test_normalises_initial_and_residual_patches(self, identity_dictionary):
        reconstruction = identity_dictionary.reconstruct_iterative(
            np.array([2.0, 0.0, 0.0, 0.0]),
            sc_lambda=0.25,
            max_iter=2,
            normed=False,
            normed_windows=True,
            verbose=False,
        )
        # Compute the expected value.
        first_pass = 2.0 * (1.0 - 0.25)
        residual_after_first_pass = 2.0 - first_pass
        second_pass = residual_after_first_pass * (1.0 - 0.25)
        expected = first_pass + second_pass
        
        np.testing.assert_allclose(reconstruction, [[expected, 0, 0, 0]])

    def test_accepts_single_signal_as_1d_array(self, identity_dictionary):
        """Return the same one-row outputs for a signal and a one-row batch."""
        signal = np.array([1.0, 0.5, 0.0, 0.0])
        options = {"sc_lambda": 0.2, "normed": False, "full_output": True, "verbose": False}

        result = identity_dictionary.reconstruct_iterative(signal, **options)
        expected = identity_dictionary.reconstruct_iterative(signal[np.newaxis, :], **options)

        for actual, reference in zip(result, expected):
            np.testing.assert_array_equal(actual, reference)

    def test_soft_thresholds_residual_and_conserves_signal(self, identity_dictionary):
        """Recover the known reconstruction and stop once the residual stabilises."""
        signals = np.array(
            [[1.0, 0.5, 0.0, 0.0], [0.25, -0.75, 0.0, 0.0]]
        )
        reconstruction, residual, iterations = (
            identity_dictionary.reconstruct_iterative(
                signals,
                sc_lambda=0.2,
                batchsize=1,
                max_iter=20,
                threshold=1e-8,
                normed=False,
                full_output=True,
                verbose=False,
            )
        )

        # The first pass soft-thresholds raw samples at 0.2. Every residual
        # sample is then at or below that threshold, so a second pass stops.
        expected_reconstruction = [[0.8, 0.3, 0, 0], [0.05, -0.55, 0, 0]]
        expected_residual = [[0.2, 0.2, 0, 0], [0.2, -0.2, 0, 0]]
        np.testing.assert_allclose(
            reconstruction, expected_reconstruction, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )
        np.testing.assert_allclose(
            residual, expected_residual, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )
        np.testing.assert_allclose(
            reconstruction + residual, signals, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )
        np.testing.assert_array_equal(iterations, [2, 2])

    @pytest.mark.reference
    def test_matches_reference(
        self, trained_reference_dictionary, spams_reference_config, data_dir
    ):
        """Compare the reconstruction, residual, and iteration count for each signal."""
        with np.load(
            data_dir / "_dictionary_spams" / "reconstructions_iterative.npz"
        ) as data:
            signals = data["input"]
            expected_reconstruction = data["target_reconstructions"]
            expected_residual = data["target_residuals"]
            expected_iterations = data["target_iters"]

        reconstruction, residual, iterations = (
            trained_reference_dictionary.reconstruct_iterative(
                signals, **spams_reference_config["iterative_reconstruction"]
            )
        )
        np.testing.assert_allclose(
            reconstruction,
            expected_reconstruction,
            rtol=SPAMS_RTOL,
            atol=SPAMS_ATOL,
        )
        np.testing.assert_allclose(
            residual, expected_residual, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )
        np.testing.assert_array_equal(iterations, expected_iterations)
        assert reconstruction.shape == signals.shape
        assert residual.shape == signals.shape


class TestReconstructLossOptimised:
    def test_ignores_reg_path_in_lasso_options(self, identity_dictionary):
        options = {"return_reg_path": True}
        signal = np.array([1.0, 0.0, 0.0, 0.0])
        reconstruction, optimum, loss = identity_dictionary.reconstruct_loss_optimised(
            signal, reference=signal, kwargs_lasso=options,
            loss_func=lambda x, y: float(np.mean((x - y) ** 2)),
        )
        np.testing.assert_allclose(reconstruction, signal)
        assert optimum > 0
        assert loss == pytest.approx(0.0)
        assert options == {"return_reg_path": True}

    def test_reuses_reference_spectrum(self, identity_dictionary, monkeypatch):
        """Transform the cropped reference once across nonzero candidates."""
        signal = np.array([3.0, 0.8, -0.48, 0.36, 0.0, 0.6, -2.0])
        reference = np.array([1.0, 0.4, -0.1, 0.12, 0.0, 0.3, 1.0])
        crop = slice(1, 6)
        points = np.log10([0.05, 0.2, 0.4])
        expected = []
        for point in points:
            candidate = identity_dictionary.reconstruct(signal[crop], 10 ** point)
            expected.append(estimators.doverlap(candidate, reference[crop], at=1))

        def evaluate_candidates(cost_function, **_):
            # A large penalty yields a null reconstruction and skips the loss.
            cost_function(1.0)
            assert rfft.call_count == 0
            losses = [cost_function(point) for point in points]
            np.testing.assert_allclose(losses, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL)
            best = np.argmin(losses)
            return {"x": points[best], "fun": losses[best], "success": True}

        monkeypatch.setattr(
            dictionary_spams_module.scipy.optimize, "minimize_scalar", evaluate_candidates
        )
        with patch.object(np.fft, "rfft", wraps=np.fft.rfft) as rfft:
            _, _, loss = identity_dictionary.reconstruct_loss_optimised(
                signal, reference=reference, limits=(crop.start, crop.stop)
            )
            assert rfft.call_count == 1 + len(points)
        assert loss == pytest.approx(min(expected), rel=SPAMS_RTOL, abs=SPAMS_ATOL)

    @pytest.mark.parametrize("normed_windows, expected", [(True, 0.4), (False, 0.8)])
    def test_finds_known_lambda(self, identity_dictionary, normed_windows, expected):
        """Shrink a peak by 40% using a relative or absolute threshold."""
        signal = np.array([2.0, 0.0, 0.0, 0.0])
        reference = np.array([1.2, 0.0, 0.0, 0.0])

        def squared_error(x, y):
            return float(np.mean((x - y) ** 2))

        reconstruction, optimum, loss = (
            identity_dictionary.reconstruct_loss_optimised(
                signal,
                reference=reference,
                loss_func=squared_error,
                normed=False,
                normed_windows=normed_windows,
                kwargs_minimize={
                    "method": "bounded",
                    "bounds": (np.log10(0.05), np.log10(0.9)),
                    "options": {"xatol": 1e-7},
                },
            )
        )

        # `xatol=1e-7` in log10(lambda) corresponds to about 2.3e-7 relative
        # in lambda. Allow 1e-5 as a reasonable margin.
        assert optimum == pytest.approx(expected, rel=1e-5, abs=0)
        np.testing.assert_allclose(
            reconstruction, reference, rtol=1e-5, atol=1e-7
        )
        assert loss == squared_error(reconstruction, reference)
        # The lambda bound allows a 4e-6 error in one of four samples.
        assert loss == pytest.approx(0.0, rel=0, abs=5e-12)

    def test_reuses_best_evaluation_when_last_is_worse(
        self, identity_dictionary, monkeypatch
    ):
        """Return the best reconstruction without evaluating its penalty twice."""
        signal = np.array([1.0, 0.0, 0.0, 0.0])
        reference = np.array([0.6, 0.0, 0.0, 0.0])
        optimum_log = np.log10(0.4)
        calls = []
        reconstruct = identity_dictionary.reconstruct

        def recording_reconstruct(signal_, sc_lambda, **kwargs):
            calls.append(sc_lambda)
            return reconstruct(signal_, sc_lambda, **kwargs)

        def minimise_with_worse_last_evaluation(cost_function, **_):
            optimum_loss = cost_function(optimum_log)
            cost_function(np.log10(0.8))
            return {"x": optimum_log, "fun": optimum_loss, "success": True}

        monkeypatch.setattr(identity_dictionary, "reconstruct", recording_reconstruct)
        monkeypatch.setattr(
            dictionary_spams_module.scipy.optimize,
            "minimize_scalar",
            minimise_with_worse_last_evaluation,
        )

        reconstruction, optimum, loss = (
            identity_dictionary.reconstruct_loss_optimised(
                signal,
                reference=reference,
                loss_func=lambda x, y: float(np.mean((x - y) ** 2)),
                normed=False,
            )
        )

        np.testing.assert_allclose(
            reconstruction, reference, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )
        assert optimum == pytest.approx(0.4, rel=SPAMS_RTOL, abs=SPAMS_ATOL)
        # The measured SPAMS error of 6e-11 in one sample gives an MSE of
        # about 9e-22 over four samples. Allow roughly ten times that error.
        assert loss == pytest.approx(0.0, rel=0, abs=1e-20)
        np.testing.assert_allclose(calls, [0.4, 0.8], rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize(
        "loss_function, estimator",
        [
            pytest.param("match", estimators.imatch, id="match"),
            pytest.param(
                "overlap", lambda x, y: estimators.doverlap(x, y, at=1), id="overlap"
            ),
            pytest.param("ssim", estimators.dssim, id="ssim"),
        ],
    )
    def test_uses_requested_loss_metric(
        self, identity_dictionary, monkeypatch, loss_function, estimator
    ):
        """Compare each named loss to its estimator at the same known reconstruction."""
        signal = np.array([0.8, -0.48, 0.36, 0.0])
        reference = np.array([0.4, -0.1, 0.12, 0.0])
        expected = np.array([0.4, -0.08, 0.0, 0.0])

        def evaluate_fixed_lambda(cost_function, **_):
            # The same candidate gives distinct scores (`fun`) for the three
            # estimators.
            point = np.log10(0.4)
            return {"x": point, "fun": cost_function(point), "success": True}

        monkeypatch.setattr(
            dictionary_spams_module.scipy.optimize, "minimize_scalar", evaluate_fixed_lambda
        )
        reconstruction, optimum, loss = (
            identity_dictionary.reconstruct_loss_optimised(
                signal,
                reference=reference,
                loss_func=loss_function,
                normed=False,
            )
        )

        assert optimum == pytest.approx(0.4, rel=SPAMS_RTOL, abs=SPAMS_ATOL)
        np.testing.assert_allclose(
            reconstruction, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )
        assert loss == pytest.approx(
            estimator(expected, reference), rel=SPAMS_RTOL, abs=SPAMS_ATOL
        )

    def test_handles_nondivisible_cropped_interval(self, identity_dictionary):
        """Optimise on the padded crop and reconstruct the full input at that lambda."""
        # fmt: off
        #                    ----|                        |------
        signal =    np.array([2.0, 1.0, 0.0, 0.0, 0.0, 2.0, -1.0])
        reference = np.array([0.0, 0.4, 0.0, 0.0, 0.0, 1.3,  0.0])
        # fmt: on

        def squared_error(x, y):
            return float(np.mean((x - y) ** 2))

        reconstruction, optimum, loss = identity_dictionary.reconstruct_loss_optimised(
            signal,
            reference=reference,
            limits=(1, 6),
            step=4,
            loss_func=squared_error,
            normed=False,
            kwargs_minimize={
                "method": "bounded",
                "bounds": (np.log10(0.01), np.log10(0.9)),
                "options": {"xatol": 1e-7},
            },
        )
        # The crop consists of two disjoint impulses with amplitudes 1 and 2.
        # Their MSE is
        #   ((0.6 - lambda)**2 + (0.7 - 2*lambda)**2) / 5,
        # which reduces to
        #   (lambda - 0.4)**2 + 0.01
        # over the search bounds.
        assert optimum == pytest.approx(0.4, rel=1e-5, abs=0)
        expected_loss = (optimum - 0.4) ** 2 + 0.01
        assert loss == pytest.approx(expected_loss, rel=SPAMS_RTOL, abs=SPAMS_ATOL)

        # The full signal is re-windowed. Both full patches have norm sqrt(5).
        threshold = optimum * np.sqrt(5)
        expected = [2 - threshold, 1 - threshold, 0, 0, 0, 2 - threshold, threshold - 1]
        np.testing.assert_allclose(
            reconstruction, expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )


@pytest.mark.integration
def test_copy_preserves_independent_training_state(trained_minimal_dictionary):
    """Preserve training metadata and give the copy independent arrays."""
    model = trained_minimal_dictionary
    copied = model.copy()

    assert copied is not model
    assert copied.trained
    assert copied.n_iter == model.n_iter
    assert copied.n_train == model.n_train
    assert copied.t_train == model.t_train
    assert copied.model is not model.model
    assert copied.model["iter"] == model.model["iter"]
    for duplicate, source in (
        (copied.dict_init, model.dict_init),
        (copied.components, model.components),
        (copied.model["A"], model.model["A"]),
        (copied.model["B"], model.model["B"]),
    ):
        np.testing.assert_array_equal(duplicate, source)
        assert not np.shares_memory(duplicate, source)


@pytest.mark.integration
def test_reset_restores_initial_state_and_allows_fresh_training(
    minimal_dictionary, minimal_training_patches
):
    """Clear continuation state and reproduce the first training run after reset."""
    model = minimal_dictionary
    initial_components = model.dict_init.copy()
    model.train(minimal_training_patches, lambda1=0.2, n_iter=2, threads=1)
    trained_components = model.components.copy()
    trained_n_iter = model.n_iter
    trained_backend_arrays = {key: model.model[key].copy() for key in ("A", "B")}

    model.reset()
    np.testing.assert_array_equal(model.components, initial_components)
    assert not model.trained
    assert model.model is None
    assert model.n_train is None
    assert model.t_train is None

    model.train(minimal_training_patches, lambda1=0.2, n_iter=2, threads=1)
    assert model.trained
    assert model.n_iter == model.model["iter"] == trained_n_iter
    assert model.n_train == len(minimal_training_patches)
    np.testing.assert_allclose(
        model.components, trained_components, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
    )
    for key, expected in trained_backend_arrays.items():
        np.testing.assert_allclose(
            model.model[key], expected, rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )


def test_patch_set_id():
    identify = dictionary_spams_module._gen_patches_id
    array = np.arange(200000, dtype=float).reshape(500, 400)
    expected = identify(array)
    assert expected.startswith("blake2b:") and len(expected) == 40
    assert identify(np.asfortranarray(array)) == expected
    assert identify(array[:, ::-1]) == identify(array[:, ::-1].copy())
    assert identify(array.reshape(400, 500)) != expected
    assert identify(array.view(np.int64)) != expected
    array[-1, -1] += 1
    assert identify(array) != expected


def test_training_history(trained_minimal_dictionary, minimal_training_patches):
    """Check history records, explicit IDs, copy isolation, and reset behavior."""
    model = trained_minimal_dictionary
    first, = model.training_history
    assert first["train_set_id"].startswith("blake2b:")
    assert first["same_population"] is None
    assert first["reused_model"] is False
    assert first["lambda1"] == 0.2
    assert first["solver_settings"]["iter_updateD"] == 1
    assert first["n_train"] == 4
    with patch.object(dictionary_spams_module, "_gen_patches_id") as identify:
        model.train(
            minimal_training_patches[:2], lambda1=0.1, n_iter=1,
            same_population=False, train_set_id="batch-2", threads=1,
        )
        identify.assert_not_called()
    assert model.training_history == [first, {
        "train_set_id": "batch-2",
        "lambda1": 0.1,
        "same_population": False,
        "reused_model": False,
        "n_train": 2,
        "n_iter": 1,
        "t_train": model.t_train,
        "solver_settings": first["solver_settings"],
    }]
    assert model.n_train == 2 and model.n_iter == 1 and model.lambda1 == 0.1
    copied = model.copy()
    copied.training_history[0]["solver_settings"].clear()
    assert first["solver_settings"]
    model.reset()
    assert model.training_history == []
    assert model.lambda1 is model.n_iter is model.n_train is model.t_train is None
    assert len(copied.training_history) == 2


@pytest.mark.parametrize("reuse", [True, False])
def test_timed_training_measurements(
    trained_minimal_dictionary, minimal_training_patches, reuse
):
    """Check timed training records elapsed time and the resulting iteration count."""
    model = trained_minimal_dictionary
    returned = model.copy().model
    returned["iter"] = 20
    # Mock SPAMS and the clock so `t_train` and iteration records are
    # deterministic.
    with (
        patch("spams.trainDL", return_value=(model.components.T, returned)) as train,
        patch.object(dictionary_spams_module.time, "perf_counter", side_effect=[2, 7.25]),
    ):
        model.train(
            minimal_training_patches, n_iter=-5, lambda1=0.2,
            same_population=True, reuse_model=reuse,
        )
    assert train.call_args.kwargs["iter"] == -5
    assert model.t_train == model.training_history[-1]["t_train"] == 5.25
    assert model.n_iter == model.training_history[-1]["n_iter"] == (18 if reuse else 20)


@pytest.mark.parametrize("failure", ["raise", "counter", "matrix", "atoms"])
def test_failed_training_is_atomic(
    trained_minimal_dictionary, minimal_training_patches, failure
):
    """Check failed training leaves the model unchanged, including partial backend mutations."""
    model = trained_minimal_dictionary
    before = model.copy()

    def fail(X, *, D, model, **kwargs):
        D.fill(0)
        model["A"].fill(0)
        if failure == "raise":
            raise RuntimeError("Training failed")
        if failure == "counter":
            model["iter"] = 0
        if failure == "matrix":
            model["B"] = np.eye(1)
        if failure == "atoms":
            D.fill(np.nan)
        return D, model

    with patch("spams.trainDL", side_effect=fail), pytest.raises((ValueError, RuntimeError)):
        model.train(minimal_training_patches, lambda1=0.2, n_iter=1, same_population=True)
    np.testing.assert_equal(vars(model), vars(before))


@pytest.mark.integration
@pytest.mark.parametrize(
    "same, regularisation, override, extra, expected",
    [
        (True, 0.2, None, {"iter_updateD": 1, "lambda2": 1e-9}, True),
        (True, 0.2, None, {"lambda2": 0.01}, False),
        (True, 0.1, None, {}, False),
        (False, 0.2, None, {}, False),
        (True, 0.2, False, {}, False),
        (True, 0.1, True, {}, True),
        (False, 0.2, True, {}, True),
    ],
)
def test_state_selection_matches_spams(
    trained_minimal_dictionary, minimal_training_patches,
    same, regularisation, override, extra, expected,
):
    """Compare automatic and explicit solver-state choices with direct SPAMS training."""
    model = trained_minimal_dictionary
    patches = minimal_training_patches[1:].copy()
    reference = model.copy()
    atoms, statistics = dictionary_spams_module.spams.trainDL(
        patches.T, D=reference.components.T, model=reference.model if expected else None,
        K=3, mode=0, modeD=0, batchsize=2, lambda1=regularisation, iter=3,
        numThreads=1, verbose=False, return_model=True, **extra,
    )
    model.train(
        patches, lambda1=regularisation, n_iter=3, same_population=same,
        reuse_model=override, threads=1, **extra,
    )
    assert model.training_history[-1]["reused_model"] is expected
    assert model.model["iter"] == statistics["iter"]
    assert model.n_iter == 3
    np.testing.assert_allclose(model.components, atoms.T, rtol=SPAMS_RTOL, atol=SPAMS_ATOL)
    for key in ("A", "B"):
        np.testing.assert_allclose(
            model.model[key], statistics[key], rtol=SPAMS_RTOL, atol=SPAMS_ATOL
        )


@pytest.mark.parametrize("options", [
    {},
    {"same_population": "yes"},
    {"same_population": True, "reuse_model": 1},
    {"same_population": False, "train_set_id": ""},
])
def test_invalid_retraining(trained_minimal_dictionary, minimal_training_patches, options):
    model = trained_minimal_dictionary
    before = model.copy()
    with patch("spams.trainDL") as train, pytest.raises((TypeError, ValueError)):
        model.train(minimal_training_patches, lambda1=0.2, n_iter=2, **options)
    train.assert_not_called()
    np.testing.assert_equal(vars(model), vars(before))


def test_trained_atoms_without_model(minimal_dictionary, minimal_training_patches):
    """Require saved solver state for reuse, while allowing training from supplied atoms."""
    model = DictionarySpams(dict_init=minimal_dictionary.components, trained=True)
    with pytest.raises(ValueError, match="saved SPAMS model"):
        model.train(
            minimal_training_patches, lambda1=0.2, n_iter=1,
            same_population=True, reuse_model=True,
        )
    model.train(
        minimal_training_patches, lambda1=0.2, n_iter=1,
        same_population=True, threads=1,
    )
    assert model.training_history[-1]["reused_model"] is False
