import os

import numpy as np
import pytest
from scipy import optimize

import clawdia
from clawdia._dictionary_spams import DictionarySpams


#------------------------------------------------------------------------------
# LOAD DATA

@pytest.fixture(scope='module')
def file_clean():
    return np.load('tests/data/strains_clean.npz')
@pytest.fixture(scope='module')
def strains_clean(file_clean):
    return file_clean['strains']
@pytest.fixture(scope='module')
def wave_pos_clean(file_clean):
    return file_clean['wave_pos']


@pytest.fixture
def components_init():
    return np.load('tests/data/_dictionary_spams/dico_spams_initial.npy')
@pytest.fixture(scope='module')
def components_trained():
    return np.load('tests/data/_dictionary_spams/dico_spams_trained.npy')


@pytest.fixture(scope='module')
def reconstructions_basic():
    return np.load('tests/data/_dictionary_spams/reconstructions_A.npz')
@pytest.fixture(scope='module')
def reconstructions_input(reconstructions_basic):
    return reconstructions_basic['input']
@pytest.fixture(scope='module')
def reconstructions_target(reconstructions_basic):
    return reconstructions_basic['target_reconstructions']
@pytest.fixture(scope='module')
def reconstructions_code_target(reconstructions_basic):
    return reconstructions_basic['target_codes']
    


#------------------------------------------------------------------------------
# COMPUTE DICTIONARIES

@pytest.fixture(scope='module')
def dico_initial(strains_clean, wave_pos_clean):
    return DictionarySpams(
        signal_pool=strains_clean,
        wave_pos=wave_pos_clean,
        a_length=64,
        d_size=80,
        lambda1=0.1,
        batch_size=1,
        identifier='Test dictionary',
        l2_normed=True,
        allow_allzeros=False,
        patch_min=16,
        random_state=42
    )


@pytest.fixture(scope='module')
def dico_trained(dico_initial, strains_clean, wave_pos_clean, components_trained):
    training_patches = clawdia.lib.extract_patches(
        strains_clean,
        patch_size=64,
        limits=wave_pos_clean,
        n_patches=100,
        random_state=84,
        l2_normed=True,
        allow_allzeros=False
    )
    dico = dico_initial.copy()
    dico.train(
        training_patches,
        n_iter=1000,
        verbose=False,
        threads=1
    )
    # Ensure the trained atoms are the same. This is necessary because
    # the training patches are also randomized inside `spams.trainDL`, which
    # uses a platform-dependent random number generator.
    dico.components = components_trained.copy()

    return dico



#------------------------------------------------------------------------------
# TESTS

def test___init__(dico_initial, components_init):
    np.testing.assert_array_almost_equal(dico_initial.components, components_init, decimal=9)


@pytest.mark.parametrize(
    "trained, n_iter",
    [
        pytest.param(False, 2, id="first-training"),
        pytest.param(False, -1, id="first-timed-training"),
        pytest.param(True, 2, id="trained-atoms-without-training-state"),
    ],
)
def test_warm_start_requires_previous_training(monkeypatch, trained, n_iter):
    """Reject an invalid continuation before SPAMS can change the dictionary."""
    model = DictionarySpams(
        dict_init=np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]),
        lambda1=0.2,
        n_iter=n_iter,
        trained=trained,
    )
    patches = np.array([[1.0, 0.0], [0.0, 1.0]])
    before = model.copy()

    def unexpected_train(*args, **kwargs):
        pytest.fail("Invalid warm_start reached spams.trainDL")

    monkeypatch.setattr("spams.trainDL", unexpected_train)
    with pytest.raises(ValueError, match="warm_start"):
        model.train(patches, warm_start=True)

    np.testing.assert_equal(vars(model), vars(before))


@pytest.mark.skipif(os.name != 'posix', reason='random reproducibility of SPAM only guaranteed on Linux')
def test_train(dico_initial, strains_clean, wave_pos_clean, components_trained):
    training_patches = clawdia.lib.extract_patches(
        strains_clean,
        patch_size=64,
        limits=wave_pos_clean,
        n_patches=100,
        random_state=84,
        l2_normed=True,
        allow_allzeros=False
    )
    dico = dico_initial.copy()
    dico.train(
        training_patches,
        n_iter=1000,
        verbose=False,
        threads=1
    )

    np.testing.assert_array_almost_equal(dico.components, components_trained, decimal=9)


@pytest.mark.skipif(os.name != 'posix', reason='random reproducibility of SPAM only guaranteed on Linux')
def test_train_warm(dico_initial, strains_clean, wave_pos_clean):
    training_patches = clawdia.lib.extract_patches(
        strains_clean,
        patch_size=64,
        limits=wave_pos_clean,
        n_patches=100,
        random_state=84,
        l2_normed=True,
        allow_allzeros=False
    )
    dico = dico_initial.copy()
    dico.train(
        training_patches,
        n_iter=1000,
        verbose=False,
        threads=1
    )
    dico.train(
        training_patches,
        warm_start=True,
        n_iter=500,
        verbose=False,
        threads=1
    )

    target_components = np.load('tests/data/_dictionary_spams/dico_spams_trained_warm.npy')

    np.testing.assert_array_almost_equal(dico.components, target_components, decimal=9)


@pytest.mark.parametrize('dico', ['dico_initial', 'dico_trained'])
def test_copy(dico, request):
    dico = request.getfixturevalue(dico)
    dico_copy = dico.copy()
    np.testing.assert_array_equal(dico.components, dico_copy.components)
    np.testing.assert_array_equal(dico.dict_init, dico_copy.dict_init)
    assert not np.shares_memory(dico.components, dico_copy.components)
    assert not np.shares_memory(dico.dict_init, dico_copy.dict_init)
    assert dico_copy.n_train == dico.n_train
    assert dico_copy.t_train == dico.t_train
    if dico.trained:
        assert dico_copy.model is not dico.model
        for key in ("A", "B"):
            np.testing.assert_array_equal(dico_copy.model[key], dico.model[key])
            assert not np.shares_memory(dico_copy.model[key], dico.model[key])


def test_reconstruct(dico_trained, reconstructions_input,
                     reconstructions_target, reconstructions_code_target):
    reconstructions = []
    codes = []

    for i, x in enumerate(reconstructions_input):
        rec, code = dico_trained.reconstruct(
            x,
            sc_lambda=0.5,
            step=2,
            normed=True,
            with_code=True
        )
        reconstructions.append(rec)
        codes.append(code.toarray())

    reconstructions = np.array(reconstructions)
    codes = np.array(codes)

    np.testing.assert_array_almost_equal(reconstructions, reconstructions_target, decimal=9)
    np.testing.assert_array_almost_equal(codes, reconstructions_code_target, decimal=9)


def test_reconstruct_batch(dico_trained, reconstructions_input, reconstructions_target):
    reconstructions = dico_trained.reconstruct_batch(
        reconstructions_input,
        sc_lambda=0.5,
        step=2,
        normed=True,
        verbose=False
    )
    
    np.testing.assert_array_almost_equal(reconstructions, reconstructions_target, decimal=9)


def test_reconstruct_minibatch(dico_trained, reconstructions_input, reconstructions_target):
    reconstructions = dico_trained.reconstruct_minibatch(
        reconstructions_input,
        sc_lambda=0.5,
        step=2,
        batchsize=2,
        normed=True,
        normed_windows=True,
        verbose=False
    )
    
    np.testing.assert_array_almost_equal(reconstructions, reconstructions_target, decimal=9)


@pytest.mark.parametrize("signal", [np.array([3.0]), np.arange(1.0, 6.0)])
def test_reconstruction_keeps_the_input_length_when_padding(signal):
    model = DictionarySpams(dict_init=np.eye(2), ignore_completeness=True)
    padded = np.pad(signal, (0, 1))
    kwargs = dict(sc_lambda=0.05, step=2, normed=False, numThreads=1)
    expected = model.reconstruct(padded, **kwargs)[:signal.size]

    assert expected[-1] > 0
    np.testing.assert_allclose(model.reconstruct(signal, **kwargs), expected)
    np.testing.assert_allclose(
        model.reconstruct_batch(signal[None], **kwargs), expected[None]
    )
    np.testing.assert_allclose(
        model.reconstruct_minibatch(signal[None], verbose=False, **kwargs),
        expected[None],
    )


@pytest.mark.parametrize("batchsize", [2, 5])
def test_partial_minibatch_uses_requested_window_normalization(batchsize):
    model = DictionarySpams(dict_init=np.eye(2), ignore_completeness=True)
    signals = np.array([[2.0, 0.0], [0.0, -3.0], [0.0, 4.0]])
    actual = model.reconstruct_minibatch(
        signals, sc_lambda=0.25, batchsize=batchsize, normed=False,
        normed_windows=False, verbose=False, numThreads=1,
    )
    expected = [[1.75, 0.0], [0.0, -2.75], [0.0, 3.75]]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_reconstruct_iterative_preserves_reconstruction_plus_residual():
    model = DictionarySpams(dict_init=np.eye(2), ignore_completeness=True)
    signals = np.array([[2.0, 0.0], [0.0, -3.0], [0.0, 4.0]])
    reconstruction, residual, iterations = model.reconstruct_iterative(
        signals,
        sc_lambda=0.25,
        step=2,
        batchsize=2,
        max_iter=20,
        threshold=1e-10,
        normed=False,
        full_output=True,
        verbose=False,
        kwargs_lasso={"numThreads": 1},
    )
    expected_residual = [[0.25, 0.0], [0.0, -0.25], [0.0, 0.25]]
    np.testing.assert_allclose(residual, expected_residual, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(reconstruction + residual, signals, atol=1e-12)
    assert np.all(iterations < 20)


@pytest.mark.parametrize(("margin", "signal", "expected"), [
    (2, [3.0, 4.0, 1.0, 0.0], [0.0, 0.0, 0.2, 0.0]),
    ((2, 4), [1.0, 0.0, 3.0, 4.0], [0.2, 0.0, 0.0, 0.0]),
])
def test_reconstruct_margin_constrained_finds_suppression_boundary(margin, signal, expected):
    model = DictionarySpams(dict_init=np.eye(2), ignore_completeness=True)
    reconstruction, code, result = model.reconstruct_margin_constrained(
        np.array(signal), margin=margin, lambda_lims=(0.1, 1.2), step=2,
        normed=False, full_output=True, kwargs_lasso={"numThreads": 1},
    )

    assert code is not None
    assert result["converged"]
    # The margin's normalized coefficients are (0.6, 0.8).
    assert result["x"] == pytest.approx(0.8, abs=1e-8)
    np.testing.assert_allclose(reconstruction, expected, atol=1e-8)


@pytest.mark.parametrize("evaluate_optimum", [False, True])
def test_loss_optimised_reconstruction_corresponds_to_reported_lambda(
    monkeypatch, evaluate_optimum
):
    model = DictionarySpams(dict_init=np.eye(2), ignore_completeness=True)
    signal = np.array([1.0, 0.0, 1.0, 0.0])

    def fake_minimize(cost, **kwargs):
        if evaluate_optimum:
            cost(0.0)
        cost(0.5)
        return optimize.OptimizeResult(x=0.0, fun=0.0)

    monkeypatch.setattr(optimize, "minimize_scalar", fake_minimize)
    monkeypatch.setattr(model, "reconstruct", lambda x, sc_lambda, **kwargs: x * sc_lambda)
    rec, l_opt, loss = model.reconstruct_loss_optimised(
        signal, reference=signal, loss_func=lambda x, y: np.mean((x - y) ** 2)
    )

    np.testing.assert_array_equal(rec, signal)
    assert l_opt == 1.0
    assert loss == 0.0


def test_loss_optimised_reconstruction_supports_overlap():
    model = DictionarySpams(dict_init=np.eye(2), ignore_completeness=True)
    signal = np.tile([1.0, 0.0], 4)
    reconstruction, _, loss = model.reconstruct_loss_optimised(
        signal, reference=signal, loss_func="overlap", step=2,
        kwargs_minimize={"method": "bounded", "bounds": (-2, -1)},
        kwargs_lasso={"numThreads": 1},
    )
    np.testing.assert_allclose(reconstruction, signal, atol=1e-12)
    assert loss == pytest.approx(0.0, abs=1e-12)


def test_reset(dico_initial, dico_trained):
    dico = dico_trained.copy()
    dico.reset()

    np.testing.assert_array_equal(dico.components, dico_initial.components)
    np.testing.assert_array_equal(dico.dict_init, dico_initial.dict_init)
    assert not dico.trained
    assert dico.n_train is None
    assert dico.t_train is None
    assert dico.model is None


def test_reset_restarts_training_from_the_initial_atoms():
    atoms = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    patches = np.array([[0.8, 0.6], [0.6, 0.8], [0.0, 1.0], [1.0, 0.0]])
    model = DictionarySpams(dict_init=atoms, lambda1=0.1)
    model.train(patches, n_iter=3, threads=1)
    expected = model.components.copy()

    model.reset()
    model.train(patches, threads=1)
    assert model.model["iter"] == 3
    np.testing.assert_array_equal(model.components, expected)
