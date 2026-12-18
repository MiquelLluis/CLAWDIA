import numpy as np
import pytest

from clawdia.dictionaries import DictionaryLRSDL, DictionarySpams
from clawdia.pipeline import Pipeline


@pytest.fixture
def classifier():
    """Use the first two coordinate axes as class atoms of length three."""
    model = DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=0)
    model.D = np.eye(3, 2)
    model.D_range = np.array([0, 1, 2])
    model.num_classes = 2
    return model


@pytest.mark.integration
def test_pipeline_classifies_denoised_rows(classifier):
    # Four denoising atoms of length three must be accepted against the
    # classifier's two atoms of the same length.
    denoiser = DictionarySpams(dict_init=np.vstack((np.eye(3), [0, 0.6, -0.8])))
    pipeline = Pipeline(
        dico_den=denoiser,
        dico_den_params={
            "sc_lambda": 0.4, "step": 3, "verbose": False, "numThreads": 1
        },
        dico_clas=classifier,
        dico_clas_params={"offset": 1, "threshold": 0.1},
    )
    strains = np.array([[0.8, 0.48, 0.36, 0.0], [0.0, 0.0, 1.0, 0.0]])

    np.testing.assert_array_equal(pipeline(strains), [1, 2])
    np.testing.assert_array_equal(pipeline(strains, full_output=False), [1, 2])
    result = pipeline(strains, full_output=True)
    assert isinstance(result, tuple)
    predictions, losses, preprocessed = result
    np.testing.assert_array_equal(predictions, [1, 2])

    # The extra atom stays inactive for these patches, so denoising applies
    # an effective soft-thresholding followed by a peak normalisation to each
    # signal.
    # With offset one, both denoised rows align with their class atoms. The raw
    # first row would exceed the rejection threshold after cropping.
    np.testing.assert_allclose(
        preprocessed,
        [[1.0, 0.2, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        rtol=0,
        atol=1e-9,
    )
    # A unit input aligned with its class atom has loss
    #   lambda - lambda**2 / 2 .
    # Allow for floating-point roundoff in the two aligned losses.
    np.testing.assert_allclose(losses, [0.00995, 0.00995], rtol=0, atol=1e-14)


def test_pipeline_rejects_untrained_classifier():
    with pytest.raises(ValueError, match="classification dictionary must be trained"):
        Pipeline(
            dico_den=DictionarySpams(dict_init=np.eye(3), ignore_completeness=True),
            dico_den_params={},
            dico_clas=DictionaryLRSDL(lambd=0.01, lambd2=0.01, k=1, k0=0),
            dico_clas_params={},
        )


def test_pipeline_rejects_longer_denoising_atoms(classifier):
    denoiser = DictionarySpams(dict_init=np.eye(4), ignore_completeness=True)

    with pytest.raises(ValueError, match="must be shorter or equal"):
        Pipeline(
            dico_den=denoiser,
            dico_den_params={},
            dico_clas=classifier,
            dico_clas_params={},
        )
