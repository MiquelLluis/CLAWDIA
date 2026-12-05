from types import SimpleNamespace

import numpy as np
import pytest

from clawdia.pipeline import Pipeline


def test_pipeline_preserves_signal_rows_and_accepts_overcomplete_dictionary():
    strains = np.arange(10.0).reshape(2, 5)

    def denoise(batch, *, normed):
        np.testing.assert_array_equal(batch, strains)
        assert normed
        return batch + 1

    def classify(batch, *, with_losses):
        np.testing.assert_array_equal(batch, strains + 1)
        assert not with_losses
        return np.array([1, 2])

    pipeline = Pipeline(
        dico_den=SimpleNamespace(components=np.ones((7, 3)), reconstruct_minibatch=denoise),
        dico_den_params={},
        dico_clas=SimpleNamespace(D=np.ones((4, 3)), predict=classify),
        dico_clas_params={},
    )
    np.testing.assert_array_equal(pipeline(strains), [1, 2])


def test_pipeline_rejects_denoising_atoms_longer_than_classification_atoms():
    with pytest.raises(ValueError, match="length of the atoms"):
        Pipeline(
            dico_den=SimpleNamespace(components=np.ones((2, 5))),
            dico_den_params={},
            dico_clas=SimpleNamespace(D=np.ones((4, 3))),
            dico_clas_params={},
        )


@pytest.mark.parametrize("with_losses", [False, True])
def test_pipeline_returns_preprocessed_signals_after_predictions(with_losses):
    preprocessed = np.ones((2, 5))
    labels = np.array([1, 2])
    losses = np.array([0.1, 0.2])
    pipeline = Pipeline(
        dico_den=SimpleNamespace(
            components=np.ones((4, 3)),
            reconstruct_minibatch=lambda strains, **kwargs: preprocessed,
        ),
        dico_den_params={},
        dico_clas=SimpleNamespace(
            D=np.ones((4, 3)),
            predict=lambda strains, with_losses: (labels, losses) if with_losses else labels,
        ),
        dico_clas_params={},
    )
    result = pipeline(
        np.zeros_like(preprocessed), with_losses=with_losses, with_preprocessed=True
    )
    assert len(result) == (3 if with_losses else 2)
    np.testing.assert_array_equal(result[0], labels)
    np.testing.assert_array_equal(result[-1], preprocessed)
    if with_losses:
        np.testing.assert_array_equal(result[1], losses)
