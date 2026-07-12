import numpy as np
import pytest

from logisticpca import prob_pca


def test_prob_pca_shapes_and_final_posterior_means():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(80, 7))
    W, latent_mean, b, sigma2 = prob_pca(
        X,
        num_components=3,
        num_iter=50,
        random_state=2,
        return_sigma=True,
    )

    assert W.shape == (7, 3)
    assert latent_mean.shape == (3, 80)
    assert b.shape == (7, 1)
    assert sigma2 > 0

    centered = X - b.T
    expected = np.linalg.pinv(W.T @ W + sigma2 * np.eye(3)) @ W.T @ centered.T
    np.testing.assert_allclose(latent_mean, expected, atol=1e-12)


def test_prob_pca_reproducibility():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(50, 5))
    result1 = prob_pca(X, num_components=2, random_state=99, return_sigma=True)
    result2 = prob_pca(X, num_components=2, random_state=99, return_sigma=True)
    for first, second in zip(result1[:-1], result2[:-1]):
        np.testing.assert_allclose(first, second)
    assert result1[-1] == result2[-1]


def test_prob_pca_validation():
    X = np.ones((8, 3))
    with pytest.raises(ValueError):
        prob_pca(X, num_components=4)
    with pytest.raises(ValueError):
        prob_pca(np.array([[1.0, np.nan]]), num_components=1)
    with pytest.raises(TypeError):
        prob_pca(X, num_components=True)
