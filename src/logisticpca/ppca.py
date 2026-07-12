"""Probabilistic principal component analysis by expectation-maximization."""

from numbers import Integral, Real

import numpy as np


def _validate_matrix(X):
    try:
        X = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a numeric two-dimensional array.") from exc

    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")
    if X.size == 0:
        raise ValueError("X must not be empty.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must not contain missing or infinite values.")
    return X


def prob_pca(
    X,
    num_components=None,
    num_iter=100,
    tol=1e-6,
    random_state=None,
    return_sigma=False,
    verbose=False,
):
    """Fit probabilistic PCA using expectation-maximization.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Continuous input matrix.

    num_components : int, optional
        Number of latent components. If omitted, defaults to
        ``min(n_samples, n_features)``.

    num_iter : int, default=100
        Maximum number of EM iterations.

    tol : float, default=1e-6
        Relative convergence tolerance for the expected squared reconstruction
        objective.

    random_state : int, optional
        Seed for loading initialization.

    return_sigma : bool, default=False
        Return the fitted residual variance when True.

    verbose : bool, default=False
        Print the objective and residual variance at each iteration.

    Returns
    -------
    W : ndarray of shape (n_features, num_components)
        Fitted loading matrix.

    latent_mean : ndarray of shape (num_components, n_samples)
        Posterior latent means computed from the final fitted parameters.

    b : ndarray of shape (n_features, 1)
        Feature means.

    sigma2 : float, optional
        Fitted residual variance, returned when ``return_sigma=True``.

    Notes
    -----
    Versions before 0.4.0 returned posterior latent means from the parameter
    values immediately preceding the final M-step. Version 0.4.0 recomputes the
    posterior means from the final ``W`` and ``sigma2`` before returning.
    """
    X = _validate_matrix(X)
    n_samples, n_features = X.shape

    if num_components is None:
        num_components = min(n_samples, n_features)
    if isinstance(num_components, bool) or not isinstance(num_components, Integral):
        raise TypeError("num_components must be an integer.")
    num_components = int(num_components)
    if num_components < 1:
        raise ValueError("num_components must be at least 1.")
    if num_components > min(n_samples, n_features):
        raise ValueError(
            "num_components must be less than or equal to min(n_samples, n_features)."
        )

    if isinstance(num_iter, bool) or not isinstance(num_iter, Integral):
        raise TypeError("num_iter must be an integer.")
    num_iter = int(num_iter)
    if num_iter < 1:
        raise ValueError("num_iter must be at least 1.")

    if isinstance(tol, bool) or not isinstance(tol, Real):
        raise TypeError("tol must be a nonnegative finite real number.")
    tol = float(tol)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be a nonnegative finite value.")

    rng = np.random.default_rng(random_state)
    b = X.mean(axis=0, keepdims=True).T
    X_centered = X - b.T

    W = rng.normal(0.0, 0.01, size=(n_features, num_components))
    sigma2 = max(float(np.var(X_centered)), 1e-12)
    identity = np.eye(num_components)
    previous_objective = None

    for iteration in range(1, num_iter + 1):
        M = W.T @ W + sigma2 * identity
        M_inv = np.linalg.pinv(M)

        latent_mean = M_inv @ W.T @ X_centered.T
        expected_zz = n_samples * sigma2 * M_inv + latent_mean @ latent_mean.T

        W_new = X_centered.T @ latent_mean.T @ np.linalg.pinv(expected_zz)

        reconstruction_term = np.sum(X_centered**2)
        cross_term = -2.0 * np.trace(latent_mean @ X_centered @ W_new)
        quadratic_term = np.trace(expected_zz @ (W_new.T @ W_new))
        objective = float(reconstruction_term + cross_term + quadratic_term)
        sigma2_new = max(objective / (n_samples * n_features), 1e-12)

        if verbose:
            print(
                f"Iteration {iteration}/{num_iter}, Objective = {objective:.6f}, "
                f"Sigma2 = {sigma2_new:.8f}"
            )

        W = W_new
        sigma2 = sigma2_new

        if previous_objective is not None:
            relative_change = abs(previous_objective - objective) / max(
                1.0, abs(previous_objective)
            )
            if relative_change <= tol:
                break
        previous_objective = objective

    # Recompute the posterior means from the final parameters. This avoids
    # returning latent means associated with the preceding EM iterate.
    M_final = W.T @ W + sigma2 * identity
    latent_mean = np.linalg.pinv(M_final) @ W.T @ X_centered.T

    if return_sigma:
        return W, latent_mean, b, sigma2
    return W, latent_mean, b
