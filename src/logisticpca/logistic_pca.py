"""Projection-based logistic principal component analysis.

The public estimator in this module implements the projection formulation of
Landgraf and Lee (2020). It does not implement the free-score logistic SVD
algorithm that was distributed under the ``LogisticPCA`` name in versions
0.3.x and earlier.
"""

from numbers import Integral, Real
import warnings

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_array, check_is_fitted


def _bernoulli_loglik(q: np.ndarray, theta: np.ndarray) -> float:
    """Return the stable Bernoulli log-likelihood for ``q = 2X - 1``."""
    return float(-np.sum(np.logaddexp(0.0, -q * theta)))


def _bernoulli_deviance_from_probabilities(
    x: np.ndarray, probabilities: np.ndarray
) -> float:
    """Return Bernoulli deviance for binary observations and probabilities."""
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    return float(
        -2.0
        * np.sum(
            x * np.log(probabilities)
            + (1.0 - x) * np.log(1.0 - probabilities)
        )
    )


def _validate_positive_finite_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a positive finite real number.")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite value.")
    return value


def _validate_nonnegative_finite_real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a nonnegative finite real number.")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a nonnegative finite value.")
    return value


class LogisticPCA(BaseEstimator, TransformerMixin):
    """Logistic principal component analysis for binary matrices.

    This estimator implements the projection formulation of Landgraf and Lee
    (2020). Let ``Q = 2X - 1`` and ``Eta = mQ``, where ``m`` is a finite
    approximation to the saturated natural parameter. The fitted natural
    parameter matrix is

    ``Theta = 1 mu' + (Eta - 1 mu') U U'``,

    where ``U`` has orthonormal columns. Bernoulli deviance is minimized with a
    majorization-minimization algorithm using the global 1/4 curvature bound of
    the logistic loss.

    Constant training columns are excluded from the estimated subspace and are
    represented as finite intercept-only features. With ``main_effects=True``,
    an all-zero column receives intercept ``-m`` and an all-one column receives
    intercept ``+m``. With ``main_effects=False``, constant-column intercepts
    remain zero.

    Parameters
    ----------
    n_components : int, default=2
        Number of principal components.

    m : float, default=4.0
        Positive finite approximation to the saturated natural parameters.
        Automatic Newton estimation of ``m`` is intentionally unsupported
        because it can be unstable. Use a prespecified value or select ``m``
        with :class:`CVLogisticPCA`.

    max_iter : int, default=1000
        Maximum number of accepted MM iterations.

    tol : float, default=1e-5
        Convergence tolerance on the decrease in average Bernoulli deviance per
        matrix entry. The criterion is invariant to matrix size.

    main_effects : bool, default=True
        Estimate feature intercepts.

    random_state : int, optional
        Random seed used only when ``random_start=True``.

    random_start : bool, default=False
        Initialize the loading basis from a random orthonormal matrix instead
        of the right singular vectors of the centered sign matrix.

    verbose : bool, default=False
        Print the average deviance after each accepted iteration.

    transform_max_iter, transform_tol : optional
        Deprecated compatibility parameters from versions before 0.4.0. They
        are ignored because complete-row scores are now computed in closed
        form.

    Attributes
    ----------
    mu_ : ndarray of shape (n_features,)
        Fitted feature intercepts.

    U_ : ndarray of shape (n_features, n_components)
        Orthonormal loading basis. Constant-feature rows are zero.

    components_ : ndarray of shape (n_components, n_features)
        Transposed loading basis, following scikit-learn convention.

    scores_ : ndarray of shape (n_samples, n_components)
        In-sample scores. These equal ``transform(X)`` for the training matrix.

    loss_history_ : list of float
        Non-increasing average Bernoulli deviance, including initialization.

    converged_ : bool
        Whether the deviance improvement met ``tol``.

    termination_reason_ : {"tolerance", "max_iter", "nonmonotone_step"}
        Reason fitting stopped.

    constant_features_ : ndarray of int
        Indices of constant training columns handled as intercept-only features.

    deviance_explained_ : float
        Proportion of null deviance explained among nonconstant features. The
        constant columns are excluded because their empirical null deviance is
        zero.

    Notes
    -----
    The implementation currently requires a dense matrix and forms feature by
    feature Gram matrices. Memory scales quadratically and the eigendecomposition
    scales cubically in the number of nonconstant features. It is therefore not
    intended for matrices with tens of thousands of unfiltered columns.

    References
    ----------
    Landgraf, A. J., & Lee, Y. (2020). Dimensionality reduction for binary data
    through the projection of natural parameters. Journal of Multivariate
    Analysis, 180, 104668. https://doi.org/10.1016/j.jmva.2020.104668
    """

    def __init__(
        self,
        n_components=2,
        m=4.0,
        max_iter=1000,
        tol=1e-5,
        main_effects=True,
        random_state=None,
        random_start=False,
        verbose=False,
        transform_max_iter=None,
        transform_tol=None,
    ):
        self.n_components = n_components
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.main_effects = main_effects
        self.random_state = random_state
        self.random_start = random_start
        self.verbose = verbose
        self.transform_max_iter = transform_max_iter
        self.transform_tol = transform_tol

    @staticmethod
    def _validate_binary_input(X) -> np.ndarray:
        # Finite checking is enabled by default. The explicit keyword changed
        # from force_all_finite to ensure_all_finite across scikit-learn releases,
        # so omitting it preserves compatibility across supported versions.
        X = check_array(
            X,
            dtype="numeric",
            accept_sparse=False,
            ensure_2d=True,
        )
        if not np.all((X == 0) | (X == 1)):
            raise ValueError("X must contain only binary values coded as 0 and 1.")
        return X.astype(float, copy=False)

    @staticmethod
    def _validate_partial_input(X, observed_mask, n_features: int):
        try:
            X = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must be a numeric two-dimensional array.") from exc
        observed_mask = np.asarray(observed_mask, dtype=bool)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if X.shape[1] != n_features:
            raise ValueError(
                f"X has {X.shape[1]} features, but LogisticPCA was fitted with "
                f"{n_features} features."
            )
        if observed_mask.shape != X.shape:
            raise ValueError("observed_mask must have the same shape as X.")
        if np.any(np.isinf(X)):
            raise ValueError("X must not contain infinite values.")
        if np.any(~np.isfinite(X[observed_mask])):
            raise ValueError("Observed entries of X must be finite.")
        observed_values = X[observed_mask]
        if not np.all((observed_values == 0) | (observed_values == 1)):
            raise ValueError("Observed entries of X must be binary values 0 or 1.")

        unobserved_values = X[~observed_mask]
        valid_unobserved = (
            np.isnan(unobserved_values)
            | (unobserved_values == 0)
            | (unobserved_values == 1)
        )
        if not np.all(valid_unobserved):
            raise ValueError(
                "Unobserved entries of X must be 0, 1, or NaN placeholders."
            )
        return X, observed_mask

    def _validate_parameters(self, n_samples: int, n_active_features: int) -> None:
        if isinstance(self.n_components, bool) or not isinstance(
            self.n_components, Integral
        ):
            raise TypeError("n_components must be an integer.")
        if self.n_components < 1:
            raise ValueError("n_components must be at least 1.")
        if self.n_components > min(n_samples, n_active_features):
            raise ValueError(
                "n_components must be less than or equal to min(n_samples, "
                "number of nonconstant features)."
            )

        _validate_positive_finite_real(self.m, "m")

        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, Integral):
            raise TypeError("max_iter must be an integer.")
        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1.")

        _validate_nonnegative_finite_real(self.tol, "tol")

        if not isinstance(self.main_effects, (bool, np.bool_)):
            raise TypeError("main_effects must be boolean.")
        if not isinstance(self.random_start, (bool, np.bool_)):
            raise TypeError("random_start must be boolean.")

        if self.transform_max_iter is not None or self.transform_tol is not None:
            warnings.warn(
                "transform_max_iter and transform_tol are deprecated and ignored; "
                "transform is a closed-form projection in logisticpca >= 0.4.0.",
                DeprecationWarning,
                stacklevel=3,
            )

    @staticmethod
    def _initial_basis(
        q: np.ndarray,
        n_components: int,
        main_effects: bool,
        random_start: bool,
        random_state,
    ) -> np.ndarray:
        n_features = q.shape[1]
        if random_start:
            rng = np.random.default_rng(random_state)
            basis, _ = np.linalg.qr(
                rng.standard_normal((n_features, n_components)), mode="reduced"
            )
            return basis[:, :n_components]

        centered = q - q.mean(axis=0) if main_effects else q
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return vt[:n_components].T

    def fit(self, X, y=None):
        """Fit projection-based Logistic PCA to a binary matrix."""
        X = self._validate_binary_input(X)
        n_samples, n_features = X.shape
        m = _validate_positive_finite_real(self.m, "m")

        constant_mask = np.all(X == X[0, :], axis=0)
        active_mask = ~constant_mask
        n_active_features = int(np.sum(active_mask))
        if n_active_features == 0:
            raise ValueError(
                "All columns are constant. Logistic PCA requires at least one "
                "nonconstant feature."
            )

        self._validate_parameters(n_samples, n_active_features)
        k = int(self.n_components)

        X_active = X[:, active_mask]
        q_active = 2.0 * X_active - 1.0
        eta = m * q_active

        if self.main_effects:
            mu = eta.mean(axis=0)
        else:
            mu = np.zeros(n_active_features, dtype=float)

        U = self._initial_basis(
            q=q_active,
            n_components=k,
            main_effects=bool(self.main_effects),
            random_start=bool(self.random_start),
            random_state=self.random_state,
        )

        UUt = U @ U.T
        theta_active = mu + (eta - mu) @ UUt
        active_loglik = _bernoulli_loglik(q_active, theta_active)

        q_full = 2.0 * X - 1.0
        constant_indices = np.flatnonzero(constant_mask)
        if constant_indices.size:
            if self.main_effects:
                constant_mu = m * q_full[0, constant_mask]
            else:
                constant_mu = np.zeros(constant_indices.size, dtype=float)
            constant_theta = np.broadcast_to(
                constant_mu, (n_samples, constant_indices.size)
            )
            constant_loglik = _bernoulli_loglik(
                q_full[:, constant_mask], constant_theta
            )
        else:
            constant_mu = np.empty(0, dtype=float)
            constant_loglik = 0.0

        n_entries = n_samples * n_features
        total_loglik = active_loglik + constant_loglik
        loss_history = [-2.0 * total_loglik / n_entries]

        if self.verbose:
            print(f"Iteration 0: avg deviance = {loss_history[-1]:.8f}")

        eta_cross = eta.T @ eta
        n_iter = 0
        converged = False
        termination_reason = "max_iter"

        for iteration in range(1, int(self.max_iter) + 1):
            previous_loss = loss_history[-1]
            previous_UUt = U @ U.T

            probabilities = expit(theta_active)
            working_response = theta_active + 4.0 * (X_active - probabilities)

            if self.main_effects:
                mu_candidate = (
                    working_response - eta @ previous_UUt
                ).mean(axis=0)
            else:
                mu_candidate = np.zeros_like(mu)

            eta_centered = eta - mu_candidate
            cross = eta_centered.T @ working_response
            gram = (
                cross
                + cross.T
                - eta_cross
                + n_samples * np.outer(mu_candidate, mu_candidate)
            )
            gram = 0.5 * (gram + gram.T)

            _, eigenvectors = np.linalg.eigh(gram)
            U_candidate = eigenvectors[:, ::-1][:, :k]
            UUt_candidate = U_candidate @ U_candidate.T
            theta_candidate = mu_candidate + eta_centered @ UUt_candidate

            active_loglik_candidate = _bernoulli_loglik(
                q_active, theta_candidate
            )
            total_loglik_candidate = active_loglik_candidate + constant_loglik
            loss_candidate = -2.0 * total_loglik_candidate / n_entries

            increase = loss_candidate - previous_loss
            numerical_tolerance = max(
                1e-12, 1e-10 * max(1.0, abs(previous_loss))
            )

            if increase > 0:
                if increase <= numerical_tolerance:
                    converged = True
                    termination_reason = "tolerance"
                else:
                    warnings.warn(
                        "The MM candidate increased Bernoulli deviance. The "
                        "candidate was rejected and the previous iterate was "
                        "retained.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    termination_reason = "nonmonotone_step"
                break

            U = U_candidate
            mu = mu_candidate
            theta_active = theta_candidate
            active_loglik = active_loglik_candidate
            total_loglik = total_loglik_candidate
            loss_history.append(loss_candidate)
            n_iter = iteration

            if self.verbose:
                print(
                    f"Iteration {iteration}: avg deviance = "
                    f"{loss_candidate:.8f}"
                )

            improvement = previous_loss - loss_candidate
            if improvement <= float(self.tol):
                converged = True
                termination_reason = "tolerance"
                break

        U_full = np.zeros((n_features, k), dtype=float)
        U_full[active_mask, :] = U

        mu_full = np.zeros(n_features, dtype=float)
        mu_full[active_mask] = mu
        if constant_indices.size:
            mu_full[constant_mask] = constant_mu

        scores = (eta - mu) @ U
        theta_full = mu_full + scores @ U_full.T
        full_loglik = _bernoulli_loglik(q_full, theta_full)

        active_probabilities = X_active.mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            null_terms = np.where(
                active_probabilities == 0,
                0.0,
                active_probabilities * np.log(active_probabilities),
            ) + np.where(
                active_probabilities == 1,
                0.0,
                (1.0 - active_probabilities)
                * np.log(1.0 - active_probabilities),
            )
        null_loglik_active = float(n_samples * np.sum(null_terms))
        null_deviance_active = -2.0 * null_loglik_active
        active_deviance = -2.0 * active_loglik

        self.n_features_in_ = n_features
        self.n_samples_ = n_samples
        self.n_active_features_ = n_active_features
        self.active_features_mask_ = active_mask
        self.constant_features_ = constant_indices
        self.mu_ = mu_full
        self.U_ = U_full
        self.components_ = U_full.T
        self.m_ = m
        self.scores_ = scores
        self.Theta_ = theta_full
        self.loss_history_ = loss_history
        self.n_iter_ = n_iter
        self.converged_ = converged
        self.termination_reason_ = termination_reason
        self.reconstruction_deviance_ = -2.0 * full_loglik
        self.average_deviance_ = self.reconstruction_deviance_ / n_entries
        self.active_reconstruction_deviance_ = active_deviance
        self.deviance_explained_ = (
            1.0 - active_deviance / null_deviance_active
            if null_deviance_active > 0
            else float("nan")
        )
        self.deviance_explained_scope_ = "nonconstant_features"
        self.is_fitted_ = True
        return self

    def fit_transform(self, X, y=None):
        """Fit the estimator and return in-sample projection scores."""
        return self.fit(X, y=y).scores_

    def transform(self, X):
        """Project complete binary rows into the fitted component space."""
        check_is_fitted(self, "is_fitted_")
        X = self._validate_binary_input(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but LogisticPCA was fitted with "
                f"{self.n_features_in_} features."
            )
        eta = self.m_ * (2.0 * X - 1.0)
        return (eta - self.mu_) @ self.U_

    @staticmethod
    def _least_squares_score(
        loadings: np.ndarray,
        target: np.ndarray,
        ridge: float,
    ) -> np.ndarray:
        k = loadings.shape[1]
        gram = loadings.T @ loadings + ridge * np.eye(k)
        rhs = loadings.T @ target
        if ridge == 0:
            return np.linalg.pinv(gram) @ rhs
        try:
            return np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(gram) @ rhs

    @staticmethod
    def _bernoulli_score(
        x: np.ndarray,
        intercepts: np.ndarray,
        loadings: np.ndarray,
        initial_score: np.ndarray,
        ridge: float,
        max_iter: int,
        tol: float,
    ) -> np.ndarray:
        score = initial_score.copy()
        identity = np.eye(loadings.shape[1])

        def objective(value):
            theta = intercepts + loadings @ value
            return float(
                np.sum(np.logaddexp(0.0, theta) - x * theta)
                + 0.5 * ridge * np.dot(value, value)
            )

        current_objective = objective(score)
        for _ in range(max_iter):
            theta = intercepts + loadings @ score
            probabilities = expit(theta)
            gradient = loadings.T @ (probabilities - x) + ridge * score
            weights = probabilities * (1.0 - probabilities)
            hessian = (loadings.T * weights) @ loadings + ridge * identity

            try:
                direction = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                direction = np.linalg.pinv(hessian) @ gradient

            if np.max(np.abs(direction)) <= tol:
                break

            directional_derivative = float(np.dot(gradient, direction))
            step_size = 1.0
            accepted = False
            for _ in range(25):
                candidate = score - step_size * direction
                candidate_objective = objective(candidate)
                if candidate_objective <= (
                    current_objective
                    - 1e-4 * step_size * max(directional_derivative, 0.0)
                    + 1e-14
                ):
                    accepted = True
                    break
                step_size *= 0.5

            if not accepted:
                break

            change = np.max(np.abs(candidate - score))
            improvement = current_objective - candidate_objective
            score = candidate
            current_objective = candidate_objective
            if change <= tol or improvement <= tol * max(1.0, current_objective):
                break

        return score

    def transform_partial(
        self,
        X,
        observed_mask,
        ridge=1e-6,
        method="bernoulli",
        max_iter=100,
        tol=1e-8,
    ):
        """Infer scores from partially observed binary rows.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Binary matrix. Unobserved entries may be represented by 0, 1, or
            ``NaN`` because their values are ignored.

        observed_mask : array-like of bool, same shape as X
            ``True`` where an entry may be used to infer that row's score.

        ridge : float, default=1e-6
            Nonnegative L2 penalty for partial-score estimation.

        method : {"bernoulli", "least_squares"}, default="bernoulli"
            ``"bernoulli"`` estimates each score by penalized Bernoulli
            likelihood using observed entries only. ``"least_squares"``
            projects the finite saturated parameters using ridge least squares.

        max_iter : int, default=100
            Maximum Newton iterations per row for ``method="bernoulli"``.

        tol : float, default=1e-8
            Newton convergence tolerance for ``method="bernoulli"``.

        Returns
        -------
        scores : ndarray of shape (n_samples, n_components)
            Scores inferred without using unobserved entries.
        """
        check_is_fitted(self, "is_fitted_")
        X, observed_mask = self._validate_partial_input(
            X, observed_mask, self.n_features_in_
        )
        ridge = _validate_nonnegative_finite_real(ridge, "ridge")
        tol = _validate_nonnegative_finite_real(tol, "tol")

        if method not in {"bernoulli", "least_squares"}:
            raise ValueError("method must be 'bernoulli' or 'least_squares'.")
        if isinstance(max_iter, bool) or not isinstance(max_iter, Integral):
            raise TypeError("max_iter must be an integer.")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1.")

        k = int(self.n_components)
        scores = np.empty((X.shape[0], k), dtype=float)

        for row_index in range(X.shape[0]):
            observed = observed_mask[row_index]
            if not np.any(observed):
                raise ValueError(
                    f"Row {row_index} has no observed entries for score inference."
                )

            loadings = self.U_[observed, :]
            x_observed = X[row_index, observed]
            target = self.m_ * (2.0 * x_observed - 1.0) - self.mu_[observed]
            initial = self._least_squares_score(loadings, target, ridge)

            if method == "least_squares":
                scores[row_index] = initial
            else:
                scores[row_index] = self._bernoulli_score(
                    x=x_observed,
                    intercepts=self.mu_[observed],
                    loadings=loadings,
                    initial_score=initial,
                    ridge=ridge,
                    max_iter=int(max_iter),
                    tol=tol,
                )

        return scores

    def inverse_transform(self, X_transformed):
        """Map latent scores to fitted Bernoulli probabilities."""
        check_is_fitted(self, "is_fitted_")
        X_transformed = check_array(
            X_transformed,
            dtype="numeric",
            accept_sparse=False,
            ensure_2d=True,
        )
        if X_transformed.shape[1] != self.n_components:
            raise ValueError(
                f"X_transformed has {X_transformed.shape[1]} components, but "
                f"LogisticPCA was fitted with {self.n_components} components."
            )
        theta = self.mu_ + X_transformed @ self.components_
        return expit(theta)

    def fitted_natural_params(self, X):
        """Return fitted natural parameters for complete binary rows."""
        check_is_fitted(self, "is_fitted_")
        return self.mu_ + self.transform(X) @ self.components_

    def predict_proba(self, X):
        """Reconstruct Bernoulli probabilities for complete binary rows."""
        return self.inverse_transform(self.transform(X))

    def reconstruct(self, X):
        """Alias for :meth:`predict_proba`."""
        return self.predict_proba(X)

    def score_samples(self, X):
        """Return sample-level Bernoulli log-likelihoods."""
        check_is_fitted(self, "is_fitted_")
        X = self._validate_binary_input(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but LogisticPCA was fitted with "
                f"{self.n_features_in_} features."
            )
        probabilities = np.clip(self.predict_proba(X), 1e-12, 1.0 - 1e-12)
        log_likelihood = (
            X * np.log(probabilities)
            + (1.0 - X) * np.log(1.0 - probabilities)
        )
        return np.sum(log_likelihood, axis=1)

    def score(self, X, y=None):
        """Return mean sample-level Bernoulli log-likelihood."""
        return float(np.mean(self.score_samples(X)))

    def reconstruction_error(self, X):
        """Return RMS error between observed values and fitted probabilities."""
        check_is_fitted(self, "is_fitted_")
        X = self._validate_binary_input(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but LogisticPCA was fitted with "
                f"{self.n_features_in_} features."
            )
        probabilities = self.predict_proba(X)
        return float(np.sqrt(np.mean((X - probabilities) ** 2)))

    def get_feature_names_out(self, input_features=None):
        """Return output component names."""
        check_is_fitted(self, "is_fitted_")
        return np.asarray(
            [f"logisticpca{i + 1}" for i in range(int(self.n_components))],
            dtype=object,
        )


class CVLogisticPCA(BaseEstimator, TransformerMixin):
    """Cross-validated selection of component count and saturation constant.

    The default ``validation='entrywise'`` procedure separates both rows and
    entries. Each model is fitted on training rows. Within each held-out row, a
    subset of features that varied in the corresponding training fold is
    withheld, the score is inferred only from the remaining observed entries,
    and Bernoulli deviance is evaluated only on the withheld entries. A
    validation entry therefore cannot inform the score used to predict itself.

    ``validation='row_reconstruction'`` is retained for complete-row
    reconstruction. It uses the entire held-out row to compute its projection
    score and must not be interpreted as entrywise prediction.

    Parameters
    ----------
    component_grid : iterable of int, optional
        Candidate component counts. The default is 1 through 5, capped by the
        smallest number of nonconstant training features across folds.

    m : float, default=4.0
        Saturation constant used when ``m_grid`` is None.

    m_grid : iterable of float, optional
        Candidate positive finite saturation constants. When supplied, the
        selector jointly evaluates every ``(m, n_components)`` pair.

    cv : int, default=5
        Number of row-level folds.

    validation : {"entrywise", "row_reconstruction"}, default="entrywise"
        Validation estimand.

    validation_fraction : float, default=0.2
        Approximate fraction of nonconstant training features withheld within
        each validation row during entrywise validation.

    score_method : {"bernoulli", "least_squares"}, default="bernoulli"
        Method used to infer partial-row scores.

    score_ridge : float, default=1e-6
        L2 penalty used for partial-row score estimation.

    score_max_iter : int, default=100
        Maximum Newton iterations per row with Bernoulli score estimation.

    score_tol : float, default=1e-8
        Convergence tolerance for Bernoulli score estimation.

    max_iter, tol, main_effects, random_start
        Passed to each :class:`LogisticPCA` fit.

    random_state : int, optional
        Seed for row splitting, masking, and random initialization.

    verbose : bool, default=False
        Print fold-level validation results.
    """

    def __init__(
        self,
        component_grid=None,
        m=4.0,
        m_grid=None,
        cv=5,
        validation="entrywise",
        validation_fraction=0.2,
        score_method="bernoulli",
        score_ridge=1e-6,
        score_max_iter=100,
        score_tol=1e-8,
        max_iter=1000,
        tol=1e-5,
        main_effects=True,
        random_state=None,
        random_start=False,
        verbose=False,
    ):
        self.component_grid = component_grid
        self.m = m
        self.m_grid = m_grid
        self.cv = cv
        self.validation = validation
        self.validation_fraction = validation_fraction
        self.score_method = score_method
        self.score_ridge = score_ridge
        self.score_max_iter = score_max_iter
        self.score_tol = score_tol
        self.max_iter = max_iter
        self.tol = tol
        self.main_effects = main_effects
        self.random_state = random_state
        self.random_start = random_start
        self.verbose = verbose

    @staticmethod
    def _validate_binary_input(X):
        return LogisticPCA._validate_binary_input(X)

    def _validate_general_parameters(self, n_samples: int):
        if isinstance(self.cv, bool) or not isinstance(self.cv, Integral):
            raise TypeError("cv must be an integer.")
        if self.cv < 2:
            raise ValueError("cv must be at least 2.")
        if self.cv > n_samples:
            raise ValueError("cv cannot exceed the number of samples.")

        if self.validation not in {"entrywise", "row_reconstruction"}:
            raise ValueError(
                "validation must be 'entrywise' or 'row_reconstruction'."
            )

        if isinstance(self.validation_fraction, bool) or not isinstance(
            self.validation_fraction, Real
        ):
            raise TypeError("validation_fraction must be a real number.")
        if not np.isfinite(self.validation_fraction) or not (
            0 < self.validation_fraction < 1
        ):
            raise ValueError("validation_fraction must be strictly between 0 and 1.")

        if self.score_method not in {"bernoulli", "least_squares"}:
            raise ValueError(
                "score_method must be 'bernoulli' or 'least_squares'."
            )
        _validate_nonnegative_finite_real(self.score_ridge, "score_ridge")
        _validate_nonnegative_finite_real(self.score_tol, "score_tol")
        if isinstance(self.score_max_iter, bool) or not isinstance(
            self.score_max_iter, Integral
        ):
            raise TypeError("score_max_iter must be an integer.")
        if self.score_max_iter < 1:
            raise ValueError("score_max_iter must be at least 1.")

        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, Integral):
            raise TypeError("max_iter must be an integer.")
        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1.")
        _validate_nonnegative_finite_real(self.tol, "tol")

        if not isinstance(self.main_effects, (bool, np.bool_)):
            raise TypeError("main_effects must be boolean.")
        if not isinstance(self.random_start, (bool, np.bool_)):
            raise TypeError("random_start must be boolean.")

    def _validate_m_grid(self):
        values = [self.m] if self.m_grid is None else list(self.m_grid)
        if not values:
            raise ValueError("m_grid must contain at least one value.")
        clean = [_validate_positive_finite_real(value, "m_grid values") for value in values]
        if len(set(clean)) != len(clean):
            raise ValueError("m_grid must not contain duplicate values.")
        return clean

    def _validate_component_grid(self, maximum_rank: int):
        if maximum_rank < 1:
            raise ValueError(
                "Every training fold must contain at least one nonconstant feature."
            )
        if self.component_grid is None:
            grid = list(range(1, min(5, maximum_rank) + 1))
        else:
            grid = list(self.component_grid)
        if not grid:
            raise ValueError("component_grid must contain at least one value.")

        clean = []
        for value in grid:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError("All component_grid values must be integers.")
            value = int(value)
            if value < 1:
                raise ValueError("All component_grid values must be at least 1.")
            if value > maximum_rank:
                raise ValueError(
                    "component_grid contains a rank that cannot be fitted in at "
                    "least one training fold. Reduce the largest candidate or "
                    "remove features that are constant within folds."
                )
            clean.append(value)
        if len(set(clean)) != len(clean):
            raise ValueError("component_grid must not contain duplicate values.")
        return clean

    @staticmethod
    def _make_entrywise_mask(
        n_rows: int,
        n_features: int,
        eligible_features: np.ndarray,
        n_withheld: int,
        rng,
    ) -> np.ndarray:
        mask = np.zeros((n_rows, n_features), dtype=bool)
        for row in range(n_rows):
            withheld = rng.choice(
                eligible_features, size=n_withheld, replace=False
            )
            mask[row, withheld] = True
        return mask

    def _make_estimator(self, n_components, m, verbose=False, seed=None):
        return LogisticPCA(
            n_components=n_components,
            m=m,
            max_iter=self.max_iter,
            tol=self.tol,
            main_effects=self.main_effects,
            random_state=seed,
            random_start=self.random_start,
            verbose=verbose,
        )

    def fit(self, X, y=None):
        """Select ``n_components`` and optionally ``m`` by validation deviance."""
        X = self._validate_binary_input(X)
        n_samples, n_features = X.shape
        self._validate_general_parameters(n_samples)
        m_grid = self._validate_m_grid()

        splitter = KFold(
            n_splits=int(self.cv),
            shuffle=True,
            random_state=self.random_state,
        )
        splits = list(splitter.split(X))

        fold_active_indices = []
        fold_maximum_ranks = []
        for train_index, _ in splits:
            X_train = X[train_index]
            active = np.flatnonzero(~np.all(X_train == X_train[0, :], axis=0))
            fold_active_indices.append(active)
            fold_maximum_ranks.append(min(len(train_index), active.size))

        maximum_rank = min(fold_maximum_ranks)
        component_grid = self._validate_component_grid(maximum_rank)
        max_components = max(component_grid)

        if self.validation == "entrywise" and maximum_rank <= max_components:
            raise ValueError(
                "Entrywise validation requires at least one nonconstant training "
                "feature beyond the largest candidate rank so that validation "
                "entries can be withheld while retaining enough observed features."
            )

        rng = np.random.default_rng(self.random_state)
        fold_masks = []
        withheld_counts = []
        if self.validation == "entrywise":
            for (_, test_index), eligible in zip(splits, fold_active_indices):
                requested = max(
                    1,
                    int(round(float(self.validation_fraction) * eligible.size)),
                )
                n_withheld = min(requested, eligible.size - max_components)
                if n_withheld < 1:
                    raise ValueError(
                        "Entrywise validation could not withhold any eligible "
                        "features in at least one fold."
                    )
                fold_masks.append(
                    self._make_entrywise_mask(
                        n_rows=len(test_index),
                        n_features=n_features,
                        eligible_features=eligible,
                        n_withheld=n_withheld,
                        rng=rng,
                    )
                )
                withheld_counts.append(n_withheld)
        else:
            fold_masks = [None] * len(splits)
            withheld_counts = [None] * len(splits)

        records = []
        base_seed = None if self.random_state is None else int(self.random_state)

        for m_value in m_grid:
            for n_components in component_grid:
                fold_deviances = []
                fold_entry_counts = []

                for fold_number, ((train_index, test_index), withheld_mask) in enumerate(
                    zip(splits, fold_masks), start=1
                ):
                    seed = None if base_seed is None else base_seed + fold_number
                    model = self._make_estimator(
                        n_components=n_components,
                        m=m_value,
                        verbose=False,
                        seed=seed,
                    )
                    model.fit(X[train_index])
                    X_test = X[test_index]

                    if self.validation == "entrywise":
                        observed_mask = ~withheld_mask
                        scores = model.transform_partial(
                            X_test,
                            observed_mask=observed_mask,
                            ridge=self.score_ridge,
                            method=self.score_method,
                            max_iter=self.score_max_iter,
                            tol=self.score_tol,
                        )
                        probabilities = model.inverse_transform(scores)
                        deviance = _bernoulli_deviance_from_probabilities(
                            X_test[withheld_mask],
                            probabilities[withheld_mask],
                        )
                        entry_count = int(np.sum(withheld_mask))
                    else:
                        probabilities = model.predict_proba(X_test)
                        deviance = _bernoulli_deviance_from_probabilities(
                            X_test, probabilities
                        )
                        entry_count = int(X_test.size)

                    average_deviance = deviance / entry_count
                    fold_deviances.append(float(average_deviance))
                    fold_entry_counts.append(entry_count)

                    if self.verbose:
                        print(
                            f"m={m_value:g}, components={n_components}, "
                            f"fold={fold_number}, average_validation_deviance="
                            f"{average_deviance:.8f}"
                        )

                mean_deviance = float(np.mean(fold_deviances))
                std_deviance = (
                    float(np.std(fold_deviances, ddof=1))
                    if len(fold_deviances) > 1
                    else 0.0
                )
                records.append(
                    {
                        "m": m_value,
                        "n_components": n_components,
                        "mean_validation_deviance": mean_deviance,
                        "std_validation_deviance": std_deviance,
                        "fold_validation_deviances": fold_deviances,
                        "fold_validation_entry_counts": fold_entry_counts,
                        # Compatibility aliases from versions <= 0.3.x.
                        "mean_deviance": mean_deviance,
                        "std_deviance": std_deviance,
                        "fold_deviances": fold_deviances,
                    }
                )

        best_record = min(
            records,
            key=lambda item: (
                item["mean_validation_deviance"],
                item["n_components"],
                item["m"],
            ),
        )
        self.cv_results_ = records
        self.best_n_components_ = best_record["n_components"]
        self.best_m_ = best_record["m"]
        self.best_score_ = best_record["mean_validation_deviance"]

        self.best_estimator_ = self._make_estimator(
            n_components=self.best_n_components_,
            m=self.best_m_,
            verbose=self.verbose,
            seed=base_seed,
        )
        self.best_estimator_.fit(X)

        self.component_grid_ = component_grid
        self.m_grid_ = m_grid
        self.validation_ = self.validation
        self.n_withheld_features_per_fold_ = withheld_counts
        self.n_features_in_ = n_features
        self.is_fitted_ = True
        return self

    def transform(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.transform(X)

    def transform_partial(
        self,
        X,
        observed_mask,
        ridge=None,
        method=None,
        max_iter=None,
        tol=None,
    ):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.transform_partial(
            X,
            observed_mask,
            ridge=self.score_ridge if ridge is None else ridge,
            method=self.score_method if method is None else method,
            max_iter=self.score_max_iter if max_iter is None else max_iter,
            tol=self.score_tol if tol is None else tol,
        )

    def fit_transform(self, X, y=None):
        return self.fit(X, y=y).transform(X)

    def inverse_transform(self, X_transformed):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.inverse_transform(X_transformed)

    def fitted_natural_params(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.fitted_natural_params(X)

    def predict_proba(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.predict_proba(X)

    def reconstruct(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.reconstruct(X)

    def reconstruction_error(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.reconstruction_error(X)

    def score_samples(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.score_samples(X)

    def score(self, X, y=None):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.score(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.get_feature_names_out(input_features)
