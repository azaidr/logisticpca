import numpy as np

from scipy.special import expit
from scipy.linalg import svd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_array, check_is_fitted


class LogisticPCA(BaseEstimator, TransformerMixin):
    """
    Logistic Principal Component Analysis for binary data.

    Logistic PCA estimates a low-rank representation of a binary matrix by
    minimizing Bernoulli deviance rather than squared reconstruction error.
    The optimization uses a Majorization-Minimization update based on the
    global upper bound of the Bernoulli log-likelihood curvature.

    Parameters
    ----------
    n_components : int, default=2
        Number of latent components.

    max_iter : int, default=100
        Maximum number of MM iterations used during fitting.

    tol : float, default=1e-5
        Absolute tolerance for convergence in Bernoulli deviance.

    transform_max_iter : int, default=100
        Maximum number of fixed-loading updates used by transform().

    transform_tol : float, default=1e-5
        Absolute tolerance for convergence of out-of-sample scores.

    verbose : bool, default=False
        If True, prints iteration-level deviance values.
    """

    def __init__(
        self,
        n_components=2,
        max_iter=100,
        tol=1e-5,
        transform_max_iter=100,
        transform_tol=1e-5,
        verbose=False,
    ):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.transform_max_iter = transform_max_iter
        self.transform_tol = transform_tol
        self.verbose = verbose

    def _validate_binary_input(self, X):
        X = check_array(
            X,
            dtype="numeric",
            accept_sparse=False,
            ensure_2d=True,
            force_all_finite=True,
        )

        if not np.array_equal(X, X.astype(bool)):
            raise ValueError("X must contain only binary values coded as 0 and 1.")

        return X.astype(float, copy=False)

    def _validate_parameters(self, n_samples, n_features):
        if not isinstance(self.n_components, int):
            raise TypeError("n_components must be an integer.")

        if self.n_components < 1:
            raise ValueError("n_components must be at least 1.")

        if self.n_components > min(n_samples, n_features):
            raise ValueError(
                "n_components must be less than or equal to min(n_samples, n_features)."
            )

        if not isinstance(self.max_iter, int):
            raise TypeError("max_iter must be an integer.")

        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1.")

        if self.tol < 0:
            raise ValueError("tol must be nonnegative.")

        if not isinstance(self.transform_max_iter, int):
            raise TypeError("transform_max_iter must be an integer.")

        if self.transform_max_iter < 1:
            raise ValueError("transform_max_iter must be at least 1.")

        if self.transform_tol < 0:
            raise ValueError("transform_tol must be nonnegative.")

    @staticmethod
    def _bernoulli_deviance(X, Theta):
        return float(2.0 * np.sum(np.logaddexp(0.0, Theta) - X * Theta))

    def fit(self, X, y=None):
        """
        Fit Logistic PCA to a binary matrix.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Binary input matrix.

        y : None
            Ignored. Present for scikit-learn compatibility.

        Returns
        -------
        self : LogisticPCA
            Fitted estimator.
        """
        X = self._validate_binary_input(X)
        n_samples, n_features = X.shape

        self._validate_parameters(n_samples, n_features)

        self.n_features_in_ = n_features
        self.n_samples_ = n_samples

        Theta = np.zeros((n_samples, n_features), dtype=float)
        self.loss_history_ = []

        previous_loss = np.inf

        for iteration in range(self.max_iter):
            P = expit(Theta)

            Z = Theta + 4.0 * (X - P)

            mu = np.mean(Z, axis=0)
            Z_centered = Z - mu

            U_full, S_full, Vt_full = svd(
                Z_centered,
                full_matrices=False,
                check_finite=False,
            )

            U_k = U_full[:, : self.n_components]
            S_k = S_full[: self.n_components]
            Vt_k = Vt_full[: self.n_components, :]

            scores = U_k * S_k
            Theta_candidate = mu + scores @ Vt_k

            loss = self._bernoulli_deviance(X, Theta_candidate)
            self.loss_history_.append(loss)

            if self.verbose:
                print(f"Iteration {iteration}: Deviance = {loss:.6f}")

            Theta = Theta_candidate

            if iteration > 0 and abs(previous_loss - loss) <= self.tol:
                break

            previous_loss = loss

        self.mu_ = mu
        self.components_ = Vt_k
        self.U_ = scores
        self.scores_ = scores
        self.Theta_ = Theta
        self.n_iter_ = len(self.loss_history_)
        self.converged_ = self.n_iter_ < self.max_iter
        self.reconstruction_deviance_ = self.loss_history_[-1]
        self.is_fitted_ = True

        return self

    def fit_transform(self, X, y=None):
        """
        Fit Logistic PCA and return the fitted latent scores.
        """
        return self.fit(X, y=y).scores_

    def transform(self, X):
        """
        Project observations into the fitted latent component space.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Binary input matrix.

        Returns
        -------
        scores : ndarray of shape (n_samples, n_components)
            Low-dimensional latent representation.
        """
        check_is_fitted(self, "is_fitted_")

        X = self._validate_binary_input(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but LogisticPCA was fitted with "
                f"{self.n_features_in_} features."
            )

        n_samples = X.shape[0]
        scores = np.zeros((n_samples, self.n_components), dtype=float)

        V = self.components_.T
        previous_scores = scores.copy()

        for _ in range(self.transform_max_iter):
            Theta = self.mu_ + scores @ V.T
            P = expit(Theta)

            Z = Theta + 4.0 * (X - P)
            scores = (Z - self.mu_) @ V

            if np.max(np.abs(scores - previous_scores)) <= self.transform_tol:
                break

            previous_scores = scores.copy()

        return scores

    def inverse_transform(self, X_transformed):
        """
        Map latent scores back to fitted Bernoulli probabilities.

        Parameters
        ----------
        X_transformed : array-like of shape (n_samples, n_components)
            Latent scores.

        Returns
        -------
        probabilities : ndarray of shape (n_samples, n_features)
            Reconstructed probabilities.
        """
        check_is_fitted(self, "is_fitted_")

        X_transformed = check_array(
            X_transformed,
            dtype="numeric",
            accept_sparse=False,
            ensure_2d=True,
            force_all_finite=True,
        )

        if X_transformed.shape[1] != self.n_components:
            raise ValueError(
                f"X_transformed has {X_transformed.shape[1]} components, but "
                f"LogisticPCA was fitted with {self.n_components} components."
            )

        Theta = self.mu_ + X_transformed @ self.components_
        return expit(Theta)

    def predict_proba(self, X):
        """
        Reconstruct Bernoulli probabilities for input observations.
        """
        scores = self.transform(X)
        return self.inverse_transform(scores)

    def reconstruct(self, X):
        """
        Alias for predict_proba().
        """
        return self.predict_proba(X)

    def score_samples(self, X):
        """
        Return sample-level Bernoulli log-likelihoods.
        """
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
        """
        Return mean sample-level Bernoulli log-likelihood.
        """
        return float(np.mean(self.score_samples(X)))

    def reconstruction_error(self, X):
        """
        Return root mean squared reconstruction error against observed binary values.
        """
        X = self._validate_binary_input(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but LogisticPCA was fitted with "
                f"{self.n_features_in_} features."
            )

        probabilities = self.predict_proba(X)

        return float(np.sqrt(np.mean((X - probabilities) ** 2)))


class CVLogisticPCA(BaseEstimator):
    """
    Cross-validated rank selection for Logistic PCA.

    Parameters
    ----------
    component_grid : iterable of int, optional
        Candidate numbers of components. If None, uses range(1, 6).

    cv : int, default=5
        Number of cross-validation folds.

    max_iter : int, default=100
        Maximum number of MM iterations for each LogisticPCA fit.

    tol : float, default=1e-5
        Convergence tolerance for LogisticPCA.

    transform_max_iter : int, default=100
        Maximum transform iterations for held-out folds.

    transform_tol : float, default=1e-5
        Transform convergence tolerance.

    random_state : int, optional
        Random seed for KFold splitting.

    verbose : bool, default=False
        If True, prints fold-level progress.
    """

    def __init__(
        self,
        component_grid=None,
        cv=5,
        max_iter=100,
        tol=1e-5,
        transform_max_iter=100,
        transform_tol=1e-5,
        random_state=None,
        verbose=False,
    ):
        self.component_grid = component_grid
        self.cv = cv
        self.max_iter = max_iter
        self.tol = tol
        self.transform_max_iter = transform_max_iter
        self.transform_tol = transform_tol
        self.random_state = random_state
        self.verbose = verbose

    def _validate_binary_input(self, X):
        X = check_array(
            X,
            dtype="numeric",
            accept_sparse=False,
            ensure_2d=True,
            force_all_finite=True,
        )

        if not np.array_equal(X, X.astype(bool)):
            raise ValueError("X must contain only binary values coded as 0 and 1.")

        return X.astype(float, copy=False)

    @staticmethod
    def _heldout_deviance(X, probabilities):
        probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)

        return float(
            -2.0
            * np.sum(
                X * np.log(probabilities)
                + (1.0 - X) * np.log(1.0 - probabilities)
            )
        )

    def fit(self, X, y=None):
        """
        Select the number of Logistic PCA components using cross-validated deviance.
        """
        X = self._validate_binary_input(X)
        n_samples, n_features = X.shape

        if not isinstance(self.cv, int):
            raise TypeError("cv must be an integer.")

        if self.cv < 2:
            raise ValueError("cv must be at least 2.")

        if self.cv > n_samples:
            raise ValueError("cv cannot exceed the number of samples.")

        if self.component_grid is None:
            component_grid = list(range(1, min(5, n_samples, n_features) + 1))
        else:
            component_grid = list(self.component_grid)

        if len(component_grid) == 0:
            raise ValueError("component_grid must contain at least one value.")

        for value in component_grid:
            if not isinstance(value, int):
                raise TypeError("All component_grid values must be integers.")

            if value < 1:
                raise ValueError("All component_grid values must be at least 1.")

            if value > min(n_samples, n_features):
                raise ValueError(
                    "All component_grid values must be less than or equal to "
                    "min(n_samples, n_features)."
                )

        splitter = KFold(
            n_splits=self.cv,
            shuffle=True,
            random_state=self.random_state,
        )

        records = []

        for n_components in component_grid:
            fold_deviances = []

            for fold_index, (train_index, test_index) in enumerate(splitter.split(X), start=1):
                model = LogisticPCA(
                    n_components=n_components,
                    max_iter=self.max_iter,
                    tol=self.tol,
                    transform_max_iter=self.transform_max_iter,
                    transform_tol=self.transform_tol,
                    verbose=False,
                )

                model.fit(X[train_index])
                probabilities = model.predict_proba(X[test_index])
                deviance = self._heldout_deviance(X[test_index], probabilities)
                fold_deviances.append(deviance)

                if self.verbose:
                    print(
                        f"components={n_components}, fold={fold_index}, "
                        f"heldout_deviance={deviance:.6f}"
                    )

            records.append(
                {
                    "n_components": n_components,
                    "mean_deviance": float(np.mean(fold_deviances)),
                    "std_deviance": float(np.std(fold_deviances, ddof=1))
                    if len(fold_deviances) > 1
                    else 0.0,
                    "fold_deviances": fold_deviances,
                }
            )

        self.cv_results_ = records
        self.best_n_components_ = min(records, key=lambda item: item["mean_deviance"])[
            "n_components"
        ]

        self.best_estimator_ = LogisticPCA(
            n_components=self.best_n_components_,
            max_iter=self.max_iter,
            tol=self.tol,
            transform_max_iter=self.transform_max_iter,
            transform_tol=self.transform_tol,
            verbose=self.verbose,
        )

        self.best_estimator_.fit(X)

        self.n_features_in_ = n_features
        self.is_fitted_ = True

        return self

    def transform(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.transform(X)

    def fit_transform(self, X, y=None):
        return self.fit(X, y=y).transform(X)

    def inverse_transform(self, X_transformed):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.inverse_transform(X_transformed)

    def predict_proba(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.predict_proba(X)

    def reconstruct(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.reconstruct(X)

    def score_samples(self, X):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.score_samples(X)

    def score(self, X, y=None):
        check_is_fitted(self, "is_fitted_")
        return self.best_estimator_.score(X)