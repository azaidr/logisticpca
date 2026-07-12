import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone

from logisticpca import CVLogisticPCA, LogisticPCA, __version__


def make_binary(seed=123, n=140, d=18, k=3):
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(n, k))
    loadings = rng.normal(scale=0.55, size=(d, k))
    intercepts = rng.normal(loc=-1.0, scale=0.35, size=d)
    probabilities = expit(intercepts + scores @ loadings.T)
    X = rng.binomial(1, probabilities).astype(float)
    X[0, :] = 0.0
    X[1, :] = 1.0
    return X


def penalized_nll(model, x, observed, score, ridge):
    theta = model.mu_[observed] + model.U_[observed] @ score
    return float(
        np.sum(np.logaddexp(0.0, theta) - x[observed] * theta)
        + 0.5 * ridge * np.dot(score, score)
    )


def test_version():
    assert __version__ == "0.4.0"


def test_fixed_m_fit_is_monotone_and_consistent():
    X = make_binary()
    model = LogisticPCA(n_components=3, m=4.0, max_iter=400, tol=1e-6)
    fitted_scores = model.fit_transform(X)

    assert np.all(np.diff(model.loss_history_) <= 1e-12)
    np.testing.assert_allclose(fitted_scores, model.transform(X), atol=1e-12)
    np.testing.assert_allclose(model.U_.T @ model.U_, np.eye(3), atol=1e-10)
    assert np.all(np.isfinite(model.Theta_))
    assert model.n_iter_ <= model.max_iter
    assert model.termination_reason_ in {
        "tolerance",
        "max_iter",
        "nonmonotone_step",
    }
    assert model.deviance_explained_scope_ == "nonconstant_features"


def test_constant_columns_are_finite_intercept_only_features():
    X = make_binary(d=10)
    X = np.column_stack([np.zeros(X.shape[0]), X, np.ones(X.shape[0])])
    model = LogisticPCA(n_components=3, m=4.0).fit(X)

    np.testing.assert_array_equal(model.constant_features_, np.array([0, 11]))
    np.testing.assert_allclose(model.U_[model.constant_features_], 0.0)
    np.testing.assert_allclose(model.mu_[model.constant_features_], [-4.0, 4.0])
    assert np.all(np.isfinite(model.predict_proba(X)))


def test_all_constant_matrix_is_rejected():
    with pytest.raises(ValueError, match="All columns are constant"):
        LogisticPCA(n_components=1).fit(np.zeros((20, 4)))


def test_nonpositive_or_nonfinite_m_is_rejected():
    X = make_binary()
    for invalid in [0, -1, np.inf, np.nan, True]:
        with pytest.raises((TypeError, ValueError)):
            LogisticPCA(n_components=2, m=invalid).fit(X)


def test_full_rank_projection_matches_saturated_probabilities():
    rng = np.random.default_rng(8)
    X = rng.integers(0, 2, size=(80, 6)).astype(float)
    X[0, :] = 0
    X[1, :] = 1
    m = 3.5
    model = LogisticPCA(n_components=6, m=m, max_iter=20).fit(X)
    expected = expit(m * (2.0 * X - 1.0))
    np.testing.assert_allclose(model.predict_proba(X), expected, atol=1e-10)


def test_partial_projection_ignores_unobserved_values_and_accepts_nan():
    X = make_binary(n=150, d=16)
    model = LogisticPCA(n_components=3, m=4.0).fit(X[:110])
    test = X[110:].copy()
    observed = np.ones_like(test, dtype=bool)
    observed[:, :4] = False

    changed = test.copy()
    changed[:, :4] = 1.0 - changed[:, :4]
    missing = test.copy()
    missing[:, :4] = np.nan

    for method in ["least_squares", "bernoulli"]:
        original_scores = model.transform_partial(test, observed, method=method)
        changed_scores = model.transform_partial(changed, observed, method=method)
        missing_scores = model.transform_partial(missing, observed, method=method)
        np.testing.assert_allclose(original_scores, changed_scores, atol=1e-11)
        np.testing.assert_allclose(original_scores, missing_scores, atol=1e-11)


def test_bernoulli_partial_scores_improve_bernoulli_objective():
    X = make_binary(n=120, d=14)
    model = LogisticPCA(n_components=3, m=4.0).fit(X[:90])
    row = X[90:91]
    observed = np.ones_like(row, dtype=bool)
    observed[:, :5] = False
    ridge = 1e-5

    least_squares = model.transform_partial(
        row, observed, ridge=ridge, method="least_squares"
    )[0]
    bernoulli = model.transform_partial(
        row, observed, ridge=ridge, method="bernoulli"
    )[0]

    ls_objective = penalized_nll(model, row[0], observed[0], least_squares, ridge)
    bernoulli_objective = penalized_nll(
        model, row[0], observed[0], bernoulli, ridge
    )
    assert bernoulli_objective <= ls_objective + 1e-10


def test_entrywise_cv_jointly_selects_k_and_m_without_entry_leakage():
    X = make_binary(n=90, d=12)
    selector = CVLogisticPCA(
        component_grid=[1, 2],
        m_grid=[2.0, 4.0],
        cv=3,
        validation="entrywise",
        validation_fraction=0.25,
        score_method="bernoulli",
        random_state=42,
        max_iter=100,
    ).fit(X)

    assert selector.best_n_components_ in {1, 2}
    assert selector.best_m_ in {2.0, 4.0}
    assert selector.validation_ == "entrywise"
    assert len(selector.cv_results_) == 4
    assert all(count >= 1 for count in selector.n_withheld_features_per_fold_)
    for record in selector.cv_results_:
        assert np.isfinite(record["mean_validation_deviance"])
        assert record["mean_validation_deviance"] == record["mean_deviance"]


def test_cv_detects_rank_that_fails_in_a_training_fold():
    X = np.zeros((12, 2), dtype=float)
    X[:6, 0] = 1.0
    X[0, 1] = 1.0
    with pytest.raises(ValueError, match="cannot be fitted"):
        CVLogisticPCA(
            component_grid=[2],
            cv=3,
            validation="row_reconstruction",
            random_state=1,
        ).fit(X)


def test_row_reconstruction_cv_is_explicitly_available():
    X = make_binary(n=80, d=10)
    selector = CVLogisticPCA(
        component_grid=[1, 2],
        cv=3,
        validation="row_reconstruction",
        random_state=7,
        max_iter=80,
    ).fit(X)
    assert selector.validation_ == "row_reconstruction"
    assert selector.n_withheld_features_per_fold_ == [None, None, None]


def test_sklearn_clone_feature_names_and_current_check_array_compatibility():
    estimator = LogisticPCA(n_components=2, m=4.0, random_state=1)
    cloned = clone(estimator)
    assert cloned.get_params() == estimator.get_params()
    cloned.fit(make_binary())
    np.testing.assert_array_equal(
        cloned.get_feature_names_out(),
        np.array(["logisticpca1", "logisticpca2"], dtype=object),
    )


def test_invalid_partial_score_arguments_are_rejected():
    X = make_binary(n=80, d=10)
    model = LogisticPCA(n_components=2).fit(X)
    observed = np.ones_like(X, dtype=bool)
    with pytest.raises(ValueError, match="method"):
        model.transform_partial(X, observed, method="invalid")
    with pytest.raises(ValueError, match="no observed entries"):
        observed[0, :] = False
        model.transform_partial(X, observed)
