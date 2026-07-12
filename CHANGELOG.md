# Changelog

## 0.4.0 - 2026-07-12

### Methodological correction

- Replaced the free-score iterated logistic SVD previously exposed as `LogisticPCA` with the projection formulation of Landgraf and Lee (2020).
- Added the finite saturated-natural-parameter constant `m` and required a positive finite value.
- Made complete-row projection closed form, so `fit_transform(X)` and `fit(X).transform(X)` are identical.

### Estimation and diagnostics

- Replaced total-deviance absolute convergence with average deviance per matrix entry.
- Added monotonic-candidate rejection and `termination_reason_`.
- Added explicit handling of all-zero and all-one columns as finite intercept-only features.
- Added `fitted_natural_params()`, `average_deviance_`, `active_reconstruction_deviance_`, and `deviance_explained_`.
- Documented that `deviance_explained_` excludes constant features.

### Validation

- Reworked `CVLogisticPCA` to support entrywise validation without allowing a withheld entry to inform its own predicted score.
- Added Bernoulli-likelihood and least-squares partial-score estimation.
- Added optional joint selection of `n_components` and `m` through `m_grid`.
- Retained complete-row reconstruction validation as an explicitly named alternative.
- Added fold-specific rank validation for rare features that become constant in a training fold.

### Compatibility and packaging

- Removed the scikit-learn validation keyword whose name changed across releases.
- Added modern `pyproject.toml` packaging and a `src/` layout.
- Added tests, GitHub Actions workflows, citation metadata, migration documentation, and release documentation.
- Corrected `prob_pca()` so returned posterior latent means correspond to the final fitted EM parameters.

### Breaking changes

- Scores, loadings, probabilities, deviance trajectories, and selected ranks can differ from versions 0.3.x.
- `m=0` is invalid; automatic Newton estimation of `m` is not supported.
- `transform_max_iter` and `transform_tol` are deprecated and ignored.
- Python 3.9 or newer is required.

## 0.3.5

- Historical release using the earlier free-score logistic SVD implementation.
- Retained through its Git tag and archived release for reproducibility.
