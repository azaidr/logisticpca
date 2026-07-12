# Migration from 0.3.5 to 0.4.0

Version 0.4.0 changes the statistical estimator. It is not a maintenance-only update.

## Estimator identity

In 0.3.5, `LogisticPCA.fit()` repeatedly formed a logistic working response and applied a truncated singular value decomposition. The resulting row scores were freely estimated from the training matrix. That procedure is better described as logistic SVD.

In 0.4.0, `LogisticPCA` implements the Landgraf-Lee projection model:

```text
Theta = 1 mu' + (mQ - 1 mu') U U'
```

with `Q = 2X - 1` and orthonormal `U`.

## Expected numerical changes

Do not expect 0.4.0 to reproduce 0.3.5 scores, loadings, reconstruction probabilities, deviance values, or downstream model results. Refit and revalidate all analyses that move to 0.4.0.

For exact reproduction of an existing 0.3.5 analysis, install the archived version:

```bash
pip install logisticpca==0.3.5
```

## Constructor changes

Old usage:

```python
LogisticPCA(
    n_components=3,
    max_iter=100,
    tol=1e-5,
    transform_max_iter=100,
    transform_tol=1e-5,
)
```

New usage:

```python
LogisticPCA(
    n_components=3,
    m=4.0,
    max_iter=1000,
    tol=1e-5,
)
```

`transform_max_iter` and `transform_tol` are accepted temporarily for compatibility but ignored with a deprecation warning.

## Convergence

In 0.3.5, `tol` was compared with a total deviance sum. In 0.4.0, it is compared with the change in average deviance per matrix entry. `converged_` therefore has a different and more interpretable meaning.

Inspect:

```python
model.converged_
model.termination_reason_
model.n_iter_
model.loss_history_
```

## Transform behavior

In 0.3.5, `fit_transform(X)` returned fitted SVD scores while `transform(X)` ran a separate iterative fixed-loading procedure. They could disagree on the training matrix.

In 0.4.0:

```python
np.allclose(model.fit_transform(X), model.transform(X))
```

is true up to numerical precision.

## Constant features

Constant training columns are no longer allowed to drive intercept estimates toward infinity. They receive zero loadings and finite intercept-only predictions.

## Cross-validation

The old row-holdout procedure used every entry of a held-out row to compute the score used to reconstruct those same entries. Version 0.4.0 defaults to entrywise validation:

```python
CVLogisticPCA(
    component_grid=[1, 2, 3, 4, 5],
    m_grid=[2.0, 4.0, 6.0],
    validation="entrywise",
)
```

Use `validation="row_reconstruction"` only when complete-row reconstruction is the intended estimand.

## Recommended release practice

Keep the `v0.3.5` Git tag and its Zenodo record unchanged. Publish 0.4.0 as a new GitHub release, PyPI release, and Zenodo version. Do not overwrite or relabel the historical 0.3.5 archive.
