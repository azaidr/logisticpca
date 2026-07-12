# Methodological notes

## Projection model

For a binary matrix `X`, define `Q = 2X - 1` and the finite saturated-natural-parameter approximation `Eta = mQ`. The fitted natural parameter matrix is

```text
Theta = 1 mu' + (Eta - 1 mu') U U'
```

where `U` has orthonormal columns. Unlike a free-score factorization, row scores are induced by the projection:

```text
scores = (Eta - 1 mu') U
```

For complete new rows, the same projection is available directly.

## MM update

At each iteration, the Bernoulli loss is majorized with the global one-quarter curvature bound. The working response is

```text
Z = Theta + 4(X - sigmoid(Theta)).
```

Given the current projection, the main effects are updated in closed form. The loading basis is then obtained from the leading eigenvectors of the symmetric Gram matrix associated with the majorized objective.

The implementation evaluates the actual Bernoulli deviance after each candidate update. A candidate that increases deviance beyond numerical tolerance is rejected.

## Convergence

The convergence statistic is the decrease in average Bernoulli deviance per matrix entry. This avoids making the effective tolerance depend on the number of rows or columns.

A monotone deviance trajectory is an algorithmic property of the accepted MM updates. It should not by itself be interpreted as proof that the optimum has been reached. Inspect `converged_`, `termination_reason_`, `n_iter_`, and the final changes in `loss_history_`.

## Constant columns

A Bernoulli intercept for an all-zero or all-one feature has no finite unpenalized maximum-likelihood estimate. The implementation removes constant training columns from the loading subspace and represents them with finite intercepts determined by `m` when main effects are enabled.

## Partial rows and entrywise validation

A complete projection score cannot be computed when some entries are absent. The default partial-row method estimates the score by ridge-penalized Bernoulli likelihood using observed entries only. The least-squares alternative projects finite saturated parameters using only observed entries.

The default cross-validation procedure combines row holdout and entry masking. It evaluates prediction of withheld entries in unseen rows. It is not identical to classical Wold-style elementwise cross-validation performed within the same training matrix, and it should be described according to this estimand.

## Computational limitations

The estimator is dense. It forms feature-by-feature matrices and uses a full symmetric eigendecomposition. Users should remove unsupported features and consider dimensional screening before fitting very wide binary matrices.
