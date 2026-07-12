# Contributing

## Development setup

```bash
git clone https://github.com/azaidr/logisticpca.git
cd logisticpca
python -m pip install -e ".[dev]"
pytest
```

## Pull requests

Changes to the Logistic PCA estimator should include tests for monotonic deviance, complete-row score consistency, constant-feature behavior, and finite outputs. Changes to entrywise validation should include a test showing that changing or replacing withheld values does not change the score inferred from observed entries.

Do not alter the estimator identity or convergence criterion without updating the README, changelog, migration documentation, and version number.

## Style

Use clear NumPy-style docstrings, descriptive variable names, and tests that exercise numerical behavior rather than only code paths.
