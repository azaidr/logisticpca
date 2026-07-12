"""Public API for logisticpca."""

from .logistic_pca import CVLogisticPCA, LogisticPCA
from .ppca import prob_pca

__version__ = "0.4.0"

__all__ = ["LogisticPCA", "CVLogisticPCA", "prob_pca"]
