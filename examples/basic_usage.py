"""Minimal Logistic PCA and cross-validation example."""

import numpy as np
from scipy.special import expit

from logisticpca import CVLogisticPCA, LogisticPCA


rng = np.random.default_rng(42)
n_samples = 300
n_features = 30
true_rank = 3

latent_scores = rng.normal(size=(n_samples, true_rank))
loadings = rng.normal(scale=0.5, size=(n_features, true_rank))
intercepts = rng.normal(loc=-1.2, scale=0.3, size=n_features)
probabilities = expit(intercepts + latent_scores @ loadings.T)
X = rng.binomial(1, probabilities)

model = LogisticPCA(n_components=3, m=4.0, random_state=42)
scores = model.fit_transform(X)
reconstructed_probabilities = model.predict_proba(X)

print("scores:", scores.shape)
print("probabilities:", reconstructed_probabilities.shape)
print("converged:", model.converged_)
print("termination:", model.termination_reason_)

selector = CVLogisticPCA(
    component_grid=[1, 2, 3, 4],
    m_grid=[2.0, 4.0, 6.0],
    cv=3,
    validation="entrywise",
    random_state=42,
)
selector.fit(X)

print("selected components:", selector.best_n_components_)
print("selected m:", selector.best_m_)
