from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .._serialization import load_model


# Referensi: van de Wiel et al. (2016), Group-regularized ridge regression, arXiv:1411.3496.
class StructuredRegressor:
    def __init__(self, learning_rate=0.9, max_iter=60, tol=1e-9):
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, features, target, penalty):
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        penalty = np.asarray(penalty, dtype=float)

        n, columns = features.shape
        gradient_matrix = features.T @ features / n
        gradient_target = features.T @ target / n

        values, vectors = np.linalg.eigh(penalty)
        values = np.maximum(values, 0)
        transform = vectors / np.sqrt(1 + values)
        gram = transform.T @ gradient_matrix @ transform
        gram.flat[:: columns + 1] += values / (1 + values)
        rhs = transform.T @ gradient_target
        feature_mean = features.mean(0) @ transform
        target_mean = float(target.mean())

        weights = np.zeros(columns)
        intercept = 0.0
        for i in range(1, self.max_iter + 1):
            slope_gradient = gram @ weights + intercept * feature_mean - rhs
            intercept_gradient = feature_mean @ weights + intercept - target_mean
            weights -= self.learning_rate * slope_gradient
            intercept -= self.learning_rate * intercept_gradient
            if max(np.max(np.abs(slope_gradient)), abs(intercept_gradient)) < self.tol:
                break

        self.coef_ = transform @ weights
        self.intercept_ = float(intercept)
        self.n_iter_ = int(i)
        self.n_features_in_ = int(columns)
        return self

    def predict(self, features):
        return np.asarray(features, dtype=float) @ self.coef_ + self.intercept_

    def save(self, path):
        with Path(path).open("wb") as dest:
            pickle.dump(self, dest, protocol=5)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as source:
            return load_model(source)
