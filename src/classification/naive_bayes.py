from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .._serialization import load_model

_LOG_2PI = float(np.log(2.0 * np.pi))
_MAX_VAR = 1e300
_MAX_QUAD = 1e300
_ABS_VAR_FLOOR = 1e-300


# Referensi: Manning, Raghavan & Schutze (2008), Introduction to Information Retrieval, Sec. 13.3.
class ScratchNaiveBayes:
    def __init__(
        self,
        kind: str = "gaussian",
        n_bins: int = 16,
        alpha: float = 1.0,
        var_smoothing: float = 1e-8,
        binning: str = "quantile",
        missing_indicator: bool = False,
    ) -> None:
        self.kind = kind
        self.n_bins = int(n_bins)
        self.alpha = float(alpha)
        self.var_smoothing = float(var_smoothing)
        self.binning = binning
        self.missing_indicator = bool(missing_indicator)

    def fit(self, X, y) -> "ScratchNaiveBayes":
        X = np.asarray(X, dtype=np.float64)
        y_int = np.asarray(y, dtype=np.int64)
        n_samples, n_features = X.shape
        self.n_features_in_ = n_features
        self.n_samples_fit_ = n_samples
        self._fitted_kind = self.kind
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.class_count_ = np.array(
            [float(np.count_nonzero(y_int == 0)), float(np.count_nonzero(y_int == 1))],
            dtype=np.float64,
        )
        self.class_prior_ = self.class_count_ / float(n_samples)

        if self.kind == "gaussian":
            self._fit_gaussian(X, y_int, self.var_smoothing)
        else:
            self._fit_histogram(X, y_int, self.n_bins, self.alpha, self.binning)

        if self.missing_indicator:
            self.missing_log_prob_, self.observed_log_prob_ = self._fit_missing_log_prob(X, y_int, self.alpha)
        else:
            self.missing_log_prob_ = None
            self.observed_log_prob_ = None
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        scores = self._log_joint_gaussian(X) if self._fitted_kind == "gaussian" else self._log_joint_histogram(X)
        return self._normalise_log_scores(scores)

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def _fit_gaussian(self, X: np.ndarray, y: np.ndarray, var_smoothing: float) -> None:
        _, n_features = X.shape
        observed = np.isfinite(X)
        global_mean = np.zeros(n_features, dtype=np.float64)
        global_var = np.zeros(n_features, dtype=np.float64)

        for f in range(n_features):
            col_obs = observed[:, f]
            if not np.any(col_obs):
                continue
            vals = X[col_obs, f]
            m, v = float(vals.mean()), float(vals.var())
            global_mean[f] = m if np.isfinite(m) else 0.0
            global_var[f] = min(v if (np.isfinite(v) and v >= 0.0) else _MAX_VAR, _MAX_VAR)

        epsilon = min(max(var_smoothing * float(global_var.max()), 0.0), _MAX_VAR)
        self.epsilon_ = epsilon
        floors = np.minimum(np.maximum(epsilon, _ABS_VAR_FLOOR * np.maximum(1.0, global_var)), _MAX_VAR)

        theta = np.empty((2, n_features), dtype=np.float64)
        var = np.empty((2, n_features), dtype=np.float64)
        for c in (0, 1):
            in_class = y == c
            for f in range(n_features):
                col_obs = observed[:, f] & in_class
                if np.any(col_obs):
                    vals = X[col_obs, f]
                    m, rv = float(vals.mean()), float(vals.var())
                else:
                    m, rv = float(global_mean[f]), float(global_var[f])
                theta[c, f] = m if np.isfinite(m) else 0.0
                rv = rv if (np.isfinite(rv) and rv >= 0.0) else _MAX_VAR
                var[c, f] = min(max(rv, 0.0) + float(floors[f]), _MAX_VAR)

        self.theta_ = theta
        self.var_ = var
        self._gaussian_log_norm = -0.5 * (_LOG_2PI + np.log(var))

    def _fit_histogram(self, X: np.ndarray, y: np.ndarray, n_bins: int, alpha: float, binning: str) -> None:
        n_features = X.shape[1]
        bin_categorical, bin_boundaries, bin_counts, bin_log_prob = [], [], [], []
        for f in range(n_features):
            col = X[:, f]
            observed = np.isfinite(col)
            categorical, boundaries = self._make_bin_spec(col[observed], n_bins, binning)
            n_eff = int(boundaries.size) if categorical else max(1, int(boundaries.size) - 1)
            width = n_eff + 1
            counts = np.zeros((2, width), dtype=np.float64)
            for c in (0, 1):
                col_obs = observed & (y == c)
                if np.any(col_obs):
                    indices = self._bin_indices(col[col_obs], boundaries, categorical)
                    counts[c] = np.bincount(indices, minlength=width).astype(np.float64)
            denom = counts.sum(axis=1) + alpha * float(width)
            with np.errstate(divide="ignore"):
                log_prob = np.log((counts + alpha) / denom[:, None])
            bin_categorical.append(categorical)
            bin_boundaries.append(boundaries)
            bin_counts.append(counts)
            bin_log_prob.append(log_prob)

        self.bin_categorical_ = bin_categorical
        self.bin_boundaries_ = bin_boundaries
        self.bin_counts_ = bin_counts
        self.bin_log_prob_ = bin_log_prob

    def _fit_missing_log_prob(self, X: np.ndarray, y: np.ndarray, alpha: float):
        _, n_features = X.shape
        missing = ~np.isfinite(X)
        has_miss = np.any(missing, axis=0)
        missing_log = np.empty((2, n_features), dtype=np.float64)
        observed_log = np.empty((2, n_features), dtype=np.float64)
        for c in (0, 1):
            in_class = y == c
            n_class = int(np.count_nonzero(in_class))
            denom = n_class + 2.0 * alpha
            for f in range(n_features):
                n_m = int(np.count_nonzero(missing[:, f] & in_class))
                with np.errstate(divide="ignore"):
                    missing_log[c, f] = np.log((n_m + alpha) / denom)
                    observed_log[c, f] = np.log((n_class - n_m + alpha) / denom) if has_miss[f] else 0.0
        return missing_log, observed_log

    @staticmethod
    def _make_bin_spec(values: np.ndarray, n_bins: int, binning: str):
        if values.size == 0:
            return True, np.empty(0, dtype=np.float64)
        unique_values = np.unique(values)
        if unique_values.size <= n_bins:
            return True, unique_values
        lower, upper = float(unique_values[0]), float(unique_values[-1])
        edges = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)) if binning == "quantile" else np.linspace(lower, upper, n_bins + 1)
        edges = np.asarray(edges, dtype=np.float64)
        edges = edges[np.isfinite(edges)]
        boundaries = np.unique(np.concatenate((np.array([lower, upper], dtype=np.float64), edges)))
        return False, np.asarray(boundaries, dtype=np.float64)

    @staticmethod
    def _bin_indices(values: np.ndarray, boundaries: np.ndarray, categorical: bool) -> np.ndarray:
        if categorical:
            n_cat = int(boundaries.size)
            if n_cat == 0:
                return np.zeros(values.size, dtype=np.int64)
            pos = np.searchsorted(boundaries, values, side="left")
            clipped = np.minimum(pos, n_cat - 1)
            matched = (pos < n_cat) & (boundaries[clipped] == values)
            return np.where(matched, clipped, n_cat).astype(np.int64)
        if boundaries.size >= 2:
            n_bins = int(boundaries.size) - 1
            interior = boundaries[1:-1]
            idx = np.searchsorted(interior, values, side="right").astype(np.int64, copy=False) if interior.size else np.zeros(values.size, dtype=np.int64)
            outside = (values < boundaries[0]) | (values > boundaries[-1])
            if np.any(outside):
                idx = idx.copy()
                idx[outside] = n_bins
            return idx
        return np.ones(values.size, dtype=np.int64)

    def _log_joint_gaussian(self, X: np.ndarray) -> np.ndarray:
        n_samples, n_features = X.shape
        scores = np.empty((n_samples, 2), dtype=np.float64)
        with np.errstate(divide="ignore"):
            log_prior = np.log(self.class_prior_)
        scores[:, 0], scores[:, 1] = log_prior[0], log_prior[1]

        for f in range(n_features):
            col = X[:, f]
            obs = np.isfinite(col)
            if np.any(obs):
                vals = col[obs]
                for c in (0, 1):
                    with np.errstate(over="ignore", invalid="ignore"):
                        diff = vals - self.theta_[c, f]
                        quad = diff * diff * (1.0 / self.var_[c, f])
                    quad = np.minimum(np.nan_to_num(quad, nan=_MAX_QUAD, posinf=_MAX_QUAD, neginf=0.0), _MAX_QUAD)
                    scores[obs, c] += self._gaussian_log_norm[c, f] - 0.5 * quad
                if self.observed_log_prob_ is not None:
                    scores[obs, 0] += self.observed_log_prob_[0, f]
                    scores[obs, 1] += self.observed_log_prob_[1, f]
            if self.missing_log_prob_ is not None:
                miss = ~obs
                if np.any(miss):
                    scores[miss, 0] += self.missing_log_prob_[0, f]
                    scores[miss, 1] += self.missing_log_prob_[1, f]
        return scores

    def _log_joint_histogram(self, X: np.ndarray) -> np.ndarray:
        n_samples, n_features = X.shape
        scores = np.empty((n_samples, 2), dtype=np.float64)
        with np.errstate(divide="ignore"):
            log_prior = np.log(self.class_prior_)
        scores[:, 0], scores[:, 1] = log_prior[0], log_prior[1]

        for f in range(n_features):
            col = X[:, f]
            obs = np.isfinite(col)
            if np.any(obs):
                idx = self._bin_indices(col[obs], self.bin_boundaries_[f], self.bin_categorical_[f])
                lp = self.bin_log_prob_[f]
                scores[obs, 0] += lp[0, idx]
                scores[obs, 1] += lp[1, idx]
                if self.observed_log_prob_ is not None:
                    scores[obs, 0] += self.observed_log_prob_[0, f]
                    scores[obs, 1] += self.observed_log_prob_[1, f]
            if self.missing_log_prob_ is not None:
                miss = ~obs
                if np.any(miss):
                    scores[miss, 0] += self.missing_log_prob_[0, f]
                    scores[miss, 1] += self.missing_log_prob_[1, f]
        return scores

    def _normalise_log_scores(self, scores: np.ndarray) -> np.ndarray:
        n_samples = scores.shape[0]
        proba = np.zeros((n_samples, 2), dtype=np.float64)
        if n_samples == 0:
            return proba
        row_max = np.max(scores, axis=1)
        finite = np.isfinite(row_max)
        if np.any(finite):
            shifted = scores[finite] - row_max[finite, None]
            with np.errstate(under="ignore"):
                vals = np.exp(shifted)
            vals /= vals.sum(axis=1, keepdims=True)
            proba[finite] = vals
        if not np.all(finite):
            priors = np.asarray(self.class_prior_, dtype=np.float64)
            total = float(priors.sum())
            proba[~finite] = priors / total if total > 0.0 else np.array([0.5, 0.5], dtype=np.float64)
        return proba

    def save(self, path):
        with Path(path).open("wb") as dest:
            pickle.dump(self, dest, protocol=5)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as source:
            return load_model(source)
