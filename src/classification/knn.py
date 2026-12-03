from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .._serialization import load_model

_EPS = float(np.finfo(np.float64).eps)
_CANCELLATION_TOL = 64.0 * _EPS
_FIT_CHUNK_BYTES = 8 * 1024 * 1024
_EUCLIDEAN_CHUNK_BYTES = 8 * 1024 * 1024
_TOLERANCE_CHUNK_BYTES = 4 * 1024 * 1024
_MANHATTAN_CHUNK_BYTES = 16 * 1024 * 1024
_MAX_TRAIN_CHUNK = 16384
_MAX_QUERY_SUBBATCH = 4096
_QUERY_BLOCK_BYTES = 8 * 1024 * 1024
_CANDIDATE_BUFFER_BYTES = 8 * 1024 * 1024
_FEATURE_BLOCK = 32
_DENSITY_QUERY_BLOCK = 64
_DENSITY_CANDIDATE_BUFFER_BYTES = 8 * 1024 * 1024


class ScratchKNNClassifier:
    def __init__(
        self,
        n_neighbors=15,
        weights="uniform",
        metric="euclidean",
        batch_size=32,
        distance_power=1.0,
        feature_weights=None,
    ):
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.metric = metric
        self.batch_size = int(batch_size)
        self.distance_power = float(distance_power)
        self.feature_weights = feature_weights

    def fit(self, X, y):
        X = np.array(X, dtype=np.float64, order="C", copy=True)
        y = np.asarray(y, dtype=np.int64).copy()
        n_samples, n_features = X.shape

        if self.feature_weights is None:
            w, w2 = None, None
        else:
            w = np.asarray(self.feature_weights, dtype=np.float64)
            w = w / float(w.max())
            w2 = w * w

        self._X = X
        self._y = y
        self._w = w
        self._w2 = w2
        self.n_features_in_ = n_features
        self.n_samples_fit_ = n_samples
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self._dist_tol = max(_CANCELLATION_TOL, 8.0 * n_features * _EPS)
        self._train_sq = self._compute_train_sq(X, w)
        return self

    @staticmethod
    def _compute_train_sq(X, w):
        n_samples = X.shape[0]
        if w is None:
            return np.einsum("ij,ij->i", X, X)
        rows = max(1, _FIT_CHUNK_BYTES // (8 * X.shape[1]))
        norms = np.empty(n_samples, dtype=np.float64)
        for start in range(0, n_samples, rows):
            stop = min(n_samples, start + rows)
            Xc = X[start:stop] * w
            norms[start:stop] = np.einsum("ij,ij->i", Xc, Xc)
        return norms

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_queries = X.shape[0]
        proba = np.empty((n_queries, 2), dtype=np.float64)
        if n_queries == 0:
            return proba

        k = int(self.n_neighbors)
        block = min(int(self.batch_size), _MAX_QUERY_SUBBATCH)
        block = min(block, max(1, _QUERY_BLOCK_BYTES // (16 * self.n_features_in_)))
        block = min(block, max(1, _CANDIDATE_BUFFER_BYTES // (16 * k)))
        for start in range(0, n_queries, block):
            stop = min(n_queries, start + block)
            proba[start:stop, 1] = self._predict_batch(
                X[start:stop], k, self.metric, self.weights, float(self.distance_power)
            )
        proba[:, 0] = 1.0 - proba[:, 1]
        return proba

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(np.int64)

    def _predict_batch(self, Q, k, metric, weights_mode, power):
        n_queries = Q.shape[0]
        n_train = self.n_samples_fit_
        buf_dist = np.full((n_queries, k), np.inf, dtype=np.float64)
        buf_idx = np.zeros((n_queries, k), dtype=np.int64)

        if metric == "euclidean":
            if self._w2 is None:
                q_scaled = Q
                q_sq = np.einsum("ij,ij->i", Q, Q)
            else:
                q_scaled = Q * self._w2
                q_sq = np.einsum("ij,ij->i", q_scaled, Q)
            rows = max(1, min(_MAX_TRAIN_CHUNK, _EUCLIDEAN_CHUNK_BYTES // (8 * n_queries)))
            for start in range(0, n_train, rows):
                stop = min(n_train, start + rows)
                distances = self._euclidean_chunk(q_scaled, self._X[start:stop], self._train_sq[start:stop], q_sq)
                sel_dist, sel_idx = self._select_chunk(distances, start, k)
                buf_dist, buf_idx = self._merge_candidates(buf_dist, buf_idx, sel_dist, sel_idx, k)
        else:
            rows = max(1, min(_MAX_TRAIN_CHUNK, _MANHATTAN_CHUNK_BYTES // (8 * n_queries * _FEATURE_BLOCK)))
            for start in range(0, n_train, rows):
                stop = min(n_train, start + rows)
                distances = self._manhattan_chunk(Q, self._X[start:stop])
                sel_dist, sel_idx = self._select_chunk(distances, start, k)
                buf_dist, buf_idx = self._merge_candidates(buf_dist, buf_idx, sel_dist, sel_idx, k)

        return self._vote_probabilities(buf_dist, buf_idx, weights_mode, power)

    def _euclidean_chunk(self, q_scaled, X_chunk, train_sq_chunk, q_sq):
        with np.errstate(over="ignore", invalid="ignore"):
            distances = q_scaled @ X_chunk.T
            distances *= -2.0
            distances += train_sq_chunk[None, :]
            distances += q_sq[:, None]
            np.maximum(distances, 0.0, out=distances)

            n_queries, n_chunk = distances.shape
            step = max(1, _TOLERANCE_CHUNK_BYTES // (8 * n_queries))
            for start in range(0, n_chunk, step):
                stop = min(n_chunk, start + step)
                block = distances[:, start:stop]
                scale = (train_sq_chunk[None, start:stop] + q_sq[:, None]) * self._dist_tol
                block[np.isfinite(scale) & (block <= scale)] = 0.0
            np.sqrt(distances, out=distances)
        return distances

    def _manhattan_chunk(self, Q, X_chunk):
        n_queries, n_chunk, n_features = Q.shape[0], X_chunk.shape[0], Q.shape[1]
        w = self._w
        distances = np.zeros((n_queries, n_chunk), dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            for start in range(0, n_features, _FEATURE_BLOCK):
                stop = min(n_features, start + _FEATURE_BLOCK)
                diff = Q[:, None, start:stop] - X_chunk[None, :, start:stop]
                np.abs(diff, out=diff)
                if w is not None:
                    diff *= w[start:stop]
                distances += diff.sum(axis=2)
                del diff
        return distances

    @staticmethod
    def _select_chunk(distances, offset, k):
        n_queries, n_chunk = distances.shape
        if n_chunk > k:
            part = np.argpartition(distances, k - 1, axis=1)
            kth = distances[np.arange(n_queries), part[:, k - 1]]
            less = distances < kth[:, None]
            need = k - less.sum(axis=1)
            tie = distances == kth[:, None]
            seen = np.cumsum(tie, axis=1, dtype=np.int32)
            mask = less | (tie & (seen <= need[:, None]))
            _, cols = np.nonzero(mask)
            cols = cols.reshape(n_queries, k)
            sel_dist = distances[np.arange(n_queries)[:, None], cols]
            sel_idx = cols.astype(np.int64) + offset
            return sel_dist, sel_idx

        m = n_chunk
        sel_dist = np.full((n_queries, k), np.inf, dtype=np.float64)
        sel_dist[:, :m] = distances
        sel_idx = np.zeros((n_queries, k), dtype=np.int64)
        sel_idx[:, :m] = np.arange(m, dtype=np.int64) + offset
        return sel_dist, sel_idx

    @staticmethod
    def _merge_candidates(buf_dist, buf_idx, sel_dist, sel_idx, k):
        all_dist = np.concatenate((buf_dist, sel_dist), axis=1)
        all_idx = np.concatenate((buf_idx, sel_idx), axis=1)
        order = np.argsort(all_dist, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(all_dist, order, axis=1), np.take_along_axis(all_idx, order, axis=1)

    def _vote_probabilities(self, dist, idx, weights_mode, power):
        valid = dist < np.inf
        labels = self._y[np.minimum(idx, self.n_samples_fit_ - 1)].astype(np.float64)

        if weights_mode == "uniform":
            weights = valid.astype(np.float64)
        else:
            exact = valid & (dist == 0.0)
            nonzero = valid & ~exact
            has_exact = exact.any(axis=1)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                dmin = np.min(np.where(nonzero, dist, np.inf), axis=1)
                powered = np.where(nonzero, dmin[:, None] / dist, 0.0) ** power
            weights = np.where(has_exact[:, None], exact.astype(np.float64), np.where(nonzero, powered, 0.0))

        return np.clip((weights * labels).sum(axis=1) / weights.sum(axis=1), 0.0, 1.0)

    def save(self, path):
        with Path(path).open("wb") as dest:
            pickle.dump(self, dest, protocol=5)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as source:
            return load_model(source)


class ExponentialKNNClassifier(ScratchKNNClassifier):
    def __init__(self, n_neighbors=151, metric="manhattan", temperature=1.0, batch_size=8):
        super().__init__(n_neighbors=n_neighbors, weights="distance", distance_power=1.0, metric=metric, batch_size=batch_size)
        self.temperature = float(temperature)

    def fit(self, X, y):
        super().fit(X, y)
        self.temperature_ = float(self.temperature)
        return self

    def _vote_probabilities(self, dist, idx, weights_mode, power):
        del weights_mode, power
        valid = dist < np.inf
        labels = self._y[np.minimum(idx, self.n_samples_fit_ - 1)].astype(np.float64)
        dmin = np.min(np.where(valid, dist, np.inf), axis=1)
        relative = np.where(valid, dist - dmin[:, None], 0.0)
        with np.errstate(over="ignore"):
            weights = np.where(valid, np.exp(-relative / self.temperature_), 0.0)
        return np.clip((weights * labels).sum(axis=1) / weights.sum(axis=1), 0.0, 1.0)


# Referensi: Conneau, Lample, Ranzato, Denoyer & Jegou (2018), Word Translation Without Parallel Data, ICLR 2018, arXiv:1710.04087.
class CSLSExponentialKNNClassifier(ExponentialKNNClassifier):
    def __init__(
        self,
        n_neighbors=1000,
        metric="manhattan",
        temperature=1.0,
        batch_size=8,
        density_neighbors=10,
        density_weight=0.5,
    ):
        super().__init__(n_neighbors=n_neighbors, metric=metric, temperature=temperature, batch_size=batch_size)
        self.density_neighbors = int(density_neighbors)
        self.density_weight = float(density_weight)

    def fit(self, X, y):
        super().fit(X, y)
        self.density_neighbors_ = int(self.density_neighbors)
        self.density_weight_ = float(self.density_weight)
        self.reference_density_ = self._reference_densities(self.density_neighbors_)
        return self

    def _reference_densities(self, density_neighbors):
        n_samples = self.n_samples_fit_
        k = density_neighbors + 1
        block = min(_DENSITY_QUERY_BLOCK, max(1, _DENSITY_CANDIDATE_BUFFER_BYTES // (16 * k)))
        densities = np.empty(n_samples, dtype=np.float64)
        for start in range(0, n_samples, block):
            stop = min(n_samples, start + block)
            dist, idx = self._search_training_rows(self._X[start:stop], k, self.metric, None)
            query_idx = np.arange(start, stop, dtype=np.int64)
            keep = idx != query_idx[:, None]
            take = keep & (np.cumsum(keep, axis=1, dtype=np.int64) <= density_neighbors)
            rows, cols = np.nonzero(take)
            selected = dist[rows, cols].reshape(stop - start, density_neighbors)
            densities[start:stop] = selected.sum(axis=1) / float(density_neighbors)
        return densities

    def _search_training_rows(self, Q, k, metric, adjustment):
        n_queries = Q.shape[0]
        n_train = self.n_samples_fit_
        buf_dist = np.full((n_queries, k), np.inf, dtype=np.float64)
        buf_idx = np.zeros((n_queries, k), dtype=np.int64)
        if n_queries == 0:
            return buf_dist, buf_idx

        if metric == "euclidean":
            if self._w2 is None:
                q_scaled = Q
                q_sq = np.einsum("ij,ij->i", Q, Q)
            else:
                q_scaled = Q * self._w2
                q_sq = np.einsum("ij,ij->i", q_scaled, Q)
            rows = max(1, min(_MAX_TRAIN_CHUNK, _EUCLIDEAN_CHUNK_BYTES // (8 * n_queries)))
            for start in range(0, n_train, rows):
                stop = min(n_train, start + rows)
                distances = self._euclidean_chunk(q_scaled, self._X[start:stop], self._train_sq[start:stop], q_sq)
                if adjustment is not None:
                    distances -= adjustment[start:stop]
                sel_dist, sel_idx = self._select_chunk(distances, start, k)
                buf_dist, buf_idx = self._merge_candidates(buf_dist, buf_idx, sel_dist, sel_idx, k)
        else:
            rows = max(1, min(_MAX_TRAIN_CHUNK, _MANHATTAN_CHUNK_BYTES // (8 * n_queries * _FEATURE_BLOCK)))
            for start in range(0, n_train, rows):
                stop = min(n_train, start + rows)
                distances = self._manhattan_chunk(Q, self._X[start:stop])
                if adjustment is not None:
                    distances -= adjustment[start:stop]
                sel_dist, sel_idx = self._select_chunk(distances, start, k)
                buf_dist, buf_idx = self._merge_candidates(buf_dist, buf_idx, sel_dist, sel_idx, k)
        return buf_dist, buf_idx

    def _predict_batch(self, Q, k, metric, weights_mode, power):
        if self.density_weight_ == 0.0:
            return super()._predict_batch(Q, k, metric, weights_mode, power)
        adjustment = self.density_weight_ * self.reference_density_
        dist, idx = self._search_training_rows(Q, k, metric, adjustment)
        return self._vote_probabilities(dist, idx, weights_mode, power)
