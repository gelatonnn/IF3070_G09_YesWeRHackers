from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from .._serialization import load_model


def _is_missing_scalar(value: Any) -> bool:
    if value is None or type(value).__name__ in ("NAType", "NaTType"):
        return True
    if isinstance(value, (float, np.floating)):
        return bool(math.isnan(float(value)))
    return bool(value != value)


def _as_2d_matrix(X: Any) -> np.ndarray:
    if isinstance(X, np.ndarray):
        return X
    if callable(getattr(X, "to_numpy", None)):
        return X.to_numpy()
    cand = np.asarray(X)
    return cand if cand.dtype.kind in "biuf" else np.asarray(X, dtype=object)


def _column_is_categorical_auto(col: np.ndarray) -> bool:
    kind = col.dtype.kind
    if kind in "biuf":
        return False
    if kind != "O":
        return True
    for value in col:
        if _is_missing_scalar(value):
            continue
        if isinstance(value, (str, bytes, bytearray)):
            return True
        try:
            float(value)
        except (TypeError, ValueError, OverflowError):
            return True
    return False


def _to_float_column(col: np.ndarray) -> np.ndarray:
    n = int(col.shape[0])
    try:
        return np.asarray(col, dtype=np.float64).reshape(n)
    except (TypeError, ValueError, OverflowError):
        return np.array([np.nan if _is_missing_scalar(v) else float(v) for v in col], dtype=np.float64)


def _fit_category_codes(col: np.ndarray, mapping: dict[Any, int]) -> np.ndarray:
    codes = np.full(int(col.shape[0]), -1, dtype=np.int64)
    for i, value in enumerate(col):
        if _is_missing_scalar(value):
            continue
        code = mapping.get(value)
        if code is None:
            code = len(mapping)
            mapping[value] = code
        codes[i] = code
    return codes


def _predict_category_codes(col: np.ndarray, mapping: dict[Any, int]) -> np.ndarray:
    codes = np.full(int(col.shape[0]), -1, dtype=np.int64)
    for i, value in enumerate(col):
        if not _is_missing_scalar(value):
            codes[i] = mapping.get(value, -2)
    return codes


# Referensi: Breiman, Friedman, Olshen & Stone (1984), Classification and Regression Trees.
class ScratchDecisionTreeClassifier:
    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | None = None,
        random_state: int | None = 3070,
        leaf_smoothing: float = 0.0,
        categorical_features: Any = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_impurity_decrease = float(min_impurity_decrease)
        self.max_features = max_features
        self.random_state = random_state
        self.leaf_smoothing = float(leaf_smoothing)
        self.categorical_features = categorical_features

    def _resolve_max_features(self, n_features: int) -> int | None:
        if self.max_features is None:
            return None
        if isinstance(self.max_features, (int, np.integer)):
            return int(self.max_features)
        return max(1, min(n_features, int(math.floor(float(self.max_features) * n_features))))

    def _resolve_categorical_features(self, raw: np.ndarray) -> np.ndarray:
        n_features = int(raw.shape[1])
        cat_mask = np.zeros(n_features, dtype=bool)
        if self.categorical_features is None:
            for j in range(n_features):
                cat_mask[j] = _column_is_categorical_auto(raw[:, j])
            return cat_mask
        arr = np.asarray(self.categorical_features)
        if arr.dtype.kind == "b":
            return arr.astype(bool, copy=True)
        cat_mask[arr.astype(np.int64)] = True
        return cat_mask

    @staticmethod
    def _gini(n0: int, n1: int) -> float:
        n = n0 + n1
        if n <= 0:
            return 0.0
        p0, p1 = n0 / n, n1 / n
        return float(1.0 - p0 * p0 - p1 * p1)

    def _leaf_probability(self, n0: int, n1: int) -> float:
        n = n0 + n1
        if n <= 0:
            return 0.5
        a = float(self.leaf_smoothing)
        p = n1 / n if a == 0.0 else (n1 + a) / (n + 2.0 * a)
        return float(min(1.0, max(0.0, p)))

    def _make_leaf(self, n0: int, n1: int) -> list[Any]:
        return [0, self._leaf_probability(n0, n1), int(n0 + n1), int(n0), int(n1), self._gini(n0, n1)]

    def _choose_candidate(
        self,
        left_count: np.ndarray,
        left_positive: np.ndarray,
        right_count: np.ndarray,
        right_positive: np.ndarray,
        base_valid: np.ndarray,
        missing_count: int,
        missing_positive: int,
    ):
        candidates = np.flatnonzero(base_valid)
        if candidates.size == 0:
            return None

        lc, rc = left_count[candidates], right_count[candidates]
        lp, rp = left_positive[candidates], right_positive[candidates]
        lf, rf = lc.astype(np.float64), rc.astype(np.float64)
        pl, pr = lp.astype(np.float64), rp.astype(np.float64)
        nl, nr = lf - pl, rf - pr

        if missing_count > 0:
            m, mp = float(missing_count), float(missing_positive)
            mn = m - mp
            score_left = 2.0 * ((pl + mp) * (nl + mn) / (lf + m) + pr * nr / rf)
            score_right = 2.0 * (pl * nl / lf + (pr + mp) * (nr + mn) / (rf + m))
            valid_left = (lc + missing_count >= self.min_samples_leaf) & (rc >= self.min_samples_leaf)
            valid_right = (lc >= self.min_samples_leaf) & (rc + missing_count >= self.min_samples_leaf)
        else:
            score = 2.0 * (pl * nl / lf + pr * nr / rf)
            score_left = score_right = score
            valid_left = valid_right = (lc >= self.min_samples_leaf) & (rc >= self.min_samples_leaf)

        score_left = np.where(valid_left, score_left, np.inf)
        score_right = np.where(valid_right, score_right, np.inf)
        combined = np.minimum(score_left, score_right)
        best_local = int(np.argmin(combined))
        child_impurity = float(combined[best_local])
        if not math.isfinite(child_impurity):
            return None

        best_pos = int(candidates[best_local])
        direction = bool(score_left[best_local] <= score_right[best_local]) if missing_count > 0 else None
        return best_pos, child_impurity, direction, int(lc[best_local]), int(rc[best_local])

    def _best_numeric_split(self, feature: int, node_indices: np.ndarray, n0: int, n1: int, sorted_subset: np.ndarray):
        n_known = int(sorted_subset.size)
        if n_known < 2:
            return None
        values = self._num[sorted_subset, feature]
        labels = self._y[sorted_subset]
        positive = int(np.sum(labels, dtype=np.int64))
        missing_count = int(node_indices.size) - n_known
        missing_positive = int(n1) - positive

        cum = np.cumsum(labels, dtype=np.int64)
        left_count = np.arange(1, n_known, dtype=np.int64)
        right_count = n_known - left_count
        left_pos = cum[:-1]
        right_pos = positive - left_pos

        chosen = self._choose_candidate(
            left_count, left_pos, right_count, right_pos,
            values[1:] > values[:-1], missing_count, missing_positive,
        )
        if chosen is None:
            return None
        best_pos, child_imp, learned_dir, left_n, right_n = chosen
        missing_go_left = bool(left_n >= right_n) if learned_dir is None else learned_dir

        lv, rv = float(values[best_pos]), float(values[best_pos + 1])
        threshold = 0.5 * lv + 0.5 * rv
        if not (lv < threshold < rv):
            threshold = lv

        n = int(node_indices.size)
        parent_imp = 2.0 * float(n0) * float(n1) / float(n)
        gain = (parent_imp - child_imp) / float(n)
        if -1e-12 < gain < 0.0:
            gain = 0.0
        return (feature, 1, float(threshold), missing_go_left, float(gain))

    def _best_categorical_split(self, feature: int, node_indices: np.ndarray, n0: int, n1: int):
        if int(self._n_categories[feature]) <= 0:
            return None
        codes = self._codes[node_indices, feature]
        labels = self._y[node_indices]
        known = codes >= 0
        n_known = int(np.sum(known, dtype=np.int64))
        if n_known < 2:
            return None

        kc, kl = codes[known], labels[known]
        length = int(kc.max()) + 1
        cat_count = np.bincount(kc, minlength=length).astype(np.int64)
        cat_pos = np.bincount(kc[kl == 1], minlength=length).astype(np.int64)
        positive = int(np.sum(cat_pos, dtype=np.int64))
        missing_count = int(node_indices.size) - n_known
        missing_positive = int(n1) - positive

        left_count, right_count = cat_count, n_known - cat_count
        left_pos, right_pos = cat_pos, positive - cat_pos
        chosen = self._choose_candidate(
            left_count, left_pos, right_count, right_pos,
            (left_count > 0) & (right_count > 0), missing_count, missing_positive,
        )
        if chosen is None:
            return None
        best_cat, child_imp, learned_dir, left_n, right_n = chosen
        missing_go_left = bool(left_n >= right_n) if learned_dir is None else learned_dir

        n = int(node_indices.size)
        parent_imp = 2.0 * float(n0) * float(n1) / float(n)
        gain = (parent_imp - child_imp) / float(n)
        if -1e-12 < gain < 0.0:
            gain = 0.0
        return (feature, 2, best_cat, missing_go_left, float(gain))

    def _feature_subset(self) -> np.ndarray:
        n_f = int(self._n_features_in_)
        mf = self._max_features_resolved
        if mf is None or int(mf) >= n_f:
            return np.arange(n_f, dtype=np.int64)
        return np.sort(self._rng.permutation(n_f)[:int(mf)].astype(np.int64, copy=False))

    def _best_split(self, node_indices: np.ndarray, n0: int, n1: int, sorted_arrays):
        best = None
        for feature in self._feature_subset():
            f = int(feature)
            cand = self._best_categorical_split(f, node_indices, n0, n1) if self._is_categorical[f] else self._best_numeric_split(f, node_indices, n0, n1, sorted_arrays[f])
            if cand is not None and math.isfinite(cand[4]) and (best is None or cand[4] > best[4]):
                best = cand
        if best is None or best[4] < 0.0:
            return None
        if float(best[4]) * float(node_indices.size) / float(self._n_samples) < float(self.min_impurity_decrease):
            return None
        return best

    def fit(self, X: Any, y: Any) -> "ScratchDecisionTreeClassifier":
        raw = _as_2d_matrix(X)
        n_samples, n_features = int(raw.shape[0]), int(raw.shape[1])
        y_int = np.asarray(y).reshape(-1).astype(np.int8)

        n_pos = int(np.sum(y_int, dtype=np.int64))
        n_neg = n_samples - n_pos
        cat_mask = self._resolve_categorical_features(raw)

        num = np.full((n_samples, n_features), np.nan, dtype=np.float64)
        codes = np.full((n_samples, n_features), -1, dtype=np.int64)
        cat_maps: list[dict[Any, int] | None] = [None] * n_features
        n_categories = np.zeros(n_features, dtype=np.int64)
        for j in range(n_features):
            col = raw[:, j]
            if cat_mask[j]:
                mapping: dict[Any, int] = {}
                codes[:, j] = _fit_category_codes(col, mapping)
                cat_maps[j] = mapping
                n_categories[j] = len(mapping)
            else:
                num[:, j] = _to_float_column(col)

        sorted_indices: list[np.ndarray | None] = [None] * n_features
        numeric_features = [int(j) for j in np.flatnonzero(~cat_mask)]
        for j in numeric_features:
            col = num[:, j]
            known = np.flatnonzero(~np.isnan(col))
            sorted_indices[j] = known[np.argsort(col[known], kind="mergesort")]

        self._num, self._codes, self._y = num, codes, y_int
        self._cat_maps, self._is_categorical, self._n_categories = cat_maps, cat_mask, n_categories
        self._n_samples, self._n_features_in_ = n_samples, n_features
        self._max_features_resolved = self._resolve_max_features(n_features)
        self._rng = np.random.RandomState(None if self.random_state is None else int(self.random_state))
        self._importance = np.zeros(n_features, dtype=np.float64)
        self.n_features_in_ = n_features
        self.classes_ = np.array([0, 1], dtype=np.int64)

        holder: list[Any] = [None]
        max_depth = None if self.max_depth is None else int(self.max_depth)
        stack = [(holder, 0, np.arange(n_samples, dtype=np.int64), 0, n_neg, n_pos, sorted_indices)]
        while stack:
            parent, slot, indices, depth, node_n0, node_n1, sorted_arrays = stack.pop()
            n_node = int(indices.size)
            if (
                node_n0 == 0
                or node_n1 == 0
                or (max_depth is not None and depth >= max_depth)
                or n_node < self.min_samples_split
                or n_node < 2 * self.min_samples_leaf
            ):
                parent[slot] = self._make_leaf(node_n0, node_n1)
                continue

            split = self._best_split(indices, node_n0, node_n1, sorted_arrays)
            if split is None:
                parent[slot] = self._make_leaf(node_n0, node_n1)
                continue

            feature, kind, value, missing_go_left, gain = split
            if kind == 1:
                col = self._num[indices, feature]
                go_left = np.where(np.isnan(col), missing_go_left, col <= float(value))
            else:
                col = self._codes[indices, feature]
                go_left = col == int(value)
                if missing_go_left:
                    go_left |= col == -1

            left_idx, right_idx = indices[go_left], indices[~go_left]
            if left_idx.size == 0 or right_idx.size == 0:
                parent[slot] = self._make_leaf(node_n0, node_n1)
                continue

            left_n1 = int(np.sum(self._y[left_idx], dtype=np.int64))
            left_n0 = int(left_idx.size) - left_n1
            right_n1 = int(np.sum(self._y[right_idx], dtype=np.int64))
            right_n0 = int(right_idx.size) - right_n1

            node = [int(kind), int(feature), value, bool(missing_go_left), None, None, n_node, self._gini(node_n0, node_n1), float(gain)]
            parent[slot] = node
            self._importance[feature] += float(n_node) * float(gain) / float(n_samples)

            left_sorted: list[np.ndarray | None] = [None] * n_features
            right_sorted: list[np.ndarray | None] = [None] * n_features
            if numeric_features:
                left_member = np.zeros(n_samples, dtype=bool)
                left_member[left_idx] = True
                for nf in numeric_features:
                    order = sorted_arrays[nf]
                    in_left = left_member[order]
                    left_sorted[nf] = order[in_left]
                    right_sorted[nf] = order[~in_left]

            stack.append((node, 5, right_idx, depth + 1, right_n0, right_n1, right_sorted))
            stack.append((node, 4, left_idx, depth + 1, left_n0, left_n1, left_sorted))

        self.tree_ = holder[0]
        imp = np.maximum(self._importance, 0.0)
        total = float(np.sum(imp))
        self.feature_importances_ = imp / total if total > 0.0 and math.isfinite(total) else np.zeros(n_features, dtype=np.float64)

        for attr in ("_num", "_codes", "_y", "_n_categories", "_n_samples", "_max_features_resolved", "_rng", "_importance"):
            if hasattr(self, attr):
                delattr(self, attr)
        return self

    def _positive_probabilities(self, X: Any) -> np.ndarray:
        raw = _as_2d_matrix(X)
        n_samples = int(raw.shape[0])
        num = np.full((n_samples, self._n_features_in_), np.nan, dtype=np.float64)
        codes = np.full((n_samples, self._n_features_in_), -1, dtype=np.int64)
        for j in range(self._n_features_in_):
            if self._is_categorical[j]:
                codes[:, j] = _predict_category_codes(raw[:, j], self._cat_maps[j] or {})
            else:
                num[:, j] = _to_float_column(raw[:, j])

        probs = np.zeros(n_samples, dtype=np.float64)
        if n_samples == 0:
            return probs
        stack = [(self.tree_, np.arange(n_samples, dtype=np.int64))]
        while stack:
            node, rows = stack.pop()
            while node[0] != 0:
                f = node[1]
                if node[0] == 1:
                    col = num[rows, f]
                    go_left = np.where(np.isnan(col), node[3], col <= node[2])
                else:
                    ch = codes[rows, f]
                    go_left = ch == node[2]
                    if node[3]:
                        go_left |= ch == -1
                l_rows, r_rows = rows[go_left], rows[~go_left]
                if r_rows.size:
                    stack.append((node[5], r_rows))
                if l_rows.size == 0:
                    node = None
                    break
                rows, node = l_rows, node[4]
            if node is not None and node[0] == 0 and rows.size:
                probs[rows] = node[1]
        return probs

    def predict_proba(self, X: Any) -> np.ndarray:
        pos = self._positive_probabilities(X)
        return np.column_stack((1.0 - pos, pos))

    def predict(self, X: Any) -> np.ndarray:
        return (self._positive_probabilities(X) > 0.5).astype(np.int64)

    def save(self, path):
        with Path(path).open("wb") as dest:
            pickle.dump(self, dest, protocol=5)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as source:
            return load_model(source)
