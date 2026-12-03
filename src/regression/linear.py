from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np

from .._serialization import load_model

_OBJ_NOISE = 1e-12
_MAX_HALVINGS = 100
_MAX_CHUNK_ROWS = 1024
_ADAM_BETA1 = 0.9
_ADAM_BETA2 = 0.999
_ADAM_EPS = 1e-8
_ADAM_STEP_SCALE_MIN = 1e-6


def _as_float_matrix(X):
    arr = np.asarray(X)
    return arr if arr.dtype in (np.float32, np.float64) else arr.astype(np.float64, copy=False)


def _regularization_terms(alpha, penalty, l1_ratio):
    if penalty is None:
        return 0.0, 0.0
    if penalty == "l2":
        return float(alpha), 0.0
    if penalty == "l1":
        return 0.0, float(alpha)
    return float(alpha) * (1.0 - float(l1_ratio)), float(alpha) * float(l1_ratio)


# Referensi: Daubechies, Defrise & De Mol (2004), Comm. Pure Appl. Math. 57(11), 1413-1457.
def _soft_threshold(values, threshold):
    if np.isscalar(threshold) and threshold == 0.0:
        return values.copy()
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0.0)


def _optimality_norm(grad, grad_b, coef, intercept, l1_coef):
    if l1_coef == 0.0:
        sub = grad
    else:
        sub = grad.copy()
        pos = coef > 0.0
        neg = coef < 0.0
        zero = ~(pos | neg)
        sub[pos] += l1_coef
        sub[neg] -= l1_coef
        gz = grad[zero]
        sub[zero] = np.sign(gz) * np.maximum(np.abs(gz) - l1_coef, 0.0)
    pg = max(float(np.max(np.abs(sub))), abs(float(grad_b)))
    scale = max(1.0, float(np.max(np.abs(coef))), abs(float(intercept)))
    return pg, scale


def _data_gradient(X, y, coef, intercept, chunk_rows):
    n, d = X.shape
    grad = np.zeros(d, dtype=np.float64)
    grad_b = 0.0
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        Xc = X[start:stop]
        res = Xc @ coef + intercept - y[start:stop]
        grad += Xc.T @ res
        grad_b += float(res.sum())
    return grad / n, grad_b / n


def _objective_value(X, y, coef, intercept, l2_coef, l1_coef, chunk_rows):
    n = X.shape[0]
    parts = []
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        res = X[start:stop] @ coef + intercept - y[start:stop]
        parts.append(float(np.dot(res, res)))
    data_loss = 0.5 * math.fsum(parts) / n
    penalty = 0.5 * l2_coef * float(np.dot(coef, coef))
    if l1_coef > 0.0:
        penalty += l1_coef * float(np.sum(np.abs(coef)))
    return float(data_loss + penalty)


def _proposal_acceptable(cand, coef, intercept, obj, noise):
    return math.isfinite(cand) and math.isfinite(intercept) and bool(np.isfinite(coef).all()) and cand <= obj + noise


class ScratchLinearRegression:
    def __init__(
        self,
        learning_rate=0.1,
        max_iter=2000,
        tol=1e-8,
        penalty=None,
        alpha=0.0,
        l1_ratio=0.5,
        optimizer="gd",
        batch_size=512,
        random_state=3070,
    ):
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.penalty = penalty
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.optimizer = optimizer
        self.batch_size = int(batch_size)
        self.random_state = random_state

    def fit(self, X, y):
        X = _as_float_matrix(X)
        y = np.asarray(y, dtype=np.float64)
        n_features = X.shape[1]
        l2_coef, l1_coef = _regularization_terms(self.alpha, self.penalty, self.l1_ratio)
        chunk_rows = max(1, min(self.batch_size, _MAX_CHUNK_ROWS))

        coef = np.zeros(n_features, dtype=np.float64)
        intercept = 0.0
        loss_curve = [_objective_value(X, y, coef, intercept, l2_coef, l1_coef, chunk_rows)]

        if self.optimizer == "gd":
            coef, intercept, n_iter, converged = self._fit_gd(X, y, coef, intercept, l2_coef, l1_coef, chunk_rows, loss_curve)
        else:
            coef, intercept, n_iter, converged = self._fit_adam(X, y, coef, intercept, l2_coef, l1_coef, chunk_rows, loss_curve)

        self.coef_ = np.ascontiguousarray(coef, dtype=np.float64)
        self.intercept_ = float(intercept)
        self.n_iter_ = int(n_iter)
        self.loss_curve_ = loss_curve
        self.converged_ = bool(converged)
        self.n_features_in_ = int(n_features)
        return self

    def _fit_gd(self, X, y, coef, intercept, l2_coef, l1_coef, chunk_rows, loss_curve):
        step = self.learning_rate
        obj = loss_curve[0]
        n_iter = 0
        converged = False
        for iteration in range(1, self.max_iter + 1):
            grad, grad_b = _data_gradient(X, y, coef, intercept, chunk_rows)
            if l2_coef != 0.0:
                grad += l2_coef * coef
            pg, scale = _optimality_norm(grad, grad_b, coef, intercept, l1_coef)
            if pg <= self.tol * scale:
                converged = True
                break

            w_new = _soft_threshold(coef - step * grad, step * l1_coef)
            b_new = intercept - step * grad_b
            cand = _objective_value(X, y, w_new, b_new, l2_coef, l1_coef, chunk_rows)
            noise = _OBJ_NOISE * max(1.0, abs(obj))
            halvings = 0
            while not _proposal_acceptable(cand, w_new, b_new, obj, noise) and halvings < _MAX_HALVINGS:
                halvings += 1
                step *= 0.5
                w_new = _soft_threshold(coef - step * grad, step * l1_coef)
                b_new = intercept - step * grad_b
                cand = _objective_value(X, y, w_new, b_new, l2_coef, l1_coef, chunk_rows)

            coef, intercept, obj = w_new, b_new, cand
            loss_curve.append(float(obj))
            n_iter = iteration
            if halvings == 0:
                step = min(step * 1.5, self.learning_rate)
        return coef, intercept, n_iter, converged

    # Referensi: Kingma & Ba (2015), Adam: A Method for Stochastic Optimization, ICLR 2015, arXiv:1412.6980.
    def _fit_adam(self, X, y, coef, intercept, l2_coef, l1_coef, chunk_rows, loss_curve):
        d = X.shape[1]
        m, v = np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64)
        m_b = v_b = 0.0
        step_scale = 1.0
        obj = loss_curve[0]
        n_iter = 0
        converged = False

        for iteration in range(1, self.max_iter + 1):
            grad, grad_b = _data_gradient(X, y, coef, intercept, chunk_rows)
            if l2_coef != 0.0:
                grad += l2_coef * coef
            pg, scale = _optimality_norm(grad, grad_b, coef, intercept, l1_coef)
            if pg <= self.tol * scale:
                converged = True
                break

            m = _ADAM_BETA1 * m + (1.0 - _ADAM_BETA1) * grad
            v = _ADAM_BETA2 * v + (1.0 - _ADAM_BETA2) * (grad * grad)
            m_b = _ADAM_BETA1 * m_b + (1.0 - _ADAM_BETA1) * grad_b
            v_b = _ADAM_BETA2 * v_b + (1.0 - _ADAM_BETA2) * grad_b * grad_b
            bc1, bc2 = 1.0 - _ADAM_BETA1 ** iteration, 1.0 - _ADAM_BETA2 ** iteration
            denom = np.sqrt(v / bc2) + _ADAM_EPS
            denom_b = math.sqrt(v_b / bc2) + _ADAM_EPS

            step = self.learning_rate * step_scale
            threshold = (step * l1_coef) / denom if l1_coef > 0.0 else 0.0
            w_adam = _soft_threshold(coef - step * ((m / bc1) / denom), threshold)
            b_adam = intercept - step * ((m_b / bc1) / denom_b)
            cand_adam = _objective_value(X, y, w_adam, b_adam, l2_coef, l1_coef, chunk_rows)
            noise = _OBJ_NOISE * max(1.0, abs(obj))

            if _proposal_acceptable(cand_adam, w_adam, b_adam, obj, noise):
                w_new, b_new, cand = w_adam, b_adam, cand_adam
                step_scale = min(1.0, step_scale + 0.05)
            else:
                gstep = self.learning_rate
                w_new = _soft_threshold(coef - gstep * grad, gstep * l1_coef)
                b_new = intercept - gstep * grad_b
                cand = _objective_value(X, y, w_new, b_new, l2_coef, l1_coef, chunk_rows)
                halvings = 0
                while not _proposal_acceptable(cand, w_new, b_new, obj, noise) and halvings < _MAX_HALVINGS:
                    halvings += 1
                    gstep *= 0.5
                    w_new = _soft_threshold(coef - gstep * grad, gstep * l1_coef)
                    b_new = intercept - gstep * grad_b
                    cand = _objective_value(X, y, w_new, b_new, l2_coef, l1_coef, chunk_rows)
                step_scale = max(step_scale * 0.5, _ADAM_STEP_SCALE_MIN)

            coef, intercept, obj = w_new, b_new, cand
            loss_curve.append(float(obj))
            n_iter = iteration
        return coef, intercept, n_iter, converged

    def predict(self, X):
        X = _as_float_matrix(X)
        chunk_rows = max(1, min(self.batch_size, _MAX_CHUNK_ROWS))
        out = np.empty(X.shape[0], dtype=np.float64)
        for start in range(0, X.shape[0], chunk_rows):
            stop = min(start + chunk_rows, X.shape[0])
            out[start:stop] = X[start:stop] @ self.coef_ + self.intercept_
        return out

    def save(self, path):
        with Path(path).open("wb") as dest:
            pickle.dump(self, dest, protocol=5)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as source:
            return load_model(source)
