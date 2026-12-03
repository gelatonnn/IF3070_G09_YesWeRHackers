from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

from .._serialization import load_model

_ADAM_BETA1 = 0.9
_ADAM_BETA2 = 0.999
_ADAM_EPS = 1e-8


def _sigmoid(z, out):
    np.negative(z, out=out)
    np.logaddexp(0.0, out, out=out)
    np.negative(out, out=out)
    np.exp(out, out=out)
    return out


def _penalty_value(w, l2_coef, l1_coef):
    value = 0.5 * l2_coef * float(np.dot(w, w))
    if l1_coef:
        value += l1_coef * float(np.abs(w).sum())
    return value


def _smooth_loss_grad(X, y, w, b, l2_coef):
    n = X.shape[0]
    z = X @ w + b
    loss = float(np.mean(np.logaddexp(0.0, z) - y * z)) + 0.5 * l2_coef * float(np.dot(w, w))
    res = np.exp(-np.logaddexp(0.0, -z)) - y
    return loss, (X.T @ res) / n + l2_coef * w, float(res.mean())


# Referensi: Kingma & Ba (2015), Adam, ICLR 2015, arXiv:1412.6980; Daubechies, Defrise & De Mol (2004), Comm. Pure Appl. Math. 57(11), 1413-1457; Nocedal & Wright (2006), Ch. 3 & 6; Nesterov (1983), Soviet Math. Dokl. 27(2), 372-376.
class ScratchLogisticRegression:
    def __init__(
        self,
        learning_rate=0.05,
        max_iter=1500,
        tol=1e-7,
        grad_tol=None,
        penalty=None,
        alpha=0.0,
        l1_ratio=0.5,
        optimizer="adam",
        random_state=3070,
        record_path=False,
    ):
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.tol = 0.0 if tol is None else float(tol)
        self.grad_tol = None if grad_tol is None else float(grad_tol)
        self.penalty = penalty
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.optimizer = optimizer
        self.random_state = random_state
        self.record_path = bool(record_path)

    def _resolve_terms(self):
        alpha = 0.0 if self.penalty is None else float(self.alpha)
        ratio = 1.0 if self.penalty == "l1" else (0.0 if self.penalty == "l2" else float(self.l1_ratio))
        return float(self.learning_rate), int(self.max_iter), float(self.tol), self.optimizer, alpha * (1.0 - ratio), alpha * ratio

    @staticmethod
    def _soft_threshold(values, threshold, scratch, sign_buf):
        np.abs(values, out=scratch)
        np.subtract(scratch, threshold, out=scratch)
        np.maximum(scratch, 0.0, out=scratch)
        np.sign(values, out=sign_buf)
        np.multiply(scratch, sign_buf, out=values)
        return values

    def _fit_bfgs(self, X, y, l2_coef, max_iter, grad_tol):
        d = X.shape[1]
        theta = np.zeros(d + 1, dtype=np.float64)
        H = np.eye(d + 1, dtype=np.float64)

        def obj(th):
            loss, gw, gb = _smooth_loss_grad(X, y, th[:-1], th[-1], l2_coef)
            g = np.empty(d + 1, dtype=np.float64)
            g[:-1], g[-1] = gw, gb
            return loss, g

        t0 = time.perf_counter()
        loss, g = obj(theta)
        gn = float(np.max(np.abs(g)))
        losses, secs = [loss], [time.perf_counter() - t0]
        for _ in range(max_iter):
            if gn <= grad_tol:
                break
            p_dir = -(H @ g)
            slope = float(g @ p_dir)
            if not np.isfinite(slope) or slope >= 0.0:
                H = np.eye(d + 1, dtype=np.float64)
                p_dir, slope = -g, -float(g @ g)
            step = 1.0
            for _ in range(60):
                cand = theta + step * p_dir
                c_loss, c_g = obj(cand)
                if np.isfinite(c_loss) and c_loss <= loss + 1e-4 * step * slope:
                    break
                step *= 0.5
            s_vec, y_vec = cand - theta, c_g - g
            curv = float(s_vec @ y_vec)
            if curv > 1e-12 * max(float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec)), 1e-300):
                rk = 1.0 / curv
                Hy = H @ y_vec
                H = H - rk * (np.outer(Hy, s_vec) + np.outer(s_vec, Hy)) + (rk * rk * float(y_vec @ Hy) + rk) * np.outer(s_vec, s_vec)
                H = 0.5 * (H + H.T)
            theta, loss, g = cand, c_loss, c_g
            gn = float(np.max(np.abs(g)))
            losses.append(loss)
            secs.append(time.perf_counter() - t0)
        return theta[:-1].copy(), float(theta[-1]), losses, secs, gn

    def _fit_nesterov(self, X, y, l2_coef, max_iter, grad_tol):
        n, d = X.shape
        means = X.mean(axis=0)
        gram = np.empty((d + 1, d + 1), dtype=np.float64)
        gram[:-1, :-1] = (X.T @ X) / n
        gram[:-1, -1] = means
        gram[-1, :-1] = means
        gram[-1, -1] = 1.0
        lr = 1.0 / (0.25 * float(np.linalg.eigvalsh(gram)[-1]) + l2_coef)

        def obj(th):
            loss, gw, gb = _smooth_loss_grad(X, y, th[:-1], th[-1], l2_coef)
            g = np.empty(d + 1, dtype=np.float64)
            g[:-1], g[-1] = gw, gb
            return loss, g

        theta = np.zeros(d + 1, dtype=np.float64)
        look = theta.copy()
        acc = 1.0
        t0 = time.perf_counter()
        loss, g = obj(theta)
        gn = float(np.max(np.abs(g)))
        losses, secs = [loss], [time.perf_counter() - t0]
        for _ in range(max_iter):
            if gn <= grad_tol:
                break
            _, lg = obj(look)
            th_new = look - lr * lg
            acc_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * acc * acc))
            look = th_new + ((acc - 1.0) / acc_new) * (th_new - theta)
            loss, g = obj(th_new)
            gn = float(np.max(np.abs(g)))
            losses.append(loss)
            secs.append(time.perf_counter() - t0)
            theta, acc = th_new, acc_new
        return theta[:-1].copy(), float(theta[-1]), losses, secs, gn

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        lr, max_iter, tol, optimizer, l2_coef, l1_coef = self._resolve_terms()
        n, d = X.shape
        self.n_features_in_ = d
        self.classes_ = np.array([0, 1], dtype=np.int64)

        if optimizer in ("bfgs", "nesterov"):
            gtol = 1e-4 if self.grad_tol is None else self.grad_tol
            if optimizer == "bfgs":
                w, b, losses, secs, gn = self._fit_bfgs(X, y, l2_coef, max_iter, gtol)
            else:
                w, b, losses, secs, gn = self._fit_nesterov(X, y, l2_coef, max_iter, gtol)
            self.coef_, self.intercept_ = w, b
            self.loss_curve_, self.time_curve_, self.grad_norm_ = losses, secs, gn
            self.n_iter_ = len(losses) - 1
            return self

        z = np.empty(n, dtype=np.float64)
        p = np.empty(n, dtype=np.float64)
        buf = np.empty(n, dtype=np.float64)
        tmp = np.empty(n, dtype=np.float64)

        t0 = time.perf_counter()
        w = np.zeros(d, dtype=np.float64)
        b = 0.0
        np.dot(X, w, out=z)
        z += b
        _sigmoid(z, p)
        np.logaddexp(0.0, z, out=buf)
        np.multiply(y, z, out=tmp)
        buf -= tmp
        loss = float(buf.mean()) + _penalty_value(w, l2_coef, l1_coef)
        self.loss_curve_ = [loss]
        self.time_curve_ = [time.perf_counter() - t0]
        self.n_iter_ = 0
        if self.record_path:
            self.path_ = [(float(b), w.copy())]

        candidate = np.empty(d, dtype=np.float64)
        grad_w = np.empty(d, dtype=np.float64)
        tmp_w = np.empty(d, dtype=np.float64)
        m_w = np.zeros(d, dtype=np.float64)
        v_w = np.zeros(d, dtype=np.float64)
        denom = np.empty(d, dtype=np.float64) if optimizer == "adam" else None
        l1_thr = np.empty(d, dtype=np.float64) if (optimizer == "adam" and l1_coef) else None
        sign_buf = np.empty(d, dtype=np.float64) if l1_coef else None
        m_b = v_b = 0.0
        gn = np.inf

        for iteration in range(1, max_iter + 1):
            p -= y
            gb = float(p.mean())
            np.dot(p, X, out=grad_w)
            grad_w /= n
            if l2_coef:
                grad_w += l2_coef * w
            gn = float(max(np.max(np.abs(grad_w)) if d else 0.0, abs(gb)))
            if self.grad_tol is not None and gn <= self.grad_tol:
                break

            if optimizer == "adam":
                m_w *= _ADAM_BETA1
                m_w += (1.0 - _ADAM_BETA1) * grad_w
                np.multiply(grad_w, grad_w, out=tmp_w)
                tmp_w *= 1.0 - _ADAM_BETA2
                v_w *= _ADAM_BETA2
                v_w += tmp_w
                m_b = _ADAM_BETA1 * m_b + (1.0 - _ADAM_BETA1) * gb
                v_b = _ADAM_BETA2 * v_b + (1.0 - _ADAM_BETA2) * gb * gb
                corr2 = np.sqrt(1.0 - _ADAM_BETA2 ** iteration)
                scale = lr * corr2 / (1.0 - _ADAM_BETA1 ** iteration)
                np.sqrt(v_w, out=denom)
                denom += _ADAM_EPS * corr2
                np.divide(m_w, denom, out=candidate)
                candidate *= scale
                np.subtract(w, candidate, out=candidate)
                if l1_coef:
                    np.divide(lr * l1_coef * corr2, denom, out=l1_thr)
                    self._soft_threshold(candidate, l1_thr, tmp_w, sign_buf)
                b_candidate = b - scale * m_b / (np.sqrt(v_b) + _ADAM_EPS * corr2)
            else:
                np.multiply(grad_w, lr, out=candidate)
                np.subtract(w, candidate, out=candidate)
                if l1_coef:
                    self._soft_threshold(candidate, lr * l1_coef, tmp_w, sign_buf)
                b_candidate = b - lr * gb

            np.dot(X, candidate, out=z)
            z += b_candidate
            _sigmoid(z, p)
            np.logaddexp(0.0, z, out=buf)
            np.multiply(y, z, out=tmp)
            buf -= tmp
            loss = float(buf.mean()) + _penalty_value(candidate, l2_coef, l1_coef)

            np.subtract(candidate, w, out=tmp_w)
            np.abs(tmp_w, out=tmp_w)
            change = max(float(tmp_w.max()) if d else 0.0, abs(b_candidate - b))
            np.copyto(w, candidate)
            b = b_candidate
            self.loss_curve_.append(loss)
            self.time_curve_.append(time.perf_counter() - t0)
            if self.record_path:
                self.path_.append((b, w.copy()))
            self.n_iter_ = iteration
            if tol:
                reference = max(1.0, abs(b))
                if d:
                    np.abs(w, out=tmp_w)
                    reference = max(reference, float(tmp_w.max()))
                if change <= tol * reference:
                    break

        if self.grad_tol is not None:
            p -= y
            gb_f = float(p.mean())
            np.dot(p, X, out=grad_w)
            grad_w /= n
            if l2_coef:
                grad_w += l2_coef * w
            gn = float(max(np.max(np.abs(grad_w)) if d else 0.0, abs(gb_f)))

        self.coef_ = w
        self.intercept_ = float(b)
        self.grad_norm_ = gn
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        z = X @ self.coef_ + self.intercept_
        p = _sigmoid(z, np.empty_like(z))
        return np.column_stack((1.0 - p, p))

    def predict(self, X):
        return ((np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_) >= 0.0).astype(np.int64)

    def save(self, path):
        with Path(path).open("wb") as dest:
            pickle.dump(self, dest, protocol=5)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as source:
            return load_model(source)
