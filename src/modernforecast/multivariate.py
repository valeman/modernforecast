"""Multivariate VAR, Hamilton Markov-Switching AR & Conjugate Bayesian DLM.

Pure-NumPy implementations covering:
- ``VARForecaster``: VAR(p) with AIC/BIC lag selection, companion-matrix stability,
  Granger causality F-test, Cholesky orthogonalized IRF & FEVD.
- ``MarkovSwitchingAR``: 2-regime Hamilton (1989) Filter, Kim Smoother & EM.
- ``BayesianDLM``: Conjugate Normal-Inverse-Gamma Dynamic Linear Model with
  variance discounting and exact Student-t predictive intervals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from modernforecast.causal import _norm_ppf


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _f_sf(x: float, df1: int, df2: int) -> float:
    """Exact survival function P(F_{df1, df2} >= x) via incomplete beta."""
    if x <= 0.0:
        return 1.0
    z = (df2) / (df2 + df1 * float(x))
    return float(min(max(_betainc(0.5 * df2, 0.5 * df1, z), 0.0), 1.0))


def _t_ppf(p: float, df: float) -> float:
    """Exact Student-t quantile via bisection on incomplete beta (accurate to 1e-10)."""
    if df > 1e5:
        return _norm_ppf(p)
    if p <= 0.5:
        return -_t_ppf(1.0 - p, df)
    lo, hi = 0.0, max(5.0, abs(_norm_ppf(p)) * 4.0)
    target = 2.0 * (1.0 - p)
    while _betainc(0.5 * df, 0.5, df / (df + hi * hi)) > target and hi < 1e6:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        sf2 = _betainc(0.5 * df, 0.5, df / (df + mid * mid))
        if sf2 > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

__all__ = [
    "BayesianDLM",
    "DLMForecastResult",
    "GrangerResult",
    "MarkovSwitchingAR",
    "MarkovSwitchingResult",
    "VARForecaster",
]


@dataclass(frozen=True)
class GrangerResult:
    """Pairwise Granger causality Wald/F-test result."""

    cause_idx: int
    effect_idx: int
    f_stat: float
    p_value: float
    df1: int
    df2: int
    granger_causes: bool


class VARForecaster:
    """Pure-NumPy Vector Autoregression VAR(p) with Granger, IRF & FEVD."""

    def __init__(self, p: int | None = None, max_p: int = 6, ridge_alpha: float = 1e-8) -> None:
        self.p = int(p) if p is not None else None
        self.max_p = int(max_p)
        self.ridge_alpha = float(ridge_alpha)
        self.p_: int = 1
        self.intercept_: np.ndarray | None = None
        self.coefs_: np.ndarray | None = None  # shape (p, K, K)
        self.sigma_u_: np.ndarray | None = None
        self.max_eigenvalue_: float = 0.0
        self.is_stable_: bool = True
        self._y_hist: np.ndarray | None = None

    @staticmethod
    def _build_design(Y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
        T, K = Y.shape
        rows = T - p
        X = np.ones((rows, 1 + p * K), dtype=np.float64)
        for lag in range(1, p + 1):
            X[:, 1 + (lag - 1) * K : 1 + lag * K] = Y[p - lag : T - lag, :]
        return X, Y[p:, :]

    def _fit_order(self, Y: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        _T, K = Y.shape
        X, Y_dep = self._build_design(Y, p)
        n_eff = X.shape[0]
        XtX = X.T @ X
        XtX[np.diag_indices_from(XtX)] += self.ridge_alpha
        B = np.linalg.solve(XtX, X.T @ Y_dep)  # (1 + p*K, K)
        U = Y_dep - X @ B
        df = max(n_eff - (1 + p * K), 1)
        sigma_mle = (U.T @ U) / n_eff
        sigma_u = (U.T @ U) / df
        sign, logdet = np.linalg.slogdet(sigma_mle + 1e-12 * np.eye(K))
        bic = float(logdet + (math.log(n_eff) / n_eff) * (p * K * K)) if sign > 0 else float("inf")
        intercept = B[0, :]
        coefs = np.stack([B[1 + lag * K : 1 + (lag + 1) * K, :].T for lag in range(p)], axis=0)
        return intercept, coefs, sigma_u, bic

    def fit(self, Y: Any) -> VARForecaster:
        Ya = np.asarray(Y, dtype=np.float64)
        if Ya.ndim != 2 or Ya.shape[0] < 10 or Ya.shape[1] < 2:
            raise ValueError("Y must have shape (T, K) with T >= 10 and K >= 2.")
        self._y_hist = Ya.copy()
        T, K = Ya.shape
        if self.p is not None:
            p_sel = self.p
            intercept, coefs, sigma_u, _ = self._fit_order(Ya, p_sel)
        else:
            upper_p = min(self.max_p, max(1, (T - 4) // (K + 2)))
            best_bic = float("inf")
            p_sel = 1
            best = self._fit_order(Ya, 1)
            for cand in range(1, upper_p + 1):
                res = self._fit_order(Ya, cand)
                if res[3] < best_bic:
                    best_bic = res[3]
                    p_sel = cand
                    best = res
            intercept, coefs, sigma_u, _ = best

        self.p_ = p_sel
        self.intercept_ = intercept
        self.coefs_ = coefs
        self.sigma_u_ = sigma_u

        # Companion matrix stability check (Hamilton Ch. 10)
        F = np.zeros((p_sel * K, p_sel * K), dtype=np.float64)
        for lag in range(p_sel):
            F[:K, lag * K : (lag + 1) * K] = coefs[lag]
        if p_sel > 1:
            F[K:, :-K] = np.eye((p_sel - 1) * K, dtype=np.float64)
        eigs = np.abs(np.linalg.eigvals(F))
        self.max_eigenvalue_ = float(np.max(eigs)) if eigs.size else 0.0
        self.is_stable_ = bool(self.max_eigenvalue_ < 1.0 - 1e-6)
        return self

    def forecast(self, h: int) -> np.ndarray:
        if self.coefs_ is None or self.intercept_ is None or self._y_hist is None:
            raise RuntimeError("Call fit() before forecast().")
        K = self._y_hist.shape[1]
        buf = np.vstack([self._y_hist[-self.p_ :], np.zeros((int(h), K), dtype=np.float64)])
        for step in range(int(h)):
            pos = self.p_ + step
            yhat = self.intercept_.copy()
            for lag in range(self.p_):
                yhat += self.coefs_[lag] @ buf[pos - 1 - lag]
            buf[pos] = yhat
        return buf[self.p_ :]

    def irf(self, steps: int = 12, orthogonalized: bool = True) -> np.ndarray:
        """Compute (steps+1, K, K) Impulse Response Functions (Cholesky orthogonalized)."""
        if self.coefs_ is None or self.sigma_u_ is None:
            raise RuntimeError("Call fit() before irf().")
        K = self.coefs_.shape[1]
        phi = np.zeros((steps + 1, K, K), dtype=np.float64)
        phi[0] = np.eye(K, dtype=np.float64)
        for s in range(1, steps + 1):
            acc = np.zeros((K, K), dtype=np.float64)
            for j in range(1, min(s, self.p_) + 1):
                acc += self.coefs_[j - 1] @ phi[s - j]
            phi[s] = acc
        if not orthogonalized:
            return phi
        P = np.linalg.cholesky(self.sigma_u_ + 1e-12 * np.eye(K))
        return np.einsum("sij,jk->sik", phi, P)

    def fevd(self, steps: int = 12) -> np.ndarray:
        """Forecast Error Variance Decomposition of shape (steps, K, K)."""
        oirf = self.irf(steps=steps - 1, orthogonalized=True)
        sq = np.cumsum(oirf ** 2, axis=0)  # (steps, K, K)
        tot = np.maximum(np.sum(sq, axis=2, keepdims=True), 1e-12)
        return sq / tot

    def granger_causality(self, cause_idx: int, effect_idx: int) -> GrangerResult:
        """F-test of H0: all p lags of cause_idx have zero effect on effect_idx."""
        if self._y_hist is None:
            raise RuntimeError("Call fit() before granger_causality().")
        Y = self._y_hist
        _T, K = Y.shape
        X_full, Y_dep = self._build_design(Y, self.p_)
        y_eff = Y_dep[:, int(effect_idx)]
        b_full = np.linalg.lstsq(X_full, y_eff, rcond=None)[0]
        rss_u = float(np.sum((y_eff - X_full @ b_full) ** 2))

        drop_cols = [1 + lag * K + int(cause_idx) for lag in range(self.p_)]
        keep_cols = [j for j in range(X_full.shape[1]) if j not in drop_cols]
        X_red = X_full[:, keep_cols]
        b_red = np.linalg.lstsq(X_red, y_eff, rcond=None)[0]
        rss_r = float(np.sum((y_eff - X_red @ b_red) ** 2))

        df1 = self.p_
        df2 = max(X_full.shape[0] - X_full.shape[1], 1)
        f_stat = ((rss_r - rss_u) / df1) / max(rss_u / df2, 1e-12)
        pval = _f_sf(max(f_stat, 0.0), df1, df2)
        return GrangerResult(
            cause_idx=int(cause_idx),
            effect_idx=int(effect_idx),
            f_stat=float(f_stat),
            p_value=pval,
            df1=df1,
            df2=df2,
            granger_causes=(pval < 0.05),
        )


@dataclass(frozen=True)
class MarkovSwitchingResult:
    """2-regime Hamilton Markov-Switching AR(1) filtered & smoothed output."""

    means: tuple[float, float]
    phis: tuple[float, float]
    sigmas: tuple[float, float]
    transition_matrix: np.ndarray
    filtered_probs: np.ndarray
    smoothed_probs: np.ndarray
    log_likelihood: float


class MarkovSwitchingAR:
    """Pure-NumPy 2-regime Hamilton (1989, Ch. 22) Filter, Kim Smoother & EM."""

    def __init__(self, max_iter: int = 60, tol: float = 1e-6) -> None:
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.result_: MarkovSwitchingResult | None = None

    @staticmethod
    def _gauss_pdf(e: np.ndarray, sigma: float) -> np.ndarray:
        s = max(float(sigma), 1e-4)
        return np.exp(-0.5 * (e / s) ** 2) / (math.sqrt(2.0 * math.pi) * s)

    def fit(self, y: Any) -> MarkovSwitchingAR:
        ya = np.asarray(y, dtype=np.float64).ravel()
        if ya.size < 25:
            raise ValueError("Need at least 25 observations for MarkovSwitchingAR.")
        y_dep = ya[1:]
        y_lag = ya[:-1]
        T = y_dep.size

        # Initialize low-mean vs high-mean regimes from sample quartiles
        q25, q75 = float(np.quantile(y_dep, 0.25)), float(np.quantile(y_dep, 0.75))
        mu = np.array([q25, q75], dtype=np.float64)
        phi = np.array([0.4, 0.4], dtype=np.float64)
        sd_all = max(float(np.std(y_dep)), 1e-3)
        sigma = np.array([0.7 * sd_all, 1.3 * sd_all], dtype=np.float64)
        P = np.array([[0.92, 0.08], [0.08, 0.92]], dtype=np.float64)

        prev_ll = -float("inf")
        filt = np.full((T, 2), 0.5, dtype=np.float64)
        smooth = np.full((T, 2), 0.5, dtype=np.float64)

        for _ in range(self.max_iter):
            # Emission densities eta[t, s]
            eta = np.empty((T, 2), dtype=np.float64)
            for s in range(2):
                err = y_dep - (mu[s] + phi[s] * (y_lag - mu[s]))
                eta[:, s] = np.maximum(self._gauss_pdf(err, sigma[s]), 1e-300)

            # Hamilton forward filter
            pred = np.empty((T, 2), dtype=np.float64)
            # Stationary initial distribution of 2-state Markov chain
            p00, p11 = P[0, 0], P[1, 1]
            pi1 = (1.0 - p00) / max(2.0 - p00 - p11, 1e-6)
            xi_prev = np.array([1.0 - pi1, pi1], dtype=np.float64)
            ll = 0.0
            for t in range(T):
                pred[t] = xi_prev @ P
                num = pred[t] * eta[t]
                denom = float(np.sum(num))
                ll += math.log(max(denom, 1e-300))
                filt[t] = num / max(denom, 1e-300)
                xi_prev = filt[t]

            # Kim backward smoother
            smooth[T - 1] = filt[T - 1]
            for t in range(T - 2, -1, -1):
                ratio = smooth[t + 1] / np.maximum(pred[t + 1], 1e-300)
                smooth[t] = filt[t] * (P @ ratio)
                smooth[t] /= max(float(np.sum(smooth[t])), 1e-300)

            if abs(ll - prev_ll) < self.tol:
                prev_ll = ll
                break
            prev_ll = ll

            # M-step: weighted least squares for (c_s, phi_s) and transition updates
            for s in range(2):
                w = smooth[:, s]
                w_sum = max(float(np.sum(w)), 1e-6)
                X_s = np.column_stack([np.ones(T), y_lag])
                Xw = X_s * w[:, None]
                A = Xw.T @ X_s + 1e-6 * np.eye(2)
                b = Xw.T @ y_dep
                c_s, phi_s = np.linalg.solve(A, b)
                phi_s = float(np.clip(phi_s, -0.95, 0.95))
                mu[s] = float(c_s / max(1.0 - phi_s, 0.05))
                phi[s] = phi_s
                err_s = y_dep - (c_s + phi_s * y_lag)
                sigma[s] = math.sqrt(max(float(np.sum(w * err_s * err_s)) / w_sum, 1e-4))

            # Update transition matrix via expected pair transitions
            P_num = np.full((2, 2), 1e-3, dtype=np.float64)
            for t in range(T - 1):
                ratio = smooth[t + 1] / np.maximum(pred[t + 1], 1e-300)
                xi_pair = np.outer(filt[t], ratio) * P
                P_num += xi_pair / max(float(np.sum(xi_pair)), 1e-300)
            P = P_num / np.sum(P_num, axis=1, keepdims=True)
            P = np.clip(P, 0.01, 0.99)
            P /= np.sum(P, axis=1, keepdims=True)

        # Canonical ordering: state 0 has lower mean than state 1
        if mu[0] > mu[1]:
            mu = mu[::-1]
            phi = phi[::-1]
            sigma = sigma[::-1]
            P = P[::-1, ::-1]
            filt = filt[:, ::-1]
            smooth = smooth[:, ::-1]

        self.result_ = MarkovSwitchingResult(
            means=(float(mu[0]), float(mu[1])),
            phis=(float(phi[0]), float(phi[1])),
            sigmas=(float(sigma[0]), float(sigma[1])),
            transition_matrix=P,
            filtered_probs=filt,
            smoothed_probs=smooth,
            log_likelihood=float(prev_ll),
        )
        return self


@dataclass(frozen=True)
class DLMForecastResult:
    """Conjugate Bayesian DLM forecast with exact Student-t predictive bands."""

    predictions: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    filtered_mean: np.ndarray
    posterior_df: float
    posterior_scale: float


class BayesianDLM:
    """Conjugate Normal-Inverse-Gamma Dynamic Linear Model (Local Linear Trend).

    Implements West & Harrison (1997) / Hamilton Ch. 12 sequential Bayesian
    updating with state discount factor ``delta_state`` and variance discount
    ``delta_obs``, yielding exact finite-sample Student-t predictive intervals.
    """

    def __init__(
        self,
        delta_state: float = 0.92,
        delta_obs: float = 0.98,
        prior_n0: float = 4.0,
        prior_s0: float = 1.0,
    ) -> None:
        if not (0.5 <= delta_state <= 1.0 and 0.5 <= delta_obs <= 1.0):
            raise ValueError("Discount factors must lie in [0.5, 1.0].")
        self.delta_state = float(delta_state)
        self.delta_obs = float(delta_obs)
        self.prior_n0 = float(prior_n0)
        self.prior_s0 = float(prior_s0)

    def fit_forecast(self, y: Any, h: int = 12, level: float = 95.0) -> DLMForecastResult:
        ya = np.asarray(y, dtype=np.float64).ravel()
        T = ya.size
        if T < 6:
            raise ValueError("Need at least 6 observations for BayesianDLM.")

        F = np.array([1.0, 0.0], dtype=np.float64)
        G = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)

        m = np.array([ya[0], float(ya[1] - ya[0])], dtype=np.float64)
        C = np.diag([10.0, 4.0])
        n_df = self.prior_n0
        s_var = self.prior_s0

        filt_means = np.empty(T, dtype=np.float64)
        for t in range(T):
            a = G @ m
            P = G @ C @ G.T
            R = P / self.delta_state
            f_t = float(F @ a)
            q_t = float(F @ R @ F) + s_var
            e_t = float(ya[t]) - f_t

            A_t = (R @ F) / max(q_t, 1e-12)
            n_prev = self.delta_obs * n_df
            d_prev = n_prev * s_var
            n_df = n_prev + 1.0
            s_var = (d_prev + s_var * (e_t * e_t) / max(q_t, 1e-12)) / n_df

            m = a + A_t * e_t
            C = (s_var / max(d_prev / max(n_prev, 1e-6), 1e-12)) * (R - np.outer(A_t, A_t) * q_t)
            C = 0.5 * (C + C.T)
            filt_means[t] = float(F @ m)

        # Multi-step exact Student-t predictive distribution
        alpha = 1.0 - float(level) / 100.0
        t_crit = _t_ppf(1.0 - 0.5 * alpha, df=max(n_df, 1.0))
        preds = np.empty(int(h), dtype=np.float64)
        lo = np.empty(int(h), dtype=np.float64)
        hi = np.empty(int(h), dtype=np.float64)

        a_k = m.copy()
        R_k = C.copy()
        W_step = (1.0 / self.delta_state - 1.0) * (G @ C @ G.T)
        for k in range(int(h)):
            a_k = G @ a_k
            R_k = G @ R_k @ G.T + W_step
            q_k = float(F @ R_k @ F) + s_var
            sd_k = math.sqrt(max(q_k, 1e-12))
            preds[k] = float(F @ a_k)
            lo[k] = preds[k] - t_crit * sd_k
            hi[k] = preds[k] + t_crit * sd_k

        return DLMForecastResult(
            predictions=preds,
            lower=lo,
            upper=hi,
            filtered_mean=filt_means,
            posterior_df=float(n_df),
            posterior_scale=math.sqrt(max(s_var, 1e-12)),
        )
