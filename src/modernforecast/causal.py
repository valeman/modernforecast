"""Causal & counterfactual forecasting: Double ML elasticity, Synthetic Control & DiD.

Pure-NumPy implementations for de-confounding price/promotional endogeneity and
measuring true incremental lift in demand forecasting pipelines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from modernforecast.conformal import vovk_quantile


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(float(z) / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to standard normal quantile (error < 1.15e-9)."""
    p = min(max(float(p), 1e-15), 1.0 - 1e-15)
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    p_lo, p_hi = 0.02425, 1.0 - 0.02425
    if p < p_lo:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= p_hi:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)

__all__ = [
    "DiDForecaster",
    "DiDResult",
    "DoubleMLElasticity",
    "ElasticityResult",
    "SyntheticControlForecaster",
    "SyntheticControlResult",
]


def _ridge_fit_predict(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 1.0
) -> np.ndarray:
    """Fast standardized closed-form Ridge regression."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    ytr = np.asarray(y_tr, dtype=np.float64).ravel()
    if Xtr.ndim == 1:
        Xtr = Xtr[:, None]
    if Xte.ndim == 1:
        Xte = Xte[:, None]
    xm = np.mean(Xtr, axis=0)
    ym = float(np.mean(ytr))
    Xc = Xtr - xm
    xs = np.std(Xc, axis=0)
    xs = np.where(xs > 1e-12, xs, 1.0)
    Z = Xc / xs
    p = Z.shape[1]
    A = Z.T @ Z
    A[np.diag_indices(p)] += max(float(alpha), 1e-10)
    coef = np.linalg.solve(A, Z.T @ (ytr - ym))
    return ym + ((Xte - xm) / xs) @ coef


def _newey_west_var_1d(psi: np.ndarray, lags: int) -> float:
    """Newey-West Bartlett HAC variance of a 1D score series."""
    T = psi.size
    xc = psi - float(np.mean(psi))
    var = float(np.dot(xc, xc)) / T
    L = min(max(int(lags), 0), max(0, T - 2))
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        cov = float(np.dot(xc[k:], xc[:-k])) / T
        var += 2.0 * w * cov
    return max(var, 1e-18)


@dataclass(frozen=True)
class ElasticityResult:
    """Cross-fitted Double ML treatment effect / price elasticity estimate."""

    theta: float
    se_hac: float
    ci_low: float
    ci_high: float
    z_stat: float
    p_value: float
    naive_ols_theta: float
    n_obs: int
    n_folds: int


class DoubleMLElasticity:
    """Cross-fitted Double/Debiased ML estimator for price & promotional elasticity.

    Implements the Neyman-orthogonal partially linear model:
        Y_t = theta * D_t + g(X_t) + eps_t,   D_t = m(X_t) + v_t
    using chronological blocked cross-fitting and Newey-West HAC standard errors.
    """

    def __init__(
        self,
        n_folds: int = 5,
        ridge_alpha: float = 1.0,
        hac_lags: int = 4,
        confidence: float = 0.95,
    ) -> None:
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2.")
        self.n_folds = int(n_folds)
        self.ridge_alpha = float(ridge_alpha)
        self.hac_lags = int(hac_lags)
        self.confidence = float(confidence)
        self.result_: ElasticityResult | None = None

    def fit(self, y: Any, treatment: Any, controls: Any) -> DoubleMLElasticity:
        ya = np.asarray(y, dtype=np.float64).ravel()
        da = np.asarray(treatment, dtype=np.float64).ravel()
        Xa = np.asarray(controls, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[:, None]
        n = ya.size
        if da.size != n or Xa.shape[0] != n:
            raise ValueError("y, treatment, and controls must share the same length.")
        if n < self.n_folds * 4:
            raise ValueError("Insufficient observations for blocked cross-fitting.")

        # Naive OLS benchmark (biased when confounders X affect both D and Y)
        d_c = da - float(np.mean(da))
        y_c = ya - float(np.mean(ya))
        naive_theta = float(np.dot(d_c, y_c) / max(float(np.dot(d_c, d_c)), 1e-12))

        # Chronological blocked cross-fitting (preserves temporal order inside blocks)
        fold_edges = np.linspace(0, n, self.n_folds + 1, dtype=int)
        y_res = np.empty(n, dtype=np.float64)
        d_res = np.empty(n, dtype=np.float64)
        for k in range(self.n_folds):
            s, e = int(fold_edges[k]), int(fold_edges[k + 1])
            mask = np.ones(n, dtype=bool)
            mask[s:e] = False
            y_hat = _ridge_fit_predict(Xa[mask], ya[mask], Xa[s:e], alpha=self.ridge_alpha)
            d_hat = _ridge_fit_predict(Xa[mask], da[mask], Xa[s:e], alpha=self.ridge_alpha)
            y_res[s:e] = ya[s:e] - y_hat
            d_res[s:e] = da[s:e] - d_hat

        denom = float(np.dot(d_res, d_res))
        if denom <= 1e-12:
            raise ValueError("Residualized treatment has near-zero variance (collinear with controls).")
        theta = float(np.dot(d_res, y_res) / denom)

        # Neyman-orthogonal influence function psi_t = d_res_t * (y_res_t - theta * d_res_t) / E[d_res^2]
        score = d_res * (y_res - theta * d_res)
        j_hat = denom / n
        lrv = _newey_west_var_1d(score, lags=self.hac_lags)
        se = math.sqrt(lrv / (n * j_hat * j_hat))
        z_crit = _norm_ppf(0.5 + 0.5 * self.confidence)
        z_stat = theta / max(se, 1e-12)
        p_val = float(2.0 * _norm_sf(abs(z_stat)))

        self.result_ = ElasticityResult(
            theta=theta,
            se_hac=se,
            ci_low=theta - z_crit * se,
            ci_high=theta + z_crit * se,
            z_stat=z_stat,
            p_value=p_val,
            naive_ols_theta=naive_theta,
            n_obs=n,
            n_folds=self.n_folds,
        )
        return self

    def predict_counterfactual_lift(self, delta_treatment: Any) -> np.ndarray:
        """Predict incremental outcome change from a counterfactual treatment shift."""
        if self.result_ is None:
            raise RuntimeError("Call fit() before predict_counterfactual_lift().")
        dt = np.asarray(delta_treatment, dtype=np.float64)
        return self.result_.theta * dt


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.flatnonzero(cond)[-1])
    tau = cssv[rho] / float(rho + 1)
    return np.maximum(v - tau, 0.0)


@dataclass(frozen=True)
class SyntheticControlResult:
    """Synthetic control counterfactual trajectory and conformal inference summary."""

    weights: np.ndarray
    counterfactual_pre: np.ndarray
    counterfactual_post: np.ndarray
    effect_post: np.ndarray
    cumulative_lift: float
    mean_lift: float
    pre_rmse: float
    post_rmse: float
    rmspe_ratio: float
    conformal_lower_post: np.ndarray
    conformal_upper_post: np.ndarray
    alpha: float


class SyntheticControlForecaster:
    """Simplex-constrained Synthetic Control with finite-sample conformal bands.

    Finds donor weights w >= 0, sum(w) = 1 minimizing pre-intervention squared
    error plus optional L2 ridge regularization, and calibrates counterfactual
    uncertainty via exact Vovk order statistics on pre-treatment residuals.
    """

    def __init__(
        self,
        l2_reg: float = 1e-4,
        max_iter: int = 2000,
        tol: float = 1e-9,
        alpha: float = 0.10,
    ) -> None:
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.alpha = float(alpha)
        self.weights_: np.ndarray | None = None

    def fit_weights(self, y_treated_pre: np.ndarray, X_donors_pre: np.ndarray) -> np.ndarray:
        y = np.asarray(y_treated_pre, dtype=np.float64).ravel()
        X = np.asarray(X_donors_pre, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] != y.size:
            raise ValueError("X_donors_pre must have shape (T_pre, J_donors).")
        T_pre, J = X.shape
        G = (X.T @ X) / T_pre + self.l2_reg * np.eye(J, dtype=np.float64)
        c = (X.T @ y) / T_pre
        L = float(np.linalg.norm(G, ord=2)) + 1e-12
        step = 1.0 / L

        w = np.full(J, 1.0 / J, dtype=np.float64)
        z = w.copy()
        t_nes = 1.0
        for _ in range(self.max_iter):
            grad = G @ z - c
            w_next = _project_simplex(z - step * grad)
            if float(np.max(np.abs(w_next - w))) < self.tol:
                w = w_next
                break
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
            z = w_next + ((t_nes - 1.0) / t_next) * (w_next - w)
            w = w_next
            t_nes = t_next
        self.weights_ = w
        return w

    def estimate(
        self,
        y_treated_pre: Any,
        y_treated_post: Any,
        X_donors_pre: Any,
        X_donors_post: Any,
    ) -> SyntheticControlResult:
        y_pre = np.asarray(y_treated_pre, dtype=np.float64).ravel()
        y_post = np.asarray(y_treated_post, dtype=np.float64).ravel()
        X_pre = np.asarray(X_donors_pre, dtype=np.float64)
        X_post = np.asarray(X_donors_post, dtype=np.float64)

        w = self.fit_weights(y_pre, X_pre)
        cf_pre = X_pre @ w
        cf_post = X_post @ w
        res_pre = y_pre - cf_pre
        eff_post = y_post - cf_post

        pre_rmse = float(np.sqrt(np.mean(res_pre ** 2)))
        post_rmse = float(np.sqrt(np.mean(eff_post ** 2)))
        q_rad = vovk_quantile(np.abs(res_pre), alpha=self.alpha, allow_infinite=True)

        return SyntheticControlResult(
            weights=w,
            counterfactual_pre=cf_pre,
            counterfactual_post=cf_post,
            effect_post=eff_post,
            cumulative_lift=float(np.sum(eff_post)),
            mean_lift=float(np.mean(eff_post)),
            pre_rmse=pre_rmse,
            post_rmse=post_rmse,
            rmspe_ratio=post_rmse / max(pre_rmse, 1e-12),
            conformal_lower_post=cf_post - q_rad,
            conformal_upper_post=cf_post + q_rad,
            alpha=self.alpha,
        )


@dataclass(frozen=True)
class DiDResult:
    """Difference-in-Differences estimate with parallel-trends diagnostic."""

    att: float
    se_hac: float
    ci_low: float
    ci_high: float
    p_value: float
    pre_trend_slope: float
    pre_trend_p_value: float
    parallel_trends_ok: bool


class DiDForecaster:
    """Difference-in-Differences counterfactual lift estimator with pre-trend check."""

    def __init__(self, hac_lags: int = 2, confidence: float = 0.95) -> None:
        self.hac_lags = int(hac_lags)
        self.confidence = float(confidence)

    def estimate(
        self,
        y_treated_pre: Any,
        y_treated_post: Any,
        y_control_pre: Any,
        y_control_post: Any,
    ) -> DiDResult:
        yt0 = np.asarray(y_treated_pre, dtype=np.float64).ravel()
        yt1 = np.asarray(y_treated_post, dtype=np.float64).ravel()
        yc0 = np.asarray(y_control_pre, dtype=np.float64).ravel()
        yc1 = np.asarray(y_control_post, dtype=np.float64).ravel()
        if yt0.size != yc0.size or yt1.size != yc1.size:
            raise ValueError("Treated and control periods must align in length.")

        diff_pre = yt0 - yc0
        diff_post = yt1 - yc1
        att = float(np.mean(diff_post) - np.mean(diff_pre))

        # Pre-trend linear slope check on (treated - control) difference
        t_idx = np.arange(diff_pre.size, dtype=np.float64)
        t_c = t_idx - float(np.mean(t_idx))
        slope = float(np.dot(t_c, diff_pre - float(np.mean(diff_pre))) / max(float(np.dot(t_c, t_c)), 1e-12))
        pre_res = diff_pre - (float(np.mean(diff_pre)) + slope * t_c)
        s2_pre = float(np.dot(pre_res, pre_res)) / max(diff_pre.size - 2, 1)
        se_slope = math.sqrt(s2_pre / max(float(np.dot(t_c, t_c)), 1e-12))
        p_slope = float(2.0 * _norm_sf(abs(slope / max(se_slope, 1e-12))))

        # HAC SE for ATT = mean(diff_post) - mean(diff_pre)
        v_pre = _newey_west_var_1d(diff_pre, lags=self.hac_lags) / diff_pre.size
        v_post = _newey_west_var_1d(diff_post, lags=self.hac_lags) / diff_post.size
        se_att = math.sqrt(v_pre + v_post)
        z_crit = _norm_ppf(0.5 + 0.5 * self.confidence)
        p_att = float(2.0 * _norm_sf(abs(att / max(se_att, 1e-12))))

        return DiDResult(
            att=att,
            se_hac=se_att,
            ci_low=att - z_crit * se_att,
            ci_high=att + z_crit * se_att,
            p_value=p_att,
            pre_trend_slope=slope,
            pre_trend_p_value=p_slope,
            parallel_trends_ok=(p_slope >= 0.05),
        )
