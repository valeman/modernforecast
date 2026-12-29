"""Hierarchical & grouped forecast reconciliation (Bottom-Up, Top-Down, OLS, MinT & Conformal).

Pure-NumPy implementation of Wickramasuriya, Athanasopoulos & Hyndman (2019)
Minimum Trace (MinT) optimal reconciliation with Schafer-Strimmer covariance
shrinkage, plus strictly out-of-sample split-calibrated coherent conformal intervals.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from modernforecast.conformal import vovk_quantile

__all__ = [
    "BottomUpReconciler",
    "ConformalReconciler",
    "MinTReconciler",
    "OLSReconciler",
    "TopDownReconciler",
    "check_coherence",
    "schafer_strimmer_shrinkage",
]


def _validate_S(S: Any) -> np.ndarray:
    S_arr = np.asarray(S, dtype=np.float64)
    if S_arr.ndim != 2 or S_arr.shape[0] < S_arr.shape[1] or S_arr.shape[1] < 1:
        raise ValueError(
            "Summing matrix S must have shape (n_total, n_bottom) with n_total >= n_bottom >= 1."
        )
    if not np.all(np.isfinite(S_arr)):
        raise ValueError("Summing matrix S must contain only finite entries.")
    return S_arr


def check_coherence(S: Any, y_reconciled: Any, tol: float = 1e-8) -> bool:
    """Verify that reconciled forecasts satisfy y_tilde = S @ y_bottom within tol."""
    S_arr = _validate_S(S)
    Y = np.asarray(y_reconciled, dtype=np.float64)
    if Y.shape[0] != S_arr.shape[0]:
        raise ValueError(f"Expected Y.shape[0]={S_arr.shape[0]}, got {Y.shape[0]}.")
    n_b = S_arr.shape[1]
    bottom = Y[-n_b:]
    recon = S_arr @ bottom
    return bool(np.max(np.abs(Y - recon)) <= tol)


def schafer_strimmer_shrinkage(residuals: np.ndarray) -> tuple[np.ndarray, float]:
    """Schafer & Strimmer (2005) optimal shrinkage covariance W_shrunk for MinT.

    Parameters
    ----------
    residuals : np.ndarray
        Out-of-sample (or 1-step) residual matrix of shape ``(T, n_total)``.

    Returns
    -------
    W_shrunk : np.ndarray
        Positive-definite shrunk covariance matrix of shape ``(n_total, n_total)``.
    lambda_hat : float
        Optimal shrinkage intensity in [0, 1].
    """
    E = np.asarray(residuals, dtype=np.float64)
    if E.ndim != 2 or E.shape[0] < 3:
        raise ValueError("residuals must have shape (T, n_total) with T >= 3.")
    if not np.all(np.isfinite(E)):
        raise ValueError("residuals must contain only finite values.")
    T, n = E.shape
    Ec = E - np.mean(E, axis=0, keepdims=True)
    # Sample covariance (unbiased)
    W = (Ec.T @ Ec) / (T - 1.0)
    diag_w = np.diag(W)
    stds = np.sqrt(np.maximum(diag_w, 1e-12))
    # Standardized correlations
    Z = Ec / stds[None, :]
    R = (Z.T @ Z) / (T - 1.0)
    # Vectorized BLAS identity for off-diagonal correlation variance:
    # sum_t (z_ti z_tj - r_mean_ij)^2 = ((Z^2)^T (Z^2))_ij - T * r_mean_ij^2
    Z2 = Z * Z
    S2 = Z2.T @ Z2
    r_mean = R * ((T - 1.0) / T)
    var_mat = (T / ((T - 1.0) ** 3)) * np.maximum(0.0, S2 - T * (r_mean * r_mean))
    # Sum strictly upper triangle (i < j)
    iu = np.triu_indices(n, k=1)
    num = float(np.sum(var_mat[iu]))
    den = float(np.sum(R[iu] ** 2))
    lam = float(np.clip(num / den, 0.0, 1.0)) if den > 1e-15 else 1.0
    target = np.diag(np.maximum(diag_w, 1e-12))
    W_shrunk = lam * target + (1.0 - lam) * W
    # Ensure strict positive definiteness
    W_shrunk[np.diag_indices_from(W_shrunk)] += 1e-9
    return W_shrunk, lam


class BottomUpReconciler:
    """Sum bottom-level base forecasts via S @ y_bottom."""

    def reconcile(self, S: Any, y_hat: Any) -> np.ndarray:
        S_arr = _validate_S(S)
        Y = np.asarray(y_hat, dtype=np.float64)
        if Y.shape[0] != S_arr.shape[0]:
            raise ValueError(f"Expected y_hat.shape[0]={S_arr.shape[0]}, got {Y.shape[0]}.")
        n_b = S_arr.shape[1]
        return S_arr @ Y[-n_b:]


class TopDownReconciler:
    """Disaggregate top-level forecast using historical proportions.

    Supports ``method='average_proportions'`` (mean of period ratios) and
    ``method='proportions_of_averages'`` (ratio of period means).
    """

    def __init__(self, method: str = "average_proportions") -> None:
        if method not in {"average_proportions", "proportions_of_averages"}:
            raise ValueError(f"Unsupported TopDown method: {method!r}")
        self.method = method
        self.proportions_: np.ndarray | None = None

    def fit(self, y_hist_bottom: Any, y_hist_top: Any) -> TopDownReconciler:
        B = np.asarray(y_hist_bottom, dtype=np.float64)
        top = np.asarray(y_hist_top, dtype=np.float64).ravel()
        if B.ndim != 2 or B.shape[1] != top.size or top.size < 1:
            raise ValueError(
                "y_hist_bottom must have shape (n_bottom, T) matching y_hist_top length T >= 1."
            )
        if not (np.all(np.isfinite(B)) and np.all(np.isfinite(top))):
            raise ValueError("Historical inputs must be finite.")
        if self.method == "average_proportions":
            valid = np.abs(top) > 1e-12
            if np.any(valid):
                props = np.mean(B[:, valid] / top[None, valid], axis=1)
            else:
                props = np.full(B.shape[0], 1.0 / B.shape[0], dtype=np.float64)
        else:
            top_mean = float(np.mean(top))
            if abs(top_mean) > 1e-12:
                props = np.mean(B, axis=1) / top_mean
            else:
                props = np.full(B.shape[0], 1.0 / B.shape[0], dtype=np.float64)
        props = np.maximum(props, 0.0)
        s = float(np.sum(props))
        self.proportions_ = props / s if s > 1e-15 else np.full(B.shape[0], 1.0 / B.shape[0])
        return self

    def reconcile(self, S: Any, y_hat: Any) -> np.ndarray:
        if self.proportions_ is None:
            raise RuntimeError("Call fit() first.")
        S_arr = _validate_S(S)
        Y = np.asarray(y_hat, dtype=np.float64)
        if Y.shape[0] != S_arr.shape[0]:
            raise ValueError(f"Expected y_hat.shape[0]={S_arr.shape[0]}, got {Y.shape[0]}.")
        if self.proportions_.size != S_arr.shape[1]:
            raise ValueError(
                f"Fitted proportions size {self.proportions_.size} != S bottom size {S_arr.shape[1]}."
            )
        top_fc = Y[0:1]
        bottom_fc = (
            self.proportions_[:, None] * top_fc
            if Y.ndim == 2
            else self.proportions_ * float(Y[0])
        )
        return S_arr @ bottom_fc


class OLSReconciler:
    """Hyndman et al. (2011) OLS optimal projection S (S^T S)^{-1} S^T y_hat."""

    def reconcile(self, S: Any, y_hat: Any) -> np.ndarray:
        S_arr = _validate_S(S)
        Y = np.asarray(y_hat, dtype=np.float64)
        if Y.shape[0] != S_arr.shape[0]:
            raise ValueError(f"Expected y_hat.shape[0]={S_arr.shape[0]}, got {Y.shape[0]}.")
        sts = S_arr.T @ S_arr
        if np.linalg.matrix_rank(sts) < S_arr.shape[1]:
            raise ValueError("Summing matrix S is rank-deficient; columns must be linearly independent.")
        G = np.linalg.solve(sts, S_arr.T)
        return S_arr @ (G @ Y)


class MinTReconciler:
    """Wickramasuriya, Athanasopoulos & Hyndman (2019) Minimum Trace Reconciler.

    Supports ``method='mint_shrink'`` (default, Schafer-Strimmer shrinkage),
    ``method='wls_var'`` (diagonal variance scaling), ``method='wls_struct'``
    (structural row-sum scaling), and ``method='ols'``.
    """

    def __init__(self, method: str = "mint_shrink") -> None:
        if method not in {"mint_shrink", "wls_var", "wls_struct", "ols"}:
            raise ValueError(f"Unsupported MinT method: {method!r}")
        self.method = method
        self.W_: np.ndarray | None = None
        self.shrinkage_lambda_: float | None = None

    def fit(self, S: Any, residuals: np.ndarray | None = None) -> MinTReconciler:
        S_arr = _validate_S(S)
        n_total, n_bottom = S_arr.shape
        if np.linalg.matrix_rank(S_arr) < n_bottom:
            raise ValueError("Summing matrix S is rank-deficient.")
        if self.method == "ols":
            self.W_ = np.eye(n_total, dtype=np.float64)
        elif self.method == "wls_struct":
            row_sums = np.sum(S_arr, axis=1)
            self.W_ = np.diag(np.maximum(row_sums, 1e-12))
        elif self.method == "wls_var":
            if residuals is None:
                raise ValueError("residuals required for method='wls_var'.")
            E = np.asarray(residuals, dtype=np.float64)
            if E.ndim != 2 or E.shape[1] != n_total or E.shape[0] < 2:
                raise ValueError(f"residuals must have shape (T>=2, {n_total}).")
            v = np.var(E, axis=0, ddof=1)
            self.W_ = np.diag(np.maximum(v, 1e-12))
        elif self.method == "mint_shrink":
            if residuals is None:
                raise ValueError("residuals required for method='mint_shrink'.")
            E = np.asarray(residuals, dtype=np.float64)
            if E.ndim != 2 or E.shape[1] != n_total:
                raise ValueError(f"residuals must have shape (T>=3, {n_total}).")
            self.W_, self.shrinkage_lambda_ = schafer_strimmer_shrinkage(E)
        self._S = S_arr
        # Precompute projection matrix P = (S^T W^{-1} S)^{-1} S^T W^{-1} via Cholesky
        L = np.linalg.cholesky(self.W_)
        U = np.linalg.solve(L, S_arr)
        V = np.linalg.solve(L.T, U)
        A = S_arr.T @ V
        self.P_ = np.linalg.solve(A, V.T)
        self.SP_ = S_arr @ self.P_
        return self

    def reconcile(self, y_hat: Any) -> np.ndarray:
        if not hasattr(self, "SP_"):
            raise RuntimeError("Call fit() first.")
        Y = np.asarray(y_hat, dtype=np.float64)
        if Y.shape[0] != self._S.shape[0]:
            raise ValueError(f"Expected y_hat.shape[0]={self._S.shape[0]}, got {Y.shape[0]}.")
        return self.SP_ @ Y


class ConformalReconciler:
    """Coherent MinT/OLS point reconciliation with strictly OOS conformal intervals.

    Splits out-of-sample base forecasts chronologically into a covariance-fitting
    prefix (``[:split_idx]``) and a strictly disjoint calibration suffix
    (``[split_idx:]``) so that MinT projection weights are never fit on the same
    residuals used to compute exact finite-sample Vovk quantiles.

    Note: Point predictions satisfy exact linear coherence ``S @ y_bottom == y``.
    Marginal intervals satisfy exact node-level finite-sample Vovk coverage
    ``>= 1 - alpha`` (nested monotonically across nominal coverage levels).
    """

    def __init__(self, method: str = "mint_shrink", allow_infinite: bool = False) -> None:
        self.reconciler = MinTReconciler(method=method)
        self.allow_infinite = bool(allow_infinite)
        self._recon_abs_residuals: np.ndarray | None = None
        self.fit_split_index_: int | None = None
        self.calibration_n_: int | None = None

    def fit(
        self,
        S: Any,
        oos_y_true: np.ndarray,
        oos_y_hat: np.ndarray,
        cal_fraction: float = 0.5,
    ) -> ConformalReconciler:
        """Fit reconciliation weights and calibrate finite-sample conformal radii.

        Parameters
        ----------
        S : array-like of shape ``(n_total, n_bottom)``
        oos_y_true : array-like of shape ``(T_oos, n_total)`` or ``(T_oos, n_total, h)``
            Out-of-sample realized values across the hierarchy in chronological order.
        oos_y_hat : array-like matching ``oos_y_true``
            Out-of-sample base forecasts across the hierarchy.
        cal_fraction : float, default=0.5
            Fraction of the trailing chronological records reserved exclusively
            for conformal quantile calibration (disjoint from MinT covariance fit).
        """
        Yt = np.asarray(oos_y_true, dtype=np.float64)
        Yh = np.asarray(oos_y_hat, dtype=np.float64)
        if Yt.shape != Yh.shape or Yt.ndim not in {2, 3}:
            raise ValueError(
                "oos_y_true and oos_y_hat must share shape (T_oos, n_total) or (T_oos, n_total, h)."
            )
        if not (np.all(np.isfinite(Yt)) and np.all(np.isfinite(Yh))):
            raise ValueError("Out-of-sample arrays must be finite.")
        if not 0.0 < float(cal_fraction) < 1.0:
            raise ValueError("cal_fraction must lie strictly in (0, 1).")

        T_oos = Yt.shape[0]
        if Yt.ndim == 2:
            min_fit = 3 if self.reconciler.method == "mint_shrink" else 2
            split_idx = max(min_fit, round(T_oos * (1.0 - float(cal_fraction))))
            if split_idx >= T_oos:
                raise ValueError(
                    f"Insufficient OOS samples (T_oos={T_oos}) for disjoint MinT fit and conformal calibration."
                )
            base_res_fit = Yt[:split_idx] - Yh[:split_idx]
            self.reconciler.fit(S, residuals=base_res_fit)
            recon_cal = (self.reconciler.SP_ @ Yh[split_idx:].T).T
            self._recon_abs_residuals = np.abs(Yt[split_idx:] - recon_cal)
        else:
            # 3D: (T_oos, n_total, h) — fit covariance on pooled step-1..h residuals in prefix
            min_fit = 3 if self.reconciler.method == "mint_shrink" else 2
            split_idx = max(min_fit, round(T_oos * (1.0 - float(cal_fraction))))
            if split_idx >= T_oos:
                raise ValueError(
                    f"Insufficient OOS samples (T_oos={T_oos}) for disjoint MinT fit and conformal calibration."
                )
            base_fit_2d = np.transpose(Yt[:split_idx] - Yh[:split_idx], (0, 2, 1)).reshape(-1, Yt.shape[1])
            self.reconciler.fit(S, residuals=base_fit_2d)
            recon_cal = np.einsum("ij,tjk->tik", self.reconciler.SP_, Yh[split_idx:])
            self._recon_abs_residuals = np.abs(Yt[split_idx:] - recon_cal)

        self.fit_split_index_ = int(split_idx)
        self.calibration_n_ = int(T_oos - split_idx)
        return self

    def reconcile_with_intervals(
        self,
        y_hat: Any,
        level: Sequence[float] = (80, 95),
    ) -> dict[str, Any]:
        if self._recon_abs_residuals is None:
            raise RuntimeError("Call fit() first.")
        recon_pt = self.reconciler.reconcile(y_hat)
        n_total = self._recon_abs_residuals.shape[1]
        lower: dict[int | float, np.ndarray] = {}
        upper: dict[int | float, np.ndarray] = {}
        lvls = sorted(float(x) for x in level)
        prev_q: np.ndarray | None = None

        for lv in lvls:
            if not 0.0 < lv < 100.0:
                raise ValueError(f"Coverage level must lie strictly in (0, 100), got {lv}.")
            alpha = 1.0 - lv / 100.0
            key: int | float = int(lv) if lv.is_integer() else lv
            if self._recon_abs_residuals.ndim == 2:
                q_arr = np.array(
                    [
                        vovk_quantile(self._recon_abs_residuals[:, j], alpha, allow_infinite=self.allow_infinite)
                        for j in range(n_total)
                    ],
                    dtype=np.float64,
                )
                if prev_q is not None:
                    q_arr = np.maximum(q_arr, prev_q)
                prev_q = q_arr
                if recon_pt.ndim == 2:
                    lower[key] = recon_pt - q_arr[:, None]
                    upper[key] = recon_pt + q_arr[:, None]
                else:
                    lower[key] = recon_pt - q_arr
                    upper[key] = recon_pt + q_arr
            else:
                # Horizon-adaptive 3D residuals: (n_cal, n_total, h_cal)
                h_cal = self._recon_abs_residuals.shape[2]
                if recon_pt.ndim == 2:
                    h_req = recon_pt.shape[1]
                    if h_req > h_cal:
                        raise ValueError(f"Requested horizon {h_req} exceeds calibrated horizons {h_cal}.")
                    q_mat = np.empty((n_total, h_req), dtype=np.float64)
                    for j in range(n_total):
                        for k in range(h_req):
                            q_mat[j, k] = vovk_quantile(
                                self._recon_abs_residuals[:, j, k], alpha, allow_infinite=self.allow_infinite
                            )
                    if prev_q is not None:
                        q_mat = np.maximum(q_mat, prev_q)
                    prev_q = q_mat
                    lower[key] = recon_pt - q_mat
                    upper[key] = recon_pt + q_mat
                else:
                    q_arr = np.array(
                        [
                            vovk_quantile(self._recon_abs_residuals[:, j, 0], alpha, allow_infinite=self.allow_infinite)
                            for j in range(n_total)
                        ],
                        dtype=np.float64,
                    )
                    if prev_q is not None:
                        q_arr = np.maximum(q_arr, prev_q)
                    prev_q = q_arr
                    lower[key] = recon_pt - q_arr
                    upper[key] = recon_pt + q_arr
        return {
            "predictions": recon_pt,
            "lower": lower,
            "upper": upper,
            "levels": tuple(lvls),
            "calibration_n": self.calibration_n_,
        }
