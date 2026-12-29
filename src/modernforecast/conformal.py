"""Finite-sample conformal prediction for time series & causal certification.

Implements exact rational Vovk order statistics (``ceil((n+1)(1-alpha))`` via
O(n) ``np.partition``), strictly out-of-sample Split Conformal Forecasting,
horizon-adaptive volatility-normalized conformal scaling, Gibbs & Candes (2021)
Adaptive Conformal Inference (unbounded alpha_t preserving finite-sample regret
bounds), Xu & Xie (2021) EnbPI, and non-crossing CQR.
"""

from __future__ import annotations

import functools
import importlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from conformalforecasting.causal_audit import (
        CausalAuditCheck,
        CausalConformalCertificate,
        audit_batch_counterfactual,
        audit_calibration_causality,
        audit_martingale_impossibility,
        audit_prefix_causality,
        certify_causal_conformal,
    )

__all__ = [
    "ACIConformal",
    "CausalAuditCheck",
    "CausalConformalCertificate",
    "ConformalQuantileRegressor",
    "EnbPIForecaster",
    "HorizonAdaptiveConformal",
    "SplitConformalForecaster",
    "audit_batch_counterfactual",
    "audit_calibration_causality",
    "audit_martingale_impossibility",
    "audit_prefix_causality",
    "certify_causal_conformal",
    "vovk_order_index",
    "vovk_quantile",
]


@functools.lru_cache(maxsize=4096)
def vovk_order_index(n: int, alpha: float) -> int:
    """Exact rational finite-sample conformal order index k = ceil((n+1)*(1-alpha)) (1-indexed)."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    a_f = float(alpha)
    if not 0.0 < a_f < 1.0:
        raise ValueError("alpha must lie strictly in (0, 1).")
    frac_level = Fraction(1, 1) - Fraction(repr(a_f))
    k = math.ceil((n + 1) * frac_level)
    return int(k)


def vovk_quantile(scores: Any, alpha: float, allow_infinite: bool = False) -> float:
    """Exact O(n) finite-sample Vovk conformal quantile using ``np.partition``.

    Raises ``ValueError`` when ``n < ceil(1/alpha) - 1`` unless ``allow_infinite=True``
    (in which case ``np.inf`` is returned — never a silent under-covering quantile).
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.size == 0 or not np.all(np.isfinite(s)):
        raise ValueError("Calibration scores must be non-empty finite numbers.")
    n = int(s.size)
    k = vovk_order_index(n, float(alpha))
    if k > n:
        if allow_infinite:
            return float("inf")
        min_n = math.ceil(1.0 / float(alpha)) - 1
        raise ValueError(
            f"Impossible finite-sample conformal coverage: n={n} calibration residuals "
            f"cannot certify level {1.0 - float(alpha):.2%} (need at least n >= {min_n})."
        )
    # 0-indexed k-th smallest element via O(n) selection
    return float(np.partition(s, k - 1)[k - 1])


@dataclass
class SplitConformalForecaster:
    """Strictly out-of-sample horizon-adaptive Split Conformal wrapper.

    Calibrates residuals ONLY on chronological walk-forward origins (never in-sample),
    computes horizon-specific Vovk order statistics, and rejects impossible sample sizes.
    """

    model_factory: Callable[[], Any]
    h: int
    n_windows: int = 20
    step: int = 1
    symmetric: bool = True

    def fit(self, y: Any) -> SplitConformalForecaster:
        arr = np.asarray(y, dtype=np.float64).ravel()
        n = arr.size
        h_int = int(self.h)
        nw = int(self.n_windows)
        st = max(1, int(self.step))
        needed = h_int + (nw - 1) * st
        if n <= needed + 4:
            raise ValueError(
                f"Series length {n} too short for h={h_int}, n_windows={nw}, step={st}."
            )
        first_origin = n - needed
        res_matrix = np.empty((nw, h_int), dtype=np.float64)
        for i in range(nw):
            origin = first_origin + i * st
            mdl = self.model_factory()
            mdl.fit(arr[:origin])
            fc = mdl.forecast(h=h_int)
            preds = np.asarray(fc.predictions if hasattr(fc, "predictions") else fc, dtype=np.float64).ravel()
            res_matrix[i, :] = arr[origin : origin + h_int] - preds[:h_int]
        self._residuals = res_matrix
        self._full_model = self.model_factory().fit(arr)
        self._y = arr
        return self

    def forecast(self, level: Sequence[float] = (80, 95)) -> dict[str, Any]:
        if not hasattr(self, "_full_model"):
            raise RuntimeError("Call fit() first.")
        fc = self._full_model.forecast(h=int(self.h))
        preds = np.asarray(fc.predictions if hasattr(fc, "predictions") else fc, dtype=np.float64).ravel()
        lvls = tuple(sorted(float(lv) for lv in level))
        lower: dict[int | float, np.ndarray] = {}
        upper: dict[int | float, np.ndarray] = {}
        for lv in lvls:
            alpha = 1.0 - lv / 100.0
            key: int | float = int(lv) if lv.is_integer() else lv
            lo = np.empty(int(self.h), dtype=np.float64)
            hi = np.empty(int(self.h), dtype=np.float64)
            for k in range(int(self.h)):
                if self.symmetric:
                    q = vovk_quantile(np.abs(self._residuals[:, k]), alpha)
                    lo[k] = preds[k] - q
                    hi[k] = preds[k] + q
                else:
                    q_lo = vovk_quantile(-self._residuals[:, k], alpha / 2.0)
                    q_hi = vovk_quantile(self._residuals[:, k], alpha / 2.0)
                    lo[k] = preds[k] - q_lo
                    hi[k] = preds[k] + q_hi
            lower[key] = lo
            upper[key] = hi
        return {"predictions": preds, "lower": lower, "upper": upper, "levels": lvls}


class HorizonAdaptiveConformal:
    """Strictly causal per-horizon finite-sample conformal interval calibrator.

    Calibrates exact Vovk order statistics independently for each forecast step
    ``k = 1..h`` (never freezing a single scalar width across horizons). Optionally
    normalizes residuals by a strictly causal local scale vector ``sigma_cal`` and
    rescales test intervals by ``sigma_test`` so heteroskedastic series stay sharp.
    """

    def __init__(
        self,
        symmetric: bool = True,
        allow_infinite: bool = False,
        min_scale: float = 1e-8,
    ) -> None:
        self.symmetric = bool(symmetric)
        self.allow_infinite = bool(allow_infinite)
        self.min_scale = float(min_scale)
        self._residuals: list[np.ndarray] | None = None
        self._scales: list[np.ndarray] | None = None

    def fit(
        self,
        residuals_by_horizon: Sequence[Any] | np.ndarray,
        scales_by_horizon: Sequence[Any] | np.ndarray | None = None,
    ) -> HorizonAdaptiveConformal:
        """Store strictly out-of-sample residuals grouped by forecast horizon.

        Parameters
        ----------
        residuals_by_horizon : 2D array ``(n_cal, h)`` or sequence of length ``h``
            Each entry ``k`` holds signed out-of-sample errors ``y_true - y_pred``
            for horizon ``k + 1``.
        scales_by_horizon : optional matching array/sequence of positive local scales
            Computed strictly causally at each calibration origin.
        """
        if isinstance(residuals_by_horizon, np.ndarray) and residuals_by_horizon.ndim == 2:
            res_list = [np.asarray(residuals_by_horizon[:, k], dtype=np.float64).ravel() for k in range(residuals_by_horizon.shape[1])]
        else:
            res_list = [np.asarray(r, dtype=np.float64).ravel() for r in residuals_by_horizon]
        if not res_list:
            raise ValueError("residuals_by_horizon must be non-empty.")

        scale_list: list[np.ndarray] | None = None
        if scales_by_horizon is not None:
            if isinstance(scales_by_horizon, np.ndarray) and scales_by_horizon.ndim == 2:
                scale_list = [np.asarray(scales_by_horizon[:, k], dtype=np.float64).ravel() for k in range(scales_by_horizon.shape[1])]
            else:
                scale_list = [np.asarray(s, dtype=np.float64).ravel() for s in scales_by_horizon]
            if len(scale_list) != len(res_list):
                raise ValueError("scales_by_horizon length must match residuals_by_horizon length.")

        norm_res: list[np.ndarray] = []
        for k, r in enumerate(res_list):
            if r.size == 0 or not np.all(np.isfinite(r)):
                raise ValueError(f"Horizon {k + 1} residuals must be non-empty and finite.")
            if scale_list is not None:
                sc = np.maximum(scale_list[k], self.min_scale)
                if sc.size != r.size or not np.all(np.isfinite(sc)):
                    raise ValueError(f"Horizon {k + 1} scales must be finite and match residual count.")
                norm_res.append(r / sc)
            else:
                norm_res.append(r)

        self._residuals = norm_res
        self._scales = scale_list
        self.calibration_counts_ = tuple(int(r.size) for r in norm_res)
        return self

    def predict_intervals(
        self,
        predictions: Any,
        level: Sequence[float] = (80, 95),
        test_scales: Any | None = None,
    ) -> tuple[np.ndarray, tuple[float, ...], dict[int | float, np.ndarray], dict[int | float, np.ndarray]]:
        """Return ``(intervals[h,2,L], levels, lower_dict, upper_dict)``."""
        if self._residuals is None:
            raise RuntimeError("Call fit() before predict_intervals().")
        preds = np.asarray(predictions, dtype=np.float64).ravel()
        h = preds.size
        if h > len(self._residuals):
            raise ValueError(
                f"Requested horizon h={h} exceeds calibrated horizons ({len(self._residuals)})."
            )
        if test_scales is not None:
            sc_test = np.maximum(np.asarray(test_scales, dtype=np.float64).ravel(), self.min_scale)
            if sc_test.size != h or not np.all(np.isfinite(sc_test)):
                raise ValueError("test_scales must be finite with length matching predictions.")
        else:
            sc_test = np.ones(h, dtype=np.float64)

        lvls = tuple(sorted(float(lv) for lv in level))
        iv = np.empty((h, 2, len(lvls)), dtype=np.float64)
        lower: dict[int | float, np.ndarray] = {}
        upper: dict[int | float, np.ndarray] = {}

        for k in range(h):
            r_k = self._residuals[k]
            prev_lo_rad = 0.0
            prev_hi_rad = 0.0
            for j, lv in enumerate(lvls):
                if not 0.0 < lv < 100.0:
                    raise ValueError(f"Coverage level must lie strictly in (0, 100), got {lv}.")
                alpha = 1.0 - lv / 100.0
                if self.symmetric:
                    q = vovk_quantile(np.abs(r_k), alpha, allow_infinite=self.allow_infinite)
                    lo_rad = max(q * sc_test[k], prev_lo_rad)
                    hi_rad = lo_rad
                else:
                    q_lo = max(0.0, vovk_quantile(-r_k, alpha / 2.0, allow_infinite=self.allow_infinite))
                    q_hi = max(0.0, vovk_quantile(r_k, alpha / 2.0, allow_infinite=self.allow_infinite))
                    lo_rad = max(q_lo * sc_test[k], prev_lo_rad)
                    hi_rad = max(q_hi * sc_test[k], prev_hi_rad)
                prev_lo_rad = lo_rad
                prev_hi_rad = hi_rad
                iv[k, 0, j] = preds[k] - lo_rad
                iv[k, 1, j] = preds[k] + hi_rad

        for j, lv in enumerate(lvls):
            key: int | float = int(lv) if lv.is_integer() else lv
            lower[key] = iv[:, 0, j]
            upper[key] = iv[:, 1, j]
        return iv, lvls, lower, upper


class ACIConformal:
    """Gibbs & Candes (2021) Adaptive Conformal Inference for non-stationary streams.

    Preserves the exact unbounded ``alpha_t`` update rule
        ``alpha_{t+1} = alpha_t + gamma * (alpha - err_t)``
    (never clipping ``alpha_t`` to [0, 1] inside the recurrence, which preserves
    the exact long-run O(1/(gamma * T)) coverage guarantee under arbitrary shift).
    """

    def __init__(self, alpha: float = 0.1, gamma: float = 0.01, window: int = 100) -> None:
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must lie in (0, 1).")
        if float(gamma) <= 0.0:
            raise ValueError("gamma must be > 0.")
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.window = int(window)
        self.alpha_t = float(alpha)
        self._scores: list[float] = []

    def calibrate(self, init_scores: Sequence[float]) -> ACIConformal:
        arr = np.asarray(init_scores, dtype=np.float64).ravel()
        self._scores = arr[-self.window :].tolist()
        self.alpha_t = self.alpha
        return self

    def current_radius(self) -> float:
        if not self._scores:
            return float("inf")
        if self.alpha_t <= 0.0:
            return float("inf")
        if self.alpha_t >= 1.0:
            return 0.0
        return vovk_quantile(self._scores, self.alpha_t, allow_infinite=True)

    def predict_and_update(self, y_pred: float, y_true: float) -> tuple[float, float, int]:
        """Emit interval BEFORE observing y_true, then update alpha_t and rolling score window."""
        radius = self.current_radius()
        lo = float(y_pred) - radius
        hi = float(y_pred) + radius
        err = 0 if (lo <= float(y_true) <= hi) else 1
        # Exact Gibbs-Candes unbounded state update
        self.alpha_t = self.alpha_t + self.gamma * (self.alpha - err)
        self._scores.append(abs(float(y_true) - float(y_pred)))
        if len(self._scores) > self.window:
            self._scores.pop(0)
        return lo, hi, err


class EnbPIForecaster:
    """Xu & Xie (2021) Ensemble Batch Prediction Intervals (out-of-bag LOO residuals)."""

    def __init__(self, alpha: float = 0.1, window: int | None = None) -> None:
        self.alpha = float(alpha)
        self.window = window
        self._loo_residuals: list[float] = []

    def fit_residuals(self, y_true: Any, oob_preds: Any) -> EnbPIForecaster:
        yt = np.asarray(y_true, dtype=np.float64).ravel()
        yp = np.asarray(oob_preds, dtype=np.float64).ravel()
        res = np.abs(yt - yp)
        if self.window is not None:
            res = res[-self.window :]
        self._loo_residuals = res.tolist()
        return self

    def predict_interval(self, y_pred: Any, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        a = self.alpha if alpha is None else float(alpha)
        q = vovk_quantile(self._loo_residuals, a, allow_infinite=False)
        yp = np.asarray(y_pred, dtype=np.float64).ravel()
        return yp - q, yp + q

    def update(self, y_true_batch: Any, y_pred_batch: Any) -> EnbPIForecaster:
        yt = np.asarray(y_true_batch, dtype=np.float64).ravel()
        yp = np.asarray(y_pred_batch, dtype=np.float64).ravel()
        new_res = np.abs(yt - yp).tolist()
        self._loo_residuals.extend(new_res)
        if self.window is not None and len(self._loo_residuals) > self.window:
            self._loo_residuals = self._loo_residuals[-self.window :]
        return self


class ConformalQuantileRegressor:
    """Romano, Patterson & Candes (2019) CQR calibrator with explicit monotonicity check."""

    def __init__(self, alpha: float = 0.1) -> None:
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must lie strictly in (0, 1).")
        self.alpha = float(alpha)
        self.q_hat_: float | None = None

    def calibrate(self, y_cal: Any, q_lo_cal: Any, q_hi_cal: Any) -> ConformalQuantileRegressor:
        yc = np.asarray(y_cal, dtype=np.float64).ravel()
        lo = np.asarray(q_lo_cal, dtype=np.float64).ravel()
        hi = np.asarray(q_hi_cal, dtype=np.float64).ravel()
        if np.any(lo > hi + 1e-12):
            raise ValueError(
                "Crossing base quantile predictions detected (q_lo > q_hi). "
                "Fix base quantile crossings explicitly before CQR calibration."
            )
        scores = np.maximum(lo - yc, yc - hi)
        self.q_hat_ = vovk_quantile(scores, self.alpha, allow_infinite=False)
        return self

    def predict_interval(self, q_lo: Any, q_hi: Any) -> tuple[np.ndarray, np.ndarray]:
        if self.q_hat_ is None:
            raise RuntimeError("Call calibrate() first.")
        lo = np.asarray(q_lo, dtype=np.float64).ravel()
        hi = np.asarray(q_hi, dtype=np.float64).ravel()
        if np.any(lo > hi + 1e-12):
            raise ValueError("Crossing test quantile predictions detected (q_lo > q_hi).")
        return lo - self.q_hat_, hi + self.q_hat_


_CAUSAL_EXPORTS = {
    "CausalAuditCheck",
    "CausalConformalCertificate",
    "audit_prefix_causality",
    "audit_batch_counterfactual",
    "audit_martingale_impossibility",
    "audit_calibration_causality",
    "certify_causal_conformal",
}


def __getattr__(name: str) -> Any:
    if name in _CAUSAL_EXPORTS:
        mod = importlib.import_module("conformalforecasting.causal_audit")
        obj = getattr(mod, name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module 'modernforecast.conformal' has no attribute {name!r}")
