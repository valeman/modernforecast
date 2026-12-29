"""Global & univariate ML forecasters with strict OOS horizon-dependent conformal intervals.

Provides:
- ``RidgeLagForecaster``: pure-NumPy closed-form standardized Ridge lag model (zero optional deps).
- ``CatBoostForecaster``: lazy CatBoost wrapper enforcing ``has_time=True`` by default.
- ``LightGBMForecaster``: lazy LightGBM wrapper with deterministic single-threaded defaults.
- ``XGBoostForecaster``: lazy XGBoost wrapper with deterministic single-threaded defaults.
- ``CustomLagForecaster``: generic adapter for any regressor exposing ``fit(X, y)`` / ``predict(X)``.

All forecasters support ``direct``, ``recursive``, and ``dirrec`` multi-step modes,
strictly chronological out-of-sample conformal calibration (never in-sample residuals),
exact Vovk ``ceil((n+1)(1-alpha))`` finite-sample quantiles per horizon, panel dicts,
and automatic Tree Extrapolation Cliff diagnostics (``extrapolation_risk_flag``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from modernforecast.conformal import vovk_quantile
from modernforecast.metrics import BacktestResult, rolling_origin_backtest
from modernforecast.ml.features import (
    ExtrapolationReport,
    TemporalFeatureBuilder,
    check_extrapolation_risk,
)

__all__ = [
    "CatBoostForecaster",
    "CustomLagForecaster",
    "LightGBMForecaster",
    "MLForecastOutput",
    "RidgeLagForecaster",
    "XGBoostForecaster",
]

_VALID_STRATEGIES = {"direct", "recursive", "dirrec"}


@dataclass
class MLForecastOutput:
    """Unified forecast output container for ML forecasters."""

    predictions: np.ndarray
    intervals: np.ndarray | None = None
    levels: tuple[float, ...] = ()
    lower: dict[int | float, np.ndarray] = field(default_factory=dict)
    upper: dict[int | float, np.ndarray] = field(default_factory=dict)
    horizon_widths: dict[int | float, np.ndarray] = field(default_factory=dict)
    extrapolation_risk_flag: bool = False
    extrapolation_report: ExtrapolationReport | None = None
    strategy: str = "direct"
    calibration_n: tuple[int, ...] = ()
    raw: Any = None


class _PureNumpyRidge:
    """Closed-form standardized Ridge regressor requiring only NumPy."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True) -> None:
        if float(alpha) < 0.0:
            raise ValueError("alpha must be >= 0.")
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)

    def fit(self, X: np.ndarray, y: np.ndarray) -> _PureNumpyRidge:
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64).ravel()
        if self.fit_intercept:
            self._x_mean = np.mean(Xa, axis=0)
            self._y_mean = float(np.mean(ya))
            Xc = Xa - self._x_mean
            yc = ya - self._y_mean
        else:
            self._x_mean = np.zeros(Xa.shape[1], dtype=np.float64)
            self._y_mean = 0.0
            Xc = Xa
            yc = ya
        scale = np.std(Xc, axis=0)
        self._x_scale = np.where(scale > 1e-12, scale, 1.0)
        Z = Xc / self._x_scale
        p = Z.shape[1]
        A = Z.T @ Z
        # Always add tiny ridge jitter if alpha == 0 and ill-conditioned
        reg = max(self.alpha, 1e-12)
        A[np.diag_indices(p)] += reg
        b = Z.T @ yc
        self._coef = np.linalg.solve(A, b)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        Z = (Xa - self._x_mean) / self._x_scale
        return self._y_mean + Z @ self._coef


class _CatBoostAdapter:
    """Thin wrapper converting float matrices + categorical panel-ID columns into CatBoost Pools."""

    def __init__(self, model: Any, cat_cols: list[int] | None = None) -> None:
        self._model = model
        self._cat_cols = list(cat_cols) if cat_cols else []

    def _to_pool_data(self, X: np.ndarray) -> Any:
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        if not self._cat_cols:
            return Xa
        X_obj = Xa.astype(object)
        for col in self._cat_cols:
            X_obj[:, col] = [round(v) for v in Xa[:, col]]
        return X_obj

    def fit(self, X: np.ndarray, y: np.ndarray, cat_features: list[int] | None = None) -> _CatBoostAdapter:
        if cat_features:
            self._cat_cols = list(cat_features)
        if self._cat_cols:
            from catboost import Pool

            pool = Pool(self._to_pool_data(X), y, cat_features=self._cat_cols)
            self._model.fit(pool)
        else:
            self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._cat_cols:
            from catboost import Pool

            pool = Pool(self._to_pool_data(X), cat_features=self._cat_cols)
            return np.asarray(self._model.predict(pool), dtype=np.float64).ravel()
        return np.asarray(self._model.predict(X), dtype=np.float64).ravel()


def _fit_estimator(
    est: Any,
    X: np.ndarray,
    y: np.ndarray,
    cat_cols: Sequence[int] | None = None,
) -> Any:
    if cat_cols and hasattr(est, "fit"):
        try:
            est.fit(X, y, cat_features=list(cat_cols))
            return est
        except TypeError:
            pass
    est.fit(X, y)
    return est


def _as_1d_series(y: Any) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Input series must be a non-empty 1D array of finite numbers.")
    return arr


def _build_direct_or_dirrec_models(
    y_train: np.ndarray,
    h: int,
    fb: TemporalFeatureBuilder,
    factory: Callable[[], Any],
    strategy: str,
    panel_id: float | None = None,
    cat_cols: Sequence[int] | None = None,
) -> tuple[list[Any], np.ndarray, list[str]]:
    """Fit horizon-specific models f_1..f_h strictly causally for Direct or DirRec."""
    models: list[Any] = []
    X_base_1, _, _, f_names = fb.build_supervised(y_train, horizon=1, panel_id=panel_id)
    prev_preds_by_origin: dict[int, list[float]] = {}

    for k in range(1, h + 1):
        Xk, yk, origs_k, _ = fb.build_supervised(y_train, horizon=k, panel_id=panel_id)
        if strategy == "dirrec" and k > 1:
            # Strictly causal augmentation: append earlier models' predictions from y[:origin]
            aug = np.array([prev_preds_by_origin[int(o)] for o in origs_k], dtype=np.float64)
            Xk_fit = np.hstack([Xk, aug])
        else:
            Xk_fit = Xk
        mdl = _fit_estimator(factory(), Xk_fit, yk, cat_cols=cat_cols)
        models.append(mdl)

        if strategy == "dirrec" and k < h:
            # Predict for all origins valid at step k + 1 using strictly y[:origin]
            valid_next = origs_k[origs_k + k < y_train.size]
            if valid_next.size > 0:
                mask = np.isin(origs_k, valid_next)
                X_pred = Xk_fit[mask]
                pk = np.asarray(mdl.predict(X_pred), dtype=np.float64).ravel()
                for o_val, p_val in zip(valid_next, pk):
                    prev_preds_by_origin.setdefault(int(o_val), []).append(float(p_val))

    return models, X_base_1, f_names


def _predict_direct_or_dirrec_batch(
    models: Sequence[Any],
    y_full: np.ndarray,
    origins: np.ndarray,
    fb: TemporalFeatureBuilder,
    strategy: str,
    panel_id: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict ``(len(origins), h)`` strictly from ``y_full[:origin]`` for each origin."""
    h = len(models)
    n_o = origins.size
    preds = np.empty((n_o, h), dtype=np.float64)
    f_names = fb.get_feature_names(include_panel_id=panel_id is not None)
    X_first = np.empty((n_o, len(f_names)), dtype=np.float64)
    prev_cols: list[np.ndarray] = []

    for k in range(1, h + 1):
        Xk = np.empty((n_o, len(f_names)), dtype=np.float64)
        for i, orig in enumerate(origins):
            t = int(orig)
            Xk[i, :] = fb.transform_origin(
                y_full[:t], t_index=t, panel_id=panel_id, horizon_step=k
            )
        if k == 1:
            X_first = Xk
        if strategy == "dirrec" and k > 1:
            X_in = np.hstack([Xk, np.column_stack(prev_cols)])
        else:
            X_in = Xk
        pk = np.asarray(models[k - 1].predict(X_in), dtype=np.float64).ravel()
        preds[:, k - 1] = pk
        if strategy == "dirrec":
            prev_cols.append(pk)

    return preds, X_first


def _predict_recursive_batch(
    model_1: Any,
    y_full: np.ndarray,
    origins: np.ndarray,
    h: int,
    fb: TemporalFeatureBuilder,
    panel_id: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized strictly causal recursive rollout from each origin in ``origins``."""
    n_o = origins.size
    preds = np.empty((n_o, h), dtype=np.float64)
    f_names = fb.get_feature_names(include_panel_id=panel_id is not None)
    min_h = fb.min_history
    # Keep per-origin rolling history strictly sliced from y_full[:origin]
    histories = [y_full[: int(o)].astype(np.float64, copy=True) for o in origins]
    # Keep expanding buffers only as long as needed if no expanding_stats
    needs_full = bool(fb.expanding_stats)
    X_first = np.empty((n_o, len(f_names)), dtype=np.float64)

    for k in range(h):
        Xk = np.empty((n_o, len(f_names)), dtype=np.float64)
        for i, orig in enumerate(origins):
            h_buf = histories[i]
            Xk[i, :] = fb.transform_origin(
                h_buf, t_index=int(orig) + k, panel_id=panel_id, horizon_step=1
            )
        if k == 0:
            X_first = Xk
        pk = np.asarray(model_1.predict(Xk), dtype=np.float64).ravel()
        preds[:, k] = pk
        if k < h - 1:
            for i in range(n_o):
                ext = np.append(histories[i], pk[i])
                if not needs_full and ext.size > min_h:
                    ext = ext[-min_h:]
                histories[i] = ext

    return preds, X_first


class _BaseLagMLForecaster:
    """Shared strict-causality ML forecasting engine with horizon-adaptive conformal intervals."""

    def __init__(
        self,
        lags: Sequence[int] = (1, 2, 3, 6, 12),
        rolling_windows: Sequence[int] = (),
        rolling_stats: Sequence[str] = ("mean", "std"),
        expanding_stats: Sequence[str] = (),
        diffs: Sequence[int] = (),
        fourier_terms: Sequence[tuple[float, int]] = (),
        calendar_period: int | None = None,
        include_time_index: bool = False,
        strategy: str = "direct",
        cal_fraction: float = 0.30,
        cal_horizon: int | None = None,
        refit_full: bool = True,
        symmetric: bool = True,
        allow_infinite: bool = False,
        feature_builder: TemporalFeatureBuilder | None = None,
    ) -> None:
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(f"strategy must be one of {sorted(_VALID_STRATEGIES)}, got {strategy!r}.")
        if not 0.0 < float(cal_fraction) < 0.8:
            raise ValueError("cal_fraction must lie strictly in (0, 0.8).")
        self.strategy = str(strategy)
        self.cal_fraction = float(cal_fraction)
        self.cal_horizon = int(cal_horizon) if cal_horizon is not None else None
        self.refit_full = bool(refit_full)
        self.symmetric = bool(symmetric)
        self.allow_infinite = bool(allow_infinite)
        self.feature_builder = feature_builder or TemporalFeatureBuilder(
            lags=lags,
            rolling_windows=rolling_windows,
            rolling_stats=rolling_stats,
            expanding_stats=expanding_stats,
            diffs=diffs,
            fourier_terms=fourier_terms,
            calendar_period=calendar_period,
            include_time_index=include_time_index,
        )
        self._y_train: np.ndarray | None = None
        self._panel_train: dict[str, np.ndarray] | None = None
        self._panel_id_map: dict[str, int] | None = None
        self._is_panel: bool = False
        self._cache: dict[int, dict[str, Any]] = {}
        self.extrapolation_risk_flag_: bool = False
        self.extrapolation_report_: ExtrapolationReport | None = None

    def _make_estimator(self) -> Any:
        raise NotImplementedError

    def _cat_feature_indices(self, feature_names: Sequence[str]) -> list[int] | None:
        return None

    def fit(self, y: Any) -> _BaseLagMLForecaster:
        """Fit on either a 1D series or a panel ``Mapping[str, array_like]``."""
        self._cache.clear()
        if isinstance(y, Mapping):
            if not y:
                raise ValueError("Panel series mapping must be non-empty.")
            panel = {str(k): _as_1d_series(v) for k, v in y.items()}
            min_len = min(arr.size for arr in panel.values())
            if min_len <= self.feature_builder.min_history + 2:
                raise ValueError(
                    f"Shortest panel series length {min_len} is too small for "
                    f"min_history={self.feature_builder.min_history}."
                )
            self._panel_train = panel
            self._panel_id_map = {sid: idx for idx, sid in enumerate(sorted(panel.keys()))}
            self._y_train = None
            self._is_panel = True
            if self.cal_horizon is not None:
                self._ensure_panel_fitted(self.cal_horizon)
        else:
            arr = _as_1d_series(y)
            if arr.size <= self.feature_builder.min_history + 2:
                raise ValueError(
                    f"Series length {arr.size} is too small for "
                    f"min_history={self.feature_builder.min_history}."
                )
            self._y_train = arr
            self._panel_train = None
            self._panel_id_map = None
            self._is_panel = False
            if self.cal_horizon is not None:
                self._ensure_univariate_fitted(self.cal_horizon)
        return self

    def _ensure_univariate_fitted(self, h: int) -> dict[str, Any]:
        if h in self._cache:
            return self._cache[h]
        assert self._y_train is not None
        y = self._y_train
        n = y.size
        fb = self.feature_builder
        min_fit_end = fb.min_history + h + 2
        cal_start = max(min_fit_end, math.floor(n * (1.0 - self.cal_fraction)))
        if cal_start >= n:
            raise ValueError(
                f"Series length {n} too short for strictly OOS calibration with "
                f"min_history={fb.min_history}, h={h}, cal_fraction={self.cal_fraction}."
            )
        y_fit = y[:cal_start]
        f_names = fb.get_feature_names(include_panel_id=False)

        # 1. Fit strictly on prefix y[:cal_start] and compute strictly OOS residuals per horizon
        if self.strategy == "recursive":
            X1, y1, _, _ = fb.build_supervised(y_fit, horizon=1)
            m1_cal = _fit_estimator(self._make_estimator(), X1, y1)
            cal_models: list[Any] = [m1_cal]
            X_train_ref = X1
            cal_origins = np.arange(cal_start, n, dtype=np.int64)
            preds_cal, _ = _predict_recursive_batch(m1_cal, y, cal_origins, h, fb)
        else:
            cal_models, X_train_ref, _ = _build_direct_or_dirrec_models(
                y_fit, h, fb, self._make_estimator, self.strategy
            )
            cal_origins = np.arange(cal_start, n, dtype=np.int64)
            preds_cal, _ = _predict_direct_or_dirrec_batch(
                cal_models, y, cal_origins, fb, self.strategy
            )

        res_by_h: list[np.ndarray] = []
        for k in range(h):
            valid_mask = (cal_origins + k) < n
            idx_t = cal_origins[valid_mask] + k
            if idx_t.size == 0:
                raise ValueError(
                    f"Zero calibration residuals available for horizon {k + 1} "
                    f"(series length={n}, cal_start={cal_start})."
                )
            res_by_h.append(y[idx_t] - preds_cal[valid_mask, k])

        # 2. Final forecasting model(s)
        if self.refit_full:
            if self.strategy == "recursive":
                Xf, yf, _, _ = fb.build_supervised(y, horizon=1)
                final_models: list[Any] = [_fit_estimator(self._make_estimator(), Xf, yf)]
                X_ref = Xf
            else:
                final_models, X_ref, _ = _build_direct_or_dirrec_models(
                    y, h, fb, self._make_estimator, self.strategy
                )
        else:
            final_models = cal_models
            X_ref = X_train_ref

        bundle = {
            "final_models": final_models,
            "res_by_h": res_by_h,
            "X_ref": X_ref,
            "feature_names": f_names,
            "cal_start": cal_start,
            "cal_counts": tuple(int(r.size) for r in res_by_h),
        }
        self._cache[h] = bundle
        return bundle

    def _fit_panel_bundle(
        self,
        panel: dict[str, np.ndarray],
        h: int,
        cal_cutoff_map: dict[str, int] | None,
    ) -> tuple[list[Any], np.ndarray, list[str]]:
        fb = self.feature_builder
        id_map = self._panel_id_map or {sid: i for i, sid in enumerate(sorted(panel.keys()))}
        sliced = {
            sid: (arr[: cal_cutoff_map[sid]] if cal_cutoff_map is not None else arr)
            for sid, arr in panel.items()
        }
        f_names = fb.get_feature_names(include_panel_id=True)
        cat_cols = self._cat_feature_indices(f_names)

        if self.strategy == "recursive":
            X1, y1, _, _, _, _ = fb.build_panel_supervised(sliced, horizon=1, panel_id_map=id_map)
            m1 = _fit_estimator(self._make_estimator(), X1, y1, cat_cols=cat_cols)
            return [m1], X1, f_names

        models: list[Any] = []
        X_ref = np.empty((0, len(f_names)), dtype=np.float64)
        prev_preds: dict[tuple[str, int], list[float]] = {}

        for k in range(1, h + 1):
            xs: list[np.ndarray] = []
            ys: list[np.ndarray] = []
            keys_k: list[tuple[str, int]] = []
            for sid in sorted(sliced.keys()):
                Xk, yk, origs_k, _ = fb.build_supervised(
                    sliced[sid], horizon=k, panel_id=id_map[sid]
                )
                if self.strategy == "dirrec" and k > 1:
                    aug = np.array([prev_preds[(sid, int(o))] for o in origs_k], dtype=np.float64)
                    Xk = np.hstack([Xk, aug])
                xs.append(Xk)
                ys.append(yk)
                keys_k.extend((sid, int(o)) for o in origs_k)
            Xk_all = np.vstack(xs)
            yk_all = np.concatenate(ys)
            if k == 1:
                X_ref = Xk_all
            mdl = _fit_estimator(self._make_estimator(), Xk_all, yk_all, cat_cols=cat_cols)
            models.append(mdl)

            if self.strategy == "dirrec" and k < h:
                pk_all = np.asarray(mdl.predict(Xk_all), dtype=np.float64).ravel()
                for (sid, o_val), p_val in zip(keys_k, pk_all):
                    if o_val + k < sliced[sid].size:
                        prev_preds.setdefault((sid, o_val), []).append(float(p_val))

        return models, X_ref, f_names

    def _ensure_panel_fitted(self, h: int) -> dict[str, Any]:
        if h in self._cache:
            return self._cache[h]
        assert self._panel_train is not None and self._panel_id_map is not None
        panel = self._panel_train
        id_map = self._panel_id_map
        fb = self.feature_builder

        cutoff_map: dict[str, int] = {}
        for sid, arr in panel.items():
            min_end = fb.min_history + h + 1
            cut = max(min_end, math.floor(arr.size * (1.0 - self.cal_fraction)))
            if cut >= arr.size:
                raise ValueError(f"Panel series {sid!r} (len={arr.size}) too short for h={h} OOS calibration.")
            cutoff_map[sid] = cut

        cal_models, X_ref_cal, f_names = self._fit_panel_bundle(panel, h, cutoff_map)
        res_buckets: list[list[float]] = [[] for _ in range(h)]
        for sid, arr in sorted(panel.items()):
            cut = cutoff_map[sid]
            origins = np.arange(cut, arr.size, dtype=np.int64)
            pid = float(id_map[sid])
            if self.strategy == "recursive":
                preds_c, _ = _predict_recursive_batch(cal_models[0], arr, origins, h, fb, panel_id=pid)
            else:
                preds_c, _ = _predict_direct_or_dirrec_batch(
                    cal_models, arr, origins, fb, self.strategy, panel_id=pid
                )
            for k in range(h):
                valid = (origins + k) < arr.size
                if np.any(valid):
                    errs = arr[origins[valid] + k] - preds_c[valid, k]
                    res_buckets[k].extend(errs.tolist())

        res_by_h = [np.asarray(b, dtype=np.float64) for b in res_buckets]
        if any(r.size == 0 for r in res_by_h):
            raise ValueError(f"Insufficient panel OOS residuals across all {h} horizons.")

        if self.refit_full:
            final_models, X_ref, _ = self._fit_panel_bundle(panel, h, None)
        else:
            final_models = cal_models
            X_ref = X_ref_cal

        bundle = {
            "final_models": final_models,
            "res_by_h": res_by_h,
            "X_ref": X_ref,
            "feature_names": f_names,
            "cal_counts": tuple(int(r.size) for r in res_by_h),
        }
        self._cache[h] = bundle
        return bundle

    def _build_intervals(
        self,
        preds: np.ndarray,
        res_by_h: Sequence[np.ndarray],
        level: Sequence[float] | None,
    ) -> tuple[
        np.ndarray | None,
        tuple[float, ...],
        dict[int | float, np.ndarray],
        dict[int | float, np.ndarray],
        dict[int | float, np.ndarray],
    ]:
        if not level:
            return None, (), {}, {}, {}
        lvls = tuple(sorted(float(lv) for lv in level))
        h = preds.size
        iv = np.empty((h, 2, len(lvls)), dtype=np.float64)
        lower: dict[int | float, np.ndarray] = {}
        upper: dict[int | float, np.ndarray] = {}
        widths: dict[int | float, np.ndarray] = {}

        for k in range(h):
            r_k = res_by_h[k]
            prev_lo_rad = 0.0
            prev_hi_rad = 0.0
            for j, lv in enumerate(lvls):
                if not 0.0 < lv < 100.0:
                    raise ValueError(f"Coverage level must lie strictly in (0, 100), got {lv}.")
                alpha = 1.0 - lv / 100.0
                if self.symmetric:
                    q = vovk_quantile(np.abs(r_k), alpha, allow_infinite=self.allow_infinite)
                    lo_rad = max(q, prev_lo_rad)
                    hi_rad = lo_rad
                else:
                    q_lo = max(0.0, vovk_quantile(-r_k, alpha / 2.0, allow_infinite=self.allow_infinite))
                    q_hi = max(0.0, vovk_quantile(r_k, alpha / 2.0, allow_infinite=self.allow_infinite))
                    lo_rad = max(q_lo, prev_lo_rad)
                    hi_rad = max(q_hi, prev_hi_rad)
                prev_lo_rad = lo_rad
                prev_hi_rad = hi_rad
                iv[k, 0, j] = preds[k] - lo_rad
                iv[k, 1, j] = preds[k] + hi_rad

        for j, lv in enumerate(lvls):
            key: int | float = int(lv) if lv.is_integer() else lv
            lower[key] = iv[:, 0, j]
            upper[key] = iv[:, 1, j]
            widths[key] = upper[key] - lower[key]
        return iv, lvls, lower, upper, widths

    def forecast(
        self,
        h: int,
        level: Sequence[float] | None = None,
        series_id: str | None = None,
    ) -> MLForecastOutput | dict[str, MLForecastOutput]:
        """Generate h-step point forecasts, horizon-adaptive conformal intervals & OOD flags."""
        if self._y_train is None and self._panel_train is None:
            raise RuntimeError("Call fit() before forecast().")
        h_int = int(h)
        if h_int < 1:
            raise ValueError("h must be >= 1.")

        if self._is_panel:
            assert self._panel_train is not None and self._panel_id_map is not None
            bundle = self._ensure_panel_fitted(h_int)
            target_ids = [series_id] if series_id is not None else sorted(self._panel_train.keys())
            outputs: dict[str, MLForecastOutput] = {}
            for sid in target_ids:
                if sid not in self._panel_train:
                    raise KeyError(f"Unknown panel series_id {sid!r}.")
                arr = self._panel_train[sid]
                pid = float(self._panel_id_map[sid])
                origins = np.array([arr.size], dtype=np.int64)
                if self.strategy == "recursive":
                    p_mat, X_te = _predict_recursive_batch(
                        bundle["final_models"][0], arr, origins, h_int, self.feature_builder, panel_id=pid
                    )
                else:
                    p_mat, X_te = _predict_direct_or_dirrec_batch(
                        bundle["final_models"], arr, origins, self.feature_builder, self.strategy, panel_id=pid
                    )
                preds = p_mat[0]
                ext_rep = check_extrapolation_risk(
                    bundle["X_ref"], X_te, feature_names=bundle["feature_names"]
                )
                iv, lvls, lo, hi, wid = self._build_intervals(preds, bundle["res_by_h"], level)
                outputs[sid] = MLForecastOutput(
                    predictions=preds,
                    intervals=iv,
                    levels=lvls,
                    lower=lo,
                    upper=hi,
                    horizon_widths=wid,
                    extrapolation_risk_flag=ext_rep.extrapolation_risk_flag,
                    extrapolation_report=ext_rep,
                    strategy=self.strategy,
                    calibration_n=bundle["cal_counts"],
                )
            if series_id is not None:
                res = outputs[series_id]
                self.extrapolation_risk_flag_ = res.extrapolation_risk_flag
                self.extrapolation_report_ = res.extrapolation_report
                return res
            return outputs

        assert self._y_train is not None
        bundle = self._ensure_univariate_fitted(h_int)
        origins = np.array([self._y_train.size], dtype=np.int64)
        if self.strategy == "recursive":
            p_mat, X_te = _predict_recursive_batch(
                bundle["final_models"][0], self._y_train, origins, h_int, self.feature_builder
            )
        else:
            p_mat, X_te = _predict_direct_or_dirrec_batch(
                bundle["final_models"], self._y_train, origins, self.feature_builder, self.strategy
            )
        preds = p_mat[0]
        ext_rep = check_extrapolation_risk(
            bundle["X_ref"], X_te, feature_names=bundle["feature_names"]
        )
        self.extrapolation_risk_flag_ = ext_rep.extrapolation_risk_flag
        self.extrapolation_report_ = ext_rep
        iv, lvls, lo, hi, wid = self._build_intervals(preds, bundle["res_by_h"], level)
        return MLForecastOutput(
            predictions=preds,
            intervals=iv,
            levels=lvls,
            lower=lo,
            upper=hi,
            horizon_widths=wid,
            extrapolation_risk_flag=ext_rep.extrapolation_risk_flag,
            extrapolation_report=ext_rep,
            strategy=self.strategy,
            calibration_n=bundle["cal_counts"],
        )

    def backtest(
        self,
        y: Any,
        h: int,
        initial_window: int,
        step: int = 1,
        embargo: int = 0,
        season_length: int = 1,
        level: Sequence[float] | None = (80, 95),
        window_type: str = "expanding",
    ) -> BacktestResult:
        """Run strict chronological rolling-origin backtesting on this configuration."""
        return rolling_origin_backtest(
            y=y,
            model_factory=self._clone_empty,
            h=h,
            initial_window=initial_window,
            step=step,
            embargo=embargo,
            season_length=season_length,
            level=level,
            window_type=window_type,
        )

    def _clone_empty(self) -> _BaseLagMLForecaster:
        raise NotImplementedError


class RidgeLagForecaster(_BaseLagMLForecaster):
    """Pure-NumPy closed-form standardized Ridge lag forecaster (zero optional deps)."""

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)
        self._kwargs = dict(kwargs)

    def _make_estimator(self) -> Any:
        return _PureNumpyRidge(alpha=self.alpha, fit_intercept=self.fit_intercept)

    def _clone_empty(self) -> RidgeLagForecaster:
        return RidgeLagForecaster(
            alpha=self.alpha,
            fit_intercept=self.fit_intercept,
            **self._kwargs,
        )


class CustomLagForecaster(_BaseLagMLForecaster):
    """Adapter wrapping any regressor factory exposing ``fit(X, y)`` / ``predict(X)``."""

    def __init__(self, estimator_factory: Callable[[], Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.estimator_factory = estimator_factory
        self._kwargs = dict(kwargs)

    def _make_estimator(self) -> Any:
        return self.estimator_factory()

    def _clone_empty(self) -> CustomLagForecaster:
        return CustomLagForecaster(self.estimator_factory, **self._kwargs)


class CatBoostForecaster(_BaseLagMLForecaster):
    """Temporal CatBoost forecaster enforcing ``has_time=True`` by default."""

    def __init__(
        self,
        iterations: int = 300,
        depth: int = 6,
        learning_rate: float = 0.05,
        has_time: bool = True,
        allow_non_temporal: bool = False,
        random_seed: int = 42,
        thread_count: int = 1,
        catboost_params: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not has_time and not allow_non_temporal:
            raise ValueError(
                "CatBoostForecaster requires has_time=True for temporal ordered boosting. "
                "Set allow_non_temporal=True only if you explicitly accept non-temporal splits."
            )
        extra_params = dict(catboost_params) if catboost_params else {}
        if extra_params.get("has_time") is False and not allow_non_temporal:
            raise ValueError(
                "catboost_params with has_time=False is blocked by temporal safety guard."
            )
        super().__init__(**kwargs)
        self.iterations = int(iterations)
        self.depth = int(depth)
        self.learning_rate = float(learning_rate)
        self.has_time = bool(has_time)
        self.allow_non_temporal = bool(allow_non_temporal)
        self.random_seed = int(random_seed)
        self.thread_count = int(thread_count)
        self.catboost_params = extra_params
        self._kwargs = dict(kwargs)

    def _cat_feature_indices(self, feature_names: Sequence[str]) -> list[int] | None:
        if "panel_id" in feature_names:
            return [feature_names.index("panel_id")]
        return None

    def _make_estimator(self) -> Any:
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError(
                "CatBoostForecaster requires optional dependency 'catboost'. "
                "Install with: pip install 'modernforecast[ml]'"
            ) from exc
        params: dict[str, Any] = {
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "has_time": self.has_time,
            "random_seed": self.random_seed,
            "thread_count": self.thread_count,
            "verbose": 0,
            "allow_writing_files": False,
        }
        params.update(self.catboost_params)
        params["has_time"] = self.has_time
        return _CatBoostAdapter(CatBoostRegressor(**params))

    def _clone_empty(self) -> CatBoostForecaster:
        return CatBoostForecaster(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            has_time=self.has_time,
            allow_non_temporal=self.allow_non_temporal,
            random_seed=self.random_seed,
            thread_count=self.thread_count,
            catboost_params=self.catboost_params,
            **self._kwargs,
        )


class LightGBMForecaster(_BaseLagMLForecaster):
    """Deterministic lazy-loaded LightGBM lag forecaster with OOS conformal intervals."""

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        random_state: int = 42,
        n_jobs: int = 1,
        lgbm_params: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)
        self.lgbm_params = dict(lgbm_params) if lgbm_params else {}
        self._kwargs = dict(kwargs)

    def _make_estimator(self) -> Any:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "LightGBMForecaster requires optional dependency 'lightgbm'. "
                "Install with: pip install 'modernforecast[ml]'"
            ) from exc
        params: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbose": -1,
            "min_child_samples": 5,
        }
        params.update(self.lgbm_params)
        try:
            return lgb.LGBMRegressor(**params)
        except (ImportError, ModuleNotFoundError, AttributeError, TypeError, lgb.basic.LightGBMError):
            # Native C-API fallback when lightgbm is installed without scikit-learn
            num_boost_round = int(params.pop("n_estimators", self.n_estimators))
            native_params = {
                "objective": params.pop("objective", "regression"),
                "learning_rate": params.pop("learning_rate", self.learning_rate),
                "num_leaves": params.pop("num_leaves", self.num_leaves),
                "seed": params.pop("random_state", self.random_state),
                "num_threads": params.pop("n_jobs", self.n_jobs),
                "verbose": -1,
                "min_data_in_leaf": params.pop("min_child_samples", 5),
                **params,
            }

            class _NativeLGBMAdapter:
                def fit(self, X: np.ndarray, y: np.ndarray) -> Any:
                    ds = lgb.Dataset(np.asarray(X, dtype=np.float64), label=np.asarray(y, dtype=np.float64).ravel())
                    self._booster = lgb.train(native_params, ds, num_boost_round=num_boost_round)
                    return self

                def predict(self, X: np.ndarray) -> np.ndarray:
                    Xa = np.asarray(X, dtype=np.float64)
                    if Xa.ndim == 1:
                        Xa = Xa[None, :]
                    return np.asarray(self._booster.predict(Xa), dtype=np.float64).ravel()

            return _NativeLGBMAdapter()

    def _clone_empty(self) -> LightGBMForecaster:
        return LightGBMForecaster(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            lgbm_params=self.lgbm_params,
            **self._kwargs,
        )


class XGBoostForecaster(_BaseLagMLForecaster):
    """Deterministic lazy-loaded XGBoost lag forecaster with OOS conformal intervals."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        random_state: int = 42,
        n_jobs: int = 1,
        xgb_params: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)
        self.xgb_params = dict(xgb_params) if xgb_params else {}
        self._kwargs = dict(kwargs)

    def _make_estimator(self) -> Any:
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "XGBoostForecaster requires optional dependency 'xgboost'. "
                "Install with: pip install 'modernforecast[ml]'"
            ) from exc
        params: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbosity": 0,
        }
        params.update(self.xgb_params)
        return XGBRegressor(**params)

    def _clone_empty(self) -> XGBoostForecaster:
        return XGBoostForecaster(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            xgb_params=self.xgb_params,
            **self._kwargs,
        )
