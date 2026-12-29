"""Strictly causal temporal feature engineering and extrapolation risk diagnostics.

Pure-NumPy implementation guaranteeing zero future lookahead: every feature row
computed for forecast origin ``t`` reads strictly from ``y[:t]``.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "ExtrapolationReport",
    "TemporalFeatureBuilder",
    "assert_temporal_no_shuffle",
    "check_extrapolation_risk",
]

_VALID_STATS = {"mean", "std", "min", "max", "median"}


def assert_temporal_no_shuffle(shuffle: bool = False) -> None:
    """Reject random shuffling in temporal cross-validation splits."""
    if shuffle:
        raise ValueError(
            "Shuffled train/test or cross-validation splits are forbidden for time series. "
            "Use chronological rolling-origin or expanding-window splits instead."
        )


@dataclass(frozen=True)
class ExtrapolationReport:
    """Tree Extrapolation Cliff diagnostic comparing test covariates to training domain."""

    extrapolation_risk_flag: bool
    ood_fraction: float
    n_oob_features: int
    affected_features: tuple[str, ...]
    max_relative_overshoot: float
    feature_oob_mask: np.ndarray


def check_extrapolation_risk(
    X_train: Any,
    X_test: Any,
    feature_names: Sequence[str] | None = None,
    quantile_low: float = 0.0,
    quantile_high: float = 1.0,
    tol: float = 1e-12,
) -> ExtrapolationReport:
    """Flag test feature rows that lie outside the training covariate/lag domain.

    Tree ensembles (CatBoost, LightGBM, XGBoost) produce piecewise-constant
    predictions outside the observed training support — making domain breaches
    the primary silent failure mode under trend or regime shifts.
    """
    Xtr = np.asarray(X_train, dtype=np.float64)
    Xte = np.asarray(X_test, dtype=np.float64)
    if Xtr.ndim == 1:
        Xtr = Xtr[:, None]
    if Xte.ndim == 1:
        Xte = Xte[None, :]
    if Xtr.ndim != 2 or Xte.ndim != 2 or Xtr.shape[1] != Xte.shape[1]:
        raise ValueError("X_train and X_test must be 2D arrays with matching column count.")
    if Xtr.shape[0] < 1 or Xte.shape[0] < 1:
        raise ValueError("X_train and X_test must be non-empty.")

    n_feat = Xtr.shape[1]
    names = (
        tuple(feature_names)
        if feature_names is not None and len(feature_names) == n_feat
        else tuple(f"f_{j}" for j in range(n_feat))
    )

    if quantile_low <= 0.0 and quantile_high >= 1.0:
        lo = np.min(Xtr, axis=0)
        hi = np.max(Xtr, axis=0)
    else:
        lo = np.quantile(Xtr, float(quantile_low), axis=0)
        hi = np.quantile(Xtr, float(quantile_high), axis=0)

    below = Xte < (lo[None, :] - tol)
    above = Xte > (hi[None, :] + tol)
    oob_mat = below | above
    feat_mask = np.any(oob_mat, axis=0)
    row_oob = np.any(oob_mat, axis=1)

    span = np.maximum(hi - lo, 1e-12)
    overshoot_lo = np.maximum(0.0, lo[None, :] - Xte) / span[None, :]
    overshoot_hi = np.maximum(0.0, Xte - hi[None, :]) / span[None, :]
    max_over = float(np.max(np.maximum(overshoot_lo, overshoot_hi)))

    affected = tuple(names[j] for j in range(n_feat) if feat_mask[j])
    return ExtrapolationReport(
        extrapolation_risk_flag=bool(np.any(feat_mask)),
        ood_fraction=float(np.mean(row_oob)),
        n_oob_features=int(np.sum(feat_mask)),
        affected_features=affected,
        max_relative_overshoot=max_over,
        feature_oob_mask=feat_mask,
    )


def _extract_calendar_values(ts: Any) -> tuple[float, ...]:
    """Extract deterministic calendar numeric features from a timestamp scalar."""
    if isinstance(ts, np.datetime64):
        # Convert to Python datetime via UTC seconds precision safely
        py_ts = ts.astype("datetime64[s]").astype(object)
    else:
        py_ts = ts

    if isinstance(py_ts, (dt.datetime, dt.date)):
        doy = float(py_ts.timetuple().tm_yday)
        dow = float(py_ts.weekday())
        month = float(py_ts.month)
        day = float(py_ts.day)
        quarter = float((py_ts.month - 1) // 3 + 1)
        is_wknd = 1.0 if dow >= 5.0 else 0.0
        return (dow, day, month, quarter, is_wknd, doy)

    raise TypeError(
        f"Unsupported timestamp type {type(ts).__name__}; expected datetime, date, or np.datetime64."
    )


def _compute_stat(vec: np.ndarray, stat: str) -> float:
    if stat == "mean":
        return float(np.mean(vec))
    if stat == "std":
        return float(np.std(vec, ddof=0))
    if stat == "min":
        return float(np.min(vec))
    if stat == "max":
        return float(np.max(vec))
    if stat == "median":
        return float(np.median(vec))
    raise ValueError(f"Unsupported summary stat: {stat!r}. Choose from {sorted(_VALID_STATS)}.")


class TemporalFeatureBuilder:
    """Strictly causal lag, rolling, expanding, difference, calendar & Fourier features.

    Every feature row at forecast origin ``t`` (predicting target ``y[t + h - 1]``)
    reads strictly from ``y[:t]`` and known-ahead time coordinates at ``t`` (never
    ``y[t]`` or any future value).
    """

    def __init__(
        self,
        lags: Sequence[int] = (1, 2, 3),
        rolling_windows: Sequence[int] = (),
        rolling_stats: Sequence[str] = ("mean", "std"),
        expanding_stats: Sequence[str] = (),
        diffs: Sequence[int] = (),
        fourier_terms: Sequence[tuple[float, int]] = (),
        calendar_period: int | None = None,
        include_calendar: bool = False,
        include_time_index: bool = False,
    ) -> None:
        lags_t = tuple(int(lag) for lag in lags)
        if any(lag < 1 for lag in lags_t):
            raise ValueError("All lags must be integers >= 1.")
        rw_t = tuple(int(w) for w in rolling_windows)
        if any(w < 2 for w in rw_t):
            raise ValueError("All rolling_windows must be integers >= 2.")
        rs_t = tuple(str(s) for s in rolling_stats)
        if any(s not in _VALID_STATS for s in rs_t):
            raise ValueError(f"rolling_stats must be a subset of {sorted(_VALID_STATS)}.")
        es_t = tuple(str(s) for s in expanding_stats)
        if any(s not in _VALID_STATS for s in es_t):
            raise ValueError(f"expanding_stats must be a subset of {sorted(_VALID_STATS)}.")
        diffs_t = tuple(int(d) for d in diffs)
        if any(d < 1 for d in diffs_t):
            raise ValueError("All diffs must be integers >= 1.")
        ft_t = tuple((float(period), int(order)) for period, order in fourier_terms)
        if any(period <= 0.0 or order < 1 for period, order in ft_t):
            raise ValueError("Each fourier_terms entry must be (period > 0, order >= 1).")
        if calendar_period is not None and int(calendar_period) < 2:
            raise ValueError("calendar_period must be >= 2.")

        self.lags = lags_t
        self.rolling_windows = rw_t
        self.rolling_stats = rs_t
        self.expanding_stats = es_t
        self.diffs = diffs_t
        self.fourier_terms = ft_t
        self.calendar_period = int(calendar_period) if calendar_period is not None else None
        self.include_calendar = bool(include_calendar)
        self.include_time_index = bool(include_time_index)

        if not (
            self.lags
            or self.rolling_windows
            or self.expanding_stats
            or self.diffs
            or self.fourier_terms
            or self.calendar_period is not None
            or self.include_calendar
            or self.include_time_index
        ):
            raise ValueError("Enable at least one feature group in TemporalFeatureBuilder.")

    @property
    def min_history(self) -> int:
        """Minimum strictly past observation count required to compute a valid row."""
        reqs = [1]
        if self.lags:
            reqs.append(max(self.lags))
        if self.rolling_windows:
            reqs.append(max(self.rolling_windows))
        if self.diffs:
            reqs.append(max(self.diffs) + 1)
        if self.expanding_stats:
            reqs.append(2)
        return max(reqs)

    def get_feature_names(self, include_panel_id: bool = False) -> list[str]:
        names = [f"lag_{lag}" for lag in self.lags]
        for w in self.rolling_windows:
            for st in self.rolling_stats:
                names.append(f"roll_{w}_{st}")
        for st in self.expanding_stats:
            names.append(f"exp_{st}")
        for d in self.diffs:
            names.append(f"diff_{d}")
        for period, order in self.fourier_terms:
            p_lbl = int(period) if period.is_integer() else period
            for k in range(1, order + 1):
                names.append(f"fourier_sin_p{p_lbl}_k{k}")
                names.append(f"fourier_cos_p{p_lbl}_k{k}")
        if self.calendar_period is not None:
            names.extend([f"phase_p{self.calendar_period}", f"phase_sin_p{self.calendar_period}", f"phase_cos_p{self.calendar_period}"])
        if self.include_calendar:
            names.extend(["cal_dow", "cal_day", "cal_month", "cal_quarter", "cal_is_weekend", "cal_doy"])
        if self.include_time_index:
            names.append("time_index")
        if include_panel_id:
            names.append("panel_id")
        return names

    def transform_origin(
        self,
        history: Any,
        t_index: int | None = None,
        timestamp: Any | None = None,
        panel_id: float | None = None,
        horizon_step: int = 1,
    ) -> np.ndarray:
        """Compute one strictly causal feature row from ``history = y[:origin]``.

        Parameters
        ----------
        history : 1D array-like
            Strictly observed past series values ending at ``origin - 1``.
        t_index : int | None
            Integer coordinate of forecast origin ``origin`` (defaults to ``len(history)``).
        timestamp : datetime | date | np.datetime64 | None
            Optional timestamp aligned with the target step when ``include_calendar=True``.
        panel_id : int | float | None
            Optional numeric panel ID appended as final column.
        horizon_step : int, default=1
            1-indexed target lead time used only for deterministic known-ahead
            Fourier/calendar coordinates ``t_target = t_index + horizon_step - 1``.
        """
        hist = np.asarray(history, dtype=np.float64).ravel()
        if hist.size < self.min_history:
            raise ValueError(f"history length {hist.size} < min_history {self.min_history}.")
        if not np.all(np.isfinite(hist)):
            raise ValueError("history must contain only finite numbers.")

        t_orig = int(hist.size if t_index is None else t_index)
        t_coord = t_orig + max(1, int(horizon_step)) - 1
        feats: list[float] = []

        # 1. Strictly past lags
        for lag in self.lags:
            feats.append(float(hist[-lag]))

        # 2. Strictly past rolling window statistics (never touching y[origin])
        for w in self.rolling_windows:
            seg = hist[-w:]
            for st in self.rolling_stats:
                feats.append(_compute_stat(seg, st))

        # 3. Strictly past expanding statistics
        for st in self.expanding_stats:
            feats.append(_compute_stat(hist, st))

        # 4. Strictly past lag differences
        for d in self.diffs:
            feats.append(float(hist[-1] - hist[-1 - d]))

        # 5. Deterministic known-ahead Fourier harmonics
        for period, order in self.fourier_terms:
            for k in range(1, order + 1):
                angle = 2.0 * math.pi * k * t_coord / period
                feats.append(math.sin(angle))
                feats.append(math.cos(angle))

        # 6. Modular cycle phase
        if self.calendar_period is not None:
            p = float(self.calendar_period)
            phase = float(t_coord % self.calendar_period)
            angle = 2.0 * math.pi * phase / p
            feats.extend([phase / p, math.sin(angle), math.cos(angle)])

        # 7. Calendar timestamp features
        if self.include_calendar:
            if timestamp is None:
                raise ValueError("timestamp is required when include_calendar=True.")
            feats.extend(_extract_calendar_values(timestamp))

        # 8. Deterministic time index
        if self.include_time_index:
            feats.append(float(t_coord))

        if panel_id is not None:
            feats.append(float(panel_id))

        return np.asarray(feats, dtype=np.float64)

    def build_supervised(
        self,
        y: Any,
        horizon: int = 1,
        timestamps: Sequence[Any] | np.ndarray | None = None,
        panel_id: float | None = None,
        min_origin: int | None = None,
        max_origin: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Build strictly causal ``(X, y_target, origins, feature_names)`` for step ``horizon``.

        For every returned row ``i`` with origin ``t = origins[i]``:
        - ``X[i]`` is computed exclusively from ``y[:t]`` and known-ahead coordinates.
        - ``y_target[i]`` equals ``y[t + horizon - 1]``.
        """
        arr = np.asarray(y, dtype=np.float64).ravel()
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("y must be a non-empty 1D array of finite numbers.")
        h_int = int(horizon)
        if h_int < 1:
            raise ValueError("horizon must be >= 1.")
        if timestamps is not None and len(timestamps) != arr.size:
            raise ValueError("timestamps length must match y length.")
        if self.include_calendar and timestamps is None:
            raise ValueError("timestamps array is required when include_calendar=True.")

        start = self.min_history if min_origin is None else max(self.min_history, int(min_origin))
        end = arr.size - h_int + 1 if max_origin is None else min(arr.size - h_int + 1, int(max_origin))
        if end <= start:
            raise ValueError(
                f"Insufficient series length {arr.size} for min_origin={start}, horizon={h_int}."
            )

        origins = np.arange(start, end, dtype=np.int64)
        n_rows = origins.size
        f_names = self.get_feature_names(include_panel_id=panel_id is not None)
        X = np.empty((n_rows, len(f_names)), dtype=np.float64)
        y_target = np.empty(n_rows, dtype=np.float64)

        for i, orig in enumerate(origins):
            t = int(orig)
            target_idx = t + h_int - 1
            ts_val = timestamps[target_idx] if (self.include_calendar and timestamps is not None) else None
            X[i, :] = self.transform_origin(
                arr[:t],
                t_index=t,
                timestamp=ts_val,
                panel_id=panel_id,
                horizon_step=h_int,
            )
            y_target[i] = arr[target_idx]

        return X, y_target, origins, f_names

    def build_panel_supervised(
        self,
        series_map: Mapping[str, Any],
        horizon: int = 1,
        timestamps_map: Mapping[str, Sequence[Any] | np.ndarray] | None = None,
        panel_id_map: Mapping[str, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, int]]:
        """Build causal pooled supervised matrix across a panel of named series.

        Returns ``(X, y_target, origins, panel_codes, feature_names, id_to_code)``.
        """
        if not series_map:
            raise ValueError("series_map must be non-empty.")
        id_map = (
            dict(panel_id_map)
            if panel_id_map is not None
            else {sid: idx for idx, sid in enumerate(sorted(series_map.keys()))}
        )
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        origs: list[np.ndarray] = []
        pcodes: list[np.ndarray] = []
        f_names: list[str] = []

        for sid in sorted(series_map.keys()):
            ts_s = timestamps_map[sid] if timestamps_map and sid in timestamps_map else None
            code = id_map[sid]
            Xi, yi, oi, fn = self.build_supervised(
                series_map[sid], horizon=horizon, timestamps=ts_s, panel_id=code
            )
            xs.append(Xi)
            ys.append(yi)
            origs.append(oi)
            pcodes.append(np.full(oi.size, code, dtype=np.int64))
            f_names = fn

        return (
            np.vstack(xs),
            np.concatenate(ys),
            np.concatenate(origs),
            np.concatenate(pcodes),
            f_names,
            id_map,
        )
