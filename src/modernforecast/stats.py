"""Classical, statistical, ETS, ARIMA, intermittent, MSSA & fast baseline models.

Uses PEP 562 lazy loading so ``import modernforecast.stats`` completes in
milliseconds without triggering JIT compilation until a JIT-backed model is
explicitly instantiated. All seasonal models accept a unified ``season_length``
keyword argument and return results exposing ``.predictions``, ``.intervals``,
``.lower[level]``, and ``.upper[level]``.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from conformalforecasting._base import UnivariateResult
    from conformalforecasting.auto import (
        ConformalAutoARIMA as AutoARIMA,
    )
    from conformalforecasting.auto import (
        ConformalAutoForecast as AutoForecast,
    )
    from conformalforecasting.auto import (
        ConformalAutoMFLES as AutoMFLES,
    )
    from conformalforecasting.auto import (
        ConformalAutoTBATS as AutoTBATS,
    )
    from conformalforecasting.auto import (
        ConformalAutoTheta as AutoTheta,
    )
    from conformalforecasting.ets import (
        ConformalAutoETS as AutoETS,
    )
    from conformalforecasting.ets import (
        ConformalDampedHolt as DampedHolt,
    )
    from conformalforecasting.ets import (
        ConformalHolt as Holt,
    )
    from conformalforecasting.ets import (
        ConformalHoltWinters as HoltWinters,
    )
    from conformalforecasting.ets import (
        ConformalMSTL as MSTL,
    )
    from conformalforecasting.ets import (
        ConformalMultHoltWinters as MultHoltWinters,
    )
    from conformalforecasting.ets import (
        ConformalSES as SES,
    )
    from conformalforecasting.ets import (
        ConformalSTLF as STLF,
    )
    from conformalforecasting.ets import (
        ConformalTBATS as TBATS,
    )
    from conformalforecasting.ets import (
        ConformalTheta as Theta,
    )
    from conformalforecasting.ets import (
        ForecastResult,
    )
    from conformalforecasting.intermittent import (
        ConformalADIDA as ADIDA,
    )
    from conformalforecasting.intermittent import (
        ConformalAutoIntermittent as AutoIntermittent,
    )
    from conformalforecasting.intermittent import (
        ConformalCrostonClassic as CrostonClassic,
    )
    from conformalforecasting.intermittent import (
        ConformalCrostonOptimized as CrostonOptimized,
    )
    from conformalforecasting.intermittent import (
        ConformalCrostonSBA as CrostonSBA,
    )
    from conformalforecasting.intermittent import (
        ConformalIMAPA as IMAPA,
    )
    from conformalforecasting.intermittent import (
        ConformalRenewal as Renewal,
    )
    from conformalforecasting.intermittent import (
        ConformalTSB as TSB,
    )
    from conformalforecasting.mssa import (
        ConformalMSSA as MSSA,
    )
    from conformalforecasting.mssa import (
        ConformalSSA as SSA,
    )
    from conformalforecasting.nbeats import (
        ConformalNBEATS as NBEATS,
    )
    from conformalforecasting.nbeats import (
        ConformalNHITS as NHITS,
    )
    from conformalforecasting.panel import ConformalForecast as PanelForecaster
    from conformalforecasting.scum import (
        ConformalAutoCES as AutoCES,
    )
    from conformalforecasting.scum import (
        ConformalSCUM as SCUM,
    )


@dataclass
class ForecastOutput:
    """Unified forecast output container with convenient level indexing.

    Attributes
    ----------
    predictions : np.ndarray
        Point forecast vector of shape ``(h,)``.
    intervals : np.ndarray | None
        Interval array of shape ``(h, 2, L)`` where ``intervals[:, 0, j]`` is
        the lower bound and ``intervals[:, 1, j]`` is the upper bound for
        ``levels[j]``.
    levels : tuple[float, ...]
        Nominal coverage percentages in ascending order (e.g., ``(80, 95)``).
    lower : dict[int | float, np.ndarray]
        Mapping from nominal coverage level to lower bound array ``(h,)``.
    upper : dict[int | float, np.ndarray]
        Mapping from nominal coverage level to upper bound array ``(h,)``.
    raw : Any
        Underlying backend result object, if any.
    """

    predictions: np.ndarray
    intervals: np.ndarray | None = None
    levels: tuple[float, ...] = ()
    lower: dict[int | float, np.ndarray] = field(default_factory=dict)
    upper: dict[int | float, np.ndarray] = field(default_factory=dict)
    raw: Any = None


def _wrap_result(res: Any, levels: Sequence[float] | None) -> ForecastOutput:
    preds = np.asarray(res.predictions, dtype=np.float64).ravel()
    iv = getattr(res, "intervals", None)
    lvls = tuple(levels) if levels is not None else tuple(getattr(res, "levels", ()))
    lower: dict[int | float, np.ndarray] = {}
    upper: dict[int | float, np.ndarray] = {}
    if iv is not None:
        iv_arr = np.asarray(iv, dtype=np.float64)
        if iv_arr.ndim == 2 and len(lvls) == 1:
            iv_arr = iv_arr[:, :, None]
        for j, lv in enumerate(lvls):
            key: int | float = int(lv) if float(lv).is_integer() else float(lv)
            lower[key] = iv_arr[:, 0, j]
            upper[key] = iv_arr[:, 1, j]
        iv = iv_arr
    return ForecastOutput(
        predictions=preds,
        intervals=iv,
        levels=lvls,
        lower=lower,
        upper=upper,
        raw=res,
    )


def _as_series(y: Any) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Input series must be a non-empty 1D array of finite numbers.")
    return arr


def _conformal_horizon_intervals(
    y: np.ndarray,
    h: int,
    level: Sequence[float] | None,
    step_fn,
    min_train: int,
) -> tuple[np.ndarray | None, tuple[float, ...]]:
    """Strictly out-of-sample rolling-origin finite-sample Vovk intervals per horizon."""
    if not level:
        return None, ()
    from modernforecast.conformal import vovk_quantile

    lvls = tuple(sorted(float(lv) for lv in level))
    n = y.size
    h_int = int(h)
    max_origins = n - min_train - 1
    if max_origins < 1:
        raise ValueError(
            f"Series length {n} is too short for strictly out-of-sample conformal "
            f"calibration (need > {min_train + 1})."
        )
    # Collect strictly causal h-step absolute errors across expanding origins
    errs_by_h: list[list[float]] = [[] for _ in range(h_int)]
    for origin in range(min_train, n):
        max_k = min(h_int, n - origin)
        if max_k < 1:
            continue
        yhat = step_fn(y[:origin], max_k)
        for k in range(max_k):
            errs_by_h[k].append(abs(float(y[origin + k] - yhat[k])))

    preds_final = step_fn(y, h_int)
    iv = np.empty((h_int, 2, len(lvls)), dtype=np.float64)
    for k in range(h_int):
        scores = np.asarray(errs_by_h[k] if errs_by_h[k] else errs_by_h[0], dtype=np.float64)
        prev_q = 0.0
        for j, lv in enumerate(lvls):
            alpha = 1.0 - lv / 100.0
            q = vovk_quantile(scores, alpha, allow_infinite=False)
            q = max(q, prev_q)
            prev_q = q
            iv[k, 0, j] = preds_final[k] - q
            iv[k, 1, j] = preds_final[k] + q
    return iv, lvls


class Naive:
    """Random-walk (last-value) benchmark forecaster with out-of-sample conformal intervals."""

    def __init__(self) -> None:
        self._y: np.ndarray | None = None

    def fit(self, y: Any) -> Naive:
        self._y = _as_series(y)
        return self

    @staticmethod
    def _point(hist: np.ndarray, h: int) -> np.ndarray:
        return np.full(h, float(hist[-1]), dtype=np.float64)

    def forecast(self, h: int, level: Sequence[float] | None = None) -> ForecastOutput:
        if self._y is None:
            raise RuntimeError("Call fit() before forecast().")
        preds = self._point(self._y, int(h))
        iv, lvls = _conformal_horizon_intervals(self._y, int(h), level, self._point, min_train=1)
        return _wrap_result(ForecastOutput(predictions=preds, intervals=iv, levels=lvls), lvls)


class SeasonalNaive:
    """Seasonal naive benchmark forecaster with out-of-sample conformal intervals."""

    def __init__(self, season_length: int = 1) -> None:
        if int(season_length) < 1:
            raise ValueError("season_length must be >= 1.")
        self.season_length = int(season_length)
        self._y: np.ndarray | None = None

    def fit(self, y: Any) -> SeasonalNaive:
        arr = _as_series(y)
        if arr.size < self.season_length:
            raise ValueError(
                f"Series length {arr.size} < season_length {self.season_length}."
            )
        self._y = arr
        return self

    def _point(self, hist: np.ndarray, h: int) -> np.ndarray:
        m = self.season_length
        tail = hist[-m:]
        idx = np.arange(h) % m
        return tail[idx].astype(np.float64, copy=True)

    def forecast(self, h: int, level: Sequence[float] | None = None) -> ForecastOutput:
        if self._y is None:
            raise RuntimeError("Call fit() before forecast().")
        preds = self._point(self._y, int(h))
        iv, lvls = _conformal_horizon_intervals(
            self._y, int(h), level, self._point, min_train=self.season_length
        )
        return _wrap_result(ForecastOutput(predictions=preds, intervals=iv, levels=lvls), lvls)


class Drift:
    """Random-walk-with-drift benchmark forecaster with out-of-sample conformal intervals."""

    def __init__(self) -> None:
        self._y: np.ndarray | None = None

    def fit(self, y: Any) -> Drift:
        arr = _as_series(y)
        if arr.size < 2:
            raise ValueError("Drift requires at least 2 observations.")
        self._y = arr
        return self

    @staticmethod
    def _point(hist: np.ndarray, h: int) -> np.ndarray:
        slope = (float(hist[-1]) - float(hist[0])) / max(1, hist.size - 1)
        steps = np.arange(1, h + 1, dtype=np.float64)
        return float(hist[-1]) + slope * steps

    def forecast(self, h: int, level: Sequence[float] | None = None) -> ForecastOutput:
        if self._y is None:
            raise RuntimeError("Call fit() before forecast().")
        preds = self._point(self._y, int(h))
        iv, lvls = _conformal_horizon_intervals(self._y, int(h), level, self._point, min_train=2)
        return _wrap_result(ForecastOutput(predictions=preds, intervals=iv, levels=lvls), lvls)


class MovingAverage:
    """Simple trailing moving-average benchmark forecaster."""

    def __init__(self, window: int = 3) -> None:
        if int(window) < 1:
            raise ValueError("window must be >= 1.")
        self.window = int(window)
        self._y: np.ndarray | None = None

    def fit(self, y: Any) -> MovingAverage:
        arr = _as_series(y)
        if arr.size < self.window:
            raise ValueError(f"Series length {arr.size} < window {self.window}.")
        self._y = arr
        return self

    def _point(self, hist: np.ndarray, h: int) -> np.ndarray:
        val = float(np.mean(hist[-self.window :]))
        return np.full(h, val, dtype=np.float64)

    def forecast(self, h: int, level: Sequence[float] | None = None) -> ForecastOutput:
        if self._y is None:
            raise RuntimeError("Call fit() before forecast().")
        preds = self._point(self._y, int(h))
        iv, lvls = _conformal_horizon_intervals(
            self._y, int(h), level, self._point, min_train=self.window
        )
        return _wrap_result(ForecastOutput(predictions=preds, intervals=iv, levels=lvls), lvls)


# Map public names to (conformalforecasting submodule, class name, uses_seasonal_period_kwarg)
_BACKEND_MAP: dict[str, tuple[str, str, bool]] = {
    "PanelForecaster": ("conformalforecasting.panel", "ConformalForecast", False),
    "ForecastResult": ("conformalforecasting.ets", "ForecastResult", False),
    "UnivariateResult": ("conformalforecasting._base", "UnivariateResult", False),
    "AutoForecast": ("conformalforecasting.auto", "ConformalAutoForecast", False),
    "AutoARIMA": ("conformalforecasting.auto", "ConformalAutoARIMA", False),
    "AutoTheta": ("conformalforecasting.auto", "ConformalAutoTheta", False),
    "AutoMFLES": ("conformalforecasting.auto", "ConformalAutoMFLES", False),
    "AutoTBATS": ("conformalforecasting.auto", "ConformalAutoTBATS", False),
    "AutoCES": ("conformalforecasting.scum", "ConformalAutoCES", False),
    "SCUM": ("conformalforecasting.scum", "ConformalSCUM", False),
    "AutoETS": ("conformalforecasting.ets", "ConformalAutoETS", True),
    "SES": ("conformalforecasting.ets", "ConformalSES", False),
    "Holt": ("conformalforecasting.ets", "ConformalHolt", False),
    "DampedHolt": ("conformalforecasting.ets", "ConformalDampedHolt", False),
    "HoltWinters": ("conformalforecasting.ets", "ConformalHoltWinters", True),
    "MultHoltWinters": ("conformalforecasting.ets", "ConformalMultHoltWinters", True),
    "STLF": ("conformalforecasting.ets", "ConformalSTLF", True),
    "MSTL": ("conformalforecasting.ets", "ConformalMSTL", True),
    "Theta": ("conformalforecasting.ets", "ConformalTheta", True),
    "TBATS": ("conformalforecasting.ets", "ConformalTBATS", True),
    "CrostonClassic": ("conformalforecasting.intermittent", "ConformalCrostonClassic", False),
    "CrostonOptimized": ("conformalforecasting.intermittent", "ConformalCrostonOptimized", False),
    "CrostonSBA": ("conformalforecasting.intermittent", "ConformalCrostonSBA", False),
    "TSB": ("conformalforecasting.intermittent", "ConformalTSB", False),
    "ADIDA": ("conformalforecasting.intermittent", "ConformalADIDA", False),
    "IMAPA": ("conformalforecasting.intermittent", "ConformalIMAPA", False),
    "Renewal": ("conformalforecasting.intermittent", "ConformalRenewal", False),
    "AutoIntermittent": ("conformalforecasting.intermittent", "ConformalAutoIntermittent", False),
    "MSSA": ("conformalforecasting.mssa", "ConformalMSSA", False),
    "SSA": ("conformalforecasting.mssa", "ConformalSSA", False),
    "NBEATS": ("conformalforecasting.nbeats", "ConformalNBEATS", False),
    "NHITS": ("conformalforecasting.nbeats", "ConformalNHITS", False),
}


def _make_unified_wrapper(public_name: str, backend_cls: type, maps_season_length: bool) -> type:
    """Wrap a backend forecaster so ``season_length`` and ``.lower``/``.upper`` work uniformly."""
    import inspect

    sig_params = set(inspect.signature(backend_cls.__init__).parameters.keys())
    if "seasonal_periods" in sig_params:
        target_season_kw = "seasonal_periods"
    elif "seasonal_period" in sig_params and maps_season_length:
        target_season_kw = "seasonal_period"
    elif "season_length" in sig_params:
        target_season_kw = "season_length"
    elif "seasonal_period" in sig_params:
        target_season_kw = "seasonal_period"
    else:
        target_season_kw = None

    class _UnifiedForecaster:
        _backend_class = backend_cls

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if target_season_kw is not None:
                for alias in ("season_length", "seasonal_period", "seasonal_periods"):
                    if alias != target_season_kw and alias in kwargs and target_season_kw not in kwargs:
                        kwargs[target_season_kw] = kwargs.pop(alias)
            self._inner = backend_cls(*args, **kwargs)

        def fit(self, *args: Any, **kwargs: Any):
            self._inner.fit(*args, **kwargs)
            return self

        def forecast(self, h: int, level: Sequence[float] | None = None, **kwargs: Any) -> ForecastOutput:
            if hasattr(self._inner, "forecast"):
                if level is not None:
                    res = self._inner.forecast(h=h, level=level, **kwargs)
                else:
                    res = self._inner.forecast(h=h, **kwargs)
                return _wrap_result(res, level)
            # Backends such as ConformalSSA / ConformalMSSA expose .predict(horizon=h, alpha=...)
            if level is None:
                res = self._inner.predict(horizon=h, **kwargs)
                preds = np.asarray(res.point, dtype=np.float64).ravel()
                return ForecastOutput(predictions=preds, raw=res)
            lvls = tuple(level)
            lower_map: dict[int | float, np.ndarray] = {}
            upper_map: dict[int | float, np.ndarray] = {}
            iv_list = []
            preds = None
            raw_last = None
            for lv in lvls:
                alpha = max(1e-6, min(1.0 - 1e-6, 1.0 - float(lv) / 100.0))
                res = self._inner.predict(horizon=h, alpha=alpha, **kwargs)
                raw_last = res
                if preds is None:
                    preds = np.asarray(res.point, dtype=np.float64).ravel()
                lo = np.asarray(res.lower, dtype=np.float64).ravel()
                hi = np.asarray(res.upper, dtype=np.float64).ravel()
                key: int | float = int(lv) if float(lv).is_integer() else float(lv)
                lower_map[key] = lo
                upper_map[key] = hi
                iv_list.append(np.column_stack([lo, hi]))
            iv_arr = np.stack(iv_list, axis=2) if iv_list else None
            return ForecastOutput(
                predictions=preds if preds is not None else np.empty(0, dtype=np.float64),
                intervals=iv_arr,
                levels=lvls,
                lower=lower_map,
                upper=upper_map,
                raw=raw_last,
            )

        def __getattr__(self, item: str) -> Any:
            return getattr(self._inner, item)

        def __repr__(self) -> str:
            return f"{public_name}({self._inner!r})"

    _UnifiedForecaster.__name__ = public_name
    _UnifiedForecaster.__qualname__ = public_name
    _UnifiedForecaster.__doc__ = backend_cls.__doc__
    return _UnifiedForecaster


def __getattr__(name: str) -> Any:
    if name in _BACKEND_MAP:
        mod_path, cls_name, maps_sl = _BACKEND_MAP[name]
        mod = importlib.import_module(mod_path)
        obj = getattr(mod, cls_name)
        if name not in {"PanelForecaster", "ForecastResult", "UnivariateResult"} and isinstance(obj, type):
            obj = _make_unified_wrapper(name, obj, maps_sl)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module 'modernforecast.stats' has no attribute {name!r}")


__all__ = [
    "ADIDA",
    "IMAPA",
    "MSSA",
    "MSTL",
    "NBEATS",
    "NHITS",
    "SCUM",
    "SES",
    "SSA",
    "STLF",
    "TBATS",
    "TSB",
    "AutoARIMA",
    "AutoCES",
    "AutoETS",
    "AutoForecast",
    "AutoIntermittent",
    "AutoMFLES",
    "AutoTBATS",
    "AutoTheta",
    "CrostonClassic",
    "CrostonOptimized",
    "CrostonSBA",
    "DampedHolt",
    "Drift",
    "ForecastOutput",
    "ForecastResult",
    "Holt",
    "HoltWinters",
    "MovingAverage",
    "MultHoltWinters",
    "Naive",
    "PanelForecaster",
    "Renewal",
    "SeasonalNaive",
    "Theta",
    "UnivariateResult",
]
