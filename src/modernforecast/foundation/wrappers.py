"""Lazy-loaded conformal evaluation wrappers for time-series foundation models.

Provides:
- ``ChronosConformal`` (Amazon Chronos checkpoints)
- ``TimesFMConformal`` (Google TimesFM checkpoints)
- ``MoiraiConformal`` (Moirai universal forecasting checkpoints)
- ``TabPFNTSConformal`` (TabPFN-TS tabular foundation checkpoints)

Zero model weights are imported or downloaded on module load or offline tests.
All wrappers accept an injectable ``predictor(context, h)`` callable so unit
tests and custom runtimes can verify strict prefix causality, exact Vovk
finite-sample coverage, horizon-adaptive uncertainty, and regime-shift flags.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from modernforecast.conformal import HorizonAdaptiveConformal

__all__ = [
    "ChronosConformal",
    "FoundationForecastOutput",
    "MoiraiConformal",
    "TabPFNTSConformal",
    "TimesFMConformal",
    "diagnose_regime_shift",
]


@dataclass
class FoundationForecastOutput:
    """Unified conformal output container for foundation-model wrappers."""

    predictions: np.ndarray
    intervals: np.ndarray | None = None
    levels: tuple[float, ...] = ()
    lower: dict[int | float, np.ndarray] = field(default_factory=dict)
    upper: dict[int | float, np.ndarray] = field(default_factory=dict)
    horizon_widths: dict[int | float, np.ndarray] = field(default_factory=dict)
    calibration_n: tuple[int, ...] = ()
    regime_shift_flag: bool = False
    volatility_shift_ratio: float = 1.0
    model_name: str = ""


def diagnose_regime_shift(
    residuals_by_horizon: Sequence[np.ndarray] | np.ndarray,
    ratio_threshold: float = 1.75,
) -> tuple[bool, float]:
    """Compare recent-quarter vs earlier absolute residual scale for shift monitoring."""
    if isinstance(residuals_by_horizon, np.ndarray) and residuals_by_horizon.ndim == 2:
        err_1 = np.abs(residuals_by_horizon[:, 0])
    else:
        err_1 = np.abs(np.asarray(residuals_by_horizon[0], dtype=np.float64).ravel())
    if err_1.size < 8:
        return False, 1.0
    split = max(2, int(err_1.size * 0.75))
    early = float(np.mean(err_1[:split]))
    recent = float(np.mean(err_1[split:]))
    ratio = recent / max(early, 1e-12)
    return bool(ratio >= float(ratio_threshold)), float(ratio)


def _normalize_predictor_output(raw: Any, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``(h,)`` point array or ``(n_samples, h)`` draws into ``(median, spread)``."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size < h or not np.all(np.isfinite(arr[:h])):
            raise ValueError(f"Predictor returned invalid 1D array of shape {arr.shape} for h={h}.")
        return arr[:h], np.ones(h, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[1] < h or arr.shape[0] < 1 or not np.all(np.isfinite(arr[:, :h])):
            raise ValueError(f"Predictor returned invalid sample array of shape {arr.shape} for h={h}.")
        sub = arr[:, :h]
        med = np.median(sub, axis=0)
        q75 = np.quantile(sub, 0.75, axis=0)
        q25 = np.quantile(sub, 0.25, axis=0)
        spread = np.maximum(q75 - q25, 1e-6)
        return med, spread
    raise ValueError(f"Unsupported predictor output shape {arr.shape}; expected (h,) or (n_samples, h).")


class _BaseFoundationConformal:
    """Strict causal rolling-origin conformal wrapper around any zero-shot FM predictor."""

    _family_name: str = "FoundationModel"
    _install_hint: str = "modernforecast[fm]"

    def __init__(
        self,
        model_id: str,
        predictor: Callable[[np.ndarray, int], Any] | None = None,
        min_context: int = 16,
        n_cal_origins: int = 24,
        step: int = 1,
        scale_adaptive: bool = True,
        shift_ratio_threshold: float = 1.75,
        allow_infinite: bool = False,
        device: str = "cpu",
    ) -> None:
        if int(min_context) < 4:
            raise ValueError("min_context must be >= 4.")
        if int(n_cal_origins) < 1 or int(step) < 1:
            raise ValueError("n_cal_origins and step must be >= 1.")
        self.model_id = str(model_id)
        self._predictor = predictor
        self.min_context = int(min_context)
        self.n_cal_origins = int(n_cal_origins)
        self.step = int(step)
        self.scale_adaptive = bool(scale_adaptive)
        self.shift_ratio_threshold = float(shift_ratio_threshold)
        self.allow_infinite = bool(allow_infinite)
        self.device = str(device)
        self._y_train: np.ndarray | None = None
        self._loaded_predictor: Callable[[np.ndarray, int], Any] | None = None
        self._cache: dict[int, dict[str, Any]] = {}

    def _load_default_predictor(self) -> Callable[[np.ndarray, int], Any]:
        raise NotImplementedError

    def _get_predictor(self) -> Callable[[np.ndarray, int], Any]:
        if self._predictor is not None:
            return self._predictor
        if self._loaded_predictor is None:
            self._loaded_predictor = self._load_default_predictor()
        return self._loaded_predictor

    def fit(self, y: Any) -> _BaseFoundationConformal:
        arr = np.asarray(y, dtype=np.float64).ravel()
        if arr.size <= self.min_context + 1 or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Input series must be finite with length > min_context + 1 ({self.min_context + 1})."
            )
        self._y_train = arr
        self._cache.clear()
        return self

    def _ensure_calibrated(self, h: int) -> dict[str, Any]:
        if h in self._cache:
            return self._cache[h]
        assert self._y_train is not None
        y = self._y_train
        n = y.size
        pred_fn = self._get_predictor()

        # Chronological calibration origins ending strictly before n
        last_origin = n - 1
        first_origin = max(self.min_context, n - 1 - (self.n_cal_origins - 1) * self.step - (h - 1))
        origins = np.arange(first_origin, last_origin + 1, self.step, dtype=np.int64)
        if origins.size > self.n_cal_origins + h:
            origins = origins[-(self.n_cal_origins + h) :]
        if origins.size < 1:
            raise ValueError(f"Series length {n} insufficient for foundation-model OOS calibration.")

        res_by_h: list[list[float]] = [[] for _ in range(h)]
        scale_by_h: list[list[float]] = [[] for _ in range(h)]

        for orig in origins:
            t = int(orig)
            max_k = min(h, n - t)
            if max_k < 1:
                continue
            med, spread = _normalize_predictor_output(pred_fn(y[:t], h), h)
            for k in range(max_k):
                res_by_h[k].append(float(y[t + k] - med[k]))
                scale_by_h[k].append(float(spread[k]) if self.scale_adaptive else 1.0)

        res_arrays = [np.asarray(r, dtype=np.float64) for r in res_by_h]
        sc_arrays = [np.asarray(s, dtype=np.float64) for s in scale_by_h]
        if any(r.size == 0 for r in res_arrays):
            raise ValueError(
                f"Series length {n} yielded empty calibration errors for at least one step in h={h}."
            )

        shift_flag, shift_ratio = diagnose_regime_shift(
            res_arrays, ratio_threshold=self.shift_ratio_threshold
        )
        bundle = {
            "res_by_h": res_arrays,
            "scale_by_h": sc_arrays,
            "cal_n": tuple(int(r.size) for r in res_arrays),
            "shift_flag": shift_flag,
            "shift_ratio": shift_ratio,
        }
        self._cache[h] = bundle
        return bundle

    def forecast(self, h: int, level: Sequence[float] | None = None) -> FoundationForecastOutput:
        if self._y_train is None:
            raise RuntimeError("Call fit() before forecast().")
        h_int = int(h)
        if h_int < 1:
            raise ValueError("h must be >= 1.")
        pred_fn = self._get_predictor()
        preds, test_spread = _normalize_predictor_output(pred_fn(self._y_train, h_int), h_int)

        if not level:
            return FoundationForecastOutput(
                predictions=preds,
                model_name=f"{self._family_name}:{self.model_id}",
            )

        bundle = self._ensure_calibrated(h_int)
        cal = HorizonAdaptiveConformal(symmetric=True, allow_infinite=self.allow_infinite).fit(
            bundle["res_by_h"],
            scales_by_horizon=bundle["scale_by_h"] if self.scale_adaptive else None,
        )
        iv, lvls, lower, upper = cal.predict_intervals(
            preds,
            level=level,
            test_scales=test_spread if self.scale_adaptive else None,
        )
        widths = {k: upper[k] - lower[k] for k in lower}
        return FoundationForecastOutput(
            predictions=preds,
            intervals=iv,
            levels=lvls,
            lower=lower,
            upper=upper,
            horizon_widths=widths,
            calibration_n=bundle["cal_n"],
            regime_shift_flag=bundle["shift_flag"],
            volatility_shift_ratio=bundle["shift_ratio"],
            model_name=f"{self._family_name}:{self.model_id}",
        )


class ChronosConformal(_BaseFoundationConformal):
    """Lazy-loaded conformal wrapper around official Amazon Chronos checkpoints."""

    _family_name = "Chronos"
    _install_hint = "chronos-forecasting"

    def __init__(self, model_id: str = "amazon/chronos-t5-small", num_samples: int = 20, **kwargs: Any) -> None:
        super().__init__(model_id=model_id, **kwargs)
        self.num_samples = int(num_samples)

    def _load_default_predictor(self) -> Callable[[np.ndarray, int], Any]:
        try:
            import torch
            from chronos import ChronosPipeline
        except ImportError as exc:
            raise ImportError(
                "ChronosConformal requires optional 'chronos-forecasting' and 'torch' packages "
                "(or pass a custom predictor callable). Zero weights are downloaded on import."
            ) from exc

        pipe = ChronosPipeline.from_pretrained(self.model_id, device_map=self.device)

        def _predict(ctx: np.ndarray, h: int) -> np.ndarray:
            t_ctx = torch.tensor(ctx, dtype=torch.float32)
            samples = pipe.predict(t_ctx, prediction_length=h, num_samples=self.num_samples)
            return samples[0].detach().cpu().numpy().astype(np.float64)

        return _predict


class TimesFMConformal(_BaseFoundationConformal):
    """Lazy-loaded conformal wrapper around official Google TimesFM checkpoints."""

    _family_name = "TimesFM"
    _install_hint = "timesfm"

    def __init__(self, model_id: str = "google/timesfm-2.0-500m-pytorch", **kwargs: Any) -> None:
        super().__init__(model_id=model_id, **kwargs)

    def _load_default_predictor(self) -> Callable[[np.ndarray, int], Any]:
        try:
            import timesfm
        except ImportError as exc:
            raise ImportError(
                "TimesFMConformal requires optional 'timesfm' package "
                "(or pass a custom predictor callable). Zero weights are downloaded on import."
            ) from exc

        tfm = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(backend=self.device),
            checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=self.model_id),
        )

        def _predict(ctx: np.ndarray, h: int) -> np.ndarray:
            point_fc, _ = tfm.forecast([ctx], freq=[0])
            return np.asarray(point_fc[0][:h], dtype=np.float64)

        return _predict


class MoiraiConformal(_BaseFoundationConformal):
    """Lazy-loaded conformal wrapper around official Moirai checkpoints."""

    _family_name = "Moirai"
    _install_hint = "uni2ts"

    def __init__(self, model_id: str = "Salesforce/moirai-1.1-R-small", **kwargs: Any) -> None:
        super().__init__(model_id=model_id, **kwargs)

    def _load_default_predictor(self) -> Callable[[np.ndarray, int], Any]:
        try:
            import importlib

            importlib.import_module("uni2ts")
        except ImportError as exc:
            raise ImportError(
                "MoiraiConformal requires optional 'uni2ts' package "
                "(or pass a custom predictor callable). Zero weights are downloaded on import."
            ) from exc
        raise NotImplementedError(
            "Pass an initialized Moirai predictor callable via predictor=... to wrap "
            "the official uni2ts checkpoint with zero implicit weight downloads."
        )


class TabPFNTSConformal(_BaseFoundationConformal):
    """Lazy-loaded conformal wrapper around official TabPFN-TS checkpoints."""

    _family_name = "TabPFN-TS"
    _install_hint = "tabpfn-time-series"

    def __init__(self, model_id: str = "tabpfn-ts-default", **kwargs: Any) -> None:
        super().__init__(model_id=model_id, **kwargs)

    def _load_default_predictor(self) -> Callable[[np.ndarray, int], Any]:
        try:
            import importlib

            importlib.import_module("tabpfn_time_series")
        except ImportError as exc:
            raise ImportError(
                "TabPFNTSConformal requires optional 'tabpfn-time-series' package "
                "(or pass a custom predictor callable). Zero weights are downloaded on import."
            ) from exc
        raise NotImplementedError(
            "Pass an initialized TabPFN-TS predictor callable via predictor=... to wrap "
            "the official tabpfn-time-series model with zero implicit weight downloads."
        )
