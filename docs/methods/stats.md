# Baselines, ETS, ARIMA, decomposition & state space

Over 30 classical and statistical forecasting models behind one unified interface: every seasonal model accepts `season_length` and returns a `ForecastOutput` exposing `.predictions`, `.intervals`, `.levels`, `.lower[level]`, and `.upper[level]`.

| | |
|---|---|
| **Use it when** | Building strong univariate or panel statistical baselines, forecasting short/medium seasonal series, or combining diverse classical families (`AutoForecast`, `SCUM`) with out-of-sample conformal intervals. |
| **Dependencies** | Core only (`numpy` + `conformalforecasting>=0.5.0`); optional `modernforecast[fast]` enables Numba JIT acceleration. |
| **In the library** | `modernforecast.stats`: `Naive`, `SeasonalNaive`, `Drift`, `MovingAverage`, `AutoForecast`, `AutoARIMA`, `AutoETS`, `AutoTheta`, `AutoMFLES`, `AutoTBATS`, `AutoCES`, `SCUM`, `SES`, `Holt`, `DampedHolt`, `HoltWinters`, `MultHoltWinters`, `STLF`, `MSTL`, `Theta`, `TBATS`, `MSSA`, `SSA`, `NBEATS`, `NHITS`, `PanelForecaster`, `ForecastOutput` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. I, Ch. 4–7 |

## Unified API & PEP 562 lazy loading

Importing `modernforecast.stats` completes in milliseconds without triggering JIT compilation until a JIT-backed model is instantiated.

- **Consistent seasonal keyword:** Backend estimators that natively use `seasonal_period`, `seasonal_periods`, or `season_length` are wrapped automatically so `season_length=12` works across every seasonal class.
- **Consistent output container (`ForecastOutput`):** Every `.forecast(h, level=[80, 95])` call returns:
  - `res.predictions`: `np.ndarray` of shape `(h,)`
  - `res.intervals`: `np.ndarray` of shape `(h, 2, L)` (or `None` when `level=None`)
  - `res.levels`: sorted tuple of nominal coverage levels, e.g., `(80.0, 95.0)`
  - `res.lower[80]`, `res.upper[80]`, `res.lower[95]`, `res.upper[95]`: `(h,)` arrays guaranteed non-crossing (`lower[95] <= lower[80] <= predictions <= upper[80] <= upper[95]`)

## Model families

| Family | Classes | Notes |
|---|---|---|
| **Fast pure-NumPy baselines** | `Naive`, `SeasonalNaive`, `Drift`, `MovingAverage` | Zero JIT warmup; strictly OOS rolling-origin Vovk intervals per horizon |
| **Automatic ensembles** | `AutoForecast`, `SCUM` | Multi-family selection / median combination (ETS, ARIMA, Theta, CES) |
| **Exponential smoothing** | `SES`, `Holt`, `DampedHolt`, `HoltWinters`, `MultHoltWinters`, `AutoETS` | Includes `conformalforecasting>=0.5.0` refined seasonal/undamped grid fix |
| **ARIMA & Theta** | `AutoARIMA`, `Theta`, `AutoTheta`, `AutoCES` | State-space ARIMA, Dynamic/Auto Theta, and Complex Exponential Smoothing |
| **Decomposition & multi-seasonality** | `STLF`, `MSTL`, `TBATS`, `AutoTBATS`, `AutoMFLES` | Single- and multi-seasonal Fourier/STL/TBATS models |
| **Subspace & analytical neural** | `SSA`, `MSSA`, `NBEATS`, `NHITS` | Singular Spectrum Analysis and pure-NumPy analytical basis expansion |
| **Panel runner** | `PanelForecaster` | Multi-series panel execution over `conformalforecasting.panel.ConformalForecast` |

## Minimal example

```python
import numpy as np
from modernforecast.metrics import mase
from modernforecast.stats import (
    AutoARIMA,
    AutoETS,
    AutoForecast,
    AutoTheta,
    HoltWinters,
    SeasonalNaive,
)

rng = np.random.default_rng(42)
t = np.arange(156, dtype=float)
y = 100.0 + 0.5 * t + 14.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 2.0, len(t))
y_train, y_test = y[:-12], y[-12:]

models = {
    "SeasonalNaive": SeasonalNaive(season_length=12),
    "HoltWinters": HoltWinters(season_length=12),
    "AutoETS": AutoETS(season_length=12),
    "AutoTheta": AutoTheta(season_length=12),
    "AutoARIMA": AutoARIMA(season_length=12),
    "AutoForecast": AutoForecast(season_length=12),
}

for name, mdl in models.items():
    fc = mdl.fit(y_train).forecast(h=12, level=[80, 95])
    err = mase(y_test, fc.predictions, y_train, season_length=12)
    cov95 = float(np.mean((y_test >= fc.lower[95]) & (y_test <= fc.upper[95])))
    print(f"{name:14s}  MASE={err:.4f}  Cov@95={cov95:.1%}")
```

## More

- Intermittent & renewal models: [Intermittent & renewal demand](intermittent.md)
- Verified 23-series M4/M3/Tourism benchmark: [Benchmarks](../benchmarks.md)
- Holt–Winters seasonal/undamped grid audit fix (`66.85 -> 16.64`): [Audits & verification](../audits.md#holt-winters-fix)
- Full symbol table: [API reference](../api.md#stats)
