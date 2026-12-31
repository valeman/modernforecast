# Tabular ML, global panels, GBDTs & MIMO

Strictly causal temporal feature engineering, four multi-step forecasting strategies (`direct`, `recursive`, `dirrec`, `mimo`), global panel training across named series dictionaries, temporal tree safety (`CatBoostForecaster` enforces `has_time=True`), and automatic Tree Extrapolation Cliff diagnostics.

| | |
|---|---|
| **Use it when** | Forecasting univariate series or multi-SKU global panels with regularized linear lag models, CatBoost, LightGBM, XGBoost, or any custom scikit-learn-style regressor, with guaranteed zero future leakage and horizon-adaptive conformal intervals. |
| **Dependencies** | `TemporalFeatureBuilder`, `RidgeLagForecaster`, `MIMOForecaster`, `CustomLagForecaster`, `check_extrapolation_risk`, `assert_temporal_no_shuffle` require core only (`numpy`). `CatBoostForecaster`, `LightGBMForecaster`, and `XGBoostForecaster` lazily import their respective libraries (`modernforecast[ml]`). |
| **In the library** | `modernforecast.ml`: `TemporalFeatureBuilder`, `RidgeLagForecaster`, `MIMOForecaster`, `CatBoostForecaster`, `LightGBMForecaster`, `XGBoostForecaster`, `CustomLagForecaster`, `MLForecastOutput`, `check_extrapolation_risk`, `ExtrapolationReport`, `assert_temporal_no_shuffle` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. II, Ch. 1–7 |

## Built-in safety guards

1. **Zero future leakage (`TemporalFeatureBuilder`):** Every feature row at forecast origin `t` reads strictly from `y[:t]` and deterministic known-ahead coordinates (`t + horizon_step - 1`). Verified by future-poisoning prefix tests in CI.
2. **CatBoost ordered boosting (`has_time=True`):** `CatBoostForecaster` raises `ValueError` if `has_time=False` is passed (directly or inside `catboost_params`) unless `allow_non_temporal=True` is set explicitly.
3. **Anti-shuffle guard (`assert_temporal_no_shuffle`):** Explicitly rejects random train/test or CV shuffling on time series.
4. **Tree Extrapolation Cliff diagnostic (`check_extrapolation_risk`):** Tree ensembles output piecewise-constant values outside the observed training domain. Every `MLForecastOutput` automatically reports `extrapolation_risk_flag` and a full `ExtrapolationReport` (`ood_fraction`, `n_oob_features`, `affected_features`, `max_relative_overshoot`).
5. **Horizon-adaptive OOS conformal calibration:** Fits on `[:cal_start]`, scores residuals strictly out-of-sample per horizon $k = 1 \dots h$ using `vovk_quantile`, and optionally refits on the full series (`refit_full=True`).

## Multi-step strategies

| Strategy | Class / Flag | Mechanics |
|---|---|---|
| `direct` | `strategy="direct"` *(default)* | Fits one dedicated model per horizon $k = 1 \dots h$; zero error accumulation |
| `recursive` | `strategy="recursive"` | Fits one 1-step model and rolls predictions forward causally |
| `dirrec` | `strategy="dirrec"` | Horizon-specific models augmented causally with earlier steps' predictions |
| `mimo` | `MIMOForecaster` | Solves one joint multi-output ridge system $(Z^\top Z + \alpha I)W = Z^\top Y$, preserving cross-horizon covariance |

## Minimal example

```python
import numpy as np
from modernforecast.ml import (
    CatBoostForecaster,
    MIMOForecaster,
    RidgeLagForecaster,
    TemporalFeatureBuilder,
    check_extrapolation_risk,
)

rng = np.random.default_rng(17)
t = np.arange(180, dtype=float)
y = 50.0 + 0.3 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.5, len(t))

# 1) Pure-NumPy Direct RidgeLagForecaster (univariate or panel dict)
ridge = RidgeLagForecaster(
    lags=(1, 2, 3, 12),
    rolling_windows=(6, 12),
    rolling_stats=("mean", "std"),
    fourier_terms=((12.0, 2),),
    strategy="direct",
    cal_fraction=0.35,
).fit(y[:-12])
fc_r = ridge.forecast(h=12, level=[80, 95])
print("Extrapolation risk flag:", fc_r.extrapolation_risk_flag)
print("Horizon 1 vs 12 width (95%):", round(fc_r.horizon_widths[95][0], 2), "->", round(fc_r.horizon_widths[95][-1], 2))

# 2) Joint multi-output MIMO forecaster
mimo = MIMOForecaster(horizon=12, lags=(1, 2, 3, 12), rolling_windows=(6, 12)).fit(y[:-12])
fc_m = mimo.forecast(h=12, level=(80, 95))

# 3) Global panel training across multiple series
panel = {
    "sku_a": y,
    "sku_b": y * 1.4 + rng.normal(0.0, 2.0, len(t)),
}
panel_fc = RidgeLagForecaster(lags=(1, 2, 12), strategy="direct", cal_fraction=0.35).fit(panel).forecast(h=6, level=[80, 95])
print("Panel keys:", list(panel_fc.keys()))

# 4) CatBoostForecaster with has_time=True enforced (requires modernforecast[ml])
# cb = CatBoostForecaster(iterations=200, depth=5, lags=(1, 2, 12)).fit(panel)
```

## More

- Full signatures & `TemporalFeatureBuilder` options: [API reference](../api.md#machine-learning)
- Real benchmark comparison (classical vs univariate ML): [Benchmarks](../benchmarks.md)
