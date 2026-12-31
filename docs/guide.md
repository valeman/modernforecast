# User guide

End-to-end workflows across all 12 submodules of `modernforecast` — from pre-modeling forecastability screening and purged walk-forward validation to classical models, intermittent demand, hierarchical MinT, global ML, causal elasticity, deep learning, foundation-model wrappers, and conformal certification.

## 1. Diagnose forecastability before modeling

Start every forecasting project by measuring extractable signal, intermittency, and theoretical predictability before spending compute on complex models.

```python
import numpy as np
from modernforecast.forecastability import assess_forecastability, fano_predictability_bound

rng = np.random.default_rng(42)
t = np.arange(180, dtype=float)
y = 100.0 + 0.4 * t + 12.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.5, len(t))

report = assess_forecastability(y, season_length=12)
print(report.summary())
print("Regime:", report.regime, "| Fano Pi_max:", round(report.fano_pi_max, 3))
```

- `highly_forecastable` / `moderately_forecastable`: proceed to seasonal statistical, global ML, or neural models.
- `intermittent_lumpy` ($\text{ADI} \ge 1.32$ and high zero share): route to `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA`, or `Renewal`.
- `near_white_noise`: retain a fast baseline (`Naive` / `SeasonalNaive`) — complex architectures only fit noise.

## 2. Score with proper metrics, FVA & purged rolling-origin CV

Never optimize or report asymmetric MAPE as your headline metric. Use scale-free `mase` / `rmsse`, strictly proper `pinball_loss` / `winkler_score` / `wis` / `crps_empirical`, and strict chronological walk-forward splits with optional `embargo` gaps.

```python
from modernforecast.metrics import diebold_mariano, fva, mase, rolling_origin_backtest, wis
from modernforecast.stats import Drift, SeasonalNaive

bt_snaive = rolling_origin_backtest(
    y,
    model_factory=lambda: SeasonalNaive(season_length=12),
    h=12,
    initial_window=96,
    step=6,
    embargo=0,
    season_length=12,
    level=(80, 95),
    window_type="expanding",
)
bt_drift = rolling_origin_backtest(
    y,
    model_factory=lambda: Drift(),
    h=12,
    initial_window=96,
    step=6,
    season_length=12,
    level=(80, 95),
)

print(f"SeasonalNaive MASE={bt_snaive.mase:.3f}, Cov95={bt_snaive.coverage_by_level[95]:.3f}")
print(f"FVA of SeasonalNaive vs Drift: {fva(bt_snaive.mae, bt_drift.mae):+.3f}")
```

## 3. Compare models safely with 2D HLN–HAC Diebold–Mariano

When evaluating multi-step rolling-origin backtests (`y_true.shape == (n_origins, H)`), pass the 2D matrices directly to `diebold_mariano` with the matching `step`. Never flatten overlapping multi-step horizons into 1D.

```python
# Per-origin averaged multi-step comparison with exact Student-t_{T-1} HLN p-value
dm_all = diebold_mariano(
    bt_snaive.y_true, bt_snaive.y_pred, bt_drift.y_pred, h=12, step=6, hln_correction=True
)
# Or test a single 1-indexed horizon (e.g., h=12)
dm_h12 = diebold_mariano(
    bt_snaive.y_true, bt_snaive.y_pred, bt_drift.y_pred, horizon=12, step=6, hln_correction=True
)
print("All-horizon DM:", dm_all)
print("Horizon-12 DM :", dm_h12)
```

Negative `dm_stat` indicates `pred_a` (first model) achieves lower loss than `pred_b` (second model).

## 4. Classical, ETS, ARIMA, state-space & intermittent models

Every estimator in `modernforecast.stats` accepts `season_length` uniformly and returns a `ForecastOutput` with `.predictions`, `.intervals`, `.lower[level]`, and `.upper[level]`.

```python
from modernforecast.stats import (
    AutoARIMA,
    AutoETS,
    AutoForecast,
    AutoTheta,
    CrostonSBA,
    HoltWinters,
    TSB,
)

y_train, y_test = y[:-12], y[-12:]
fc = AutoETS(season_length=12).fit(y_train).forecast(h=12, level=[80, 95])
print("AutoETS MASE:", round(mase(y_test, fc.predictions, y_train, season_length=12), 4))
print("AutoETS 95% band at h=1:", round(fc.lower[95][0], 2), "to", round(fc.upper[95][0], 2))

# Intermittent demand (sparse SKUs)
y_sparse = np.where(rng.random(160) < 0.25, rng.poisson(3.0, size=160) + 1.0, 0.0).astype(float)
fc_int = CrostonSBA().fit(y_sparse[:-12]).forecast(h=12, level=[80, 95])
fc_tsb = TSB().fit(y_sparse[:-12]).forecast(h=12, level=[80, 95])
```

## 5. Finite-sample conformal calibration & causal certification

Calibrate exact Vovk intervals on any base model, track non-stationary streams with unbounded `ACIConformal`, and certify zero temporal leakage via `certify_causal_conformal`.

```python
from modernforecast.conformal import (
    ACIConformal,
    ConformalQuantileRegressor,
    HorizonAdaptiveConformal,
    SplitConformalForecaster,
    certify_causal_conformal,
    vovk_quantile,
)
from modernforecast.stats import Naive

# Strictly out-of-sample walk-forward Split Conformal
sc = SplitConformalForecaster(lambda: Naive(), h=4, n_windows=25).fit(y)
out_sc = sc.forecast(level=[80, 90])

# Online unbounded ACI under distribution shift
aci = ACIConformal(alpha=0.10, gamma=0.05, window=40).calibrate(np.abs(rng.normal(0, 1, 30)))
lo, hi, err = aci.predict_and_update(y_pred=170.0, y_true=171.2)

# End-to-end black-box prefix causality audit
cert = certify_causal_conformal(
    predict_series=lambda arr, cutoff: SeasonalNaive(season_length=12).fit(arr[:cutoff]).forecast(h=4).predictions,
    y=y,
    prefix_tol=1e-10,
)
assert cert.certified
```

## 6. Hierarchical MinT & coherent conformal reconciliation

Ensure bottom-level SKUs, intermediate groups, and top-level totals sum coherently ($\tilde{y} = S \tilde{y}_{\text{bottom}}$) using Schäfer–Strimmer MinT shrinkage, and calibrate conformal radii on a strictly disjoint chronological split.

```python
from modernforecast.hierarchical import ConformalReconciler, MinTReconciler, check_coherence

S = np.array([
    [1, 1, 1, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
], dtype=float)

bottom = rng.normal(20.0, 2.0, size=(80, 4))
Y_true = (S @ bottom.T).T
Y_hat = Y_true + rng.normal(0.0, 1.5, size=Y_true.shape)

# Disjoint-split MinT + finite-sample conformal intervals
crec = ConformalReconciler(method="mint_shrink").fit(S, Y_true[:70], Y_hat[:70], cal_fraction=0.5)
rec = crec.reconcile_with_intervals(Y_hat[70:].T, level=[80, 95])
assert check_coherence(S, rec["predictions"])
```

## 7. Global ML tabular features, multi-step strategies & tree safety

Build leak-free features with `TemporalFeatureBuilder`, run `direct`, `recursive`, `dirrec`, or joint `mimo` multi-step forecasting, train globally across panel dictionaries, and inspect `extrapolation_risk_flag`.

```python
from modernforecast.ml import (
    MIMOForecaster,
    RidgeLagForecaster,
    TemporalFeatureBuilder,
    assert_temporal_no_shuffle,
)

assert_temporal_no_shuffle(shuffle=False)

# Global panel training across named series
panel = {
    "store_1": y,
    "store_2": 1.25 * y + rng.normal(0.0, 2.0, len(y)),
}
ml_model = RidgeLagForecaster(
    lags=(1, 2, 3, 12),
    rolling_windows=(6, 12),
    fourier_terms=((12.0, 2),),
    strategy="direct",
    cal_fraction=0.35,
).fit(panel)
panel_out = ml_model.forecast(h=12, level=[80, 95])
print("store_1 extrapolation risk:", panel_out["store_1"].extrapolation_risk_flag)

# Joint multi-output MIMO Ridge
mimo_fc = MIMOForecaster(horizon=12, lags=(1, 2, 3, 12), rolling_windows=(6, 12)).fit(y).forecast(h=12, level=(80, 95))
```

When `modernforecast[ml]` is installed, `CatBoostForecaster` (with `has_time=True` enforced by default and automatic categorical `panel_id` handling), `LightGBMForecaster`, and `XGBoostForecaster` share the exact same interface.

## 8. Causal elasticity, Synthetic Control & Difference-in-Differences

```python
from modernforecast.causal import DiDForecaster, DoubleMLElasticity, SyntheticControlForecaster

seas = np.sin(2.0 * np.pi * t / 12.0)
X_ctrl = np.column_stack([seas, np.cos(2.0 * np.pi * t / 12.0), 0.01 * t])
log_p = 2.0 + 0.6 * seas + rng.normal(0.0, 0.12, len(t))
log_q = 5.0 - 1.8 * log_p + 2.4 * seas + rng.normal(0.0, 0.10, len(t))

dml = DoubleMLElasticity(n_folds=5, ridge_alpha=1e-2, hac_lags=4).fit(log_q, log_p, X_ctrl)
print(f"Deconfounded elasticity: {dml.result_.theta:.3f} (vs biased OLS {dml.result_.naive_ols_theta:.3f})")
```

## 9. Multivariate systems, classification, anomaly detection & MLOps

```python
from modernforecast.beyond import MiniRocketClassifier, dtw_distance, matrix_profile
from modernforecast.mlops import ColdStartPooler, RetrainingPolicySimulator, ShadowModeGate
from modernforecast.multivariate import BayesianDLM, MarkovSwitchingAR, VARForecaster

# Conjugate Bayesian DLM with exact Student-t predictive bands
dlm_res = BayesianDLM(delta_state=0.92, delta_obs=0.98).fit_forecast(y, h=12, level=95.0)

# Unsupervised Matrix Profile anomaly detection
mp = matrix_profile(y, window=12)
print("Top discord index:", mp.top_discord_idx)

# Retraining economics & shadow-mode promotion gating
ret = RetrainingPolicySimulator(base_error_cost=1000.0, drift_rate_per_period=0.02, retrain_cost=300.0).optimize()
print("Optimal retraining cadence (periods):", ret.best_cadence)
```

## 10. Deep learning & foundation-model wrappers

All 7 pure-NumPy deep learning estimators and analytical `NBEATS`/`NHITS` run out of the box without PyTorch; `PatchTSTForecaster`, `iTransformerForecaster`, and `DeepQuantileForecaster` activate when `modernforecast[dl]` is installed.

```python
from modernforecast.dl import DLinearForecaster, PatchAttentionForecaster, TSMixerForecaster
from modernforecast.foundation import (
    ChronosConformal,
    FoundationRouter,
    GIFTEvalEntry,
    GIFTEvalScorecard,
    MeanScaleTokenizer,
)

# Pure-NumPy RevIN + DLinear with strictly OOS conformal intervals
fc_dlin = DLinearForecaster(context_len=24, moving_avg=5).fit(y_train).forecast(h=12, level=[80, 95])

# Injectable zero-download foundation-model wrapper
def mock_fm(ctx: np.ndarray, h: int) -> np.ndarray:
    return np.repeat(ctx[-12:][:h][None, :], 16, axis=0) + rng.normal(0.0, 0.5, size=(16, h))

fc_fm = ChronosConformal(predictor=mock_fm, min_context=24, n_cal_origins=24).fit(y_train).forecast(h=12, level=[80, 95])
print("FM regime shift flag:", fc_fm.regime_shift_flag)
```
