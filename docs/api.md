# API reference

Generated directly from the `modernforecast` source docstrings and grouped by submodule. Every top-level submodule is lazily imported via PEP 562 (`import modernforecast` loads only `numpy`).

---

## Forecastability

::: modernforecast.forecastability
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - assess_forecastability
        - ForecastabilityReport
        - fano_predictability_bound
        - foreca_omega
        - permutation_entropy
        - weighted_permutation_entropy
        - spectral_entropy
        - spectral_flatness
        - approximate_entropy
        - sample_entropy
        - lempel_ziv_complexity
        - acf_values
        - acf_signal_energy
        - trend_seasonal_strength
        - intermittency_profile
        - hurst_exponent
        - naive_skill_snr
        - turning_point_zscore

---

## Metrics

::: modernforecast.metrics
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - mae
        - rmse
        - smape
        - mase
        - rmsse
        - pinball_loss
        - scaled_pinball
        - winkler_score
        - wis
        - crps_empirical
        - coverage
        - fva
        - diebold_mariano
        - pit_values
        - BacktestResult
        - rolling_origin_backtest
        - evaluate

!!! note "Alias"
    `modernforecast.metrics.interval_score` is an exact alias for `winkler_score`.

---

## Conformal

::: modernforecast.conformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - vovk_order_index
        - vovk_quantile
        - SplitConformalForecaster
        - HorizonAdaptiveConformal
        - ACIConformal
        - EnbPIForecaster
        - ConformalQuantileRegressor

### Causal leakage certification (lazily re-exported)

`modernforecast.conformal` lazily re-exports the black-box causal audit suite from `conformalforecasting.causal_audit`:

| Symbol | Purpose |
|---|---|
| `certify_causal_conformal` | End-to-end causal certificate checking prefix invariance, batch isolation, calibration causality, and martingale impossibility |
| `audit_prefix_causality` | Verifies bit-exact prefix invariance when future observations are perturbed |
| `audit_batch_counterfactual` | Verifies zero cross-series or batch-order leakage |
| `audit_calibration_causality` | Verifies sequential intervals calibrate strictly on past residuals |
| `audit_martingale_impossibility` | Tests for lookahead cheating on synthetic martingale series |
| `CausalAuditCheck`, `CausalConformalCertificate` | Structured check and certificate dataclasses with `.certified` and `.summary()` |

---

## Stats

::: modernforecast.stats
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - ForecastOutput
        - Naive
        - SeasonalNaive
        - Drift
        - MovingAverage

### Lazily wrapped classical, ETS, ARIMA, intermittent & subspace models

All classes below are lazily imported from `conformalforecasting` on first access, wrapped so `season_length` works uniformly across every seasonal model, and return a `ForecastOutput` exposing `.predictions`, `.intervals`, `.levels`, `.lower[level]`, and `.upper[level]`:

| Public Class (`modernforecast.stats`) | Underlying `conformalforecasting` Class | Category |
|---|---|---|
| `AutoForecast` | `ConformalAutoForecast` | Automatic multi-family selector |
| `AutoARIMA` | `ConformalAutoARIMA` | Automatic ARIMA / SARIMA |
| `AutoETS` | `ConformalAutoETS` | Automatic Exponential Smoothing |
| `AutoTheta` | `ConformalAutoTheta` | Automatic Dynamic Theta |
| `AutoMFLES` | `ConformalAutoMFLES` | Multi-frequency Fourier/trend/ES |
| `AutoTBATS`, `TBATS` | `ConformalAutoTBATS`, `ConformalTBATS` | Multi-seasonal trigonometric state space |
| `AutoCES`, `SCUM` | `ConformalAutoCES`, `ConformalSCUM` | Complex ES & Simple Combination of Univariate Models |
| `SES`, `Holt`, `DampedHolt` | `ConformalSES`, `ConformalHolt`, `ConformalDampedHolt` | Non-seasonal exponential smoothing |
| `HoltWinters`, `MultHoltWinters` | `ConformalHoltWinters`, `ConformalMultHoltWinters` | Additive & multiplicative Holt–Winters |
| `STLF`, `MSTL`, `Theta` | `ConformalSTLF`, `ConformalMSTL`, `ConformalTheta` | Decomposition & Theta forecasting |
| `CrostonClassic`, `CrostonOptimized`, `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA`, `Renewal`, `AutoIntermittent` | `ConformalCroston*`, `ConformalTSB`, `ConformalADIDA`, `ConformalIMAPA`, `ConformalRenewal`, `ConformalAutoIntermittent` | Intermittent & renewal demand |
| `SSA`, `MSSA` | `ConformalSSA`, `ConformalMSSA` | Singular Spectrum Analysis |
| `NBEATS`, `NHITS` | `ConformalNBEATS`, `ConformalNHITS` | Pure-NumPy analytical basis expansion |
| `PanelForecaster`, `ForecastResult`, `UnivariateResult` | `ConformalForecast`, `ForecastResult`, `UnivariateResult` | Panel runner & raw backend containers |

---

## Hierarchical

::: modernforecast.hierarchical
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - check_coherence
        - schafer_strimmer_shrinkage
        - BottomUpReconciler
        - TopDownReconciler
        - OLSReconciler
        - MinTReconciler
        - ConformalReconciler

---

## Machine Learning

::: modernforecast.ml
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - assert_temporal_no_shuffle
        - ExtrapolationReport
        - check_extrapolation_risk
        - TemporalFeatureBuilder
        - MLForecastOutput
        - RidgeLagForecaster
        - CustomLagForecaster
        - CatBoostForecaster
        - LightGBMForecaster
        - XGBoostForecaster
        - MIMOForecaster

---

## Causal

::: modernforecast.causal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - ElasticityResult
        - DoubleMLElasticity
        - SyntheticControlResult
        - SyntheticControlForecaster
        - DiDResult
        - DiDForecaster

---

## Multivariate

::: modernforecast.multivariate
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - GrangerResult
        - VARForecaster
        - MarkovSwitchingResult
        - MarkovSwitchingAR
        - DLMForecastResult
        - BayesianDLM

---

## Beyond

::: modernforecast.beyond
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - MiniRocketTransformer
        - MiniRocketClassifier
        - dtw_distance
        - MatrixProfileResult
        - matrix_profile

---

## MLOps

::: modernforecast.mlops
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - ColdStartForecast
        - ColdStartPooler
        - RetrainingEconomicsResult
        - RetrainingPolicySimulator
        - ShadowGateResult
        - ShadowModeGate

---

## Deep Learning

::: modernforecast.dl
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - RevIN
        - DLinearForecaster
        - TSMixerForecaster
        - PatchAttentionForecaster
        - TS2VecEncoder
        - NeuralODEForecaster
        - STGNNForecaster
        - DLForecastOutput
        - PatchTSTForecaster
        - iTransformerForecaster
        - DeepQuantileForecaster

### Analytical N-BEATS / N-HiTS (lazily re-exported)

`modernforecast.dl` also lazily exposes `NBEATS`, `NBEATSConfig`, `NHITS`, and `NHITSConfig` (backed by `conformalforecasting.nbeats`, requiring zero PyTorch).

---

## Foundation Models

::: modernforecast.foundation
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - MeanScaleTokenizer
        - PatchSequenceTokenizer
        - GIFTEvalEntry
        - GIFTEvalScorecard
        - FoundationRouteDecision
        - FoundationRouter
        - FoundationForecastOutput
        - diagnose_regime_shift
        - ChronosConformal
        - TimesFMConformal
        - MoiraiConformal
        - TabPFNTSConformal
