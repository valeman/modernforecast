# What's inside

**12 lazily loaded submodules** (`<15 ms` cold import) unifying classical statistical models, forecastability diagnostics, strictly proper evaluation, finite-sample conformal intervals, hierarchical MinT reconciliation, global ML/GBDTs, causal counterfactuals, multivariate systems, time-series classification/anomaly detection, production MLOps gates, pure-NumPy & PyTorch deep learning, and foundation-model tooling — backed only by `numpy` and `conformalforecasting` in the core install.

## Submodules at a glance

| Submodule | Companion Book Volume | Core Scope |
|---|---|---|
| [`modernforecast.forecastability`](methods/forecastability.md) | **Vol. I** (Ch. 2) | 17-metric pre-modeling diagnostics, ForeCA $\Omega$, exact nonlinear Fano predictability bound $\Pi_{\max}$, ADI/$\text{CV}^2$ demand quadrants |
| [`modernforecast.metrics`](methods/metrics.md) | **Vol. I** (Ch. 3) | Scale-free & strictly proper scoring (`mase`, `rmsse`, `pinball_loss`, `scaled_pinball`, `wis`, `crps_empirical`, `winkler_score`), `fva`, purged `rolling_origin_backtest`, 2D-safe Student-$t_{T-1}$ HLN `diebold_mariano` |
| [`modernforecast.stats`](methods/stats.md) | **Vol. I** (Ch. 4–8) | 30+ classical, ETS, ARIMA, Theta, TBATS, CES, MFLES, SCUM, MSSA/SSA, MSTL & intermittent demand models with unified `season_length` & `.lower`/`.upper` outputs |
| [`modernforecast.conformal`](methods/conformal.md) | **Vol. I** (Ch. 9) & **Vol. II–III** | Exact rational `vovk_order_index` / `vovk_quantile`, `SplitConformalForecaster`, `HorizonAdaptiveConformal`, unbounded `ACIConformal`, `EnbPIForecaster`, `ConformalQuantileRegressor`, `certify_causal_conformal` |
| [`modernforecast.ml`](methods/ml.md) | **Vol. II** (Ch. 1–7) | Leak-free `TemporalFeatureBuilder`, Direct/Recursive/DirRec/MIMO strategies (`MIMOForecaster`, `RidgeLagForecaster`, `CatBoostForecaster` with `has_time=True`, `LightGBMForecaster`, `XGBoostForecaster`, `CustomLagForecaster`), `check_extrapolation_risk`, `assert_temporal_no_shuffle` |
| [`modernforecast.hierarchical`](methods/hierarchical.md) | **Vol. II** (Ch. 8) | `BottomUpReconciler`, `TopDownReconciler`, `OLSReconciler`, `MinTReconciler` (`schafer_strimmer_shrinkage`), `check_coherence`, disjoint-split 2D/3D `ConformalReconciler` |
| [`modernforecast.causal`](methods/causal.md) | **Vol. II** | Cross-fitted `DoubleMLElasticity` (Newey–West HAC SEs), simplex `SyntheticControlForecaster`, `DiDForecaster` with pre-trend testing |
| [`modernforecast.multivariate`](methods/multivariate.md) | **Vol. II** | `VARForecaster` (BIC lag selection, companion stability, Granger F-test, Cholesky IRF, FEVD), Hamilton 2-regime `MarkovSwitchingAR`, conjugate `BayesianDLM` |
| [`modernforecast.beyond`](methods/beyond.md) | **Vol. II** | Pure-NumPy `MiniRocketTransformer` / `MiniRocketClassifier`, Sakoe–Chiba `dtw_distance`, exact z-normalized `matrix_profile` |
| [`modernforecast.mlops`](methods/mlops.md) | **Vol. II** (Ch. 9) | Empirical-Bayes `ColdStartPooler`, `RetrainingPolicySimulator`, FVA + HLN DM + coverage `ShadowModeGate` |
| [`modernforecast.dl`](methods/dl.md) | **Vol. III** (Ch. 1–3) | Pure-NumPy `RevIN`, `DLinearForecaster`, `TSMixerForecaster`, `PatchAttentionForecaster`, `TS2VecEncoder`, `NeuralODEForecaster`, `STGNNForecaster`, analytical `NBEATS`/`NHITS`; optional PyTorch `PatchTSTForecaster`, `iTransformerForecaster`, `DeepQuantileForecaster` |
| [`modernforecast.foundation`](methods/foundation.md) | **Vol. III** (Ch. 4–8) | `MeanScaleTokenizer`, `PatchSequenceTokenizer`, leakage-aware `GIFTEvalScorecard`, `FoundationRouter`, lazy conformal wrappers (`ChronosConformal`, `TimesFMConformal`, `MoiraiConformal`, `TabPFNTSConformal`, `diagnose_regime_shift`) |

---

## Volume I — Classical, Diagnostics, Evaluation & Conformal

| Method / Tool | What it gives you | Public Symbol(s) |
|---|---|---|
| [Forecastability diagnostics](methods/forecastability.md) | 17 entropy, spectral, autocorrelation, intermittency & Hurst diagnostics plus exact nonlinear Fano $\Pi_{\max}$ | `assess_forecastability`, `ForecastabilityReport`, `fano_predictability_bound`, `foreca_omega`, `permutation_entropy`, `weighted_permutation_entropy`, `spectral_entropy`, `spectral_flatness`, `approximate_entropy`, `sample_entropy`, `lempel_ziv_complexity`, `acf_values`, `acf_signal_energy`, `trend_seasonal_strength`, `intermittency_profile`, `hurst_exponent`, `naive_skill_snr`, `turning_point_zscore` |
| [Proper scoring, FVA & DM/HLN](methods/metrics.md) | Scale-free point errors, strictly proper quantile/interval/CRPS rules, purged walk-forward CV, 2D-safe Student-$t_{T-1}$ HLN DM test | `mae`, `rmse`, `smape`, `mase`, `rmsse`, `pinball_loss`, `scaled_pinball`, `winkler_score`, `interval_score`, `wis`, `crps_empirical`, `coverage`, `pit_values`, `fva`, `diebold_mariano`, `rolling_origin_backtest`, `BacktestResult`, `evaluate` |
| [Baselines & classical models](methods/stats.md) | Fast baselines, ETS, ARIMA, Theta, TBATS, CES, MFLES, SCUM, MSTL/STLF, SSA/MSSA, and panel wrapper with unified `season_length` | `Naive`, `SeasonalNaive`, `Drift`, `MovingAverage`, `AutoForecast`, `AutoARIMA`, `AutoETS`, `AutoTheta`, `AutoMFLES`, `AutoTBATS`, `AutoCES`, `SCUM`, `SES`, `Holt`, `DampedHolt`, `HoltWinters`, `MultHoltWinters`, `STLF`, `MSTL`, `Theta`, `TBATS`, `MSSA`, `SSA`, `PanelForecaster`, `ForecastOutput` |
| [Intermittent & renewal demand](methods/intermittent.md) | Specialized sparse/lumpy demand forecasters with conformal intervals | `CrostonClassic`, `CrostonOptimized`, `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA`, `Renewal`, `AutoIntermittent` |
| [Finite-sample conformal & causal audits](methods/conformal.md) | Exact Vovk quantiles, OOS split & horizon-adaptive calibration, unbounded ACI, EnbPI, CQR, and black-box leakage certification | `vovk_order_index`, `vovk_quantile`, `SplitConformalForecaster`, `HorizonAdaptiveConformal`, `ACIConformal`, `EnbPIForecaster`, `ConformalQuantileRegressor`, `certify_causal_conformal`, `audit_prefix_causality`, `audit_batch_counterfactual`, `audit_martingale_impossibility`, `audit_calibration_causality` |

---

## Volume II — Machine Learning, Hierarchical, Causal, Multivariate & MLOps

| Method / Tool | What it gives you | Public Symbol(s) |
|---|---|---|
| [Tabular ML, GBDTs & MIMO](methods/ml.md) | Causal lag/rolling/Fourier features, Direct/Recursive/DirRec/MIMO multi-step models, CatBoost `has_time=True` safety, tree extrapolation risk | `TemporalFeatureBuilder`, `RidgeLagForecaster`, `MIMOForecaster`, `CatBoostForecaster`, `LightGBMForecaster`, `XGBoostForecaster`, `CustomLagForecaster`, `MLForecastOutput`, `check_extrapolation_risk`, `ExtrapolationReport`, `assert_temporal_no_shuffle` |
| [Hierarchical reconciliation](methods/hierarchical.md) | Coherent Bottom-Up, Top-Down, OLS, MinT (Schäfer–Strimmer shrinkage), and disjoint-split conformal reconciliation | `BottomUpReconciler`, `TopDownReconciler`, `OLSReconciler`, `MinTReconciler`, `ConformalReconciler`, `schafer_strimmer_shrinkage`, `check_coherence` |
| [Causal & counterfactual](methods/causal.md) | Deconfounded price/promo elasticity via cross-fitted Double ML (HAC SEs), simplex Synthetic Control with conformal bands, DiD with pre-trend test | `DoubleMLElasticity`, `ElasticityResult`, `SyntheticControlForecaster`, `SyntheticControlResult`, `DiDForecaster`, `DiDResult` |
| [Multivariate & state space](methods/multivariate.md) | Stable VAR(p) with IRF/FEVD/Granger causality, Hamilton 2-regime Markov-Switching AR, conjugate Bayesian DLM | `VARForecaster`, `GrangerResult`, `MarkovSwitchingAR`, `MarkovSwitchingResult`, `BayesianDLM`, `DLMForecastResult` |
| [Beyond forecasting](methods/beyond.md) | Pure-NumPy time-series classification, elastic DTW similarity, and z-normalized Matrix Profile motif/discord discovery | `MiniRocketTransformer`, `MiniRocketClassifier`, `dtw_distance`, `matrix_profile`, `MatrixProfileResult` |
| [Production MLOps](methods/mlops.md) | Empirical-Bayes new-SKU cold-start pooling, retraining cadence economics, and automated champion/challenger promotion gate | `ColdStartPooler`, `ColdStartForecast`, `RetrainingPolicySimulator`, `RetrainingEconomicsResult`, `ShadowModeGate`, `ShadowGateResult` |

---

## Volume III — Deep Learning, Transformers & Foundation Models

| Method / Tool | What it gives you | Public Symbol(s) |
|---|---|---|
| [Pure-NumPy deep learning](methods/dl.md) | Zero-PyTorch `RevIN`, `DLinear`, `TSMixer`, `PatchAttention`, `TS2Vec`, irregular-time `NeuralODE`, graph `STGNN`, and analytical `NBEATS`/`NHITS` | `RevIN`, `DLinearForecaster`, `TSMixerForecaster`, `PatchAttentionForecaster`, `TS2VecEncoder`, `NeuralODEForecaster`, `STGNNForecaster`, `NBEATS`, `NHITS`, `NBEATSConfig`, `NHITSConfig`, `DLForecastOutput` |
| [Optional PyTorch deep learning](methods/dl.md#optional-pytorch-forecasters-dl) | End-to-end backpropagated PatchTST, iTransformer, and CQR-calibrated DeepQuantile with causal OOS conformal intervals | `PatchTSTForecaster`, `iTransformerForecaster`, `DeepQuantileForecaster` |
| [Foundation-model engines & wrappers](methods/foundation.md) | Chronos/TimesFM/Moirai tokenizers, contamination-aware GIFT-Eval scorecard, FVA+DM routing gate, and zero-download conformal wrappers | `MeanScaleTokenizer`, `PatchSequenceTokenizer`, `GIFTEvalEntry`, `GIFTEvalScorecard`, `FoundationRouter`, `FoundationRouteDecision`, `ChronosConformal`, `TimesFMConformal`, `MoiraiConformal`, `TabPFNTSConformal`, `FoundationForecastOutput`, `diagnose_regime_shift` |

---

## Find it by the name you know

| You are looking for | Where to go |
|---|---|
| ForeCA $\Omega$, Fano bound, permutation/spectral entropy, ADI/$\text{CV}^2$ | [Forecastability & Fano bound](methods/forecastability.md) |
| MASE, RMSSE, WIS, CRPS, Pinball, FVA, Diebold–Mariano, walk-forward CV | [Proper metrics, FVA & DM/HLN](methods/metrics.md) |
| Finite-sample Vovk quantile, ACI, EnbPI, CQR, leakage certification | [Conformal intervals & causal audit](methods/conformal.md) |
| AutoETS, AutoARIMA, AutoTheta, Holt–Winters, TBATS, MSTL, MSSA, SCUM | [Baselines, ETS, ARIMA & state space](methods/stats.md) |
| Croston, SBA, TSB, ADIDA, IMAPA, intermittent/lumpy SKUs | [Intermittent & renewal demand](methods/intermittent.md) |
| MinT, Schäfer–Strimmer shrinkage, Bottom-Up, Top-Down, coherent intervals | [Hierarchical & MinT reconciliation](methods/hierarchical.md) |
| CatBoost `has_time=True`, LightGBM, XGBoost, MIMO, tree extrapolation cliff | [Tabular ML, GBDTs & MIMO](methods/ml.md) |
| Price elasticity, Double ML, Synthetic Control, Difference-in-Differences | [Causal elasticity, Synthetic Control & DiD](methods/causal.md) |
| VAR, Granger causality, IRF, FEVD, Hamilton regime switching, Bayesian DLM | [Multivariate VAR, Markov-Switching & DLM](methods/multivariate.md) |
| MiniROCKET, DTW, Matrix Profile, motif/discord anomaly detection | [Classification, DTW & Matrix Profile](methods/beyond.md) |
| New-SKU cold start, retraining schedule, champion/challenger shadow gate | [Cold-start, retraining & shadow gates](methods/mlops.md) |
| RevIN, DLinear, TSMixer, PatchTST, iTransformer, N-BEATS, N-HiTS, Neural ODE, STGNN | [Pure-NumPy & PyTorch deep learning](methods/dl.md) |
| Chronos, TimesFM, Moirai, TabPFN-TS, GIFT-Eval contamination, FM routing | [Foundation models, tokenizers & routing](methods/foundation.md) |
