# Changelog

All notable changes to `modernforecast` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-29

First production-stable release unifying all 12 submodules of the `modernforecast`
stack with strictly out-of-sample finite-sample conformal intervals, zero heavy
core dependencies (`numpy` + `conformalforecasting` only), and PEP 562 lazy
loading (`<15 ms` cold import).

### Added
- **12 Unified Submodules (PEP 562 lazy-loaded):**
  - `modernforecast.forecastability`: 17-metric pre-modeling diagnostics (permutation, weighted permutation, spectral, approximate & sample entropy; ForeCA $\Omega$; Hurst exponent; Lempel-Ziv complexity; spectral flatness; turning-point z-score; seasonal/trend strength; ADI/$\text{CV}^2$ intermittency) plus exact nonlinear Fano predictability bound $\Pi_{\max}$.
  - `modernforecast.stats`: Classical, statistical, intermittent, and state-space models (`AutoForecast`, `AutoARIMA`, `AutoETS`, `AutoTheta`, `AutoMFLES`, `AutoTBATS`, `AutoCES`, `SCUM`, `MSSA`/`SSA`, `MSTL`, `STLF`, `SES`, `Holt`, `DampedHolt`, `HoltWinters`, `MultHoltWinters`, `CrostonClassic`/`SBA`/`Optimized`, `TSB`, `ADIDA`, `IMAPA`, `Renewal`, `Naive`, `SeasonalNaive`, `Drift`, `MovingAverage`, `PanelForecaster`).
  - `modernforecast.metrics`: Strictly proper & scale-free evaluation (`MASE`, `RMSSE`, `pinball_loss`, `scaled_pinball`, `WIS`, `CRPS`, `interval_score`, `winkler_score`, `coverage`, `pit_values`, `fva`), strict chronological `rolling_origin_backtest`, and `diebold_mariano`.
  - `modernforecast.conformal`: Exact rational `vovk_order_index` and `vovk_quantile` with impossible-window rejection, `SplitConformalForecaster`, `HorizonAdaptiveConformal`, `ACIConformal`, `EnbPIForecaster`, `ConformalQuantileRegressor`, and `certify_causal_conformal` prefix/batch/calibration leakage audits.
  - `modernforecast.hierarchical`: `BottomUpReconciler`, `TopDownReconciler` (`average_proportions` & `proportions_of_averages`), `OLSReconciler`, `MinTReconciler` with BLAS-accelerated Schäfer–Strimmer shrinkage (`schafer_strimmer_shrinkage`), rank-deficient $S$ rejection, and disjoint-split `ConformalReconciler` (2D & 3D horizon-adaptive).
  - `modernforecast.ml`: Leak-free `TemporalFeatureBuilder`, Direct/Recursive/DirRec/MIMO multi-step strategies (`MIMOForecaster`, `RidgeLagForecaster`, `CatBoostForecaster` with `has_time=True` enforced, `LightGBMForecaster`, `XGBoostForecaster`, `CustomLagForecaster`), anti-shuffle temporal guard (`assert_temporal_no_shuffle`), and tree extrapolation diagnostics (`check_extrapolation_risk`).
  - `modernforecast.causal`: Cross-fitted `DoubleMLElasticity` with Newey–West HAC standard errors, simplex-constrained `SyntheticControlForecaster`, and `DiDForecaster` with pre-trend testing.
  - `modernforecast.multivariate`: Stable `VARForecaster` (companion eigenvalues, orthogonalized IRF, FEVD, Granger causality), Hamilton `MarkovSwitchingAR`, and conjugate `BayesianDLM`.
  - `modernforecast.beyond`: Pure-NumPy `MiniRocketTransformer` / `MiniRocketClassifier`, Sakoe–Chiba `dtw_distance`, and STOMP `matrix_profile` for motif/discord anomaly detection.
  - `modernforecast.mlops`: Empirical-Bayes `ColdStartPooler`, `RetrainingPolicySimulator`, and FVA/DM/coverage `ShadowModeGate`.
  - `modernforecast.dl`: Pure-NumPy `RevIN`, `DLinearForecaster`, `TSMixerForecaster`, `PatchAttentionForecaster`, `TS2VecEncoder`, `NeuralODEForecaster`, `STGNNForecaster`, lazy analytical `NBEATS`/`NHITS`, plus optional PyTorch `[dl]` wrappers (`PatchTSTForecaster`, `iTransformerForecaster`, `DeepQuantileForecaster`).
  - `modernforecast.foundation`: Pure-NumPy `MeanScaleTokenizer`, `PatchSequenceTokenizer`, leakage-aware `GIFTEvalScorecard`, `FoundationRouter`, and lazy zero-download conformal wrappers (`ChronosConformal`, `TimesFMConformal`, `MoiraiConformal`, `TabPFNTSConformal`, `diagnose_regime_shift`).
- **CI & Packaging Workflows:** GitHub Actions test matrix across Python `3.10`–`3.13` (pytest, ruff, zero-forbidden-imports gate) and PyPI Trusted Publishing (OIDC) release workflow.

### Changed & Hardened
- **Exact Student-$t_{T-1}$ HLN Diebold–Mariano Test:** `diebold_mariano(..., hln_correction=True)` now evaluates exact two-sided $p$-values under Student's $t$-distribution with $T - 1$ degrees of freedom via a pure-Python regularized incomplete beta continued fraction (`_t_sf_two_sided`), eliminating normal-tail anti-conservatism on small evaluation windows.
- **Unbounded `ACIConformal` Under Distribution Shift:** `ACIConformal` now returns $+\infty$ strictly when $\alpha_t \le 0$ (per Gibbs & Candès, 2021) instead of heuristic finite clipping, preserving exact long-run distribution-free coverage guarantees under abrupt regime shifts.
- **Pure-NumPy BLAS & Cache Acceleration:** Replaced 3D `np.einsum` gradient contractions in `TSMixerForecaster` (`2.99×` faster) and `TS2VecEncoder` (`1.24×` faster) with 2D BLAS `DGEMM`, fused GELU forward/backward `tanh`, and hoisted transposed RK4 operators in `NeuralODEForecaster` (`1.36×` faster) with verified machine-epsilon numerical parity ($\le 2.6 \times 10^{-13}$).
- **Development Status:** Promoted package classifier to `Development Status :: 5 - Production/Stable`.
