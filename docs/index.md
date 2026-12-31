# modernforecast

Unified, mathematically verified Python forecasting — Classical & Statistical, Machine Learning, Causal & Multivariate, Deep Learning, Transformers, and Foundation Models behind one distribution-free conformal API. **Core dependencies are strictly `numpy` and `conformalforecasting`, with PEP 562 lazy loading (`<15 ms` cold import).**

!!! note "v1.0.0 Installation"
    `modernforecast` v1.0.0 currently installs directly from GitHub (`valeman/modernforecast@v1.0.0`), paired with `conformalforecasting>=0.5.0` from PyPI. Optional extras (`[fast]`, `[ml]`, `[dl]`, `[fm]`, `[all]`) install strictly on demand.

=== "pip (core — recommended)"

    ```bash
    pip install "conformalforecasting>=0.5.0"
    pip install "git+https://github.com/valeman/modernforecast.git@v1.0.0"
    ```

=== "pip (with Numba JIT)"

    ```bash
    pip install "conformalforecasting>=0.5.0"
    pip install "modernforecast[fast] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"
    ```

=== "pip (with GBDTs / ML)"

    ```bash
    pip install "conformalforecasting>=0.5.0"
    pip install "modernforecast[ml] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"
    ```

=== "pip (with PyTorch DL/FM)"

    ```bash
    pip install "conformalforecasting>=0.5.0"
    pip install "modernforecast[dl] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"
    ```

## Quickstarts

=== "Classical + Conformal"

    ```python
    import numpy as np
    from modernforecast.forecastability import assess_forecastability
    from modernforecast.stats import AutoForecast, SeasonalNaive
    from modernforecast.metrics import diebold_mariano, mase
    from modernforecast.conformal import ACIConformal

    rng = np.random.default_rng(42)
    t = np.arange(180, dtype=float)
    y = 100.0 + 0.4 * t + 12.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.5, len(t))

    # 1) Diagnose forecastability before modeling
    report = assess_forecastability(y, season_length=12)
    print(report.regime, f"ForeCA={report.foreca_omega:.3f}", f"Fano Pi_max={report.fano_pi_max:.3f}")

    # 2) Fit AutoForecast with strictly out-of-sample conformal intervals
    fc = AutoForecast(season_length=12).fit(y[:-12]).forecast(h=12, level=[80, 95])
    print("MASE:", round(mase(y[-12:], fc.predictions, y[:-12], season_length=12), 4))

    # 3) Exact Student-t_{T-1} HLN Diebold-Mariano comparison vs SeasonalNaive
    naive_fc = SeasonalNaive(season_length=12).fit(y[:-12]).forecast(h=12)
    print(diebold_mariano(y[-12:], fc.predictions, naive_fc.predictions, h=12, hln_correction=True))

    # 4) Online Adaptive Conformal Inference under distribution shift
    aci = ACIConformal(alpha=0.10, gamma=0.05, window=40).calibrate(np.abs(rng.normal(0, 1, 30)))
    lo, hi, err = aci.predict_and_update(y_pred=170.0, y_true=171.2)
    ```

=== "ML + Causal + MinT"

    ```python
    import numpy as np
    from modernforecast.ml import MIMOForecaster
    from modernforecast.causal import DoubleMLElasticity
    from modernforecast.mlops import ShadowModeGate

    rng = np.random.default_rng(7)
    t = np.arange(200, dtype=float)
    y = 50.0 + 0.3 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.5, len(t))

    # Multi-output (MIMO) ML forecaster with horizon-adaptive conformal intervals
    mimo = MIMOForecaster(horizon=12, lags=(1, 2, 3, 12), rolling_windows=(6, 12)).fit(y)
    fc = mimo.forecast(h=12, level=(80, 95))

    # Deconfounded price elasticity via cross-fitted Double ML (HAC standard errors)
    seas = np.sin(2.0 * np.pi * t / 12.0)
    X_ctrl = np.column_stack([seas, np.cos(2.0 * np.pi * t / 12.0), 0.01 * t])
    log_p = 2.0 + 0.6 * seas + rng.normal(0.0, 0.12, len(t))
    log_q = 5.0 - 1.8 * log_p + 2.4 * seas + rng.normal(0.0, 0.10, len(t))
    elast = DoubleMLElasticity(n_folds=5, hac_lags=4).fit(log_q, log_p, X_ctrl).result_
    print(f"Estimated elasticity: {elast.theta:.3f} (95% CI: [{elast.ci_low:.3f}, {elast.ci_high:.3f}])")

    # Production champion/challenger promotion gate (FVA + HLN DM + coverage + extrapolation guard)
    gate = ShadowModeGate(min_fva=0.05, max_dm_p=0.05, target_coverage=0.90)
    ```

=== "Pure-NumPy DL + Foundation"

    ```python
    import numpy as np
    from modernforecast.dl import DLinearForecaster, PatchAttentionForecaster
    from modernforecast.foundation import GIFTEvalEntry, GIFTEvalScorecard, MeanScaleTokenizer

    rng = np.random.default_rng(11)
    t = np.arange(180, dtype=float)
    y = 100.0 + 0.4 * t + 12.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.2, len(t))

    # Sub-millisecond RevIN + DLinear with strictly out-of-sample conformal intervals
    fc_dl = DLinearForecaster(context_len=24, moving_avg=5).fit(y[:-12]).forecast(h=12, level=[80, 95])

    # Patch Self-Attention with inspectable attention weights
    pat = PatchAttentionForecaster(context_len=32, patch_len=8, stride=4, d_model=24, n_heads=4).fit(y[:-12])
    fc_pat = pat.forecast(h=12, level=[80, 95])

    # Mean-scale tokenization & leakage-aware GIFT-Eval aggregation
    tok = MeanScaleTokenizer(n_bins=4096, bound=15.0)
    token_ids, scale = tok.encode(y)

    scorecard = GIFTEvalScorecard([
        GIFTEvalEntry("retail_wk", "W", 12, 0.80, 1.00, 0.75, 1.00, leaked_in_pretraining=False),
        GIFTEvalEntry("energy_hr", "H", 24, 0.90, 1.00, 0.85, 1.00, leaked_in_pretraining=False),
        GIFTEvalEntry("contaminated_ds", "D", 14, 0.10, 1.00, 0.10, 1.00, leaked_in_pretraining=True),
    ]).summarize(exclude_contaminated=True)
    print("Clean geometric-mean rel-MASE:", round(scorecard["gmean_rel_mase"], 4))
    ```

## Explore by task

<div class="grid cards" markdown>

-   **Forecastability & proper evaluation** · *`forecastability` + `metrics`*

    ---

    17-metric pre-modeling diagnostics (ForeCA $\Omega$, permutation/spectral/ApEn/SampEn entropy, Hurst, LZ complexity, ADI/$\text{CV}^2$, exact nonlinear Fano $\Pi_{\max}$), scale-free proper scoring (`mase`, `rmsse`, `pinball_loss`, `wis`, `crps_empirical`), `fva`, purged `rolling_origin_backtest`, and 2D-safe Student-$t_{T-1}$ HLN `diebold_mariano`.

    [Forecastability →](methods/forecastability.md) · [Metrics & DM →](methods/metrics.md)

-   **Finite-sample conformal & causal audits** · *`conformal`*

    ---

    Exact rational Vovk order statistics (`vovk_order_index`, `vovk_quantile`), strictly out-of-sample `SplitConformalForecaster`, `HorizonAdaptiveConformal`, unbounded `ACIConformal`, `EnbPIForecaster`, non-crossing `ConformalQuantileRegressor`, and `certify_causal_conformal`.

    [Conformal & causal audit →](methods/conformal.md)

-   **Classical, ETS, ARIMA & intermittent** · *`stats`*

    ---

    30+ unified models with consistent `season_length` and `.lower[level]` / `.upper[level]` outputs: `Naive`, `SeasonalNaive`, `Drift`, `AutoForecast`, `AutoARIMA`, `AutoETS`, `AutoTheta`, `AutoMFLES`, `AutoTBATS`, `AutoCES`, `SCUM`, `MSSA`/`SSA`, `MSTL`, `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA`, `Renewal`.

    [Classical & ETS/ARIMA →](methods/stats.md) · [Intermittent demand →](methods/intermittent.md)

-   **Hierarchical & coherent reconciliation** · *`hierarchical`*

    ---

    `BottomUpReconciler`, `TopDownReconciler`, `OLSReconciler`, `MinTReconciler` (BLAS-accelerated Schäfer–Strimmer covariance shrinkage), rank-deficient $S$ guards, `check_coherence`, and disjoint-split 2D/3D `ConformalReconciler`.

    [Hierarchical reconciliation →](methods/hierarchical.md)

-   **Global & panel machine learning** · *`ml`*

    ---

    Strictly causal `TemporalFeatureBuilder`, Direct/Recursive/DirRec/MIMO multi-step strategies (`MIMOForecaster`, `RidgeLagForecaster`, `CatBoostForecaster` with `has_time=True` enforced, `LightGBMForecaster`, `XGBoostForecaster`, `CustomLagForecaster`), `assert_temporal_no_shuffle`, and `check_extrapolation_risk`.

    [Tabular ML & GBDTs →](methods/ml.md)

-   **Causal, multivariate, TSAD & MLOps** · *`causal` + `multivariate` + `beyond` + `mlops`*

    ---

    `DoubleMLElasticity` (HAC SEs), `SyntheticControlForecaster`, `DiDForecaster`; `VARForecaster` (IRF/FEVD/Granger), Hamilton `MarkovSwitchingAR`, `BayesianDLM`; `MiniRocketClassifier`, `dtw_distance`, `matrix_profile`; `ColdStartPooler`, `RetrainingPolicySimulator`, `ShadowModeGate`.

    [Causal →](methods/causal.md) · [Multivariate →](methods/multivariate.md) · [MLOps →](methods/mlops.md)

-   **Deep learning & foundation models** · *`dl` + `foundation`*

    ---

    Pure-NumPy `RevIN`, `DLinearForecaster`, `TSMixerForecaster`, `PatchAttentionForecaster`, `TS2VecEncoder`, `NeuralODEForecaster`, `STGNNForecaster`, analytical `NBEATS`/`NHITS`; optional PyTorch `PatchTSTForecaster`, `iTransformerForecaster`, `DeepQuantileForecaster`; `MeanScaleTokenizer`, `PatchSequenceTokenizer`, `GIFTEvalScorecard`, `FoundationRouter`, and lazy conformal wrappers (`ChronosConformal`, `TimesFMConformal`, `MoiraiConformal`, `TabPFNTSConformal`).

    [Deep learning →](methods/dl.md) · [Foundation models →](methods/foundation.md)

</div>

## Which submodule should I pick?

```mermaid
flowchart TD
    A["What stage of the forecasting workflow are you in?"] --> B["Diagnose & evaluate"]
    A --> C["Classical & hierarchical"]
    A --> D["Tabular ML, causal & systems"]
    A --> E["Deep learning & foundation models"]

    B --> B1["Is the series forecastable? -> modernforecast.forecastability"]
    B --> B2["Score, backtest & compare models -> modernforecast.metrics"]
    B --> B3["Calibrate & certify intervals -> modernforecast.conformal"]

    C --> C1["Single/panel classical & intermittent -> modernforecast.stats"]
    C --> C2["Coherent group/SKU hierarchies -> modernforecast.hierarchical"]

    D --> D1["Global GBDTs, lags & MIMO -> modernforecast.ml"]
    D --> D2["Price elasticity & counterfactual lift -> modernforecast.causal"]
    D --> D3["VAR, regime switching & Bayesian DLM -> modernforecast.multivariate"]
    D --> D4["Classification, DTW, anomalies & MLOps -> modernforecast.beyond / mlops"]

    E --> E1["Pure-NumPy & PyTorch neural forecasters -> modernforecast.dl"]
    E --> E2["Tokenizers, GIFT-Eval, routing & FM wrappers -> modernforecast.foundation"]
```

## Core design invariants

1. **Zero in-sample calibration defaults:** Every prediction interval calibrates strictly on chronological out-of-sample residuals.
2. **Exact finite-sample Vovk quantiles:** Order statistics use exact rational arithmetic $k = \lceil (n+1)(1-\alpha) \rceil$ via $O(n)$ `np.partition` and refuse impossible calibration sizes ($n < \lceil 1/\alpha \rceil - 1$).
3. **Horizon-aware non-crossing intervals:** Multi-step intervals track per-horizon uncertainty across $h = 1 \dots H$ and enforce monotone nesting across nominal levels.
4. **Temporal tree safety:** `CatBoostForecaster` enforces `has_time=True` by default, and `assert_temporal_no_shuffle` blocks random CV shuffles.
5. **Zero-bloat lazy core:** Core `modernforecast` depends only on `numpy` and `conformalforecasting`, with AST-verified zero forbidden imports across `src/modernforecast/`.

## Official companion books

`modernforecast` is the unified Python stack for the **3-Volume *Mastering Modern Time Series Forecasting, Second Edition*** trilogy and companion forecasting books at [valeriy.ai/books](https://valeriy.ai/books/):

- ***Mastering Modern Time Series Forecasting, Second Edition*** (3-Volume Series):
  - **Volume I:** Classical & Statistical Forecasting
  - **Volume II:** Machine Learning, Global Panels & Hierarchical Forecasting
  - **Volume III:** Deep Learning, Transformers & Foundation Models
- ***Mastering Modern Forecasting: Principles and Practice in Python***
- ***Probabilistic Forecasting with Conformal Prediction in Python***
- ***Forecasting Metrics That Don't Lie***

## More resources

| I want to | Page |
|---|---|
| See all 12 submodules mapped to Volumes I–III | [What's inside](whats-inside.md) |
| Follow end-to-end workflows across the entire stack | [User guide](guide.md) |
| Inspect verified M4/M3/Tourism & CPU latency benchmarks | [Benchmarks](benchmarks.md) |
| Review line-by-line correctness audits & verified fixes | [Audits & verification](audits.md) |
| Check install extras, finite-sample rules & common questions | [FAQ](faq.md) |
| Look up exact function/class signatures and parameters | [API reference](api.md) |
