# `modernforecast`

**Unified, mathematically verified Python forecasting — Classical & Statistical, Machine Learning, Causal & Multivariate, Deep Learning, Transformers, and Foundation Models under one clean, distribution-free conformal API.**

[![Documentation](https://img.shields.io/badge/docs-valeman.github.io%2Fmodernforecast-blue.svg)](https://valeman.github.io/modernforecast/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Version 1.0.0](https://img.shields.io/badge/version-1.0.0-brightgreen.svg)](CHANGELOG.md)

**Documentation:** https://valeman.github.io/modernforecast/ · **Companion Books:** https://valeriy.ai/books/  
Author: **Valery Manokhin, PhD, MBA, CQF** (`val@valeriy.ai` · https://valeriy.ai/)  
Copyright © 2026 Valery Manokhin. Licensed under the MIT License.

---

## Why `modernforecast` Exists

Production forecasting teams routinely stitch together incompatible libraries and silently inherit statistical bugs that distort inventory, staffing, and financial decisions:

- **In-sample residual calibration** that understates out-of-sample uncertainty by 2×–4×.
- **Missing finite-sample Vovk `(n + 1)` order statistics** (bare linear-interpolated `np.quantile` breaks finite-sample coverage guarantees and fails to reject impossible window counts `n < ceil(1 / alpha) - 1`).
- **Frozen scalar interval widths** across multi-step horizons `h = 1..H`, ignoring error growth over lead time.
- **Asymmetric MAPE defaults** that reward systematic under-forecasting and explode near zero.
- **Temporal leakage in ML pipelines** from shuffled CV splits, lookahead scaling, or missing `has_time=True` ordered boosting guards.

`modernforecast` unifies **12 lazily loaded submodules** (`<15 ms` cold import, zero heavy core dependencies beyond `numpy` and `conformalforecasting`) under one deterministic, causality-certified API.

---

## Installation

`modernforecast` v1.0.0 currently installs directly from GitHub (`valeman/modernforecast@v1.0.0`), paired with `conformalforecasting>=0.5.0` from PyPI:

```bash
# Core pure-NumPy stack (Stats, Forecastability, Metrics, Conformal, Hierarchical,
# Causal, Multivariate, Beyond/TSAD, MLOps, pure-NumPy DL & FM Tokenizers/Routing)
pip install "conformalforecasting>=0.5.0"
pip install "git+https://github.com/valeman/modernforecast.git@v1.0.0"

# Optional extras installed strictly on demand
pip install "modernforecast[fast] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"   # Numba JIT acceleration
pip install "modernforecast[ml] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"     # CatBoost, LightGBM, XGBoost, scikit-learn
pip install "modernforecast[dl] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"     # Optional PyTorch PatchTST / iTransformer / DeepQuantile
pip install "modernforecast[fm] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"     # Optional PyTorch runtime for pretrained FM backends
pip install "modernforecast[all] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"    # Full stack including pandas & polars adapters
```

---

## Architecture: All 12 Submodules

Every submodule is lazily loaded via PEP 562 (`import modernforecast` loads zero GBDT, PyTorch, or foundation-model weights).

| Submodule | Scope | Key Classes & Functions |
|---|---|---|
| `modernforecast.forecastability` | Pre-modeling diagnostics | `assess_forecastability` (17 metrics: ForeCA $\Omega$, permutation/spectral/sample/approx entropy, Hurst, LZ complexity, ADI/$\text{CV}^2$), exact nonlinear `fano_predictability_bound` |
| `modernforecast.stats` | Classical & statistical | `AutoForecast`, `AutoARIMA`, `AutoETS`, `AutoTheta`, `AutoMFLES`, `AutoTBATS`, `AutoCES`, `SCUM`, `MSSA`/`SSA`, `MSTL`, `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA`, `Renewal`, `Naive`, `SeasonalNaive`, `Drift` |
| `modernforecast.metrics` | Proper scoring & testing | `mase`, `rmsse`, `pinball_loss`, `wis`, `crps_empirical`, `interval_score`, `winkler_score`, `coverage`, `fva`, `diebold_mariano` (exact Student-$t_{T-1}$ HLN), `rolling_origin_backtest` |
| `modernforecast.conformal` | Finite-sample uncertainty | `vovk_order_index`, `vovk_quantile`, `SplitConformalForecaster`, `HorizonAdaptiveConformal`, unbounded `ACIConformal`, `EnbPIForecaster`, `ConformalQuantileRegressor`, `certify_causal_conformal` |
| `modernforecast.hierarchical` | Coherent reconciliation | `BottomUpReconciler`, `TopDownReconciler`, `OLSReconciler`, `MinTReconciler` (Schäfer–Strimmer shrinkage), `ConformalReconciler`, `check_coherence` |
| `modernforecast.ml` | Global & panel ML | `TemporalFeatureBuilder`, `MIMOForecaster`, `RidgeLagForecaster`, `CatBoostForecaster` (`has_time=True`), `LightGBMForecaster`, `XGBoostForecaster`, `check_extrapolation_risk`, `assert_temporal_no_shuffle` |
| `modernforecast.causal` | Counterfactual & pricing | `DoubleMLElasticity` (cross-fitted + Newey–West HAC), `SyntheticControlForecaster`, `DiDForecaster` |
| `modernforecast.multivariate` | Systems & regimes | `VARForecaster` (IRF, FEVD, Granger causality), Hamilton `MarkovSwitchingAR`, conjugate `BayesianDLM` |
| `modernforecast.beyond` | Classification & TSAD | `MiniRocketClassifier`, `MiniRocketTransformer`, Sakoe–Chiba `dtw_distance`, STOMP `matrix_profile` |
| `modernforecast.mlops` | Production governance | `ColdStartPooler`, `RetrainingPolicySimulator`, `ShadowModeGate` (FVA + HLN DM + coverage) |
| `modernforecast.dl` | Deep learning & graphs | Pure-NumPy `RevIN`, `DLinearForecaster`, `TSMixerForecaster`, `PatchAttentionForecaster`, `TS2VecEncoder`, `NeuralODEForecaster`, `STGNNForecaster`, analytical `NBEATS`/`NHITS`; optional PyTorch `PatchTSTForecaster`, `iTransformerForecaster`, `DeepQuantileForecaster` |
| `modernforecast.foundation` | Foundation models | `MeanScaleTokenizer`, `PatchSequenceTokenizer`, leakage-aware `GIFTEvalScorecard`, `FoundationRouter`, lazy conformal wrappers (`ChronosConformal`, `TimesFMConformal`, `MoiraiConformal`, `TabPFNTSConformal`, `diagnose_regime_shift`) |

---

## Quickstarts

### 1. Classical, Forecastability & Finite-Sample Conformal

```python
import numpy as np
from modernforecast.forecastability import assess_forecastability
from modernforecast.stats import AutoForecast, SeasonalNaive
from modernforecast.metrics import diebold_mariano, mase, rolling_origin_backtest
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

### 2. Global ML, Causal Elasticity, Hierarchical MinT & Shadow Gating

```python
import numpy as np
from modernforecast.ml import MIMOForecaster, RidgeLagForecaster
from modernforecast.causal import DoubleMLElasticity
from modernforecast.hierarchical import ConformalReconciler, check_coherence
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

### 3. Pure-NumPy Deep Learning & Foundation-Model Tooling (Zero PyTorch Required)

```python
import numpy as np
from modernforecast.dl import (
    DLinearForecaster,
    PatchAttentionForecaster,
    TSMixerForecaster,
    TS2VecEncoder,
    NeuralODEForecaster,
    STGNNForecaster,
)
from modernforecast.foundation import (
    FoundationRouter,
    GIFTEvalEntry,
    GIFTEvalScorecard,
    MeanScaleTokenizer,
)

rng = np.random.default_rng(11)
t = np.arange(180, dtype=float)
y = 100.0 + 0.4 * t + 12.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.2, len(t))

# Sub-millisecond RevIN + DLinear with strictly out-of-sample conformal intervals
fc_dl = DLinearForecaster(context_len=24, moving_avg=5).fit(y[:-12]).forecast(h=12, level=[80, 95])

# Channel-independent Patch Self-Attention with inspectable attention maps
pat = PatchAttentionForecaster(context_len=32, patch_len=8, stride=4, d_model=24, n_heads=4).fit(y[:-12])
fc_pat = pat.forecast(h=12, level=[80, 95])

# Chronos-style mean-scale tokenization & leakage-aware GIFT-Eval aggregation
tok = MeanScaleTokenizer(n_bins=4096, bound=15.0)
token_ids, scale = tok.encode(y)

scorecard = GIFTEvalScorecard([
    GIFTEvalEntry("retail_wk", "W", 12, 0.80, 1.00, 0.75, 1.00, leaked_in_pretraining=False),
    GIFTEvalEntry("energy_hr", "H", 24, 0.90, 1.00, 0.85, 1.00, leaked_in_pretraining=False),
    GIFTEvalEntry("contaminated_ds", "D", 14, 0.10, 1.00, 0.10, 1.00, leaked_in_pretraining=True),
]).summarize(exclude_contaminated=True)
print("Clean geometric-mean rel-MASE:", round(scorecard["gmean_rel_mase"], 4))
```

---

## Verified Benchmark Highlights

### 23-Series Real Benchmark (M4 + M3 + Tourism, `OPENBLAS_NUM_THREADS=1`)

Evaluated strictly out-of-sample across `m3_monthly`, `m3_other`, `m4_daily`, `m4_monthly`, `m4_quarterly`, `tourism_monthly`, and `tourism_quarterly` (see [Benchmarks](https://valeman.github.io/modernforecast/benchmarks/) and [Audits & verification](https://valeman.github.io/modernforecast/audits/)):

| Model | `n_ok` | Latency (`ms/series`) | `MASE` | `RMSSE` | `Cov@80%` | `Cov@95%` |
|---|---:|---:|---:|---:|---:|---:|
| `SeasonalNaive` | 23/23 | 2.45 | 1.6688 | 1.5782 | 65.4% | 85.7% |
| `AutoETS` | 23/23 | 973.98 | **1.4262** | 1.3749 | 77.5% | **94.8%** |
| `NHITS` (pure NumPy) | 23/23 | 47.78 | 1.4347 | 1.3780 | 73.4% | 84.6% |
| `AutoTheta` | 23/23 | 166.93 | 1.4419 | **1.3729** | 75.9% | 89.1% |
| `NBEATS` (pure NumPy) | 23/23 | 62.58 | 1.4804 | 1.3938 | 68.7% | 86.4% |
| `RidgeLag_Direct` | 20/23 | 35.43 | 1.5180 | 1.4001 | 74.2% | 87.9% |
| `CatBoost_hasTime` | 20/23 | 829.09 | 1.7758 | 1.5714 | 78.5% | 90.0% |

*Three short series lacked sufficient history for `lags=(1,2,12) + h=12 + 35%` chronological calibration (`n >= 19` for 95% Vovk validity) and are excluded from univariate ML averages rather than silently under-covering.*

### Pure-NumPy Deep Learning & Foundation-Model Latencies (Single-Threaded CPU)

Measured on Linux x86_64 (`CPython 3.13`, `OPENBLAS_NUM_THREADS=1`, full `fit()` + OOS conformal `forecast(h=12)`):

| Estimator / Engine | Workload | Latency (`ms/call`) |
|---|---|---:|
| `MeanScaleTokenizer` | 4,096 bins encode + decode + entropy (`T=240`) | `0.026 ms` |
| `GIFTEvalScorecard` | 96 cells × 6 frequencies + leakage audit | `0.093 ms` |
| `DLinearForecaster` | RevIN + closed-form trend/seasonal ridge + OOS conformal | `0.893 ms` |
| `STGNNForecaster` | 8-node 2-hop graph diffusion (`T=200`) + OOS conformal | `4.464 ms` |
| `PatchAttentionForecaster` | 4-head patch self-attention (`L=32, P=8`) + OOS conformal | `5.596 ms` |
| `NeuralODEForecaster` | Irregularly sampled RK4 ODE-RNN (`T=180`) + OOS conformal | `20.680 ms` |
| `TSMixerForecaster` | 2-channel RevIN residual MLP (`50` AdamW epochs) + OOS conformal | `36.117 ms` |
| `TS2VecEncoder` | 16×96 panel hierarchical InfoNCE (`25` epochs) + pooling | `118.385 ms` |

---

## Core Design Invariants (Enforced in CI)

1. **Zero In-Sample Calibration Defaults:** Every prediction interval calibrates strictly on out-of-sample rolling-origin residuals.
2. **Exact Finite-Sample Vovk Quantiles:** Uses exact rational `ceil((n + 1)(1 - alpha))` order statistics and rejects impossible window counts (`n < ceil(1 / alpha) - 1`).
3. **Horizon-Aware Non-Crossing Intervals:** Multi-step intervals scale properly across `h = 1..H` and guarantee monotone nesting (`lo_95 <= lo_80 <= point <= hi_80 <= hi_95`).
4. **Temporal Tree Safety:** `CatBoostForecaster` enforces `has_time=True` by default and blocks random temporal shuffles.
5. **Exact Causality Certification:** `certify_causal_conformal` verifies bit-exact prefix invariance, counterfactual batch isolation, and calibration causality.
6. **Zero Bloated Core:** Core installation depends strictly on `numpy` and `conformalforecasting`, with AST-verified zero forbidden imports across `src/`.

---

## Official Companion Books

`modernforecast` is the canonical Python stack across Valery Manokhin's forecasting books:

- ***Mastering Modern Time Series Forecasting, 2nd Edition*** (3-Volume Series):
  - **Vol I:** Classical & Statistical Forecasting
  - **Vol II:** Machine Learning, Global Panels & Hierarchical Forecasting
  - **Vol III:** Deep Learning, Transformers & Foundation Models
- ***Mastering Modern Forecasting: Principles and Practice in Python***
- ***Probabilistic Forecasting with Conformal Prediction in Python***
- ***Forecasting Metrics That Don't Lie***

---

## Citation

If you use `modernforecast` in research, teaching, or production benchmarks, please cite:

```bibtex
@software{manokhin2026modernforecast,
  author       = {Manokhin, Valery},
  title        = {modernforecast: Unified, Mathematically Verified Python Forecasting Stack with Finite-Sample Conformal Prediction},
  year         = {2026},
  version      = {1.0.0},
  url          = {https://github.com/valeman/modernforecast},
  license      = {MIT}
}
```

*Disclaimer: Provided for research, education, and software development under the MIT License, on an as-is basis with no warranty or liability for production, financial, or trading decisions.*
