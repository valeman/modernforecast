# Benchmarks

Reproducible accuracy, empirical coverage, cold-import latency, and CPU throughput benchmarks for `modernforecast` v1.0.0. All timings below were measured on Linux x86_64 (`CPython 3.13.18`) under single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, warmup excluded).

---

## 1. Real-Data Multi-Dataset Benchmark (23 Series: M4 + M3 + Tourism)

Evaluated strictly out-of-sample across `m3_monthly`, `m3_other`, `m4_daily`, `m4_monthly`, `m4_quarterly`, `tourism_monthly`, and `tourism_quarterly` (`season_length <= 12`). Every model produces point forecasts plus strictly out-of-sample 80% and 95% finite-sample conformal intervals.

| Model | `n_ok` | Latency (`ms/series`) | `MASE` | `RMSSE` | `Cov@80%` | `Cov@95%` |
|---|---:|---:|---:|---:|---:|---:|
| `SeasonalNaive` | 23/23 | 2.45 | 1.6688 | 1.5782 | 65.4% | 85.7% |
| `AutoETS` | 23/23 | 973.98 | **1.4262** | 1.3749 | 77.5% | **94.8%** |
| `NHITS` (pure NumPy) | 23/23 | 47.78 | 1.4347 | 1.3780 | 73.4% | 84.6% |
| `AutoTheta` | 23/23 | 166.93 | 1.4419 | **1.3729** | 75.9% | 89.1% |
| `NBEATS` (pure NumPy) | 23/23 | 62.58 | 1.4804 | 1.3938 | 68.7% | 86.4% |
| `RidgeLag_Direct` | 20/23 | 35.43 | 1.5180 | 1.4001 | 74.2% | 87.9% |
| `XGBoost_Direct` | 20/23 | 306.01 | 1.7597 | 1.6138 | 78.5% | 89.2% |
| `CatBoost_hasTime` | 20/23 | 829.09 | 1.7758 | 1.5714 | 78.5% | 90.0% |
| `LightGBM_Direct` | 20/23 | 342.09 | 1.9203 | 1.7455 | **81.3%** | 90.8% |

### Key takeaways

- **Finite-sample honesty (`n_ok = 20/23` for univariate ML):** Three short series lacked enough chronological history for `lags=(1, 2, 12) + h=12 + 35%` strictly out-of-sample calibration ($\min n_{95} = \lceil 1/0.05 \rceil - 1 = 19$). Instead of silently under-covering, `modernforecast` emits infinite intervals (`allow_infinite=True`) and excludes those three series from finite univariate ML averages.
- **Classical & analytical basis models dominate short univariate series:** `AutoETS` (`1.4262` MASE, `94.8%` empirical coverage at 95%), pure-NumPy `NHITS` (`1.4347` MASE, `20.4×` faster than `AutoETS`), and `AutoTheta` (`1.4419` MASE, best `RMSSE` at `1.3729`) outperform univariate tree models trained on single series — reinforcing the global multi-series panel paradigm covered in Volume II.

---

## 2. Core Import & Algorithmic Acceleration Benchmarks

Hybrid Python/native CPU sampling profiling (`CPython 3.13.18`, `OPENBLAS_NUM_THREADS=1`) drove targeted algebraic speedups across the pure-NumPy core while preserving exact numerical parity:

| Optimization | Target Module | Before | After | Speedup | Numerical Parity |
|---|---|---:|---:|---:|---|
| **PEP 562 Lazy Module & Model Loading** | `__init__.py`, `stats.py` | `44,467.4 ms` (eager JIT) | **`7.11–11.92 ms`** | **`3,730×`** | Exact (`0` diff) |
| **Fused 2D Boolean Recurrence (`ApEn` + `SampEn`)** | `forecastability.py` | `268` samples (41.9%) | **`10` samples** (6.9%) | **`26.8×`** | Exact |
| **BLAS `DGEMM` Schäfer–Strimmer Shrinkage** | `hierarchical.py` | `202` samples (31.6%) | **`< 10` samples** | **`20×+`** | $\le 10^{-14}$ |
| **Full Core Pure-NumPy Workload** | `forecastability` + `MinT` + `ACI` + `SeasonalNaive` | `2.60 s` | **`0.58 s`** | **`4.5×`** | Exact |

Cold core import (`import modernforecast`) runs in **`7.11 ms`** with **zero** eager heavy imports (`catboost`, `lightgbm`, `xgboost`, `torch`, `scipy`, `sklearn`, `pandas` are all absent from `sys.modules`).

---

## 3. Pure-NumPy Deep Learning & Foundation-Model Latencies

Single-threaded CPU latencies (`OPENBLAS_NUM_THREADS=1`) covering full `fit()` plus strictly out-of-sample conformal `forecast(h=12)` (before vs. after replacing 3D `np.einsum` gradient contractions with 2D BLAS `DGEMM`, fusing GELU `tanh`, and hoisting transposed RK4 operators):

| Estimator / Engine | Workload | Before (`ms/call`) | After (`ms/call`) | Speedup | Max Abs Diff |
|---|---|---:|---:|---:|---:|
| `MeanScaleTokenizer` | 4,096 bins encode + decode + entropy ($T=240$) | `0.0421` | **`0.0258`** | `1.63×` | `0.000e+00` |
| `GIFTEvalScorecard` | 96 cells $\times$ 6 frequencies + leakage audit | `0.1458` | **`0.0925`** | `1.58×` | `0.000e+00` |
| `DLinearForecaster` | RevIN + closed-form trend/seasonal ridge + OOS conformal | `1.017` | **`0.893`** | `1.14×` | `0.000e+00` |
| `STGNNForecaster` | 8-node 2-hop graph diffusion ($T=200$) + OOS conformal | `7.054` | **`4.464`** | `1.58×` | `0.000e+00` |
| `PatchAttentionForecaster` | 4-head patch self-attention ($L=32, P=8$) + OOS conformal | `5.252` | `5.596` | `0.94×` | `0.000e+00` |
| `NeuralODEForecaster` | Irregularly sampled RK4 ODE-RNN ($T=180$) + OOS conformal | `28.034` | **`20.680`** | **`1.36×`** | `7.105e-15` |
| `TSMixerForecaster` | 2-channel RevIN residual MLP (50 AdamW epochs) + OOS conformal | `107.980` | **`36.117`** | **`2.99×`** | `2.558e-13` |
| `TS2VecEncoder` | $16 \times 96$ panel contrastive InfoNCE (25 epochs) + pooling | `146.398` | **`118.385`** | **`1.24×`** | `0.000e+00` |
| **Total Profiled Workload** | All 8 pure-NumPy Volume III estimators | `2.5 s` | **`1.8 s`** | **`1.39×`** | **All $\le 10^{-12}$** |
