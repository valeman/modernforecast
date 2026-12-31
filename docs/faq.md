# FAQ

## How do I install `modernforecast` v1.0.0?

`modernforecast` v1.0.0 currently installs directly from GitHub (`valeman/modernforecast@v1.0.0`), paired with `conformalforecasting>=0.5.0` from PyPI:

```bash
pip install "conformalforecasting>=0.5.0"
pip install "git+https://github.com/valeman/modernforecast.git@v1.0.0"
```

Do **not** run bare `pip install modernforecast` until the package is published to PyPI.

## What optional extras are available, and when do I need them?

| What you use | Install command |
|---|---|
| Core pure-NumPy stack: `forecastability`, `metrics`, `conformal`, `stats`, `hierarchical`, `causal`, `multivariate`, `beyond`, `mlops`, `TemporalFeatureBuilder`, `RidgeLagForecaster`, `MIMOForecaster`, all 7 pure-NumPy `dl` models + analytical `NBEATS`/`NHITS`, and all `foundation` tokenizers/scorecard/router/injectable wrappers | `pip install "conformalforecasting>=0.5.0"` + `pip install "git+https://github.com/valeman/modernforecast.git@v1.0.0"` |
| Numba JIT acceleration for `conformalforecasting` statistical backends | `pip install "modernforecast[fast] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"` |
| `CatBoostForecaster`, `LightGBMForecaster`, `XGBoostForecaster` | `pip install "modernforecast[ml] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"` |
| PyTorch `PatchTSTForecaster`, `iTransformerForecaster`, `DeepQuantileForecaster` | `pip install "modernforecast[dl] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"` |
| PyTorch runtime for foundation-model checkpoints (`ChronosConformal`, `TimesFMConformal`, `MoiraiConformal`, `TabPFNTSConformal`) | `pip install "modernforecast[fm] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"` (plus the upstream checkpoint package: `chronos-forecasting`, `timesfm`, `uni2ts`, or `tabpfn-time-series`) |
| Full stack (`fast` + `ml` + `dl` + `pandas` + `polars`) | `pip install "modernforecast[all] @ git+https://github.com/valeman/modernforecast.git@v1.0.0"` |

## Why does `vovk_quantile` raise `ValueError` on short series?

For miscoverage $\alpha \in (0, 1)$, exact finite-sample split conformal coverage requires $k = \lceil (n + 1)(1 - \alpha) \rceil \le n$, which requires at least $n \ge \lceil 1 / \alpha \rceil - 1$ strictly out-of-sample calibration residuals:

- **80% interval** ($\alpha = 0.20$): at least `4` calibration residuals
- **90% interval** ($\alpha = 0.10$): at least `9` calibration residuals
- **95% interval** ($\alpha = 0.05$): at least `19` calibration residuals
- **99% interval** ($\alpha = 0.01$): at least `99` calibration residuals

Below those thresholds, no finite interval can guarantee distribution-free finite-sample coverage. Rather than silently under-covering, `modernforecast` raises `ValueError` by default — or emits $(-\infty, +\infty)$ if you explicitly pass `allow_infinite=True`.

## Why can `ACIConformal` return infinite bounds during a shock?

In Gibbs & Candès (2021) Adaptive Conformal Inference, the working level $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$ must remain **unclipped**. During sustained distribution shifts, $\alpha_t$ can drop to $\le 0$, signaling that the recent residual window cannot bound the new shock regime; returning $(-\infty, +\infty)$ preserves the exact $O(1/(\gamma T))$ long-run coverage guarantee.

## Why does `CatBoostForecaster` reject `has_time=False`?

By default, CatBoost permutes rows randomly during ordered boosting and target-statistic computation, which introduces temporal lookahead leakage on time-series panels. `CatBoostForecaster` enforces `has_time=True` automatically and blocks `has_time=False` unless you explicitly opt out with `allow_non_temporal=True`.

## Why does `modernforecast` avoid MAPE by default?

MAPE is asymmetric (penalizing over-forecasts far more heavily than under-forecasts), rewards systematic under-forecasting, and explodes or becomes undefined whenever actuals are zero or near zero. `modernforecast.metrics` defaults to scale-free `mase` and `rmsse` for point accuracy and strictly proper `pinball_loss`, `winkler_score`, `wis`, and `crps_empirical` for probabilistic accuracy.

## How does `modernforecast` relate to `conformalforecasting` and `pyconformal`?

- **`conformalforecasting`** (PyPI) provides the fast NumPy/Numba classical statistical models (`AutoETS`, `AutoARIMA`, `AutoTheta`, `SCUM`, `MSSA`, intermittent demand, analytical `NBEATS`/`NHITS`) and the `causal_audit` certification suite.
- **`modernforecast`** builds directly on top of `conformalforecasting>=0.5.0`, unifying its statistical models under a consistent `season_length` / `ForecastOutput` API and adding 11 additional submodules covering forecastability, proper metrics & 2D HLN–HAC DM tests, hierarchical MinT, global ML/GBDTs/MIMO, causal elasticity, multivariate VAR/Markov-Switching/DLM, MiniROCKET/DTW/Matrix Profile, MLOps gates, pure-NumPy & PyTorch deep learning, and foundation-model tooling.
- **`pyconformal`** is the companion general-purpose conformal prediction library for tabular regression, classification, Venn-Abers calibration, predictive distributions, panels, risk control, and online conformal trackers.

## How do I cite `modernforecast`?

See [`CITATION.cff`](https://github.com/valeman/modernforecast/blob/main/CITATION.cff) or use:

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
