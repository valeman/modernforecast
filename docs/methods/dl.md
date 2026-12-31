# Deep learning, transformers, representation, Neural ODE & STGNN

Pure-NumPy deep learning forecasters (requiring zero PyTorch), lazily re-exported analytical `NBEATS`/`NHITS`, and optional PyTorch `[dl]` sequence/transformer/quantile architectures — every single one calibrated strictly out-of-sample with causal prefix normalization and finite-sample conformal intervals.

| | |
|---|---|
| **Use it when** | Comparing modern neural architectures (`DLinear`, `TSMixer`, `PatchAttention`, `NBEATS`, `NHITS`, `PatchTST`, `iTransformer`, `DeepQuantile`), learning contrastive embeddings (`TS2VecEncoder`), forecasting irregularly sampled continuous-time series (`NeuralODEForecaster`), or modeling spatial sensor/store networks (`STGNNForecaster`). |
| **Dependencies** | All 7 pure-NumPy models + analytical `NBEATS`/`NHITS` require **core only** (`numpy` + `conformalforecasting`). `PatchTSTForecaster`, `iTransformerForecaster`, and `DeepQuantileForecaster` lazily import `torch` (`modernforecast[dl]`). |
| **In the library** | `modernforecast.dl`: `RevIN`, `DLinearForecaster`, `TSMixerForecaster`, `PatchAttentionForecaster`, `TS2VecEncoder`, `NeuralODEForecaster`, `STGNNForecaster`, `NBEATS`, `NHITS`, `NBEATSConfig`, `NHITSConfig`, `PatchTSTForecaster`, `iTransformerForecaster`, `DeepQuantileForecaster`, `DLForecastOutput` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. III, Ch. 1–3 |

## Pure-NumPy neural forecasters (zero PyTorch)

| Class | Architecture & Mechanics | Typical CPU Latency (`h=12`) |
|---|---|---:|
| `RevIN` | Reversible Instance Normalization (Kim et al., ICLR 2022) per-window normalize/denormalize with zero cross-window leakage | — |
| `DLinearForecaster` | RevIN + moving-average trend/seasonal decomposition + exact closed-form ridge projection + OOS `HorizonAdaptiveConformal` | `0.893 ms` |
| `TSMixerForecaster` | RevIN + residual time-mixing & feature-mixing MLP with BLAS 2D `DGEMM` AdamW backprop + ridge readout + OOS conformal | `36.117 ms` |
| `PatchAttentionForecaster` | RevIN + overlapping patching + sinusoidal PE + multi-head scaled dot-product attention encoder (inspectable `last_attention_weights_`) + ridge head + OOS conformal | `5.596 ms` |
| `TS2VecEncoder` | Pure-NumPy single-layer dilated contrastive encoder with temporal + instance-wise InfoNCE loss and Roy–Vetterli `effective_rank` collapse check | `118.385 ms` |
| `NeuralODEForecaster` | Irregularly sampled continuous-time latent ODE-RNN (`dh/dt = A h + c tanh(U h)`) integrated via RK4 with data-driven irregular-time spectral frequencies | `20.680 ms` |
| `STGNNForecaster` | $K$-hop symmetrically normalized graph diffusion $(D^{-1/2}(A+I)D^{-1/2})^k$ + causal multi-lag convolutions + per-node OOS conformal | `4.464 ms` |
| `NBEATS` / `NHITS` | Lazily loaded pure-NumPy analytical basis expansion (`conformalforecasting.nbeats`) | `47.8–62.6 ms` |

## Optional PyTorch forecasters (`[dl]`)

- **`PatchTSTForecaster`:** End-to-end backpropagated channel-independent Patch Transformer (Nie et al., ICLR 2023) with chronological mini-batches, causal prefix scaling, and OOS `HorizonAdaptiveConformal`.
- **`iTransformerForecaster`:** Inverted Transformer (Liu et al., ICLR 2024) embedding each variate's lookback as a token and attending across variates.
- **`DeepQuantileForecaster`:** Residual MLP trained directly under multi-quantile pinball loss, isotonically sorted (`np.sort`) to prevent base quantile crossings, and calibrated per horizon via `ConformalQuantileRegressor` (CQR).

## Minimal example (pure NumPy — runs anywhere)

```python
import numpy as np
from modernforecast.dl import (
    DLinearForecaster,
    NeuralODEForecaster,
    PatchAttentionForecaster,
    STGNNForecaster,
    TS2VecEncoder,
    TSMixerForecaster,
)

rng = np.random.default_rng(11)
t = np.arange(180, dtype=float)
y1 = 80.0 + 0.3 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.0, len(t))
y2 = 40.0 + 0.1 * t + 6.0 * np.cos(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.0, len(t))

# 1) Sub-millisecond DLinear with OOS conformal intervals
fc_dlin = DLinearForecaster(context_len=24, moving_avg=5).fit(y1[:-12]).forecast(h=12, level=[80, 95])

# 2) Multivariate TSMixer
fc_tsm = TSMixerForecaster(context_len=24, hidden_dim=24, epochs=35, seed=11).fit(np.column_stack([y1, y2])[:-12]).forecast(h=12, level=[80, 90])

# 3) Patch Self-Attention with inspectable attention weights
pat = PatchAttentionForecaster(context_len=32, patch_len=8, stride=4, d_model=16, n_heads=4, seed=11).fit(y1[:-12])
fc_pat = pat.forecast(h=12, level=[80, 90])
print("Attention weights shape (n_heads, n_patches, n_patches):", pat.last_attention_weights_.shape)

# 4) Irregularly sampled NeuralODE
t_irr = np.cumsum(rng.uniform(0.3, 1.7, size=140))
y_irr = 20.0 + 5.0 * np.sin(2.0 * np.pi * t_irr / 12.0) + rng.normal(0.0, 0.4, len(t_irr))
fc_ode = NeuralODEForecaster(latent_dim=8, seed=23).fit(t_irr[:120], y_irr[:120]).forecast(t_irr[120:130], level=[80, 90])

# 5) 4-node graph STGNN
A = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=float)
Y_g = rng.normal(0.0, 1.0, size=(150, 4))
preds_all, fc_n0 = STGNNForecaster(lags=(1, 2, 3), diffusion_hops=2).fit(Y_g[:138], A).forecast(h=6, level=[80, 90], node_idx=0)
print("STGNN all-nodes shape:", preds_all.shape, "node 0 cov90 width:", np.round(fc_n0.horizon_widths[90][:3], 2))
```

## More

- Pure-NumPy CPU latency & acceleration table: [Benchmarks](../benchmarks.md)
- Full class signatures: [API reference](../api.md#deep-learning)
