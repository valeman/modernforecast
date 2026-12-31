# Proper metrics, FVA, rolling-origin CV & DM/HLN testing

Scale-free point accuracy, strictly proper probabilistic scoring rules, Forecast Value Added (FVA), purged chronological backtesting, and a 2D-safe Student-$t_{T-1}$ Harvey–Leybourne–Newbold Diebold–Mariano test — never defaulting to asymmetric MAPE.

| | |
|---|---|
| **Use it when** | Scoring point, quantile, interval, or sample forecasts; benchmarking against `SeasonalNaive`; running strict walk-forward backtests; or testing whether a challenger beats a champion significantly. |
| **Dependencies** | Core only (`numpy`) — zero SciPy required (exact Student-$t$ tails via regularized incomplete beta continued fractions). |
| **In the library** | `modernforecast.metrics`: `mae`, `rmse`, `smape`, `mase`, `rmsse`, `pinball_loss`, `scaled_pinball`, `winkler_score`, `interval_score`, `wis`, `crps_empirical`, `coverage`, `pit_values`, `fva`, `diebold_mariano`, `rolling_origin_backtest`, `BacktestResult`, `evaluate` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. I, Ch. 3; *Forecasting Metrics That Don't Lie* |

## Scoring rules

### Scale-free point metrics (`mase`, `rmsse`)

Hyndman & Koehler (2006) MASE and M5 RMSSE scale out-of-sample error by the in-sample seasonal naive difference on `y_train`:

$$\text{MASE} = \frac{\frac{1}{H}\sum_{t=1}^{H} |y_t - \hat{y}_t|}{\frac{1}{T-m}\sum_{t=m+1}^{T}|y_t - y_{t-m}|}, \qquad \text{RMSSE} = \sqrt{\frac{\frac{1}{H}\sum_{t=1}^{H} (y_t - \hat{y}_t)^2}{\frac{1}{T-m}\sum_{t=m+1}^{T}(y_t - y_{t-m})^2}}.$$

### Strictly proper probabilistic scores (`pinball_loss`, `winkler_score`, `wis`, `crps_empirical`)

- **Pinball loss** at quantile $q \in (0, 1)$: $\rho_q(y, \hat{y}_q) = \max\bigl(q(y - \hat{y}_q),\; (q - 1)(y - \hat{y}_q)\bigr)$.
- **Winkler / Interval Score** at miscoverage $\alpha \in (0, 1)$ (`interval_score` is an alias):
  $$S_\alpha(\ell, u; y) = (u - \ell) + \frac{2}{\alpha}(\ell - y)_+ + \frac{2}{\alpha}(y - u)_+.$$
- **Weighted Interval Score (WIS)** across $K$ central intervals with miscoverages $\alpha_1, \dots, \alpha_K$ and median $\hat{m}$ (Bracher et al., 2021):
  $$\text{WIS} = \frac{1}{K + \tfrac{1}{2}}\left(\frac{1}{2}|y - \hat{m}| + \sum_{k=1}^{K}\frac{\alpha_k}{2} S_{\alpha_k}(\ell_k, u_k; y)\right).$$
- **Empirical CRPS** (`crps_empirical`): exact $O(M \log M)$ computation via sorted sample draws $(n, M)$ without $O(M^2)$ memory.

### Forecast Value Added (`fva`)

$$\text{FVA} = 1 - \frac{\text{error}_{\text{model}}}{\text{error}_{\text{benchmark}}}.$$

Positive FVA confirms the model beats the baseline; negative FVA flags value destruction.

## 2D-safe Student-$t_{T-1}$ HLN Diebold–Mariano test

!!! warning "Never flatten 2D `(n_origins, H)` rolling-origin errors into 1D"
    Flattening overlapping multi-step forecast arrays from rolling-origin backtests inflates the empirical Type-I error rate under the equal-accuracy null from nominal $5\%$ to **over $50\%$** (`~53%` in Monte Carlo tests). Pass 2D `(n_origins, H)` arrays directly to `diebold_mariano`.

When given 2D `(n_origins, H)` arrays:

- **Default (`horizon=None`)**: averages the per-step loss across all $H$ horizons at each origin (yielding one loss differential $d_t$ per origin) and sets the Bartlett/Newey–West truncation lag to $\max(h - 1, \lceil H / \text{step} \rceil - 1)$.
- **Single horizon (`horizon=k`, 1-indexed)**: tests column `k - 1` with overlap lag $\lceil k / \text{step} \rceil - 1$.
- **Exact finite-sample tails (`hln_correction=True`)**: applies the Harvey–Leybourne–Newbold (1997) variance factor and evaluates exact two-sided $p$-values under Student's $t_{T-1}$ via a pure-Python regularized incomplete beta continued fraction (`_t_sf_two_sided`).

Negative `dm_stat` means `pred_a` has lower loss than `pred_b`.

## Minimal example

```python
import numpy as np
from modernforecast.metrics import (
    diebold_mariano,
    evaluate,
    rolling_origin_backtest,
    wis,
)
from modernforecast.stats import Drift, SeasonalNaive

rng = np.random.default_rng(7)
t = np.arange(140, dtype=float)
y = 50.0 + 0.4 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.5, len(t))

# Strictly causal walk-forward backtest with optional embargo gap
bt_sn = rolling_origin_backtest(
    y,
    model_factory=lambda: SeasonalNaive(season_length=12),
    h=6,
    initial_window=72,
    step=3,
    embargo=0,
    season_length=12,
    level=(80, 95),
    window_type="expanding",
)
bt_dr = rolling_origin_backtest(
    y,
    model_factory=lambda: Drift(),
    h=6,
    initial_window=72,
    step=3,
    season_length=12,
    level=(80, 95),
)

print(f"SeasonalNaive MASE={bt_sn.mase:.3f}, Cov95={bt_sn.coverage_by_level[95]:.3f}")
# Pass 2D (n_origins, H) arrays directly with matching step=3!
dm = diebold_mariano(bt_sn.y_true, bt_sn.y_pred, bt_dr.y_pred, h=6, step=3, hln_correction=True)
print("2D HLN-HAC DM test:", dm)

# Unified single-split evaluation + WIS
fc = SeasonalNaive(season_length=12).fit(y[:-12]).forecast(h=12, level=[80, 95])
print(evaluate(y[-12:], fc.predictions, y_train=y[:-12], season_length=12, lower=fc.lower[95], upper=fc.upper[95], alpha=0.05))
print("WIS:", round(wis(y[-12:], fc.predictions, [fc.lower[80], fc.lower[95]], [fc.upper[80], fc.upper[95]], [0.20, 0.05]), 4))
```

## More

- Null calibration audit for 2D HLN–HAC DM: [Audits & verification](../audits.md#dm-null-calibration)
- Full parameter signatures: [API reference](../api.md#metrics)
