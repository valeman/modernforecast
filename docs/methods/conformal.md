# Conformal intervals & causal certification

Distribution-free, finite-sample prediction intervals calibrated strictly on out-of-sample chronological residuals, plus black-box temporal leakage certification.

| | |
|---|---|
| **Use it when** | Computing exact Vovk finite-sample quantiles, calibrating horizon-adaptive multi-step intervals, tracking coverage under distribution shift with unbounded ACI, calibrating quantile models with non-crossing CQR, or certifying any forecaster for zero temporal leakage. |
| **Dependencies** | Core only (`numpy` + `conformalforecasting` for `certify_causal_conformal`). |
| **In the library** | `modernforecast.conformal`: `vovk_order_index`, `vovk_quantile`, `SplitConformalForecaster`, `HorizonAdaptiveConformal`, `ACIConformal`, `EnbPIForecaster`, `ConformalQuantileRegressor`, `certify_causal_conformal`, `audit_prefix_causality`, `audit_batch_counterfactual`, `audit_martingale_impossibility`, `audit_calibration_causality`, `CausalAuditCheck`, `CausalConformalCertificate` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. I Ch. 9, Vol. II Ch. 7, Vol. III Ch. 6–7; *Probabilistic Forecasting with Conformal Prediction in Python* |

## Mathematical guarantees

### Exact rational Vovk order statistics (`vovk_order_index`, `vovk_quantile`)

For $n$ calibration nonconformity scores $s_1, \dots, s_n$ and miscoverage $\alpha \in (0, 1)$, finite-sample split conformal coverage requires the $k$-th smallest score where

$$k = \left\lceil (n + 1)(1 - \alpha) \right\rceil.$$

- `vovk_order_index(n, alpha)` evaluates $(n + 1)(1 - \alpha)$ in exact `fractions.Fraction` arithmetic (eliminating binary floating-point rounding bugs at boundary values such as $n = 19, \alpha = 0.05$).
- `vovk_quantile(scores, alpha, allow_infinite=False)` selects the $k$-th order statistic in $O(n)$ via `np.partition`. When $k > n$ (i.e., $n < \lceil 1/\alpha \rceil - 1$, such as $n < 19$ for $95\%$ coverage), it raises `ValueError` by default — or returns $+\infty$ if `allow_infinite=True` — rather than silently returning an under-covering empirical quantile.

### Horizon-adaptive conformal scaling (`HorizonAdaptiveConformal`)

Calibrates exact Vovk order statistics independently for each forecast step $k = 1, \dots, h$ (never freezing one scalar width across horizons), supports optional causal volatility normalization (`scales_by_horizon`, `test_scales`), and enforces monotone non-crossing nesting across nominal levels.

### Unbounded Adaptive Conformal Inference (`ACIConformal`)

Implements Gibbs & Candès (2021) online calibration under arbitrary distribution shift:

$$\alpha_{t+1} = \alpha_t + \gamma \bigl(\alpha - \mathbf{1}\{y_t \notin [\hat{\ell}_t, \hat{u}_t]\}\bigr).$$

`ACIConformal` keeps $\alpha_t$ **unclipped** inside the recurrence: when $\alpha_t \le 0$, `current_radius()` returns $+\infty$, preserving the exact $O(1/(\gamma T))$ long-run coverage guarantee even during abrupt volatility or level shifts.

### Non-crossing CQR (`ConformalQuantileRegressor`)

Implements Romano, Patterson & Candès (2019) Conformalized Quantile Regression using scores $s_i = \max(\hat{q}_{\text{lo}}(x_i) - y_i,\; y_i - \hat{q}_{\text{hi}}(x_i))$, and explicitly rejects crossing base quantile inputs ($\hat{q}_{\text{lo}} > \hat{q}_{\text{hi}}$) with `ValueError` instead of silently swapping bounds.

### Black-box leakage certification (`certify_causal_conformal`)

Lazily re-exports the causal audit suite from `conformalforecasting.causal_audit`, testing any forecaster end-to-end for:

1. **Prefix causality (`audit_prefix_causality`)**: perturbing future observations $y_{t:}$ must leave forecasts issued at origin $t$ bit-exact (`0.000e+00` diff).
2. **Batch counterfactual isolation (`audit_batch_counterfactual`)**: sibling series or batch ordering cannot leak information across targets.
3. **Calibration causality (`audit_calibration_causality`)**: sequential intervals use strictly past residuals.
4. **Martingale impossibility (`audit_martingale_impossibility`)**: detects lookahead cheating on synthetic random walks.

## Minimal example

```python
import numpy as np
from modernforecast.conformal import (
    ACIConformal,
    ConformalQuantileRegressor,
    HorizonAdaptiveConformal,
    SplitConformalForecaster,
    certify_causal_conformal,
    vovk_order_index,
    vovk_quantile,
)
from modernforecast.stats import Naive, SeasonalNaive

rng = np.random.default_rng(123)

# 1) Exact Vovk order statistic & impossible-window refusal
print("Vovk rank (n=19, alpha=0.05):", vovk_order_index(19, 0.05))
q95 = vovk_quantile(np.arange(1.0, 20.0), alpha=0.05)

# 2) Strictly OOS walk-forward SplitConformalForecaster
y = np.cumsum(rng.normal(0.0, 1.0, size=140)) + 100.0
sc = SplitConformalForecaster(lambda: Naive(), h=4, n_windows=25).fit(y)
out = sc.forecast(level=[80, 90])

# 3) HorizonAdaptiveConformal on heteroskedastic multi-step residuals
res_mat = rng.normal(0.0, 1.0, size=(60, 4)) * np.array([1.0, 2.0, 3.0, 4.0])
hac = HorizonAdaptiveConformal(symmetric=True).fit(res_mat)
iv, lvls, lo, hi = hac.predict_intervals(np.full(4, 100.0), level=[80, 95])

# 4) Unbounded ACI under 4x volatility shift
aci = ACIConformal(alpha=0.10, gamma=0.05, window=40).calibrate(np.abs(rng.normal(0, 1, 30)))
errs = []
for step in range(200):
    yt = float(rng.normal(0.0, 1.0 if step < 100 else 4.0))
    _, _, err = aci.predict_and_update(y_pred=0.0, y_true=yt)
    errs.append(err)
print("ACI long-run coverage under 4x shift:", round(1.0 - float(np.mean(errs)), 3))

# 5) CQR calibration on non-crossing quantile predictions
y_cal = rng.normal(10.0, 2.0, size=60)
cqr = ConformalQuantileRegressor(alpha=0.10).calibrate(y_cal, np.full(60, 7.5), np.full(60, 12.5))
cqr_lo, cqr_hi = cqr.predict_interval(np.array([7.5, 8.0]), np.array([12.5, 13.0]))

# 6) Certify zero temporal leakage on SeasonalNaive
cert = certify_causal_conformal(
    predict_series=lambda arr, t: SeasonalNaive(season_length=12).fit(arr[:t]).forecast(h=4).predictions,
    y=y,
    prefix_tol=1e-10,
)
print("Causally certified:", cert.certified)
```

## More

- Verification & audit details: [Audits & verification](../audits.md)
- Full signatures: [API reference](../api.md#conformal)
