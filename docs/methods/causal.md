# Causal elasticity, Synthetic Control & Difference-in-Differences

De-confound price and promotional endogeneity and quantify true incremental lift with finite-sample conformal bands and Newey–West HAC standard errors — pure NumPy, zero external econometric packages required.

| | |
|---|---|
| **Use it when** | Estimating price/promotional elasticity when firms change prices during demand peaks, measuring counterfactual campaign lift across treated regions/SKUs, or running Difference-in-Differences with automated parallel-trends diagnostics. |
| **Dependencies** | Core only (`numpy`). |
| **In the library** | `modernforecast.causal`: `DoubleMLElasticity`, `ElasticityResult`, `SyntheticControlForecaster`, `SyntheticControlResult`, `DiDForecaster`, `DiDResult` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. II |

## Methods

### Cross-fitted Double ML elasticity (`DoubleMLElasticity`)

Estimates the Neyman-orthogonal partially linear model:

$$Y_t = \theta D_t + g(X_t) + \varepsilon_t, \qquad D_t = m(X_t) + v_t.$$

- Uses **chronological blocked cross-fitting** (`n_folds=5`) to residualize both outcome $\tilde{Y}_t = Y_t - \hat{g}(X_t)$ and treatment $\tilde{D}_t = D_t - \hat{m}(X_t)$ via standardized closed-form ridge regression.
- Computes $\hat{\theta} = \sum_t \tilde{D}_t \tilde{Y}_t / \sum_t \tilde{D}_t^2$ with **Newey–West Bartlett HAC** standard errors (`hac_lags`) robust to serial autocorrelation.
- Reports `naive_ols_theta` alongside `theta` so endogeneity bias is immediately visible.

### Simplex Synthetic Control (`SyntheticControlForecaster`)

Constructs a convex combination of untreated donor series minimizing pre-intervention MSE plus optional $\ell_2$ regularization via Nesterov-accelerated projected gradient onto the probability simplex $\{w \ge 0,\; \sum_j w_j = 1\}$. Uncertainty bands around the post-intervention counterfactual are calibrated from pre-intervention absolute residuals using exact `vovk_quantile`.

### Difference-in-Differences (`DiDForecaster`)

Computes ATT $= (\bar{Y}_{\text{treated,post}} - \bar{Y}_{\text{control,post}}) - (\bar{Y}_{\text{treated,pre}} - \bar{Y}_{\text{control,pre}})$ with Newey–West HAC standard errors and an explicit pre-trend slope test (`pre_trend_slope`, `pre_trend_p_value`, `parallel_trends_ok`).

## Minimal example

```python
import numpy as np
from modernforecast.causal import (
    DiDForecaster,
    DoubleMLElasticity,
    SyntheticControlForecaster,
)

rng = np.random.default_rng(7)
T = 360
t = np.arange(T, dtype=float)
seas = np.sin(2.0 * np.pi * t / 12.0)
X_ctrl = np.column_stack([seas, np.cos(2.0 * np.pi * t / 12.0), 0.01 * t])

# Endogenous pricing: price rises during seasonal peaks
log_p = 2.0 + 0.6 * seas + 0.15 * (0.01 * t) + rng.normal(0.0, 0.12, T)
log_q = 5.0 - 1.8 * log_p + 2.4 * seas + 0.3 * (0.01 * t) + rng.normal(0.0, 0.10, T)

dml = DoubleMLElasticity(n_folds=5, ridge_alpha=1e-2, hac_lags=4).fit(log_q, log_p, X_ctrl)
res = dml.result_
print(f"Double ML theta={res.theta:.3f} (95% CI [{res.ci_low:.3f}, {res.ci_high:.3f}]) vs naive OLS={res.naive_ols_theta:.3f}")
print("Counterfactual +10% log-price lift:", dml.predict_counterfactual_lift(0.10))

# Synthetic Control & DiD on a +15 campaign lift
T_pre, T_post, J = 40, 12, 6
donors = 100.0 + rng.normal(0.0, 5.0, (T_pre + T_post, J)) + 12.0 * np.sin(np.arange(T_pre + T_post)[:, None] * 2 * np.pi / 12)
true_w = np.array([0.45, 0.35, 0.20, 0.0, 0.0, 0.0])
y_treated = donors @ true_w + rng.normal(0.0, 0.6, T_pre + T_post)
y_treated[T_pre:] += 15.0

sc_res = SyntheticControlForecaster(l2_reg=1e-4, alpha=0.10).estimate(
    y_treated[:T_pre], y_treated[T_pre:], donors[:T_pre], donors[T_pre:]
)
print(f"SC mean lift={sc_res.mean_lift:.2f}, RMSPE ratio={sc_res.rmspe_ratio:.2f}")

did_res = DiDForecaster(hac_lags=2).estimate(
    y_treated[:T_pre], y_treated[T_pre:], donors[:T_pre, 0], donors[T_pre:, 0]
)
print(f"DiD ATT={did_res.att:.2f}, parallel_trends_ok={did_res.parallel_trends_ok}")
```

## More

- Full parameter reference: [API reference](../api.md#causal)
