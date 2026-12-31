# Multivariate VAR, Markov-Switching AR & Bayesian DLM

Pure-NumPy econometric and state-space primitives for coupled multivariate systems, structural regime detection, and conjugate online Bayesian dynamic linear models.

| | |
|---|---|
| **Use it when** | Forecasting coupled macro/demand vectors with impulse responses and Granger causality (`VARForecaster`), detecting hidden expansion/recession or high/low-volatility regimes (`MarkovSwitchingAR`), or producing sequential exact Student-$t$ predictive intervals (`BayesianDLM`). |
| **Dependencies** | Core only (`numpy`) — exact $F$-distribution and Student-$t$ tails computed via pure-Python incomplete beta continued fractions. |
| **In the library** | `modernforecast.multivariate`: `VARForecaster`, `GrangerResult`, `MarkovSwitchingAR`, `MarkovSwitchingResult`, `BayesianDLM`, `DLMForecastResult` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. II |

## Models

### Vector Autoregression (`VARForecaster`)

Fits $\text{VAR}(p)$ systems $Y_t = c + \sum_{\ell=1}^{p} A_\ell Y_{t-\ell} + u_t$ with:

- Automatic BIC lag order selection (`p=None`, searching `1..max_p`).
- **Companion-matrix stability verification** (`is_stable_`, `max_eigenvalue_`).
- **Cholesky orthogonalized Impulse Response Functions** (`irf(steps, orthogonalized=True)`).
- **Forecast Error Variance Decomposition** (`fevd(steps)`), summing to `1.0` across shocks at every horizon.
- **Pairwise Granger causality $F$-test** (`granger_causality(cause_idx, effect_idx)`).

### Hamilton 2-Regime Markov-Switching AR (`MarkovSwitchingAR`)

Implements Hamilton (1989) forward filtering, Kim backward smoothing, and EM parameter estimation for 2-regime $\text{AR}(1)$ dynamics with regime-specific means, persistences, volatilities, and transition matrix $P$. States are ordered canonically (`means[0] <= means[1]`).

### Conjugate Bayesian Dynamic Linear Model (`BayesianDLM`)

Implements West & Harrison (1997) sequential Normal–Inverse-Gamma updating for a Local Linear Trend with state discount `delta_state` and observation variance discount `delta_obs`, producing exact finite-sample Student-$t$ predictive intervals without MCMC.

## Minimal example

```python
import numpy as np
from modernforecast.multivariate import (
    BayesianDLM,
    MarkovSwitchingAR,
    VARForecaster,
)

rng = np.random.default_rng(99)
T = 260
Y = np.zeros((T, 2))
for t in range(1, T):
    Y[t, 0] = 0.65 * Y[t - 1, 0] + rng.normal(0.0, 1.0)
    Y[t, 1] = 0.55 * Y[t - 1, 0] + 0.30 * Y[t - 1, 1] + rng.normal(0.0, 1.0)

# 1) VAR(p) with stability, IRF, FEVD & Granger causality
var = VARForecaster(p=1).fit(Y)
print("Stable:", var.is_stable_, "max_eig:", round(var.max_eigenvalue_, 3))
print("Granger 0->1:", var.granger_causality(0, 1))
print("Forecast shape:", var.forecast(6).shape, "FEVD shape:", var.fevd(8).shape)

# 2) 2-regime Hamilton Markov-Switching AR
regimes = np.zeros(200, dtype=int)
regimes[80:140] = 1
y_ms = np.where(regimes == 0, 2.0 + rng.normal(0.0, 0.6, 200), -3.0 + rng.normal(0.0, 1.2, 200))
ms_res = MarkovSwitchingAR(max_iter=40).fit(y_ms).result_
print("Recovered regime means:", [round(m, 2) for m in ms_res.means])

# 3) Conjugate Bayesian DLM with exact Student-t bands
t_idx = np.arange(80, dtype=float)
y_dlm = 10.0 + 0.5 * t_idx + rng.normal(0.0, 1.0, 80)
dlm_res = BayesianDLM(delta_state=0.92, delta_obs=0.98).fit_forecast(y_dlm, h=8, level=95.0)
print("DLM posterior df:", round(dlm_res.posterior_df, 2), "h=1 band:", round(dlm_res.lower[0], 2), "to", round(dlm_res.upper[0], 2))
```

## More

- Full signatures & dataclasses: [API reference](../api.md#multivariate)
