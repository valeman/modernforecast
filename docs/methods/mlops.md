# Cold-start pooling, retraining economics & shadow-mode gating

Operational governance utilities for production forecasting systems: empirical-Bayes donor pooling for brand-new SKUs, cost-optimal retraining schedules, and automated statistical promotion gates for champion/challenger rollouts.

| | |
|---|---|
| **Use it when** | Launching zero-history or ramp-up SKUs from similar donor profiles, optimizing retraining frequency against model drift and compute cost, or gating model promotions in CI/shadow mode using FVA, HLN DM significance, coverage, and extrapolation flags. |
| **Dependencies** | Core only (`numpy`). |
| **In the library** | `modernforecast.mlops`: `ColdStartPooler`, `ColdStartForecast`, `RetrainingPolicySimulator`, `RetrainingEconomicsResult`, `ShadowModeGate`, `ShadowGateResult` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. II, Ch. 9 |

## Components

### Empirical-Bayes new-SKU pooling (`ColdStartPooler`)

Matches a new product's standardized attribute vector to its top-$k$ cosine-similar historical donors with temperature-scaled softmax weights. Supports both zero-history launches (`own_history=None`) and early ramp-up SKUs (`own_history` of 1–8 periods), shrinking the demand level smoothly via $w_{\text{own}} = T_{\text{own}} / (T_{\text{own}} + \text{prior\_strength})$ while calibrating intervals from donor dispersion using `vovk_quantile`.

### Retraining cadence optimizer (`RetrainingPolicySimulator`)

Models total cost over `horizon_periods` across candidate retraining intervals $K$:

$$C(K) = \sum_{t=0}^{T-1} c_{\text{err}}\bigl(1 + r_{\text{drift}}\,(t \bmod K)\bigr) + \left\lfloor \frac{T - 1}{K} \right\rfloor c_{\text{retrain}},$$

identifying the cost-minimizing cadence and quantifying savings versus always-retrain ($K=1$) and never-retrain baselines.

### Automated shadow-mode gate (`ShadowModeGate`)

Evaluates a challenger against the production champion and approves promotion (`promote=True`) **only** when every check passes:

1. Positive Forecast Value Added `fva_gain >= min_fva`.
2. Statistically significant HLN Diebold–Mariano improvement (`dm_stat < 0` and `dm_p_value <= max_dm_p`).
3. Empirical interval coverage above `target_coverage - coverage_tol` (when intervals are supplied).
4. Zero tree extrapolation cliff alarm (`extrapolation_risk=False`).

## Minimal example

```python
import numpy as np
from modernforecast.mlops import (
    ColdStartPooler,
    RetrainingPolicySimulator,
    ShadowModeGate,
)

rng = np.random.default_rng(21)

# 1) Cold-start donor pooling for a new SKU with 4 weeks of actuals
attrs = rng.normal(0.0, 1.0, size=(24, 4))
t = np.arange(16, dtype=float)
base = 20.0 + 5.0 * np.sin(2.0 * np.pi * t / 8.0)
curves = np.array([base * (1.0 + 0.3 * a[0]) + rng.normal(0.0, 0.8, 16) for a in attrs])

pool = ColdStartPooler(k_donors=10, prior_strength=4.0, alpha=0.10).fit(attrs, curves)
fc = pool.predict(new_attributes=np.array([1.2, 0.0, 0.0, 0.0]), own_history=np.full(4, 38.0), h=8)
print("Shrinkage weight on own history:", fc.shrinkage_weight_own, "pred[:3]:", np.round(fc.predictions[:3], 2))

# 2) Optimal retraining cadence
opt = RetrainingPolicySimulator(
    base_error_cost=1000.0, drift_rate_per_period=0.02, retrain_cost=300.0, horizon_periods=52
).optimize()
print(f"Best cadence: every {opt.best_cadence} periods (savings vs always: {opt.savings_vs_always_pct:.1f}%)")

# 3) Automated shadow-mode promotion gate
yt = rng.normal(100.0, 5.0, size=80)
champ = yt + rng.normal(0.0, 3.0, size=80)
chall = yt + rng.normal(0.0, 1.2, size=80)
gate = ShadowModeGate(min_fva=0.05, max_dm_p=0.05, target_coverage=0.90)
decision = gate.evaluate(yt, champ, chall, chall_lower=chall - 2.5, chall_upper=chall + 2.5, extrapolation_risk=False)
print("Promote challenger:", decision.promote, f"FVA={decision.fva_gain:+.3f}", f"p={decision.dm_p_value:.4f}")
```

## More

- Full signatures & result fields: [API reference](../api.md#mlops)
