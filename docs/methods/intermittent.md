# Intermittent & renewal demand forecasting

Dedicated models for sparse, slow-moving, and lumpy demand series ($\text{ADI} \ge 1.32$) with conformal prediction intervals — routed automatically from `modernforecast.forecastability.intermittency_profile`.

| | |
|---|---|
| **Use it when** | Forecasting spare parts, slow-moving retail SKUs, or lumpy B2B orders where many periods have zero demand and standard ETS/ARIMA or MAPE fail. |
| **Dependencies** | Core only (`numpy` + `conformalforecasting>=0.5.0`). |
| **In the library** | `modernforecast.stats`: `CrostonClassic`, `CrostonOptimized`, `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA`, `Renewal`, `AutoIntermittent` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. I, Ch. 8 |

## Available intermittent demand models

| Class | Method | When to choose |
|---|---|---|
| `CrostonClassic` | Classical Croston (1972) separate smoothing of non-zero demand size $z_t$ and inter-demand interval $p_t$, forecasting $\hat{y} = \hat{z}/\hat{p}$ | Baseline reference for intermittent demand |
| `CrostonSBA` | Syntetos–Boylan Approximation $(1 - \alpha_p/2)\,\hat{z}/\hat{p}$ | Corrects Croston's upward inversion bias; strong default for intermittent SKUs |
| `CrostonOptimized` | Data-driven smoothing-parameter optimization for size and interval | Series with enough non-zero events to optimize $(\alpha_z, \alpha_p)$ |
| `TSB` | Teunter–Syntetos–Babai (2011) smoothing of demand probability $d_t$ and size $z_t$ | Essential when SKUs face obsolescence (long trailing zero runs) |
| `ADIDA` | Aggregate–Disaggregate Intermittent Demand Approach | Temporal aggregation smooths sparse counts before forecasting |
| `IMAPA` | Intermittent Multiple Aggregation Prediction Algorithm | Combines forecasts across multiple temporal aggregation levels |
| `Renewal` | Renewal-process count & demand model | Lumpy demand with non-geometric inter-arrival patterns |
| `AutoIntermittent` | Automatic selector across intermittent/renewal candidates | Large sparse SKU catalogs |

## Minimal example

```python
import numpy as np
from modernforecast.forecastability import intermittency_profile
from modernforecast.stats import ADIDA, IMAPA, TSB, AutoIntermittent, CrostonSBA

rng = np.random.default_rng(7)
# Simulate sparse intermittent demand (zero ~75% of periods)
y = np.where(rng.random(180) < 0.25, rng.poisson(4.0, size=180) + 1.0, 0.0).astype(float)

adi, cv2, quad = intermittency_profile(y)
print(f"ADI={adi:.2f}, CV^2={cv2:.2f}, quadrant={quad}")

for cls in (CrostonSBA, TSB, ADIDA, IMAPA, AutoIntermittent):
    fc = cls().fit(y[:-12]).forecast(h=12, level=[80, 95])
    print(f"{cls.__name__:17s}  mean_pred={fc.predictions.mean():.2f}  hi95_h1={fc.upper[95][0]:.2f}")
```

## More

- Diagnosing ADI and $\text{CV}^2$: [Forecastability & Fano bound](forecastability.md#demand-quadrants)
- Full symbol list: [API reference](../api.md#stats)
