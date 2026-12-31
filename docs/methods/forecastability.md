# Forecastability diagnostics & Fano predictability bound

Before selecting a forecasting model, quantify how much extractable signal exists in the series, whether demand is intermittent or lumpy, and what theoretical predictability ceiling governs the data.

| | |
|---|---|
| **Use it when** | Screening a catalog of series before modeling, routing near-white-noise series to cheap baselines, or separating intermittent/lumpy SKUs from smooth seasonal demand. |
| **Dependencies** | Core only (`numpy`) — zero SciPy or statsmodels required. |
| **In the library** | `modernforecast.forecastability`: `assess_forecastability`, `ForecastabilityReport`, `fano_predictability_bound`, `foreca_omega`, `permutation_entropy`, `weighted_permutation_entropy`, `spectral_entropy`, `spectral_flatness`, `approximate_entropy`, `sample_entropy`, `lempel_ziv_complexity`, `acf_values`, `acf_signal_energy`, `trend_seasonal_strength`, `intermittency_profile`, `hurst_exponent`, `naive_skill_snr`, `turning_point_zscore` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. I, Ch. 2 |

## Mathematical foundations

### Exact nonlinear Fano predictability bound ($\Pi_{\max}$)

For a discrete process with $N \ge 2$ states and entropy rate $H$ (in bits), Song et al. (2010) derive the theoretical upper bound on next-step predictability $\Pi_{\max} \in [1/N, 1]$ from Fano's inequality:

$$H = H_2(\Pi_{\max}) + (1 - \Pi_{\max}) \log_2(N - 1), \qquad H_2(p) = -p\log_2 p - (1 - p)\log_2(1 - p).$$

`fano_predictability_bound(entropy_rate_bits, n_states)` solves this strictly decreasing nonlinear equation via 80 iterations of bisection. Unlike the erroneous linear approximation $1 - H/\log_2(N)$ (which wrongly returns $0$ for a fair coin), exact inversion returns $\Pi_{\max} = 1/N$ at maximum entropy (e.g., $0.50$ for $N=2, H=1$) and $\Pi_{\max} = 1.0$ at $H = 0$.

### ForeCA spectral forecastability ($\Omega$)

Goerg (2013) defines spectral forecastability as

$$\Omega(y) = 1 - H_{\text{spec}}(y) \in [0, 1], \qquad H_{\text{spec}}(y) = -\frac{1}{\log_2 K}\sum_{k=1}^{K} p_k \log_2 p_k,$$

where $p_k$ is the normalized non-DC power spectral density. Pure white noise has flat PSD ($H_{\text{spec}} \to 1, \Omega \to 0$), whereas a clean sinusoid concentrates energy into a single frequency ($\Omega \to 1$).

### Syntetos–Boylan demand quadrants ($\text{ADI}$ and $\text{CV}^2$) {#demand-quadrants}

`intermittency_profile(y)` computes Average Demand Interval ($\text{ADI}$, mean gap between non-zero demands) and squared coefficient of variation of non-zero demand sizes ($\text{CV}^2 = \operatorname{Var}(y_{>0}) / \bar{y}_{>0}^2$), classifying series using the Syntetos & Boylan (2005) thresholds ($\text{ADI} = 1.32$, $\text{CV}^2 = 0.49$):

| Quadrant | Condition | Recommended family |
|---|---|---|
| `smooth` | $\text{ADI} < 1.32$ and $\text{CV}^2 < 0.49$ | ETS, Theta, ARIMA, ML |
| `erratic` | $\text{ADI} < 1.32$ and $\text{CV}^2 \ge 0.49$ | Robust ETS / conformal intervals |
| `intermittent` | $\text{ADI} \ge 1.32$ and $\text{CV}^2 < 0.49$ | `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA` |
| `lumpy` | $\text{ADI} \ge 1.32$ and $\text{CV}^2 \ge 0.49$ | `TSB`, `Renewal`, `AutoIntermittent` |

### Fast fused ApEn & SampEn

`approximate_entropy` and `sample_entropy` share a single-pass 2D boolean recurrence (`_fused_apen_sampen`) that replaces four 3D Chebyshev tensor passes with one $O(n^2)$ distance mask and diagonal shifts, yielding a `26.8×` speedup with exact parity.

## Minimal example

```python
import numpy as np
from modernforecast.forecastability import (
    assess_forecastability,
    fano_predictability_bound,
    intermittency_profile,
)

rng = np.random.default_rng(42)
t = np.arange(240, dtype=float)
y_seasonal = 100.0 + 0.3 * t + 15.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.0, len(t))
y_noise = rng.normal(0.0, 1.0, size=240)
y_sparse = np.where(rng.random(240) < 0.25, rng.exponential(5.0, size=240), 0.0)

rep = assess_forecastability(y_seasonal, season_length=12, order=3)
print(rep.summary())
print("Regimes:", rep.regime, assess_forecastability(y_noise, season_length=12).regime)

adi, cv2, quad = intermittency_profile(y_sparse)
print(f"Intermittency: ADI={adi:.2f}, CV^2={cv2:.2f}, quadrant={quad}")

# Exact nonlinear Fano bound on a 6-state process with 1.5 bits entropy rate
print("Fano Pi_max:", round(fano_predictability_bound(1.5, n_states=6), 6))
```

## More

- Full signatures & docstrings: [API reference](../api.md#forecastability)
- Intermittent demand models for sparse quadrants: [Intermittent & renewal demand](intermittent.md)
- Routing series by forecastability before invoking foundation models: [Foundation models & routing](foundation.md)
