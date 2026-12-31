# Time-series classification, DTW & Matrix Profile (TSAD)

Pure-NumPy primitives for time-series classification (`MiniRocketTransformer` / `MiniRocketClassifier`), elastic similarity matching (`dtw_distance`), and unsupervised motif and discord anomaly detection (`matrix_profile`).

| | |
|---|---|
| **Use it when** | Classifying fixed-length time-series shapes, measuring warp-invariant distance between signals, or discovering repeating motifs and anomalous discords in telemetry/demand streams without external dependencies. |
| **Dependencies** | Core only (`numpy`). |
| **In the library** | `modernforecast.beyond`: `MiniRocketTransformer`, `MiniRocketClassifier`, `dtw_distance`, `matrix_profile`, `MatrixProfileResult` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. II |

## Primitives

- **`MiniRocketTransformer` & `MiniRocketClassifier`:** Applies the exact 84 canonical length-9 MiniROCKET kernels (three `+2` weights, six `-1` weights) across geometric dilations, extracts proportion-of-positive-values (PPV) features with quantile-calibrated biases, and pairs them with a standardized closed-form multi-class ridge head.
- **`dtw_distance(a, b, window=None)`:** Exact Sakoe–Chiba banded Dynamic Time Warping Euclidean distance in $O(n \cdot w)$ time and $O(m)$ space.
- **`matrix_profile(y, window, exclusion_zone=None)`:** Exact z-normalized Euclidean self-join Matrix Profile via BLAS Gram matrix $Z Z^\top$ with trivial-match exclusion band $|i - j| \le \text{exclusion\_zone}$, returning the closest motif pair (`motif_pair`, `motif_distance`) and highest-distance discord anomaly (`top_discord_idx`, `top_discord_distance`).

## Minimal example

```python
import numpy as np
from modernforecast.beyond import (
    MiniRocketClassifier,
    dtw_distance,
    matrix_profile,
)

rng = np.random.default_rng(5)
t = np.linspace(0.0, 4.0 * np.pi, 48)

# 1) MiniROCKET time-series classification
X0 = np.sin(t)[None, :] + rng.normal(0.0, 0.25, size=(30, 48))
X1 = np.cos(2.0 * t)[None, :] + rng.normal(0.0, 0.25, size=(30, 48))
X = np.vstack([X0, X1])
y = np.array([0] * 30 + [1] * 30)
tr_idx, te_idx = np.r_[0:20, 30:50], np.r_[20:30, 50:60]

clf = MiniRocketClassifier(n_features=252, ridge_alpha=10.0, seed=42).fit(X[tr_idx], y[tr_idx])
print("MiniROCKET test accuracy:", float(np.mean(clf.predict(X[te_idx]) == y[te_idx])))

# 2) Sakoe-Chiba banded DTW distance
print("DTW (shifted sin):", round(dtw_distance(np.sin(t), np.roll(np.sin(t), 1), window=4), 4))

# 3) Matrix Profile discord anomaly detection
t_mp = np.arange(200, dtype=float)
sig = np.sin(2.0 * np.pi * t_mp / 20.0) + rng.normal(0.0, 0.05, 200)
sig[120:132] += np.array([0.0, 2.5, -3.0, 3.5, -2.5, 2.0, -1.5, 1.0, 0.5, -0.5, 0.2, 0.0])
mp = matrix_profile(sig, window=20)
print(f"Motif pair={mp.motif_pair} (d={mp.motif_distance:.2f}), top discord={mp.top_discord_idx} (d={mp.top_discord_distance:.2f})")
```

## More

- Full signatures: [API reference](../api.md#beyond)
