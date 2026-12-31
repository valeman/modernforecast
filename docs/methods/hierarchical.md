# Hierarchical & MinT forecast reconciliation

Coherent point reconciliation across product, geographic, or grouped hierarchies using Bottom-Up, Top-Down, OLS, and Minimum Trace (MinT) with BLAS-accelerated Schäfer–Strimmer covariance shrinkage — plus disjoint-split 2D and 3D horizon-adaptive conformal intervals.

| | |
|---|---|
| **Use it when** | Forecasts at total, regional, category, and SKU levels must add up exactly ($\tilde{y} = S \tilde{y}_{\text{bottom}}$) while minimizing trace forecast variance and preserving valid finite-sample intervals. |
| **Dependencies** | Core only (`numpy`) — zero SciPy or scikit-learn required. |
| **In the library** | `modernforecast.hierarchical`: `BottomUpReconciler`, `TopDownReconciler`, `OLSReconciler`, `MinTReconciler`, `ConformalReconciler`, `schafer_strimmer_shrinkage`, `check_coherence` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. II, Ch. 8 |

## Mathematical formulation

Let $S \in \mathbb{R}^{n_{\text{total}} \times n_{\text{bottom}}}$ be the summing matrix mapping bottom-level series to all nodes in the hierarchy. Reconciled forecasts $\tilde{y} = S P \hat{y}$ are linearly coherent ($S \tilde{y}_{\text{bottom}} = \tilde{y}$) and unbiased whenever $P S = I$.

### Minimum Trace (MinT) projection

Wickramasuriya, Athanasopoulos & Hyndman (2019) prove that the minimum-variance coherent linear projection is

$$P = (S^\top W^{-1} S)^{-1} S^\top W^{-1}, \qquad \tilde{y} = S P \hat{y},$$

where $W$ is the covariance matrix of base forecast errors. `MinTReconciler` solves $P$ via Cholesky factorization (rejecting rank-deficient $S$) and supports four covariance estimators:

- `method="mint_shrink"` *(default)*: Schäfer & Strimmer (2005) optimal shrinkage toward the diagonal variance target $W_{\text{shrunk}} = \hat{\lambda}\,\operatorname{diag}(W) + (1 - \hat{\lambda}) W$, computed via a vectorized BLAS identity `((Z^2)^T (Z^2))` that handles high-dimensional regimes ($T < n_{\text{total}}$) cleanly and runs `20×+` faster than nested loops.
- `method="wls_var"`: diagonal residual variance scaling.
- `method="wls_struct"`: structural row-sum scaling $\operatorname{diag}(S \mathbf{1})$.
- `method="ols"`: identity covariance $W = I$.

### Disjoint-split `ConformalReconciler`

To avoid in-sample optimism when calibrating conformal intervals around MinT forecasts, `ConformalReconciler.fit(S, oos_y_true, oos_y_hat, cal_fraction=0.5)` splits chronological out-of-sample records into two strictly disjoint segments:

1. **Prefix `[:split_idx]`**: fits the MinT covariance matrix $W$ and projection $S P$.
2. **Suffix `[split_idx:]`**: applies fixed $S P$ to held-out base forecasts and computes exact node-level (2D) or node-and-horizon-level (3D) Vovk order statistics via `vovk_quantile`.

## Minimal example

```python
import numpy as np
from modernforecast.hierarchical import (
    BottomUpReconciler,
    ConformalReconciler,
    MinTReconciler,
    OLSReconciler,
    TopDownReconciler,
    check_coherence,
)

# Hierarchy: 1 Total + 2 Regions + 4 Bottom SKUs => S shape (7, 4)
S = np.array([
    [1, 1, 1, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
], dtype=float)

rng = np.random.default_rng(99)
bottom_true = rng.normal(25.0, 2.5, size=(80, 4))
Y_true = (S @ bottom_true.T).T                      # (80, 7) coherent actuals
Y_hat = Y_true + rng.normal(0.0, 1.5, size=Y_true.shape)

# 1) Point reconciliation (BottomUp, TopDown, OLS, MinT-Shrink)
y_bu = BottomUpReconciler().reconcile(S, Y_hat[-1])
y_td = TopDownReconciler(method="average_proportions").fit(bottom_true.T, Y_true[:, 0]).reconcile(S, Y_hat[-1])
y_ols = OLSReconciler().reconcile(S, Y_hat[-1])
mint = MinTReconciler(method="mint_shrink").fit(S, residuals=Y_true[:-1] - Y_hat[:-1])
y_mint = mint.reconcile(Y_hat[-1])
print("All coherent:", all(check_coherence(S, y) for y in (y_bu, y_td, y_ols, y_mint)))
print("Optimal shrinkage lambda:", round(mint.shrinkage_lambda_, 4))

# 2) Disjoint-split coherent MinT + finite-sample conformal intervals
crec = ConformalReconciler(method="mint_shrink").fit(S, Y_true[:70], Y_hat[:70], cal_fraction=0.5)
out = crec.reconcile_with_intervals(Y_hat[70:].T, level=[80, 95])
print("Coherent point forecast:", check_coherence(S, out["predictions"]), "cal_n:", out["calibration_n"])
```

## More

- Full signatures & 3D horizon-adaptive support: [API reference](../api.md#hierarchical)
- Schäfer–Strimmer BLAS speedup benchmarks: [Benchmarks](../benchmarks.md)
