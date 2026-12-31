# Audits & statistical correctness verification

Every statistical routine in `modernforecast` is audited line by line against primary mathematical definitions, Monte Carlo null calibrations, and adversarial leakage tests before release. This page documents the key defects discovered during auditing and the exact fixes enforced in `modernforecast` v1.0.0 and `conformalforecasting` v0.5.0.

---

## 1. 2D HLN–HAC Diebold–Mariano null calibration (`53% -> 4.8%`) {#dm-null-calibration}

**What goes wrong in naive implementations.** In rolling-origin multi-step backtesting, forecast errors form a 2D matrix of shape `(n_origins, H)` where adjacent origins overlap in target dates. Flattening that 2D matrix into a 1D vector and calling a 1-step or Gaussian Diebold–Mariano test treats $n_{\text{origins}} \times H$ correlated entries as independent observations and understates the long-run variance. Under the true equal-accuracy null ($H_0: \mathbb{E}[d_t] = 0$) at nominal $\alpha = 0.05$, naive flattening inflates the false-positive rejection rate from `5%` to **`~53%`**.

**How `modernforecast.metrics.diebold_mariano` fixes it.**

1. **Native 2D `(n_origins, H)` handling:** Never flattens multi-step panels. When `horizon=None`, it computes one averaged loss differential per forecast origin and sets the Bartlett/Newey–West HAC lag to $\max(h - 1,\; \lceil H / \text{step} \rceil - 1)$. When `horizon=k` (1-indexed) is specified, it tests column $k - 1$ with overlap lag $\lceil k / \text{step} \rceil - 1$.
2. **Exact Student-$t_{T-1}$ HLN finite-sample tails:** When `hln_correction=True`, applies the Harvey–Leybourne–Newbold (1997) variance adjustment and evaluates exact two-sided $p$-values under Student's $t_{T-1}$ via a pure-Python regularized incomplete beta continued fraction (`_t_sf_two_sided`), eliminating normal-tail anti-conservatism on small backtest windows.

**Verified outcome:** Under repeated equal-accuracy Monte Carlo rolling-origin simulations at $\alpha = 0.05$, empirical false-positive rejection drops from **`~53%`** (flattened 1D) to **`4.8%`** (matching the nominal 5% level).

---

## 2. Holt–Winters seasonal grid and undamped trend fix (`66.85 -> 16.64`) {#holt-winters-fix}

**What our audit found.** During forensic verification on the standard 12-month AirPassengers holdout benchmark, additive Holt–Winters initially produced an RMSE of **`66.85`** (worse than seasonal naive) and multiplicative Holt–Winters produced **`35.80`**, compared against the `16.98` / `15.81` reference range. Tracing `conformalforecasting/ets.py` identified two root causes:

1. The seasonal smoothing grid (`g_grid`) was capped at `[0.03, 0.22]`, preventing seasonal states from adapting rapidly enough on strong seasonal growth series.
2. `hw_add` and `hw_mult` searched only damped-trend (`tr_t=2`) candidates and omitted undamped linear-trend (`tr_t=1`) Holt–Winters specifications.

**Fix shipped in `conformalforecasting>=0.5.0` (required by `modernforecast` v1.0.0):**

- Expanded the ETS parameter search grid (`a_grid`, `b_grid`, `g_grid` up to `0.85`, `p_grid` up to `0.98`).
- Added undamped linear-trend (`tr_t=1`) candidates to both `HoltWinters` (`hw_add`) and `MultHoltWinters` (`hw_mult`).

**Verified outcome:** On the 12-month AirPassengers benchmark, additive Holt–Winters RMSE dropped from **`66.85`** to **`16.64`**, matching reference accuracy while retaining strictly out-of-sample conformal prediction intervals.

---

## 3. Exact finite-sample Vovk quantiles & impossible-window refusal

**Common library defect.** Many forecasting libraries compute conformal quantiles with bare `np.quantile(scores, 1 - alpha)` or silently emit finite 95% intervals from 2–10 calibration windows. For an unbounded outcome, finite-sample split conformal validity requires order index $k = \lceil (n + 1)(1 - \alpha) \rceil \le n$, which is mathematically impossible when $n < \lceil 1/\alpha \rceil - 1$ (e.g., $n < 9$ for 90%, $n < 19$ for 95%).

**Enforced invariant in `modernforecast.conformal`:**

- `vovk_order_index(n, alpha)` computes $\lceil (n + 1)(1 - \alpha) \rceil$ in exact rational `fractions.Fraction` arithmetic (verified across randomized Hypothesis property tests for $n \in [1, 500],\; \alpha \in [0.01, 0.50]$).
- `vovk_quantile` selects the exact order statistic in $O(n)$ via `np.partition` and raises `ValueError` whenever $k > n$ (or returns $+\infty$ when `allow_infinite=True`).

---

## 4. Unbounded `ACIConformal` recurrence under distribution shift

**Common library defect.** Clipping the adaptive miscoverage level $\alpha_t$ to $[0, 1]$ inside Gibbs & Candès (2021) Adaptive Conformal Inference breaks its long-run coverage guarantee during sustained distribution shifts.

**Enforced invariant in `modernforecast.conformal.ACIConformal`:**

- Maintains the exact unbounded state update $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$ and returns radius $+\infty$ whenever $\alpha_t \le 0$, preserving the $O(1/(\gamma T))$ long-run coverage bound under 4× volatility shifts in CI tests.

---

## 5. Leakage-audit proofs & temporal safety gates

Every release is verified against four automated anti-leakage checks:

| Audit / Proof | Target | Verified Result |
|---|---|---|
| **Future-poisoning prefix test** | `TemporalFeatureBuilder` (all 8 feature groups: lags, rolling, expanding, diffs, Fourier, phase, calendar, time index) | Bit-exact `0.000e+00` difference for all origins $\le t_{\text{cutoff}}$ under $+1000 \pm 500$ future corruption |
| **Black-box `certify_causal_conformal`** | `SeasonalNaive`, `RidgeLagForecaster` (point + sequential conformal intervals), `ChronosConformal` | `certified = True`, `0.000e+00` prefix invariance, zero counterfactual batch or calibration leakage |
| **Temporal tree & CV guards** | `CatBoostForecaster`, `assert_temporal_no_shuffle` | `has_time=False` and `shuffle=True` raise `ValueError` immediately |
| **Disjoint hierarchical calibration** | `ConformalReconciler` | Strictly separates MinT covariance prefix `[:split_idx]` from conformal calibration suffix `[split_idx:]` |
| **AST zero-forbidden-imports gate** | All `.py` files under `src/modernforecast/` | Verified in GitHub Actions across Python `3.10`–`3.13`: zero forbidden third-party forecasting or heavy runtime imports in core |
