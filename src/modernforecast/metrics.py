"""Strictly proper & scale-free forecasting metrics, FVA, DM/HLN tests, and causal backtesting.

Pure-NumPy core with zero heavy dependencies; never defaults to asymmetric MAPE.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "BacktestResult",
    "coverage",
    "crps_empirical",
    "diebold_mariano",
    "evaluate",
    "fva",
    "interval_score",
    "mae",
    "mase",
    "pinball_loss",
    "pit_values",
    "rmse",
    "rmsse",
    "rolling_origin_backtest",
    "scaled_pinball",
    "smape",
    "winkler_score",
    "wis",
]


def _arr(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).ravel()


def mae(y_true: Any, y_pred: Any) -> float:
    yt, yp = _arr(y_true), _arr(y_pred)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: Any, y_pred: Any) -> float:
    yt, yp = _arr(y_true), _arr(y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def smape(y_true: Any, y_pred: Any, eps: float = 1e-12) -> float:
    """Symmetric MAPE in [0, 200]% with safe zero-denominator guard."""
    yt, yp = _arr(y_true), _arr(y_pred)
    denom = np.abs(yt) + np.abs(yp)
    safe = np.where(denom > eps, 2.0 * np.abs(yt - yp) / np.maximum(denom, eps), 0.0)
    return float(100.0 * np.mean(safe))


def _naive_scale(y_train: Any, season_length: int = 1, squared: bool = False) -> float:
    tr = _arr(y_train)
    m = max(1, int(season_length))
    if tr.size <= m:
        raise ValueError(f"y_train length {tr.size} must exceed season_length {m}.")
    diffs = tr[m:] - tr[:-m]
    scale = float(np.mean(diffs * diffs)) if squared else float(np.mean(np.abs(diffs)))
    if scale <= 1e-15:
        raise ValueError("In-sample seasonal naive scale is zero (constant training series).")
    return scale


def mase(y_true: Any, y_pred: Any, y_train: Any, season_length: int = 1) -> float:
    """Hyndman & Koehler (2006) Mean Absolute Scaled Error."""
    scale = _naive_scale(y_train, season_length=season_length, squared=False)
    return mae(y_true, y_pred) / scale


def rmsse(y_true: Any, y_pred: Any, y_train: Any, season_length: int = 1) -> float:
    """M5 / Makridakis et al. Root Mean Squared Scaled Error."""
    yt, yp = _arr(y_true), _arr(y_pred)
    scale_sq = _naive_scale(y_train, season_length=season_length, squared=True)
    return float(np.sqrt(np.mean((yt - yp) ** 2) / scale_sq))


def pinball_loss(y_true: Any, y_quantile: Any, q: float) -> float:
    """Strictly proper quantile (pinball) loss for quantile level q in (0, 1)."""
    if not 0.0 < float(q) < 1.0:
        raise ValueError("q must lie strictly in (0, 1).")
    yt, yq = _arr(y_true), _arr(y_quantile)
    diff = yt - yq
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def scaled_pinball(y_true: Any, y_quantile: Any, y_train: Any, q: float, season_length: int = 1) -> float:
    """Scale-free Scaled Pinball Loss (SPL, M5 uncertainty metric)."""
    scale = _naive_scale(y_train, season_length=season_length, squared=False)
    return pinball_loss(y_true, y_quantile, q=q) / scale


def winkler_score(y_true: Any, lower: Any, upper: Any, alpha: float) -> float:
    """Strictly proper Winkler / Gneiting-Raftery Interval Score at miscoverage alpha."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie strictly in (0, 1).")
    yt, lo, hi = _arr(y_true), _arr(lower), _arr(upper)
    width = hi - lo
    below = np.maximum(0.0, lo - yt)
    above = np.maximum(0.0, yt - hi)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


interval_score = winkler_score


def wis(
    y_true: Any,
    y_median: Any,
    lowers: Sequence[Any],
    uppers: Sequence[Any],
    alphas: Sequence[float],
) -> float:
    """Bracher et al. (2021) Weighted Interval Score (strictly proper)."""
    yt = _arr(y_true)
    med = _arr(y_median)
    K = len(alphas)
    if K == 0 or len(lowers) != K or len(uppers) != K:
        raise ValueError("lowers, uppers, and alphas must have equal non-zero length.")
    total = 0.5 * float(np.mean(np.abs(yt - med)))
    for lo, hi, a in zip(lowers, uppers, alphas):
        total += 0.5 * float(a) * winkler_score(yt, lo, hi, alpha=float(a))
    return total / (K + 0.5)


def crps_empirical(y_true: Any, samples: np.ndarray) -> float:
    """Exact O(M log M) empirical CRPS for forecast sample draws of shape (n, M)."""
    yt = _arr(y_true)
    S = np.asarray(samples, dtype=np.float64)
    if S.ndim == 1:
        S = S[None, :]
    n, M = S.shape
    if yt.size != n:
        raise ValueError("y_true length must match samples.shape[0].")
    S_sorted = np.sort(S, axis=1)
    term1 = np.mean(np.abs(S_sorted - yt[:, None]), axis=1)
    # Exact pairwise term via sorted ranks: (1/(2 M^2)) sum |x_i - x_j|
    weights = (2.0 * np.arange(1, M + 1, dtype=np.float64) - M - 1.0)
    term2 = np.sum(S_sorted * weights[None, :], axis=1) / (M * M)
    return float(np.mean(term1 - term2))


def coverage(y_true: Any, lower: Any, upper: Any) -> float:
    """Empirical closed-interval coverage share in [0, 1]."""
    yt, lo, hi = _arr(y_true), _arr(lower), _arr(upper)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def fva(model_error: float, benchmark_error: float) -> float:
    """Gilliland (2010) Forecast Value Added: positive = skill gain over baseline."""
    if benchmark_error <= 1e-15:
        raise ValueError("benchmark_error must be strictly positive.")
    return float(1.0 - float(model_error) / float(benchmark_error))


def _norm_sf_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _betacf_metrics(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _t_sf_two_sided(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value 2 * P(T_df >= |t_stat|) = I_{df/(df+t^2)}(df/2, 1/2)."""
    if df <= 0:
        return 1.0
    if df > 100000:
        return _norm_sf_two_sided(t_stat)
    t_abs = abs(float(t_stat))
    if t_abs == 0.0:
        return 1.0
    if not math.isfinite(t_abs):
        return 0.0
    x = float(df) / (float(df) + t_abs * t_abs)
    a, b = 0.5 * float(df), 0.5
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf_metrics(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf_metrics(b, a, 1.0 - x) / b
    return float(min(max(val, 0.0), 1.0))


def diebold_mariano(
    y_true: Any,
    pred_a: Any,
    pred_b: Any,
    h: int = 1,
    loss: str = "abs",
    hln_correction: bool = True,
    horizon: int | None = None,
    step: int = 1,
) -> dict[str, float]:
    """Diebold-Mariano (1995) test with Harvey-Leybourne-Newbold (1997) finite-sample adjustment.

    Negative ``dm_stat`` indicates ``pred_a`` has lower loss than ``pred_b``.
    When ``hln_correction=True``, the two-sided p-value is evaluated under
    Student's t-distribution with ``T - 1`` degrees of freedom per HLN (1997).

    Multi-step safety: when 2D ``(n_origins, H)`` rolling-origin arrays are
    passed, NEVER flatten overlapping errors (which inflates Type-I error above
    50%). Instead:
      - If ``horizon`` (1-indexed, ``1..H``) is given, test that single horizon
        column with overlap lag ``ceil(horizon / step) - 1``.
      - Otherwise, average the per-step loss across all ``H`` horizons at each
        origin (producing one loss differential per origin) with overlap lag
        ``max(h - 1, ceil(H / step) - 1)``.
    """
    yt_raw = np.asarray(y_true, dtype=np.float64)
    pa_raw = np.asarray(pred_a, dtype=np.float64)
    pb_raw = np.asarray(pred_b, dtype=np.float64)
    if yt_raw.shape != pa_raw.shape or yt_raw.shape != pb_raw.shape:
        raise ValueError("y_true, pred_a, and pred_b must have identical shapes.")

    st = max(1, int(step))
    if yt_raw.ndim == 2:
        _n_orig, H = yt_raw.shape
        if horizon is not None:
            h_idx = int(horizon) - 1
            if not (0 <= h_idx < H):
                raise ValueError(f"horizon must be in 1..{H}, got {horizon}.")
            yt, pa, pb = yt_raw[:, h_idx], pa_raw[:, h_idx], pb_raw[:, h_idx]
            if loss == "abs":
                d = np.abs(yt - pa) - np.abs(yt - pb)
            elif loss == "sq":
                d = (yt - pa) ** 2 - (yt - pb) ** 2
            else:
                raise ValueError("loss must be 'abs' or 'sq'.")
            eff_h = max(1, math.ceil(int(horizon) / st))
        else:
            if loss == "abs":
                d = np.mean(np.abs(yt_raw - pa_raw) - np.abs(yt_raw - pb_raw), axis=1)
            elif loss == "sq":
                d = np.mean((yt_raw - pa_raw) ** 2 - (yt_raw - pb_raw) ** 2, axis=1)
            else:
                raise ValueError("loss must be 'abs' or 'sq'.")
            eff_h = max(int(h), math.ceil(H / st))
    else:
        yt, pa, pb = yt_raw.ravel(), pa_raw.ravel(), pb_raw.ravel()
        if loss == "abs":
            d = np.abs(yt - pa) - np.abs(yt - pb)
        elif loss == "sq":
            d = (yt - pa) ** 2 - (yt - pb) ** 2
        else:
            raise ValueError("loss must be 'abs' or 'sq'.")
        eff_h = max(1, int(h))

    T = d.size
    if T < 3:
        raise ValueError("At least 3 forecast observations are required for DM test.")
    d_bar = float(np.mean(d))
    dc = d - d_bar
    # Newey-West / Bartlett long-run variance up to lag eff_h - 1
    max_lag = min(max(0, eff_h - 1), T - 2)
    gamma0 = float(np.dot(dc, dc) / T)
    lrv = gamma0
    for k in range(1, max_lag + 1):
        w = 1.0 - k / (max_lag + 1.0)
        gk = float(np.dot(dc[k:], dc[:-k]) / T)
        lrv += 2.0 * w * gk
    lrv = max(lrv, 1e-15)
    dm = d_bar / math.sqrt(lrv / T)
    if hln_correction:
        h_adj = min(eff_h, max(1, T // 2))
        num = T + 1.0 - 2.0 * h_adj + (h_adj * (h_adj - 1.0)) / T
        factor = math.sqrt(max(num, 1e-6) / T)
        dm *= factor
        p_val = _t_sf_two_sided(dm, df=T - 1)
    else:
        p_val = _norm_sf_two_sided(dm)
    return {
        "dm_stat": float(dm),
        "p_value": float(p_val),
        "mean_loss_diff": d_bar,
        "n_obs": float(T),
        "effective_h": float(eff_h),
    }


def pit_values(y_true: Any, samples: np.ndarray) -> np.ndarray:
    """Empirical Probability Integral Transform (PIT) values in [0, 1]."""
    yt = _arr(y_true)
    S = np.asarray(samples, dtype=np.float64)
    return np.mean(S <= yt[:, None], axis=1)


@dataclass
class BacktestResult:
    """Strictly causal rolling-origin backtest evaluation summary."""

    origins: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    mae: float
    rmse: float
    mase: float
    rmsse: float
    fva_vs_naive: float
    coverage_by_level: dict[int | float, float]
    winkler_by_level: dict[int | float, float]


def rolling_origin_backtest(
    y: Any,
    model_factory: Callable[[], Any],
    h: int,
    initial_window: int,
    step: int = 1,
    embargo: int = 0,
    season_length: int = 1,
    level: Sequence[float] | None = (80, 95),
    window_type: str = "expanding",
) -> BacktestResult:
    """Strict causal walk-forward / rolling-origin backtest with optional embargo gap."""
    arr = _arr(y)
    n = arr.size
    h_int = int(h)
    init = int(initial_window)
    st = max(1, int(step))
    emb = max(0, int(embargo))
    if init + emb + h_int > n:
        raise ValueError("Series too short for requested initial_window + embargo + h.")

    origins: list[int] = []
    trues: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    naive_preds: list[np.ndarray] = []
    lo_buf: dict[int | float, list[np.ndarray]] = {}
    hi_buf: dict[int | float, list[np.ndarray]] = {}

    for origin in range(init, n - emb - h_int + 1, st):
        start_idx = 0 if window_type == "expanding" else max(0, origin - init)
        train_slice = arr[start_idx:origin]
        test_slice = arr[origin + emb : origin + emb + h_int]

        model = model_factory()
        model.fit(train_slice)
        out = model.forecast(h=h_int + emb, level=level)
        p_slice = np.asarray(out.predictions, dtype=np.float64)[emb : emb + h_int]

        # Seasonal naive benchmark on exact same origin for honest FVA
        m = max(1, int(season_length))
        if train_slice.size >= m:
            tail = train_slice[-m:]
            n_slice = tail[np.arange(emb, emb + h_int) % m]
        else:
            n_slice = np.full(h_int, float(train_slice[-1]), dtype=np.float64)

        origins.append(origin)
        trues.append(test_slice)
        preds.append(p_slice)
        naive_preds.append(n_slice)

        if level and hasattr(out, "lower") and out.lower:
            for lv in level:
                k: int | float = int(lv) if float(lv).is_integer() else float(lv)
                if k in out.lower and k in out.upper:
                    lo_buf.setdefault(k, []).append(np.asarray(out.lower[k])[emb : emb + h_int])
                    hi_buf.setdefault(k, []).append(np.asarray(out.upper[k])[emb : emb + h_int])

    Y_true = np.vstack(trues)
    Y_pred = np.vstack(preds)
    Y_naive = np.vstack(naive_preds)

    m_mae = mae(Y_true, Y_pred)
    n_mae = mae(Y_true, Y_naive)
    cov_map = {k: coverage(Y_true, np.vstack(lo_buf[k]), np.vstack(hi_buf[k])) for k in lo_buf}
    wink_map = {
        k: winkler_score(Y_true, np.vstack(lo_buf[k]), np.vstack(hi_buf[k]), alpha=1.0 - float(k) / 100.0)
        for k in lo_buf
    }

    return BacktestResult(
        origins=np.asarray(origins, dtype=np.int64),
        y_true=Y_true,
        y_pred=Y_pred,
        mae=m_mae,
        rmse=rmse(Y_true, Y_pred),
        mase=mase(Y_true, Y_pred, arr[:init], season_length=season_length),
        rmsse=rmsse(Y_true, Y_pred, arr[:init], season_length=season_length),
        fva_vs_naive=fva(m_mae, n_mae) if n_mae > 1e-15 else 0.0,
        coverage_by_level=cov_map,
        winkler_by_level=wink_map,
    )


def evaluate(
    y_true: Any,
    y_pred: Any,
    y_train: Any | None = None,
    season_length: int = 1,
    lower: Any | None = None,
    upper: Any | None = None,
    alpha: float | None = None,
) -> dict[str, float]:
    """Compute a unified dictionary of scale-free point & proper probabilistic metrics."""
    out = {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
    }
    if y_train is not None:
        out["mase"] = mase(y_true, y_pred, y_train, season_length=season_length)
        out["rmsse"] = rmsse(y_true, y_pred, y_train, season_length=season_length)
    if lower is not None and upper is not None and alpha is not None:
        out["coverage"] = coverage(y_true, lower, upper)
        out["winkler"] = winkler_score(y_true, lower, upper, alpha=alpha)
    return out
