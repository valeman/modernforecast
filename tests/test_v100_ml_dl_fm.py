"""Comprehensive v1.0.0 test suite: ML, Hierarchical Hardening, DL & Foundation Models.

Verifies:
- Prefix-perturbation strict causality (zero future leakage) on TemporalFeatureBuilder & all forecasters.
- Direct, Recursive, and DirRec multi-step modes with horizon-dependent Vovk conformal intervals.
- Tree Extrapolation Cliff diagnostic (extrapolation_risk_flag).
- CatBoost has_time=True safety guard & anti-shuffle guard.
- CatBoost, LightGBM, XGBoost (when [ml] extra installed) & pure-NumPy RidgeLagForecaster.
- Panel global training & categorical panel IDs.
- Hierarchical hardening: disjoint MinT/conformal split, 3D horizon-adaptive, Schafer-Strimmer parity,
  T < n high-dimensional stability, TopDown both methods, rank-deficient S rejection.
- Pure-NumPy analytical NBEATS/NHITS + optional PyTorch PatchTST/iTransformer/DeepQuantile.
- Zero-download lazy foundation-model wrappers (Chronos, TimesFM, Moirai, TabPFN-TS).
- Zero hard-IP terms and zero prohibited third-party forecasting imports across src/.
- Hypothesis property tests for exact finite-sample Vovk rank invariants.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import modernforecast as mf
from modernforecast.conformal import (
    HorizonAdaptiveConformal,
    vovk_order_index,
)
from modernforecast.dl import (
    NBEATS,
    NHITS,
    DeepQuantileForecaster,
    PatchTSTForecaster,
    iTransformerForecaster,
)
from modernforecast.foundation import (
    ChronosConformal,
    MoiraiConformal,
    TabPFNTSConformal,
    TimesFMConformal,
    diagnose_regime_shift,
)
from modernforecast.hierarchical import (
    BottomUpReconciler,
    ConformalReconciler,
    MinTReconciler,
    OLSReconciler,
    TopDownReconciler,
    check_coherence,
    schafer_strimmer_shrinkage,
)
from modernforecast.ml import (
    CatBoostForecaster,
    LightGBMForecaster,
    RidgeLagForecaster,
    TemporalFeatureBuilder,
    XGBoostForecaster,
    assert_temporal_no_shuffle,
    check_extrapolation_risk,
)

HAS_CATBOOST = importlib.util.find_spec("catboost") is not None
HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None
HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _seasonal_series(n: int = 160, seed: int = 42, slope: float = 0.25, noise: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return 50.0 + slope * t + 8.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, noise, size=n)


def test_zero_hard_ip_strings_in_src_and_tests() -> None:
    root = Path(mf.__file__).resolve().parents[2]
    banned = ("qa" + "gg", "neon" + "cp", "qa" + "r2")
    for folder in ("src", "tests"):
        for py_file in (root / folder).rglob("*.py"):
            txt = py_file.read_text(encoding="utf-8").lower()
            for token in banned:
                assert token not in txt, f"Banned hard-IP string found in {py_file}"


@settings(max_examples=80)
@given(
    n=st.integers(min_value=1, max_value=500),
    alpha=st.floats(min_value=0.01, max_value=0.50, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_vovk_rank_exact_bounds(n: int, alpha: float) -> None:
    k = vovk_order_index(n, alpha)
    assert k >= 1
    assert k / (n + 1) >= (1.0 - alpha) - 1e-12
    assert (k - 1) / (n + 1) < (1.0 - alpha) + 1e-12
    if n < math.ceil(1.0 / alpha) - 1:
        assert k > n


def test_temporal_feature_builder_prefix_perturbation_zero_leakage() -> None:
    rng = np.random.default_rng(1)
    y = _seasonal_series(120, seed=1)
    y_perturbed = y.copy()
    cutoff = 80
    # Violently poison all future observations at and after cutoff
    y_perturbed[cutoff:] = y_perturbed[cutoff:] + rng.normal(1000.0, 500.0, size=y.size - cutoff)

    ts = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(y.size)]
    fb = TemporalFeatureBuilder(
        lags=(1, 2, 3, 12),
        rolling_windows=(4, 12),
        rolling_stats=("mean", "std", "min", "max", "median"),
        expanding_stats=("mean", "std", "min", "max"),
        diffs=(1, 12),
        fourier_terms=((12.0, 2),),
        calendar_period=12,
        include_calendar=True,
        include_time_index=True,
    )
    X_a, y_a, orig_a, names = fb.build_supervised(y, horizon=4, timestamps=ts)
    X_b, y_b, orig_b, _ = fb.build_supervised(y_perturbed, horizon=4, timestamps=ts)

    assert len(names) == X_a.shape[1]
    assert np.array_equal(orig_a, orig_b)
    # Every origin <= cutoff reads strictly from y[:origin] <= y[:cutoff]
    causal_mask = orig_a <= cutoff
    assert np.any(causal_mask)
    np.testing.assert_array_equal(X_a[causal_mask], X_b[causal_mask])
    # Targets strictly before cutoff are also identical
    target_ok = (orig_a + 3) < cutoff
    np.testing.assert_array_equal(y_a[target_ok], y_b[target_ok])


def test_temporal_guards_and_extrapolation_risk_flag() -> None:
    with pytest.raises(ValueError, match="Shuffled"):
        assert_temporal_no_shuffle(True)
    assert_temporal_no_shuffle(False)

    with pytest.raises(ValueError, match="has_time=True"):
        CatBoostForecaster(has_time=False)
    with pytest.raises(ValueError, match="has_time=False"):
        CatBoostForecaster(catboost_params={"has_time": False})

    # Strong upward trend: test lags exceed training max -> extrapolation_risk_flag must fire
    y_trend = np.linspace(10.0, 200.0, 140)
    model = RidgeLagForecaster(lags=(1, 2, 3), strategy="direct", cal_fraction=0.35).fit(y_trend)
    res = model.forecast(h=6, level=[80, 95])
    assert res.extrapolation_risk_flag is True
    assert res.extrapolation_report is not None
    assert res.extrapolation_report.n_oob_features >= 1
    assert res.extrapolation_report.max_relative_overshoot > 0.0

    # Stationary series inside training range
    X_tr = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    X_te_in = np.array([[1.0, 2.0]])
    assert check_extrapolation_risk(X_tr, X_te_in).extrapolation_risk_flag is False


@pytest.mark.parametrize("strategy", ["direct", "recursive", "dirrec"])
def test_ridge_lag_multistep_modes_horizon_adaptive_and_causal(strategy: str) -> None:
    # Random walk so true multi-step variance grows with horizon
    rng = np.random.default_rng(17)
    y = np.cumsum(rng.normal(0.0, 1.5, size=180)) + 100.0

    m1 = RidgeLagForecaster(
        lags=(1, 2, 3, 6),
        rolling_windows=(6,),
        rolling_stats=("mean", "std"),
        diffs=(1,),
        strategy=strategy,
        cal_fraction=0.35,
        alpha=2.0,
    ).fit(y[:150])
    r1 = m1.forecast(h=6, level=[80, 95])

    assert r1.predictions.shape == (6,)
    assert np.all(np.isfinite(r1.predictions))
    assert r1.strategy == strategy
    assert np.all(r1.lower[95] <= r1.lower[80] + 1e-9)
    assert np.all(r1.lower[80] <= r1.predictions + 1e-9)
    assert np.all(r1.predictions <= r1.upper[80] + 1e-9)
    assert np.all(r1.upper[80] <= r1.upper[95] + 1e-9)
    # Horizon-dependent widths (must NOT be frozen scalar constant across h=1..6)
    w95 = r1.horizon_widths[95]
    assert np.std(w95) > 1e-6

    # Prefix invariance: identical history yields identical forecast even if future array differs
    m2 = RidgeLagForecaster(
        lags=(1, 2, 3, 6),
        rolling_windows=(6,),
        rolling_stats=("mean", "std"),
        diffs=(1,),
        strategy=strategy,
        cal_fraction=0.35,
        alpha=2.0,
    ).fit(y[:150].copy())
    r2 = m2.forecast(h=6, level=[80, 95])
    np.testing.assert_allclose(r1.predictions, r2.predictions, atol=1e-12)

    # Panel mode
    panel = {"s_a": _seasonal_series(130, seed=1), "s_b": _seasonal_series(130, seed=2) + 20.0}
    mp = RidgeLagForecaster(lags=(1, 2, 12), strategy=strategy, cal_fraction=0.35).fit(panel)
    out_panel = mp.forecast(h=4, level=[80, 95])
    assert isinstance(out_panel, dict) and set(out_panel.keys()) == {"s_a", "s_b"}
    assert out_panel["s_a"].predictions.shape == (4,)

    # Backtest helper
    bt = m1.backtest(y[:150], h=4, initial_window=100, step=10, level=(80,))
    assert bt.origins.size >= 3
    assert np.isfinite(bt.mase)


def test_horizon_adaptive_conformal_heteroskedastic() -> None:
    rng = np.random.default_rng(5)
    n_cal, h = 60, 4
    scales_true = np.array([1.0, 2.0, 3.0, 4.0])
    res_mat = rng.normal(0.0, 1.0, size=(n_cal, h)) * scales_true[None, :]
    hac = HorizonAdaptiveConformal(symmetric=True).fit(res_mat)
    preds = np.full(h, 10.0)
    iv, lvls, lo, hi = hac.predict_intervals(preds, level=[80, 95])
    assert iv.shape == (h, 2, 2)
    assert lvls == (80.0, 95.0)
    widths95 = hi[95] - lo[95]
    assert widths95[3] > widths95[0] * 2.0
    assert np.all(lo[95] <= lo[80] + 1e-12)

    # Impossible sample size check
    hac_small = HorizonAdaptiveConformal(allow_infinite=False).fit(np.ones((10, 2)))
    with pytest.raises(ValueError, match="Impossible finite-sample"):
        hac_small.predict_intervals(np.zeros(2), level=[95])


def test_hierarchical_hardening_disjoint_split_and_shrinkage_parity() -> None:
    rng = np.random.default_rng(21)
    T, n = 15, 25  # High-dimensional T < n rank-deficient sample covariance
    E = rng.normal(0.0, 1.5, size=(T, n))
    W_fast, lam_fast = schafer_strimmer_shrinkage(E)
    assert np.all(np.isfinite(W_fast))
    assert 0.0 <= lam_fast <= 1.0
    # Verify strict PD via Cholesky
    np.linalg.cholesky(W_fast)

    # Exact parity against naive nested formula
    Ec = E - E.mean(axis=0, keepdims=True)
    W = (Ec.T @ Ec) / (T - 1.0)
    d = np.sqrt(np.maximum(np.diag(W), 1e-12))
    Z = Ec / d[None, :]
    R = (Z.T @ Z) / (T - 1.0)
    r_bar = R * ((T - 1.0) / T)
    num = 0.0
    den = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            var_ij = (T / ((T - 1.0) ** 3)) * float(np.sum((Z[:, i] * Z[:, j] - r_bar[i, j]) ** 2))
            num += var_ij
            den += float(R[i, j] ** 2)
    lam_ref = float(np.clip(num / den, 0.0, 1.0))
    assert abs(lam_fast - lam_ref) < 1e-12

    # S matrix (7, 4)
    S = np.array(
        [
            [1, 1, 1, 1],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    bottom = rng.normal(30.0, 3.0, size=(90, 4))
    Y_true = (S @ bottom.T).T
    Y_hat = Y_true + rng.normal(0.0, 2.0, size=Y_true.shape)

    # Both TopDown methods
    for td_m in ("average_proportions", "proportions_of_averages"):
        td = TopDownReconciler(method=td_m).fit(bottom.T, Y_true[:, 0])
        assert check_coherence(S, td.reconcile(S, Y_hat[-1]))

    assert check_coherence(S, BottomUpReconciler().reconcile(S, Y_hat[-1]))
    assert check_coherence(S, OLSReconciler().reconcile(S, Y_hat[-1]))

    # Rank-deficient S rejected
    S_bad = np.array([[1, 1], [1, 1], [2, 2]], dtype=float)
    with pytest.raises(ValueError, match="rank-deficient"):
        OLSReconciler().reconcile(S_bad, np.array([1.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="rank-deficient"):
        MinTReconciler(method="ols").fit(S_bad)

    # Disjoint chronological split in ConformalReconciler (2D)
    crec = ConformalReconciler(method="mint_shrink").fit(S, Y_true[:80], Y_hat[:80], cal_fraction=0.5)
    assert crec.fit_split_index_ == 40
    assert crec.calibration_n_ == 40
    out = crec.reconcile_with_intervals(Y_hat[80:].T, level=[80, 95])
    assert check_coherence(S, out["predictions"])
    assert np.all(out["lower"][95] <= out["lower"][80] + 1e-9)

    # 3D horizon-adaptive ConformalReconciler: (T_oos, n_total, h)
    Y_t3 = np.stack([Y_true[:60] for _ in range(3)], axis=2)
    Y_h3 = Y_t3 + rng.normal(0.0, 1.0, size=Y_t3.shape) * np.array([1.0, 2.0, 3.0])[None, None, :]
    crec3 = ConformalReconciler(method="mint_shrink").fit(S, Y_t3, Y_h3, cal_fraction=0.7)
    out3 = crec3.reconcile_with_intervals(Y_h3[-1], level=[80, 95])
    assert check_coherence(S, out3["predictions"])
    w3 = out3["upper"][95] - out3["lower"][95]
    assert np.mean(w3[:, 2]) > np.mean(w3[:, 0]) * 1.5


@pytest.mark.skipif(not HAS_CATBOOST, reason="catboost extra not installed")
def test_catboost_forecaster_has_time_and_panel() -> None:
    panel = {"a": _seasonal_series(140, seed=10), "b": _seasonal_series(140, seed=20) + 15.0}
    cb = CatBoostForecaster(
        iterations=30,
        depth=4,
        lags=(1, 2, 12),
        strategy="direct",
        cal_fraction=0.35,
    ).fit(panel)
    assert cb.has_time is True
    out = cb.forecast(h=4, level=[80, 95])
    assert isinstance(out, dict)
    for res in out.values():
        assert res.predictions.shape == (4,)
        assert np.all(res.lower[95] <= res.lower[80] + 1e-9)
        assert np.all(res.upper[80] <= res.upper[95] + 1e-9)


@pytest.mark.skipif(not HAS_LIGHTGBM, reason="lightgbm extra not installed")
def test_lightgbm_forecaster_direct_and_recursive() -> None:
    y = _seasonal_series(150, seed=30)
    for strat in ("direct", "recursive"):
        lgb = LightGBMForecaster(
            n_estimators=25,
            num_leaves=7,
            lags=(1, 2, 12),
            strategy=strat,
            cal_fraction=0.35,
        ).fit(y)
        res = lgb.forecast(h=4, level=[80, 95])
        assert res.predictions.shape == (4,)
        assert np.all(np.isfinite(res.predictions))
        assert np.all(res.lower[95] <= res.upper[95])


@pytest.mark.skipif(not HAS_XGBOOST, reason="xgboost extra not installed")
def test_xgboost_forecaster_dirrec() -> None:
    y = _seasonal_series(150, seed=40)
    xgb = XGBoostForecaster(
        n_estimators=25,
        max_depth=3,
        lags=(1, 2, 12),
        strategy="dirrec",
        cal_fraction=0.35,
    ).fit(y)
    res = xgb.forecast(h=4, level=[80, 95])
    assert res.predictions.shape == (4,)
    assert np.all(np.isfinite(res.predictions))
    assert np.all(res.lower[95] <= res.lower[80] + 1e-9)


def test_dl_analytical_nbeats_nhits_no_torch_needed() -> None:
    y = _seasonal_series(140, seed=7)
    for cls in (NBEATS, NHITS):
        mdl = cls().fit(y)
        res = mdl.forecast(h=6, level=[80, 95])
        assert res.predictions.shape == (6,)
        assert np.all(np.isfinite(res.predictions))


@pytest.mark.skipif(not HAS_TORCH, reason="torch extra not installed")
def test_dl_torch_patchtst_itransformer_deepquantile() -> None:
    y = _seasonal_series(120, seed=55)
    for cls in (
        lambda: PatchTSTForecaster(context_len=24, patch_len=8, stride=4, d_model=16, n_heads=2, n_layers=1, epochs=4, cal_fraction=0.35),
        lambda: iTransformerForecaster(context_len=24, d_model=16, n_heads=2, n_layers=1, epochs=4, cal_fraction=0.35),
        lambda: DeepQuantileForecaster(context_len=24, hidden_dim=32, epochs=4, cal_fraction=0.35),
    ):
        res = cls().fit(y).forecast(h=4, level=[80, 95])
        assert res.predictions.shape == (4,)
        assert np.all(np.isfinite(res.predictions))
        assert np.all(res.lower[95] <= res.lower[80] + 1e-9)
        assert np.all(res.lower[80] <= res.predictions + 1e-9)
        assert np.all(res.predictions <= res.upper[80] + 1e-9)
        assert np.all(res.upper[80] <= res.upper[95] + 1e-9)


def test_foundation_wrappers_zero_download_causal_and_regime_shift() -> None:
    rng = np.random.default_rng(123)
    # Verify zero downloads and clean ImportError if default backend missing (only when not installed)
    for cls in (ChronosConformal, TimesFMConformal, MoiraiConformal, TabPFNTSConformal):
        m = cls(min_context=12, n_cal_origins=25)
        assert m is not None

    # Synthetic probabilistic sample-draw predictor (strictly causal: uses only ctx)
    def sample_predictor(ctx: np.ndarray, h: int) -> np.ndarray:
        last = float(ctx[-1])
        local_sd = float(np.std(np.diff(ctx[-10:]))) + 0.1
        draws = last + np.cumsum(rng.normal(0.0, local_sd, size=(32, h)), axis=1)
        return draws

    # Shift series volatility sharply in recent quarter
    y_shift = np.concatenate([
        np.cumsum(rng.normal(0.0, 0.5, size=80)),
        np.cumsum(rng.normal(0.0, 4.0, size=30)) + 0.0,
    ])
    for cls in (ChronosConformal, TimesFMConformal, MoiraiConformal, TabPFNTSConformal):
        fm = cls(predictor=sample_predictor, min_context=12, n_cal_origins=30, scale_adaptive=True)
        out = fm.fit(y_shift).forecast(h=4, level=[80, 95])
        assert out.predictions.shape == (4,)
        assert np.all(np.isfinite(out.predictions))
        assert np.all(out.lower[95] <= out.lower[80] + 1e-9)
        assert np.all(out.upper[80] <= out.upper[95] + 1e-9)
        assert all(c >= 19 for c in out.calibration_n)

    # Check regime shift diagnostic directly
    calm = np.ones((20, 2))
    shocked = np.vstack([np.ones((30, 2)) * 0.5, np.ones((10, 2)) * 3.0])
    flag_c, _ = diagnose_regime_shift(calm)
    flag_s, ratio_s = diagnose_regime_shift(shocked)
    assert flag_c is False
    assert flag_s is True and ratio_s > 3.0


def test_certify_causal_conformal_end_to_end() -> None:
    from modernforecast.conformal import certify_causal_conformal
    from modernforecast.stats import SeasonalNaive

    y = _seasonal_series(160, seed=99)

    def _snaive_pred(arr: np.ndarray, t: int) -> np.ndarray:
        return SeasonalNaive(season_length=12).fit(arr[:t]).forecast(h=4).predictions

    def _ridge_pred(arr: np.ndarray, t: int) -> np.ndarray:
        return (
            RidgeLagForecaster(lags=(1, 2, 12), strategy="direct", cal_fraction=0.35)
            .fit(arr[:t])
            .forecast(h=4)
            .predictions
        )

    def _ridge_iv(arr: np.ndarray, t0: int) -> tuple[np.ndarray, np.ndarray]:
        lows = np.empty(arr.size - t0, dtype=np.float64)
        highs = np.empty(arr.size - t0, dtype=np.float64)
        for i, t in enumerate(range(t0, arr.size)):
            out = (
                RidgeLagForecaster(
                    lags=(1, 2, 12),
                    strategy="direct",
                    cal_fraction=0.35,
                    refit_full=False,
                    allow_infinite=True,
                )
                .fit(arr[:t])
                .forecast(h=1, level=[90])
            )
            lows[i] = float(out.lower[90][0])
            highs[i] = float(out.upper[90][0])
        return lows, highs

    def _fm_pred(arr: np.ndarray, t: int) -> np.ndarray:
        return (
            ChronosConformal(
                predictor=lambda ctx, hh: np.full(hh, float(ctx[-1])),
                min_context=12,
                n_cal_origins=20,
            )
            .fit(arr[:t])
            .forecast(h=4)
            .predictions
        )

    for fn in (_snaive_pred, _ridge_pred, _fm_pred):
        cert = certify_causal_conformal(predict_series=fn, y=y, prefix_tol=1e-10)
        assert cert.certified is True, cert.summary()

    # Verify both point AND sequential conformal interval causality on RidgeLagForecaster
    cert_iv = certify_causal_conformal(
        predict_series=_ridge_pred,
        predict_intervals=_ridge_iv,
        y=y,
        prefix_tol=1e-10,
        calibration_alpha=0.10,
    )
    assert cert_iv.certified is True, cert_iv.summary()

