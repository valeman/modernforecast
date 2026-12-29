"""Comprehensive mathematical-invariant, causality, and zero-bloat tests for modernforecast v0.2.0."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import modernforecast as mf
from modernforecast.conformal import (
    ACIConformal,
    ConformalQuantileRegressor,
    EnbPIForecaster,
    SplitConformalForecaster,
    vovk_order_index,
    vovk_quantile,
)
from modernforecast.forecastability import (
    assess_forecastability,
    fano_predictability_bound,
    intermittency_profile,
)
from modernforecast.hierarchical import (
    BottomUpReconciler,
    ConformalReconciler,
    MinTReconciler,
    OLSReconciler,
    TopDownReconciler,
    check_coherence,
)
from modernforecast.metrics import (
    coverage,
    crps_empirical,
    diebold_mariano,
    fva,
    pinball_loss,
    rolling_origin_backtest,
    wis,
)
from modernforecast.stats import Drift, MovingAverage, Naive, SeasonalNaive


def test_version_and_zero_forbidden_imports() -> None:
    assert mf.__version__ == "1.0.0"
    src_root = Path(mf.__file__).resolve().parent
    forbidden = {"statsforecast", "mlforecast", "neuralforecast", "utilsforecast", "nixtla", "sktime", "skforecast", "darts", "gluonts", "scipy", "sklearn", "statsmodels", "pandas"}
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"Forbidden import {node.module} in {py_file}"


def test_exact_nonlinear_fano_bound() -> None:
    # Fair coin (N=2, H=1.0 bit): exact Fano Pi_max = 0.50 (NOT 0.0!)
    assert abs(fano_predictability_bound(1.0, 2) - 0.5) < 1e-9
    # Deterministic (H=0.0): exact Pi_max = 1.0
    assert abs(fano_predictability_bound(0.0, 6) - 1.0) < 1e-9
    # Uniform die (N=6, H=log2(6)): exact Pi_max = 1/6
    assert abs(fano_predictability_bound(np.log2(6), 6) - 1.0 / 6.0) < 1e-9
    # Loaded die (N=6, H=1.5 bits): exact nonlinear solution = 0.721515... (vs erroneous linear 0.41)
    pi_die = fano_predictability_bound(1.5, 6)
    h_check = -(pi_die * np.log2(pi_die) + (1 - pi_die) * np.log2(1 - pi_die)) + (1 - pi_die) * np.log2(5)
    assert abs(h_check - 1.5) < 1e-9
    assert abs(pi_die - 0.721515119) < 1e-6


def test_forecastability_suite_separates_regimes() -> None:
    rng = np.random.default_rng(42)
    t = np.arange(240, dtype=float)
    seasonal = 100.0 + 0.3 * t + 15.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0, 1.0, size=len(t))
    white_noise = rng.normal(0.0, 1.0, size=240)
    intermittent = np.where(rng.random(240) < 0.25, rng.exponential(5.0, size=240), 0.0)

    rep_s = assess_forecastability(seasonal, season_length=12)
    rep_w = assess_forecastability(white_noise, season_length=12)
    rep_i = assess_forecastability(intermittent, season_length=12)

    assert rep_s.regime == "highly_forecastable"
    assert rep_w.regime == "near_white_noise"
    assert rep_i.regime == "intermittent_lumpy"
    assert rep_s.foreca_omega > rep_w.foreca_omega + 0.3
    assert rep_s.fano_pi_max > rep_w.fano_pi_max
    assert "ForecastabilityReport" in rep_s.summary()
    adi, _cv2, quad = intermittency_profile(intermittent)
    assert adi >= 1.32 and quad in {"intermittent", "lumpy"}


def test_vovk_exact_rational_quantile_and_impossibility_guard() -> None:
    # Exact Vovk rank for n=19, alpha=0.05: ceil(20 * 0.95) = 19 (max)
    assert vovk_order_index(19, 0.05) == 19
    scores = np.arange(1.0, 20.0)
    assert vovk_quantile(scores, 0.05) == 19.0
    # n=18 cannot certify 95% finite-sample coverage (ceil(19*0.95)=19 > 18)
    with pytest.raises(ValueError, match="Impossible finite-sample"):
        vovk_quantile(np.arange(1.0, 19.0), 0.05)
    assert np.isinf(vovk_quantile(np.arange(1.0, 19.0), 0.05, allow_infinite=True))


def test_fast_baselines_and_rolling_backtest_and_fva() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(120, dtype=float)
    y = 50.0 + 0.5 * t + 8.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0, 1.5, size=len(t))

    for model in [Naive(), SeasonalNaive(season_length=12), Drift(), MovingAverage(window=6)]:
        res = model.fit(y).forecast(h=6, level=[80, 95])
        assert res.predictions.shape == (6,)
        assert np.all(res.lower[95] <= res.lower[80] + 1e-9)
        assert np.all(res.lower[80] <= res.predictions + 1e-9)
        assert np.all(res.predictions <= res.upper[80] + 1e-9)
        assert np.all(res.upper[80] <= res.upper[95] + 1e-9)

    bt = rolling_origin_backtest(
        y,
        lambda: SeasonalNaive(season_length=12),
        h=6,
        initial_window=60,
        step=3,
        season_length=12,
        level=(80, 95),
    )
    assert bt.origins.size >= 15
    assert bt.mase > 0.0 and bt.rmsse > 0.0
    assert 0.5 <= bt.coverage_by_level[95] <= 1.0

    dm = diebold_mariano(bt.y_true.ravel(), bt.y_true.ravel() + 0.5, bt.y_true.ravel() + 2.5, h=6)
    assert dm["dm_stat"] < 0.0 and dm["p_value"] < 0.05


def test_conformal_stack_split_aci_enbpi_cqr() -> None:
    rng = np.random.default_rng(123)
    y = np.cumsum(rng.normal(0.0, 1.0, size=140)) + 100.0
    sc = SplitConformalForecaster(lambda: Naive(), h=4, n_windows=25).fit(y)
    out = sc.forecast(level=[80, 90])
    assert out["predictions"].shape == (4,)
    assert np.all(out["lower"][90] <= out["lower"][80] + 1e-9)

    # ACI unbounded alpha_t achieves near-nominal long-run coverage under regime shift
    aci = ACIConformal(alpha=0.1, gamma=0.05, window=40).calibrate(np.abs(rng.normal(0, 1, size=30)))
    errs = []
    for t_idx in range(200):
        scale = 1.0 if t_idx < 100 else 4.0
        yt = float(rng.normal(0.0, scale))
        _, _, e = aci.predict_and_update(0.0, yt)
        errs.append(e)
    emp_cov = 1.0 - float(np.mean(errs))
    assert 0.82 <= emp_cov <= 0.96

    # EnbPI
    enb = EnbPIForecaster(alpha=0.1, window=50).fit_residuals(y[:60], y[:60] + rng.normal(0, 1, 60))
    lo, hi = enb.predict_interval(np.array([100.0, 101.0]))
    assert np.all(lo < hi)

    # CQR rejects crossing quantiles explicitly
    cqr = ConformalQuantileRegressor(alpha=0.1)
    with pytest.raises(ValueError, match="Crossing"):
        cqr.calibrate(np.array([1.0, 2.0]), np.array([2.0, 1.0]), np.array([1.0, 3.0]))


def test_hierarchical_mint_and_conformal_coherence() -> None:
    # 1 Total + 2 Regions + 4 Bottom SKUs => S shape (7, 4)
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
    bottom_true = rng.normal(20.0, 2.0, size=(60, 4))
    Y_true = (S @ bottom_true.T).T  # (60, 7) coherent
    # Incoherent noisy base forecasts
    Y_hat = Y_true + rng.normal(0.0, 1.5, size=Y_true.shape)
    residuals = Y_true - Y_hat

    for rec in [BottomUpReconciler(), OLSReconciler()]:
        y_rec = rec.reconcile(S, Y_hat[-1])
        assert check_coherence(S, y_rec)

    td = TopDownReconciler().fit(bottom_true.T, Y_true[:, 0])
    assert check_coherence(S, td.reconcile(S, Y_hat[-1]))

    mint = MinTReconciler(method="mint_shrink").fit(S, residuals=residuals)
    y_mint = mint.reconcile(Y_hat[-1])
    assert check_coherence(S, y_mint)
    assert 0.0 <= mint.shrinkage_lambda_ <= 1.0

    crec = ConformalReconciler(method="mint_shrink").fit(S, Y_true[:45], Y_hat[:45])
    out = crec.reconcile_with_intervals(Y_hat[45:].T, level=[80, 95])
    assert check_coherence(S, out["predictions"])
    assert np.all(out["lower"][95] <= out["lower"][80] + 1e-9)
    assert np.all(out["upper"][80] <= out["upper"][95] + 1e-9)


def test_proper_scores_sanity() -> None:
    rng = np.random.default_rng(11)
    y = rng.normal(10.0, 2.0, size=50)
    samples_good = rng.normal(10.0, 2.0, size=(50, 200))
    samples_bad = rng.normal(14.0, 2.0, size=(50, 200))
    assert crps_empirical(y, samples_good) < crps_empirical(y, samples_bad)
    assert wis(y, np.full_like(y, 10.0), [np.full_like(y, 7.0)], [np.full_like(y, 13.0)], [0.2]) > 0.0
    assert abs(fva(1.5, 2.0) - 0.25) < 1e-12
    assert pinball_loss(y, np.quantile(y, 0.5) * np.ones_like(y), 0.5) > 0.0
    assert 0.0 <= coverage(y, y - 1.0, y + 1.0) <= 1.0
