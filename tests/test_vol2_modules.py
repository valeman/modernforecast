"""Comprehensive unit and mathematical invariant tests for Volume II modernforecast modules."""

from __future__ import annotations

import numpy as np

from modernforecast.beyond import (
    MiniRocketClassifier,
    dtw_distance,
    matrix_profile,
)
from modernforecast.causal import (
    DiDForecaster,
    DoubleMLElasticity,
    SyntheticControlForecaster,
)
from modernforecast.ml import MIMOForecaster, RidgeLagForecaster
from modernforecast.mlops import (
    ColdStartPooler,
    RetrainingPolicySimulator,
    ShadowModeGate,
)
from modernforecast.multivariate import (
    BayesianDLM,
    MarkovSwitchingAR,
    VARForecaster,
)


def test_mimo_vs_direct_and_conformal_nesting() -> None:
    rng = np.random.default_rng(42)
    t = np.arange(160, dtype=float)
    y = 50.0 + 0.3 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.5, t.size)
    mimo = MIMOForecaster(horizon=12, lags=(1, 2, 3, 12), rolling_windows=(6, 12)).fit(y)
    fc = mimo.forecast(h=12, level=(80, 95))
    assert fc.predictions.shape == (12,)
    assert fc.strategy == "mimo"
    assert np.all(fc.lower[95] <= fc.lower[80])
    assert np.all(fc.lower[80] <= fc.predictions)
    assert np.all(fc.predictions <= fc.upper[80])
    assert np.all(fc.upper[80] <= fc.upper[95])

    direct = RidgeLagForecaster(lags=(1, 2, 3, 12), strategy="direct", cal_horizon=12).fit(y)
    fc_d = direct.forecast(h=12, level=(80, 95))
    assert fc_d.predictions.shape == (12,)


def test_double_ml_deconfounds_price_elasticity() -> None:
    rng = np.random.default_rng(7)
    T = 360
    # Unobserved demand shock / seasonal confounder X drives BOTH price D (up in peak) & demand Y (up in peak)
    t = np.arange(T, dtype=float)
    seas = np.sin(2.0 * np.pi * t / 12.0)
    trend = 0.01 * t
    X = np.column_stack([seas, np.cos(2.0 * np.pi * t / 12.0), trend])
    # Endogenous pricing: firm raises price when seasonal demand is high
    log_price = 2.0 + 0.6 * seas + 0.15 * trend + rng.normal(0.0, 0.12, size=T)
    true_elasticity = -1.80
    log_qty = 5.0 + true_elasticity * log_price + 2.4 * seas + 0.3 * trend + rng.normal(0.0, 0.10, size=T)

    dml = DoubleMLElasticity(n_folds=5, ridge_alpha=1e-2, hac_lags=4).fit(log_qty, log_price, X)
    res = dml.result_
    assert res is not None
    assert abs(res.theta - true_elasticity) < 0.20
    assert res.ci_low <= true_elasticity <= res.ci_high
    # Naive OLS suffers severe upward endogeneity bias
    assert abs(res.naive_ols_theta - true_elasticity) > abs(res.theta - true_elasticity) + 0.3


def test_synthetic_control_and_did_lift() -> None:
    rng = np.random.default_rng(11)
    T_pre, T_post, J = 40, 12, 6
    T = T_pre + T_post
    donors = 100.0 + rng.normal(0.0, 5.0, size=(T, J)) + np.sin(np.arange(T)[:, None] * 2 * np.pi / 12) * 12.0
    true_w = np.array([0.45, 0.35, 0.20, 0.0, 0.0, 0.0])
    y_treated = donors @ true_w + rng.normal(0.0, 0.6, size=T)
    y_treated[T_pre:] += 15.0  # true +15 lift

    sc = SyntheticControlForecaster(l2_reg=1e-4, alpha=0.10)
    res = sc.estimate(y_treated[:T_pre], y_treated[T_pre:], donors[:T_pre], donors[T_pre:])
    assert abs(float(np.sum(res.weights)) - 1.0) < 1e-6
    assert np.all(res.weights >= -1e-9)
    assert abs(res.mean_lift - 15.0) < 2.0
    assert res.rmspe_ratio > 5.0

    did = DiDForecaster().estimate(y_treated[:T_pre], y_treated[T_pre:], donors[:T_pre, 0], donors[T_pre:, 0])
    assert did.parallel_trends_ok
    assert abs(did.att - 15.0) < 3.5


def test_cold_start_retraining_and_shadow_gate() -> None:
    rng = np.random.default_rng(21)
    attrs = rng.normal(0.0, 1.0, size=(24, 4))
    t = np.arange(16, dtype=float)
    base_shape = 20.0 + 5.0 * np.sin(2.0 * np.pi * t / 8.0)
    curves = np.array([base_shape * (1.0 + 0.3 * a[0]) + rng.normal(0.0, 0.8, 16) for a in attrs])

    pool = ColdStartPooler(k_donors=10, prior_strength=4.0, alpha=0.10).fit(attrs, curves)
    fc0 = pool.predict(np.array([1.2, 0.0, 0.0, 0.0]), own_history=None, h=8)
    assert fc0.predictions.shape == (8,) and fc0.shrinkage_weight_own == 0.0
    assert np.all(fc0.lower <= fc0.predictions) and np.all(fc0.predictions <= fc0.upper)

    fc4 = pool.predict(np.array([1.2, 0.0, 0.0, 0.0]), own_history=np.full(4, 40.0), h=8)
    assert abs(fc4.shrinkage_weight_own - 0.5) < 1e-9

    sim = RetrainingPolicySimulator(base_error_cost=1000.0, drift_rate_per_period=0.02, retrain_cost=300.0, horizon_periods=52)
    opt = sim.optimize()
    assert opt.best_cadence in (4, 8)
    assert opt.min_total_cost < opt.always_retrain_cost and opt.min_total_cost < opt.never_retrain_cost

    yt = rng.normal(100.0, 5.0, size=80)
    champ = yt + rng.normal(0.0, 3.0, size=80)
    chall = yt + rng.normal(0.0, 1.2, size=80)
    gate = ShadowModeGate(min_fva=0.05, max_dm_p=0.05, target_coverage=0.90)
    g_res = gate.evaluate(yt, champ, chall, chall - 2.5, chall + 2.5, extrapolation_risk=False)
    assert g_res.promote is True and g_res.fva_gain > 0.3


def test_multivariate_var_markov_and_dlm() -> None:
    rng = np.random.default_rng(99)
    T = 260
    Y = np.zeros((T, 2))
    for t in range(1, T):
        Y[t, 0] = 0.65 * Y[t - 1, 0] + rng.normal(0.0, 1.0)
        Y[t, 1] = 0.55 * Y[t - 1, 0] + 0.30 * Y[t - 1, 1] + rng.normal(0.0, 1.0)

    var = VARForecaster(p=1).fit(Y)
    assert var.is_stable_ and var.max_eigenvalue_ < 0.9
    assert var.forecast(6).shape == (6, 2)
    assert var.irf(8).shape == (9, 2, 2)
    fevd = var.fevd(8)
    assert np.allclose(np.sum(fevd, axis=2), 1.0, atol=1e-9)
    gc_01 = var.granger_causality(cause_idx=0, effect_idx=1)
    gc_10 = var.granger_causality(cause_idx=1, effect_idx=0)
    assert gc_01.granger_causes and not gc_10.granger_causes

    # 2-regime Markov switching series
    s = np.zeros(200, dtype=int)
    s[80:140] = 1
    y_ms = np.where(s == 0, 2.0 + rng.normal(0.0, 0.6, 200), -3.0 + rng.normal(0.0, 1.2, 200))
    ms = MarkovSwitchingAR(max_iter=40).fit(y_ms)
    assert ms.result_ is not None
    assert ms.result_.means[0] < -1.5 and ms.result_.means[1] > 1.0

    # Conjugate Bayesian DLM
    t_idx = np.arange(80, dtype=float)
    y_dlm = 10.0 + 0.5 * t_idx + rng.normal(0.0, 1.0, 80)
    dlm_res = BayesianDLM(delta_state=0.92, delta_obs=0.98).fit_forecast(y_dlm, h=8, level=95.0)
    assert dlm_res.predictions.shape == (8,)
    assert np.all(dlm_res.lower < dlm_res.predictions) and np.all(dlm_res.predictions < dlm_res.upper)


def test_beyond_minirocket_dtw_and_matrix_profile() -> None:
    rng = np.random.default_rng(5)
    t = np.linspace(0, 4 * np.pi, 48)
    X0 = np.sin(t)[None, :] + rng.normal(0.0, 0.25, size=(30, 48))
    X1 = np.cos(2.0 * t)[None, :] + rng.normal(0.0, 0.25, size=(30, 48))
    X = np.vstack([X0, X1])
    y = np.array([0] * 30 + [1] * 30)
    clf = MiniRocketClassifier(n_features=252, seed=42).fit(X[:40], y[:40])
    # Balanced split: first 20 of class 0, first 20 of class 1
    tr_idx = np.r_[0:20, 30:50]
    te_idx = np.r_[20:30, 50:60]
    clf = MiniRocketClassifier(n_features=252, seed=42).fit(X[tr_idx], y[tr_idx])
    acc = float(np.mean(clf.predict(X[te_idx]) == y[te_idx]))
    assert acc >= 0.95

    assert dtw_distance(np.sin(t), np.sin(t), window=4) == 0.0
    assert dtw_distance(np.sin(t), np.roll(np.sin(t), 1), window=4) < dtw_distance(np.sin(t), -np.sin(t), window=4)

    # Periodic signal with one injected discord anomaly around index 120
    t_mp = np.arange(200, dtype=float)
    sig = np.sin(2.0 * np.pi * t_mp / 20.0) + rng.normal(0.0, 0.05, 200)
    sig[120:132] += np.array([0.0, 2.5, -3.0, 3.5, -2.5, 2.0, -1.5, 1.0, 0.5, -0.5, 0.2, 0.0])
    mp = matrix_profile(sig, window=20)
    assert 100 <= mp.top_discord_idx <= 135
    assert mp.top_discord_distance > 3.0 * mp.motif_distance
