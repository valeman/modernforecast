"""Smoke & mathematical-invariant tests for modernforecast."""

from __future__ import annotations

import numpy as np

import modernforecast as mf
from modernforecast.stats import AutoARIMA, AutoETS, AutoForecast, AutoTheta


def test_version_and_core_exports() -> None:
    assert mf.__version__ == "1.0.0"
    assert hasattr(mf, "stats")
    assert hasattr(mf, "metrics")
    assert hasattr(mf, "conformal")
    assert hasattr(mf, "forecastability")
    assert hasattr(mf, "hierarchical")
    assert hasattr(mf, "ml")
    assert hasattr(mf, "dl")
    assert hasattr(mf, "foundation")


def test_stats_conformal_non_crossing_and_causal() -> None:
    rng = np.random.default_rng(42)
    t = np.arange(120, dtype=float)
    y = 100.0 + 0.4 * t + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 2.0, size=len(t))

    models = [
        AutoForecast(season_length=12),
        AutoTheta(season_length=12),
        AutoARIMA(season_length=12),
        AutoETS(seasonal_period=12),
    ]
    for model in models:
        res = model.fit(y).forecast(h=12, level=[80, 95])
        assert res.predictions.shape == (12,)
        assert np.all(np.isfinite(res.predictions))
        assert res.intervals.shape == (12, 2, 2)
        lo80, hi80 = res.intervals[:, 0, 0], res.intervals[:, 1, 0]
        lo95, hi95 = res.intervals[:, 0, 1], res.intervals[:, 1, 1]
        assert np.all(lo95 <= lo80 + 1e-9)
        assert np.all(lo80 <= res.predictions + 1e-9)
        assert np.all(res.predictions <= hi80 + 1e-9)
        assert np.all(hi80 <= hi95 + 1e-9)
