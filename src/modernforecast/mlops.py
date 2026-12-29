"""Cold-start SKU pooling, production MLOps retraining economics & shadow gating.

Pure-NumPy operational utilities for Volume II production forecasting systems.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from modernforecast.conformal import vovk_quantile
from modernforecast.metrics import diebold_mariano, fva, mae

__all__ = [
    "ColdStartForecast",
    "ColdStartPooler",
    "RetrainingEconomicsResult",
    "RetrainingPolicySimulator",
    "ShadowGateResult",
    "ShadowModeGate",
]


@dataclass(frozen=True)
class ColdStartForecast:
    """Cold-start trajectory with empirical-Bayes shrinkage and conformal bounds."""

    predictions: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    donor_weights: np.ndarray
    donor_indices: np.ndarray
    shrinkage_weight_own: float
    alpha: float


class ColdStartPooler:
    """Attribute-similarity k-NN & Empirical-Bayes donor pooler for new SKUs.

    Supports zero-history launches (``own_history=None``) and ramp-up SKUs with
    1--8 periods of actuals, smoothly shrinking the level scale toward emerging
    realizations via ``w_own = T_own / (T_own + prior_strength)`` while calibrating
    uncertainty from donor dispersion via exact Vovk order statistics.
    """

    def __init__(
        self,
        k_donors: int = 8,
        prior_strength: float = 4.0,
        temperature: float = 0.25,
        alpha: float = 0.10,
    ) -> None:
        if k_donors < 1:
            raise ValueError("k_donors must be >= 1.")
        self.k_donors = int(k_donors)
        self.prior_strength = float(prior_strength)
        self.temperature = max(float(temperature), 1e-4)
        self.alpha = float(alpha)
        self._attr_norm: np.ndarray | None = None
        self._donor_curves: np.ndarray | None = None

    def fit(self, donor_attributes: Any, donor_curves: Any) -> ColdStartPooler:
        A = np.asarray(donor_attributes, dtype=np.float64)
        C = np.asarray(donor_curves, dtype=np.float64)
        if A.ndim != 2 or C.ndim != 2 or A.shape[0] != C.shape[0]:
            raise ValueError("donor_attributes (N, D) and donor_curves (N, H) must align.")
        # Standardize & L2-normalize attribute rows for cosine similarity
        self._attr_mean = np.mean(A, axis=0)
        sd = np.std(A, axis=0)
        self._attr_std = np.where(sd > 1e-12, sd, 1.0)
        Z = (A - self._attr_mean) / self._attr_std
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        self._attr_norm = Z / np.maximum(norms, 1e-12)
        self._donor_curves = C.copy()
        return self

    def predict(
        self,
        new_attributes: Any,
        own_history: Any | None = None,
        h: int | None = None,
    ) -> ColdStartForecast:
        if self._attr_norm is None or self._donor_curves is None:
            raise RuntimeError("Call fit() before predict().")
        x = np.asarray(new_attributes, dtype=np.float64).ravel()
        z = (x - self._attr_mean) / self._attr_std
        z_norm = z / max(float(np.linalg.norm(z)), 1e-12)

        sims = self._attr_norm @ z_norm
        k = min(self.k_donors, sims.size)
        top_idx = np.argsort(sims)[::-1][:k]
        top_sims = sims[top_idx]
        logits = (top_sims - float(np.max(top_sims))) / self.temperature
        w = np.exp(logits)
        w = w / float(np.sum(w))

        curves = self._donor_curves[top_idx]  # (k, H_total)
        H_tot = curves.shape[1]
        prior_curve = w @ curves

        if own_history is not None and np.asarray(own_history).size > 0:
            y_own = np.asarray(own_history, dtype=np.float64).ravel()
            t0 = min(y_own.size, H_tot - 1)
            w_own = float(t0) / (float(t0) + self.prior_strength)
            prior_prefix = float(np.mean(prior_curve[:t0]))
            own_prefix = float(np.mean(y_own[:t0]))
            scale_ratio = own_prefix / max(abs(prior_prefix), 1e-6)
            blended_scale = (1.0 - w_own) * 1.0 + w_own * scale_ratio
            start = t0
        else:
            w_own = 0.0
            blended_scale = 1.0
            start = 0

        end = H_tot if h is None else min(H_tot, start + int(h))
        pred = prior_curve[start:end] * blended_scale

        # Conformal half-width from scaled donor curves around consensus prior
        donor_res = np.abs(curves[:, start:end] * blended_scale - pred[None, :])
        radii = np.array(
            [vovk_quantile(donor_res[:, j], alpha=self.alpha, allow_infinite=False)
             if donor_res.shape[0] >= int(np.ceil(1.0 / self.alpha)) - 1
             else float(np.max(donor_res[:, j]))
             for j in range(pred.size)],
            dtype=np.float64,
        )
        return ColdStartForecast(
            predictions=pred,
            lower=np.maximum(0.0, pred - radii),
            upper=pred + radii,
            donor_weights=w,
            donor_indices=top_idx,
            shrinkage_weight_own=w_own,
            alpha=self.alpha,
        )


@dataclass(frozen=True)
class RetrainingEconomicsResult:
    """Optimal retraining cadence balancing drift error cost vs compute/ops cost."""

    best_cadence: int
    min_total_cost: float
    always_retrain_cost: float
    never_retrain_cost: float
    savings_vs_always_pct: float
    cadence_grid: tuple[int, ...]
    total_costs: tuple[float, ...]


class RetrainingPolicySimulator:
    """Economic optimizer for production forecasting retraining schedules.

    Models total operational cost over ``horizon_periods`` as:
        C(K) = sum_{t=1}^T [error_cost(t; K)] + floor(T / K) * retrain_cost
    where forecast error degrades at rate ``drift_rate_per_period`` since the
    last retrain and resets upon retraining.
    """

    def __init__(
        self,
        base_error_cost: float = 1000.0,
        drift_rate_per_period: float = 0.015,
        retrain_cost: float = 400.0,
        horizon_periods: int = 52,
    ) -> None:
        self.base_error_cost = float(base_error_cost)
        self.drift_rate_per_period = float(drift_rate_per_period)
        self.retrain_cost = float(retrain_cost)
        self.horizon_periods = int(horizon_periods)

    def evaluate_cadence(self, cadence: int) -> float:
        K = max(1, int(cadence))
        total = 0.0
        for t in range(self.horizon_periods):
            age = t % K
            if t > 0 and age == 0:
                total += self.retrain_cost
            total += self.base_error_cost * (1.0 + self.drift_rate_per_period * age)
        return float(total)

    def optimize(self, candidate_cadences: tuple[int, ...] = (1, 2, 4, 8, 13, 26, 52)) -> RetrainingEconomicsResult:
        costs = tuple(self.evaluate_cadence(k) for k in candidate_cadences)
        best_idx = int(np.argmin(costs))
        always_cost = self.evaluate_cadence(1)
        never_cost = self.evaluate_cadence(self.horizon_periods + 1)
        savings = 100.0 * (always_cost - costs[best_idx]) / max(always_cost, 1e-12)
        return RetrainingEconomicsResult(
            best_cadence=int(candidate_cadences[best_idx]),
            min_total_cost=float(costs[best_idx]),
            always_retrain_cost=float(always_cost),
            never_retrain_cost=float(never_cost),
            savings_vs_always_pct=float(savings),
            cadence_grid=tuple(int(k) for k in candidate_cadences),
            total_costs=costs,
        )


@dataclass(frozen=True)
class ShadowGateResult:
    """Champion-vs-challenger shadow promotion decision and evidence ledger."""

    promote: bool
    fva_gain: float
    dm_stat: float
    dm_p_value: float
    challenger_coverage: float | None
    extrapolation_risk: bool
    reasons: tuple[str, ...]


class ShadowModeGate:
    """Automated shadow-mode promotion gate for production ML forecasters."""

    def __init__(
        self,
        min_fva: float = 0.01,
        max_dm_p: float = 0.05,
        target_coverage: float = 0.90,
        coverage_tol: float = 0.05,
        h: int = 1,
    ) -> None:
        self.min_fva = float(min_fva)
        self.max_dm_p = float(max_dm_p)
        self.target_coverage = float(target_coverage)
        self.coverage_tol = float(coverage_tol)
        self.h = int(h)

    def evaluate(
        self,
        y_true: Any,
        champ_pred: Any,
        chall_pred: Any,
        chall_lower: Any | None = None,
        chall_upper: Any | None = None,
        extrapolation_risk: bool = False,
    ) -> ShadowGateResult:
        yt = np.asarray(y_true, dtype=np.float64).ravel()
        yc = np.asarray(champ_pred, dtype=np.float64).ravel()
        yn = np.asarray(chall_pred, dtype=np.float64).ravel()

        fva_val = float(fva(mae(yt, yn), mae(yt, yc)))
        dm_res = diebold_mariano(yt, yn, yc, h=self.h, hln_correction=True)

        dm_stat = float(dm_res["dm_stat"] if isinstance(dm_res, dict) and "dm_stat" in dm_res else dm_res["statistic"] if isinstance(dm_res, dict) else dm_res.statistic)
        dm_pval = float(dm_res["p_value"] if isinstance(dm_res, dict) else dm_res.p_value)

        reasons: list[str] = []
        if fva_val < self.min_fva:
            reasons.append(f"FVA {fva_val:+.3f} < min_fva {self.min_fva:.3f}")
        if not (dm_stat < 0.0 and dm_pval <= self.max_dm_p):
            reasons.append(f"HLN DM not significant (stat={dm_stat:.2f}, p={dm_pval:.4f})")

        cov_val: float | None = None
        if chall_lower is not None and chall_upper is not None:
            lo = np.asarray(chall_lower, dtype=np.float64).ravel()
            hi = np.asarray(chall_upper, dtype=np.float64).ravel()
            cov_val = float(np.mean((yt >= lo) & (yt <= hi)))
            if cov_val < self.target_coverage - self.coverage_tol:
                reasons.append(
                    f"Coverage {cov_val:.3f} below floor {self.target_coverage - self.coverage_tol:.3f}"
                )
        if extrapolation_risk:
            reasons.append("Tree extrapolation cliff flag triggered on shadow batch")

        return ShadowGateResult(
            promote=(len(reasons) == 0),
            fva_gain=fva_val,
            dm_stat=dm_stat,
            dm_p_value=dm_pval,
            challenger_coverage=cov_val,
            extrapolation_risk=bool(extrapolation_risk),
            reasons=tuple(reasons),
        )
