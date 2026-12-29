"""Multi-Input Multi-Output (MIMO) joint-horizon Ridge forecaster with conformal bands."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from modernforecast.conformal import vovk_quantile
from modernforecast.ml.features import TemporalFeatureBuilder, check_extrapolation_risk
from modernforecast.ml.forecasters import MLForecastOutput

__all__ = ["MIMOForecaster"]


class MIMOForecaster:
    """Joint multi-horizon MIMO Ridge forecaster preserving cross-horizon covariance.

    Unlike recursive rollout (which accumulates bias) or independent direct models
    (which ignore target covariance across horizons), MIMO solves one multi-output
    standardized ridge system ``(Z.T @ Z + alpha I) W = Z.T @ Y`` jointly for all
    ``h`` forecast steps and calibrates horizon-specific finite-sample Vovk bands.
    """

    def __init__(
        self,
        horizon: int = 12,
        lags: Sequence[int] = (1, 2, 3, 6, 12),
        rolling_windows: Sequence[int] = (6, 12),
        rolling_stats: Sequence[str] = ("mean", "std"),
        fourier_terms: Sequence[tuple[float, int]] = (),
        alpha: float = 1.0,
        cal_fraction: float = 0.30,
        allow_infinite: bool = False,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")
        self.horizon = int(horizon)
        self.alpha = float(alpha)
        self.cal_fraction = float(cal_fraction)
        self.allow_infinite = bool(allow_infinite)
        self.feature_builder = TemporalFeatureBuilder(
            lags=lags,
            rolling_windows=rolling_windows,
            rolling_stats=rolling_stats,
            fourier_terms=fourier_terms,
        )

    def _build_xy(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        min_h = self.feature_builder.min_history
        n = y.size
        max_o = n - self.horizon
        if max_o <= min_h + 2:
            raise ValueError("Series too short for MIMO horizon and lag structure.")
        origins = np.arange(min_h, max_o + 1, dtype=int)
        X = np.vstack([self.feature_builder.transform_origin(y[:o], t_index=int(o), horizon_step=1) for o in origins])
        Y = np.vstack([y[o : o + self.horizon] for o in origins])
        return X, Y

    @staticmethod
    def _fit_mo_ridge(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xm = np.mean(X, axis=0)
        ym = np.mean(Y, axis=0)
        Xc = X - xm
        xs = np.std(Xc, axis=0)
        xs = np.where(xs > 1e-12, xs, 1.0)
        Z = Xc / xs
        p = Z.shape[1]
        A = Z.T @ Z
        A[np.diag_indices(p)] += max(alpha, 1e-10)
        W = np.linalg.solve(A, Z.T @ (Y - ym))
        return xm, xs, ym, W

    def fit(self, y: Any) -> MIMOForecaster:
        ya = np.asarray(y, dtype=np.float64).ravel()
        self._y = ya.copy()
        X, Y = self._build_xy(ya)
        n_rows = X.shape[0]
        n_cal = max(5, round(n_rows * self.cal_fraction))
        n_tr = n_rows - n_cal
        if n_tr < 5:
            raise ValueError("Not enough MIMO training rows before calibration split.")

        xm, xs, ym, W = self._fit_mo_ridge(X[:n_tr], Y[:n_tr], self.alpha)
        pred_cal = ym + ((X[n_tr:] - xm) / xs) @ W
        self._cal_abs_res = np.abs(Y[n_tr:] - pred_cal)  # (n_cal, h)

        # Refit on full supervised MIMO matrix for final forecasting
        self._X_train = X
        self._xm, self._xs, self._ym, self._W = self._fit_mo_ridge(X, Y, self.alpha)
        return self

    def forecast(self, h: int | None = None, level: Sequence[float] | None = (80, 95)) -> MLForecastOutput:
        if not hasattr(self, "_W"):
            raise RuntimeError("Call fit() before forecast().")
        hh = self.horizon if h is None else int(h)
        if hh > self.horizon:
            raise ValueError(f"Requested h={hh} exceeds fitted MIMO horizon={self.horizon}.")
        x_next = self.feature_builder.transform_origin(self._y, t_index=int(self._y.size), horizon_step=1)[None, :]
        preds = (self._ym + ((x_next - self._xm) / self._xs) @ self._W).ravel()[:hh]
        extrap = check_extrapolation_risk(self._X_train, x_next, feature_names=self.feature_builder.get_feature_names())

        lower: dict[int | float, np.ndarray] = {}
        upper: dict[int | float, np.ndarray] = {}
        widths: dict[int | float, np.ndarray] = {}
        lvls = tuple(level) if level is not None else ()
        iv_list = []
        for lv in lvls:
            alpha = 1.0 - float(lv) / 100.0
            q_h = np.array(
                [vovk_quantile(self._cal_abs_res[:, j], alpha=alpha, allow_infinite=self.allow_infinite)
                 for j in range(hh)],
                dtype=np.float64,
            )
            key: int | float = int(lv) if float(lv).is_integer() else float(lv)
            lower[key] = preds - q_h
            upper[key] = preds + q_h
            widths[key] = 2.0 * q_h
            iv_list.append(np.column_stack([lower[key], upper[key]]))
        iv_arr = np.stack(iv_list, axis=2) if iv_list else None
        return MLForecastOutput(
            predictions=preds,
            intervals=iv_arr,
            levels=lvls,
            lower=lower,
            upper=upper,
            horizon_widths=widths,
            extrapolation_risk_flag=extrap.extrapolation_risk_flag,
            extrapolation_report=extrap,
            strategy="mimo",
            calibration_n=tuple(int(self._cal_abs_res.shape[0]) for _ in range(hh)),
        )
