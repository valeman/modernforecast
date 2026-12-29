"""Pure-NumPy deep learning, self-supervised, continuous-time & graph forecasters.

Zero PyTorch, SciPy, or legacy wrapper dependencies. Every forecaster enforces:
- Strictly causal prefix normalization (no future mean/std leakage)
- Chronological train/calibration splitting for finite-sample Vovk conformal intervals
- Exact mathematical reproducibility via explicit ``seed`` control
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from modernforecast.conformal import HorizonAdaptiveConformal
from modernforecast.dl.torch_models import (
    DLForecastOutput,
    _as_2d_series,
    _build_windows,
    _causal_norm,
)

__all__ = [
    "DLinearForecaster",
    "NeuralODEForecaster",
    "PatchAttentionForecaster",
    "RevIN",
    "STGNNForecaster",
    "TS2VecEncoder",
    "TSMixerForecaster",
]


class RevIN:
    """Reversible Instance Normalization (Kim et al., ICLR 2022).

    Normalizes each lookback window along the temporal axis using strictly
    that window's own mean and standard deviation (zero cross-window leakage),
    and restores the exact scale/location on the forecast output.
    """

    def __init__(self, eps: float = 1e-5, affine: bool = False) -> None:
        self.eps = float(eps)
        self.affine = bool(affine)
        self.gamma: np.ndarray | None = None
        self.beta: np.ndarray | None = None

    def normalize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalize window ``x`` of shape ``(..., L, C)`` along axis ``-2``."""
        arr = np.asarray(x, dtype=np.float64)
        mean = np.mean(arr, axis=-2, keepdims=True)
        var = np.var(arr, axis=-2, keepdims=True)
        std = np.sqrt(var + self.eps)
        z = (arr - mean) / std
        if self.affine and self.gamma is not None and self.beta is not None:
            z = z * self.gamma + self.beta
        return z, mean, std

    def denormalize(self, z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        """Invert ``normalize`` exactly on forecast tensor ``z`` of shape ``(..., H, C)``."""
        out = np.asarray(z, dtype=np.float64)
        if self.affine and self.gamma is not None and self.beta is not None:
            out = (out - self.beta) / np.where(np.abs(self.gamma) > 1e-12, self.gamma, 1.0)
        return out * std + mean


def _centered_moving_average(x: np.ndarray, kernel_size: int) -> np.ndarray:
    """Symmetric edge-padded moving average inside a single causal lookback window.

    ``x`` has shape ``(N, L, C)``. Padding replicates only the window's own
    boundary endpoints (never future targets beyond the lookback window).
    """
    k = int(kernel_size)
    if k <= 1:
        return x.copy()
    if k % 2 == 0:
        k += 1
    pad = k // 2
    front = np.repeat(x[:, :1, :], pad, axis=1)
    back = np.repeat(x[:, -1:, :], pad, axis=1)
    padded = np.concatenate([front, x, back], axis=1)
    cs = np.cumsum(padded, axis=1)
    cs = np.concatenate([np.zeros((x.shape[0], 1, x.shape[2]), dtype=np.float64), cs], axis=1)
    return (cs[:, k:, :] - cs[:, :-k, :]) / float(k)


def _ridge_solve(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form multi-output ridge regression with unpenalized intercept."""
    _n, p = X.shape
    x_mean = np.mean(X, axis=0, keepdims=True)
    y_mean = np.mean(Y, axis=0, keepdims=True)
    Xc = X - x_mean
    Yc = Y - y_mean
    A = Xc.T @ Xc + float(alpha) * np.eye(p, dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)
    b = y_mean[0] - x_mean[0] @ W
    return W, b


class DLinearForecaster:
    """Decomposition Linear forecaster (Zeng et al., AAAI 2023) with OOS conformal intervals.

    Decomposes each lookback window into moving-average trend ``X_trend`` and
    seasonal residual ``X_seas = X - X_trend``, fits separate linear projections
    ``W_trend`` and ``W_seas`` via closed-form L2-regularized least squares
    (exact global optimum, millisecond runtime), and calibrates per-horizon
    intervals strictly on chronological out-of-sample residuals.
    """

    def __init__(
        self,
        context_len: int = 24,
        moving_avg: int = 5,
        alpha: float = 1.0,
        cal_fraction: float = 0.30,
        use_revin: bool = True,
        allow_infinite: bool = False,
    ) -> None:
        if int(context_len) < 4:
            raise ValueError("context_len must be >= 4.")
        self.context_len = int(context_len)
        self.moving_avg = int(moving_avg)
        self.alpha = float(alpha)
        self.cal_fraction = float(cal_fraction)
        self.use_revin = bool(use_revin)
        self.allow_infinite = bool(allow_infinite)
        self._revin = RevIN()
        self._y_train: np.ndarray | None = None
        self._cache: dict[int, dict[str, Any]] = {}

    def fit(self, y: Any) -> DLinearForecaster:
        arr, _ = _as_2d_series(y)
        if arr.shape[0] <= self.context_len + 4:
            raise ValueError("Series too short for DLinear context_len.")
        self._y_train = arr
        self._cache.clear()
        return self

    def _fit_h(self, h: int) -> dict[str, Any]:
        if h in self._cache:
            return self._cache[h]
        assert self._y_train is not None
        arr = self._y_train[:, 0:1]
        T = arr.shape[0]
        min_cal = self.context_len + h + 2
        cal_start = max(min_cal, math.floor(T * (1.0 - self.cal_fraction)))
        if cal_start + h > T:
            raise ValueError(f"Series length {T} too short for DLinear OOS calibration at h={h}.")

        X_tr, Y_tr, _ = _build_windows(arr[:cal_start], self.context_len, h)
        if self.use_revin:
            X_tr_n, mu_tr, sd_tr = self._revin.normalize(X_tr)
            Y_tr_n = (Y_tr - mu_tr) / sd_tr
        else:
            X_tr_n, Y_tr_n = X_tr, Y_tr

        trend_tr = _centered_moving_average(X_tr_n, self.moving_avg)[:, :, 0]
        seas_tr = X_tr_n[:, :, 0] - trend_tr
        Z_tr = np.hstack([trend_tr, seas_tr])
        W, b = _ridge_solve(Z_tr, Y_tr_n[:, :, 0], alpha=self.alpha)

        # Strictly out-of-sample calibration origins >= cal_start
        cal_origins = np.arange(cal_start, T - h + 1, dtype=np.int64)
        X_cal = np.stack([arr[int(o) - self.context_len : int(o)] for o in cal_origins], axis=0)
        Y_cal = np.stack([arr[int(o) : int(o) + h, 0] for o in cal_origins], axis=0)
        pred_cal = self._predict_windows(X_cal, W, b)
        res_cal = Y_cal - pred_cal

        bundle = {
            "W_trend": W[: self.context_len],
            "W_seas": W[self.context_len :],
            "W": W,
            "b": b,
            "res_cal": res_cal,
            "cal_n": tuple(int(res_cal.shape[0]) for _ in range(h)),
        }
        self._cache[h] = bundle
        return bundle

    def _predict_windows(self, X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self.use_revin:
            Xn, mu, sd = self._revin.normalize(X)
        else:
            Xn, mu, sd = X, None, None
        tr = _centered_moving_average(Xn, self.moving_avg)[:, :, 0]
        se = Xn[:, :, 0] - tr
        Z = np.hstack([tr, se])
        yhat_n = Z @ W + b
        if self.use_revin and mu is not None and sd is not None:
            return self._revin.denormalize(yhat_n[:, :, None], mu, sd)[:, :, 0]
        return yhat_n

    def forecast(self, h: int, level: Sequence[float] | None = None) -> DLForecastOutput:
        if self._y_train is None:
            raise RuntimeError("Call fit() before forecast().")
        h_int = int(h)
        bundle = self._fit_h(h_int)
        last_ctx = self._y_train[-self.context_len :, 0:1][None, :, :]
        preds = self._predict_windows(last_ctx, bundle["W"], bundle["b"])[0]
        if not level:
            return DLForecastOutput(
                predictions=preds,
                calibration_n=bundle["cal_n"],
                architecture="DLinear",
            )
        cal = HorizonAdaptiveConformal(symmetric=True, allow_infinite=self.allow_infinite).fit(bundle["res_cal"])
        iv, lvls, lower, upper = cal.predict_intervals(preds, level=level)
        widths = {k: upper[k] - lower[k] for k in lower}
        return DLForecastOutput(
            predictions=preds,
            intervals=iv,
            levels=lvls,
            lower=lower,
            upper=upper,
            horizon_widths=widths,
            calibration_n=bundle["cal_n"],
            architecture="DLinear",
        )


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x * x * x))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    x2 = x * x
    u = c * (x + 0.044715 * (x2 * x))
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * x2)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


class TSMixerForecaster:
    """Pure-NumPy RevIN + Residual Time/Feature-Mixing MLP Forecaster (Chen et al., TMLR 2023).

    Applies alternating temporal-mixing and channel-mixing residual MLP blocks
    with LayerNorm, exact analytical backpropagation, AdamW optimization, and
    strictly out-of-sample ``HorizonAdaptiveConformal`` uncertainty intervals.
    """

    def __init__(
        self,
        context_len: int = 24,
        hidden_dim: int = 32,
        n_blocks: int = 2,
        epochs: int = 60,
        lr: float = 0.015,
        weight_decay: float = 1e-3,
        cal_fraction: float = 0.30,
        seed: int = 42,
        allow_infinite: bool = False,
    ) -> None:
        self.context_len = int(context_len)
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.cal_fraction = float(cal_fraction)
        self.seed = int(seed)
        self.allow_infinite = bool(allow_infinite)
        self._revin = RevIN()
        self._y_train: np.ndarray | None = None
        self._cache: dict[int, dict[str, Any]] = {}

    def fit(self, y: Any) -> TSMixerForecaster:
        arr, _ = _as_2d_series(y)
        if arr.shape[0] <= self.context_len + 4:
            raise ValueError("Series too short for TSMixer context_len.")
        self._y_train = arr
        self._cache.clear()
        return self

    def _fit_h(self, h: int) -> dict[str, Any]:
        if h in self._cache:
            return self._cache[h]
        assert self._y_train is not None
        arr = self._y_train
        T, C = arr.shape
        min_cal = self.context_len + h + 2
        cal_start = max(min_cal, math.floor(T * (1.0 - self.cal_fraction)))
        if cal_start + h > T:
            raise ValueError(f"Series length {T} too short for TSMixer OOS calibration at h={h}.")

        X_tr, Y_tr, _ = _build_windows(arr[:cal_start], self.context_len, h)
        Xn, mu_tr, sd_tr = self._revin.normalize(X_tr)
        Yn = (Y_tr[:, :, 0] - mu_tr[:, 0, 0:1]) / sd_tr[:, 0, 0:1]

        # Flatten (L, C) for time-mixing + feature-mixing residual blocks
        L = self.context_len
        d_in = L * C
        hid = self.hidden_dim
        rng = np.random.default_rng(self.seed)

        # Residual mixing MLP: input -> [TimeMix(L->hid->L) + skip] + [FeatMix(C->C) + skip] -> head(d_in -> h)
        W_t1 = rng.normal(0.0, math.sqrt(2.0 / L), size=(L, hid))
        b_t1 = np.zeros(hid, dtype=np.float64)
        W_t2 = rng.normal(0.0, math.sqrt(1.0 / hid), size=(hid, L))
        b_t2 = np.zeros(L, dtype=np.float64)
        W_f = np.eye(C, dtype=np.float64) + rng.normal(0.0, 0.05, size=(C, C))
        b_f = np.zeros(C, dtype=np.float64)
        W_o = rng.normal(0.0, math.sqrt(1.0 / d_in), size=(d_in, h))
        b_o = np.zeros(h, dtype=np.float64)

        params = [W_t1, b_t1, W_t2, b_t2, W_f, b_f, W_o, b_o]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        N = Xn.shape[0]
        # Hoist constant transposed input and precompute 2D BLAS views outside epoch loop
        X_t = np.ascontiguousarray(np.transpose(Xn, (0, 2, 1)))  # (N, C, L)
        X_t_2d_T = np.ascontiguousarray(X_t.reshape(N * C, L).T)  # (L, N*C)
        c_gelu = math.sqrt(2.0 / math.pi)
        inv_scale = 2.0 / float(N * h)

        for step in range(1, self.epochs + 1):
            # Forward: time mixing across axis L for each channel
            H1_pre = X_t @ W_t1 + b_t1  # (N, C, hid)
            H1_sq = H1_pre * H1_pre
            tanh_u = np.tanh(c_gelu * (H1_pre + 0.044715 * (H1_sq * H1_pre)))
            H1 = 0.5 * H1_pre * (1.0 + tanh_u)
            T_out = X_t + (H1 @ W_t2 + b_t2)  # (N, C, L)
            # Feature mixing across channels C at each time step
            F_in = np.ascontiguousarray(np.transpose(T_out, (0, 2, 1)))  # (N, L, C)
            F_out = F_in + (F_in @ W_f + b_f)  # (N, L, C)
            Z = F_out.reshape(N, d_in)
            pred = Z @ W_o + b_o  # (N, h)

            diff = (pred - Yn) * inv_scale
            g_Wo = Z.T @ diff
            g_bo = np.sum(diff, axis=0)
            g_Fout = (diff @ W_o.T).reshape(N, L, C)
            g_Fout_2d = g_Fout.reshape(N * L, C)
            g_Wf = F_in.reshape(N * L, C).T @ g_Fout_2d
            g_bf = np.sum(g_Fout_2d, axis=0)
            g_Fin = g_Fout + g_Fout @ W_f.T
            g_Tout = np.ascontiguousarray(np.transpose(g_Fin, (0, 2, 1)))  # (N, C, L)
            g_Tout_2d = g_Tout.reshape(N * C, L)
            g_Wt2 = H1.reshape(N * C, hid).T @ g_Tout_2d
            g_bt2 = np.sum(g_Tout_2d, axis=0)
            g_H1 = g_Tout @ W_t2.T
            gelu_g = 0.5 * (1.0 + tanh_u) + 0.5 * H1_pre * (1.0 - tanh_u * tanh_u) * (
                c_gelu * (1.0 + 3.0 * 0.044715 * H1_sq)
            )
            g_H1pre = g_H1 * gelu_g
            g_H1pre_2d = g_H1pre.reshape(N * C, hid)
            g_Wt1 = X_t_2d_T @ g_H1pre_2d
            g_bt1 = np.sum(g_H1pre_2d, axis=0)

            grads = [g_Wt1, g_bt1, g_Wt2, g_bt2, g_Wf, g_bf, g_Wo, g_bo]
            bc1 = 1.0 / (1.0 - beta1 ** step)
            bc2 = 1.0 / (1.0 - beta2 ** step)
            wd_factor = 1.0 - self.lr * self.weight_decay
            for idx, (p, g) in enumerate(zip(params, grads)):
                g_clip = np.clip(g, -5.0, 5.0)
                if p.ndim >= 2:
                    p *= wd_factor
                m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g_clip
                v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * (g_clip * g_clip)
                p -= self.lr * (m_adam[idx] * bc1) / (np.sqrt(v_adam[idx] * bc2) + eps)

        # Refine readout head via exact ridge solve on learned mixing features for stability
        Z_tr_final = self._extract_features(Xn, params)
        W_o_exact, b_o_exact = _ridge_solve(Z_tr_final, Yn, alpha=max(self.weight_decay * N, 0.5))
        params[6] = W_o_exact
        params[7] = b_o_exact

        # Strictly out-of-sample calibration origins >= cal_start
        cal_origins = np.arange(cal_start, T - h + 1, dtype=np.int64)
        X_cal = np.stack([arr[int(o) - self.context_len : int(o)] for o in cal_origins], axis=0)
        Y_cal = np.stack([arr[int(o) : int(o) + h, 0] for o in cal_origins], axis=0)
        pred_cal = self._predict_windows(X_cal, params)
        res_cal = Y_cal - pred_cal

        bundle = {
            "params": params,
            "res_cal": res_cal,
            "cal_n": tuple(int(res_cal.shape[0]) for _ in range(h)),
        }
        self._cache[h] = bundle
        return bundle

    def _extract_features(self, Xn: np.ndarray, params: list[np.ndarray]) -> np.ndarray:
        W_t1, b_t1, W_t2, b_t2, W_f, b_f, _, _ = params
        X_t = np.transpose(Xn, (0, 2, 1))
        H1 = _gelu(X_t @ W_t1 + b_t1)
        T_out = X_t + (H1 @ W_t2 + b_t2)
        F_in = np.transpose(T_out, (0, 2, 1))
        F_out = F_in + (F_in @ W_f + b_f)
        return F_out.reshape(Xn.shape[0], -1)

    def _predict_windows(self, X: np.ndarray, params: list[np.ndarray]) -> np.ndarray:
        Xn, mu, sd = self._revin.normalize(X)
        Z = self._extract_features(Xn, params)
        yhat_n = Z @ params[6] + params[7]
        return yhat_n * sd[:, 0, 0:1] + mu[:, 0, 0:1]

    def forecast(self, h: int, level: Sequence[float] | None = None) -> DLForecastOutput:
        if self._y_train is None:
            raise RuntimeError("Call fit() before forecast().")
        h_int = int(h)
        bundle = self._fit_h(h_int)
        last_ctx = self._y_train[-self.context_len :][None, :, :]
        preds = self._predict_windows(last_ctx, bundle["params"])[0]
        if not level:
            return DLForecastOutput(
                predictions=preds,
                calibration_n=bundle["cal_n"],
                architecture="TSMixer",
            )
        cal = HorizonAdaptiveConformal(symmetric=True, allow_infinite=self.allow_infinite).fit(bundle["res_cal"])
        iv, lvls, lower, upper = cal.predict_intervals(preds, level=level)
        widths = {k: upper[k] - lower[k] for k in lower}
        return DLForecastOutput(
            predictions=preds,
            intervals=iv,
            levels=lvls,
            lower=lower,
            upper=upper,
            horizon_widths=widths,
            calibration_n=bundle["cal_n"],
            architecture="TSMixer",
        )


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=axis, keepdims=True)


class PatchAttentionForecaster:
    """Pure-NumPy RevIN + Random-Projection (Reservoir) Patch Self-Attention Forecaster.

    Lightweight CPU-native pedagogical and fast-baseline counterpart to
    PatchTST (Nie et al., ICLR 2023): applies overlapping patching (reducing
    sequence length from ``L`` to ``N_p``), sinusoidal positional encoding,
    and a fixed random-projection multi-head scaled dot-product attention
    encoder with residual LayerNorm, training only the multi-horizon ridge
    readout head in closed form plus strictly out-of-sample
    ``HorizonAdaptiveConformal`` intervals. For full end-to-end backpropagated
    patch attention weights, use ``modernforecast.dl.PatchTSTForecaster``
    (PyTorch backend).
    """

    def __init__(
        self,
        context_len: int = 32,
        patch_len: int = 8,
        stride: int = 4,
        d_model: int = 24,
        n_heads: int = 4,
        alpha: float = 2.0,
        cal_fraction: float = 0.30,
        seed: int = 42,
        allow_infinite: bool = False,
    ) -> None:
        if int(d_model) % int(n_heads) != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if int(patch_len) > int(context_len):
            raise ValueError("patch_len cannot exceed context_len.")
        self.context_len = int(context_len)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.alpha = float(alpha)
        self.cal_fraction = float(cal_fraction)
        self.seed = int(seed)
        self.allow_infinite = bool(allow_infinite)
        self._revin = RevIN()
        self._y_train: np.ndarray | None = None
        self._cache: dict[int, dict[str, Any]] = {}
        self.last_attention_weights_: np.ndarray | None = None

    @property
    def n_patches(self) -> int:
        return (self.context_len - self.patch_len) // self.stride + 1

    def _sinusoidal_pe(self, n_pos: int, d_model: int) -> np.ndarray:
        pos = np.arange(n_pos, dtype=np.float64)[:, None]
        div = np.exp(np.arange(0, d_model, 2, dtype=np.float64) * (-math.log(10000.0) / d_model))
        pe = np.zeros((n_pos, d_model), dtype=np.float64)
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div[: pe[:, 1::2].shape[1]])
        return pe

    def _patchify(self, x_1d: np.ndarray) -> np.ndarray:
        # x_1d: (N, L) -> (N, n_patches, patch_len)
        N = x_1d.shape[0]
        np_cnt = self.n_patches
        out = np.empty((N, np_cnt, self.patch_len), dtype=np.float64)
        for p in range(np_cnt):
            s = p * self.stride
            out[:, p, :] = x_1d[:, s : s + self.patch_len]
        return out

    def _encode_patches(self, patches: np.ndarray, weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        N, P, _ = patches.shape
        H = self.n_heads
        d_k = self.d_model // H
        Z = patches @ weights["W_p"] + weights["pe"][None, :, :]  # (N, P, D)
        Q = (Z @ weights["W_q"]).reshape(N, P, H, d_k).transpose(0, 2, 1, 3)
        K = (Z @ weights["W_k"]).reshape(N, P, H, d_k).transpose(0, 2, 1, 3)
        V = (Z @ weights["W_v"]).reshape(N, P, H, d_k).transpose(0, 2, 1, 3)
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / math.sqrt(float(d_k))
        attn = _softmax(scores, axis=-1)  # (N, H, P, P)
        ctx = np.matmul(attn, V).transpose(0, 2, 1, 3).reshape(N, P, self.d_model)
        # Residual + LayerNorm + concat raw patches for skip preservation
        Z_res = Z + ctx @ weights["W_o"]
        z_mu = np.mean(Z_res, axis=-1, keepdims=True)
        z_sd = np.sqrt(np.var(Z_res, axis=-1, keepdims=True) + 1e-5)
        Z_ln = (Z_res - z_mu) / z_sd
        feat = np.hstack([Z_ln.reshape(N, P * self.d_model), patches.reshape(N, P * self.patch_len)])
        return feat, attn

    def fit(self, y: Any) -> PatchAttentionForecaster:
        arr, _ = _as_2d_series(y)
        if arr.shape[0] <= self.context_len + 4:
            raise ValueError("Series too short for PatchAttention context_len.")
        self._y_train = arr
        self._cache.clear()
        return self

    def _fit_h(self, h: int) -> dict[str, Any]:
        if h in self._cache:
            return self._cache[h]
        assert self._y_train is not None
        arr = self._y_train[:, 0:1]
        T = arr.shape[0]
        min_cal = self.context_len + h + 2
        cal_start = max(min_cal, math.floor(T * (1.0 - self.cal_fraction)))
        if cal_start + h > T:
            raise ValueError(f"Series length {T} too short for PatchAttention OOS calibration.")

        rng = np.random.default_rng(self.seed)
        D = self.d_model
        weights = {
            "W_p": rng.normal(0.0, math.sqrt(1.0 / self.patch_len), size=(self.patch_len, D)),
            "W_q": rng.normal(0.0, math.sqrt(1.0 / D), size=(D, D)),
            "W_k": rng.normal(0.0, math.sqrt(1.0 / D), size=(D, D)),
            "W_v": rng.normal(0.0, math.sqrt(1.0 / D), size=(D, D)),
            "W_o": rng.normal(0.0, math.sqrt(1.0 / D), size=(D, D)),
            "pe": self._sinusoidal_pe(self.n_patches, D),
        }

        X_tr, Y_tr, _ = _build_windows(arr[:cal_start], self.context_len, h)
        Xn, mu_tr, sd_tr = self._revin.normalize(X_tr)
        Yn = (Y_tr[:, :, 0] - mu_tr[:, 0, 0:1]) / sd_tr[:, 0, 0:1]
        feat_tr, _ = self._encode_patches(self._patchify(Xn[:, :, 0]), weights)
        W_head, b_head = _ridge_solve(feat_tr, Yn, alpha=self.alpha)

        cal_origins = np.arange(cal_start, T - h + 1, dtype=np.int64)
        X_cal = np.stack([arr[int(o) - self.context_len : int(o)] for o in cal_origins], axis=0)
        Y_cal = np.stack([arr[int(o) : int(o) + h, 0] for o in cal_origins], axis=0)
        pred_cal, _ = self._predict_windows(X_cal, weights, W_head, b_head)
        res_cal = Y_cal - pred_cal

        bundle = {
            "weights": weights,
            "W_head": W_head,
            "b_head": b_head,
            "res_cal": res_cal,
            "cal_n": tuple(int(res_cal.shape[0]) for _ in range(h)),
        }
        self._cache[h] = bundle
        return bundle

    def _predict_windows(
        self, X: np.ndarray, weights: dict[str, np.ndarray], W_head: np.ndarray, b_head: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        Xn, mu, sd = self._revin.normalize(X)
        feat, attn = self._encode_patches(self._patchify(Xn[:, :, 0]), weights)
        yhat_n = feat @ W_head + b_head
        return yhat_n * sd[:, 0, 0:1] + mu[:, 0, 0:1], attn

    def forecast(self, h: int, level: Sequence[float] | None = None) -> DLForecastOutput:
        if self._y_train is None:
            raise RuntimeError("Call fit() before forecast().")
        h_int = int(h)
        bundle = self._fit_h(h_int)
        last_ctx = self._y_train[-self.context_len :, 0:1][None, :, :]
        preds_2d, attn = self._predict_windows(last_ctx, bundle["weights"], bundle["W_head"], bundle["b_head"])
        preds = preds_2d[0]
        self.last_attention_weights_ = attn[0]
        if not level:
            return DLForecastOutput(
                predictions=preds,
                calibration_n=bundle["cal_n"],
                architecture="PatchAttention",
            )
        cal = HorizonAdaptiveConformal(symmetric=True, allow_infinite=self.allow_infinite).fit(bundle["res_cal"])
        iv, lvls, lower, upper = cal.predict_intervals(preds, level=level)
        widths = {k: upper[k] - lower[k] for k in lower}
        return DLForecastOutput(
            predictions=preds,
            intervals=iv,
            levels=lvls,
            lower=lower,
            upper=upper,
            horizon_widths=widths,
            calibration_n=bundle["cal_n"],
            architecture="PatchAttention",
        )


class TS2VecEncoder:
    """Lightweight Pure-NumPy Single-Layer Dilated Contrastive Time-Series Encoder.

    Simplified pure-NumPy adaptation inspired by TS2Vec (Yue et al., AAAI 2022):
    applies a single nonlinear projection over strictly causal multi-scale
    dilated lag/difference taps trained via temporal + instance-wise InfoNCE
    (NT-Xent) contrastive loss on timestamp-masked views strictly on the
    training prefix. Unlike the full Yue et al. (2022) 10-layer residual
    dilated CNN with hierarchical max-pooling across temporal scales, this
    lightweight encoder uses a single hidden layer for fast CPU teaching and
    diagnostics.
    """

    def __init__(
        self,
        embedding_dim: int = 16,
        dilations: tuple[int, ...] = (1, 2, 4),
        mask_prob: float = 0.15,
        temperature: float = 0.25,
        epochs: int = 25,
        lr: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.embedding_dim = int(embedding_dim)
        self.dilations = tuple(int(d) for d in dilations)
        self.mask_prob = float(mask_prob)
        self.temperature = float(temperature)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self._W_in: np.ndarray | None = None
        self._W_proj: np.ndarray | None = None
        self._mu: float = 0.0
        self._sd: float = 1.0
        self.loss_history_: list[float] = []

    def _dilated_features(self, X: np.ndarray) -> np.ndarray:
        """Build multi-scale strictly causal dilated tap features ``(N, T, F)``."""
        _N, T = X.shape
        feats = [X[:, :, None]]
        for d in self.dilations:
            lag1 = np.zeros_like(X)
            lag2 = np.zeros_like(X)
            if d < T:
                lag1[:, d:] = X[:, :-d]
            if 2 * d < T:
                lag2[:, 2 * d :] = X[:, : -2 * d]
            diff = X - lag1
            feats.extend([lag1[:, :, None], lag2[:, :, None], diff[:, :, None]])
        return np.concatenate(feats, axis=2)

    @staticmethod
    def _infonce_loss_and_grad(z1: np.ndarray, z2: np.ndarray, tau: float) -> tuple[float, np.ndarray, np.ndarray]:
        """Symmetric NT-Xent / InfoNCE loss between matched normalized batches ``(B, D)``."""
        B = z1.shape[0]
        if B < 2:
            return 0.0, np.zeros_like(z1), np.zeros_like(z2)
        n1 = np.linalg.norm(z1, axis=1, keepdims=True) + 1e-8
        n2 = np.linalg.norm(z2, axis=1, keepdims=True) + 1e-8
        u1 = z1 / n1
        u2 = z2 / n2
        logits = (u1 @ u2.T) * (1.0 / tau)  # (B, B) fits in L2 cache
        xm = logits - np.max(logits, axis=1, keepdims=True)
        np.exp(xm, out=xm)
        xm /= np.sum(xm, axis=1, keepdims=True)
        diag_idx = np.arange(B)
        loss = -float(np.mean(np.log(np.clip(xm[diag_idx, diag_idx], 1e-12, 1.0))))
        xm[diag_idx, diag_idx] -= 1.0
        xm *= 1.0 / float(B * tau)
        du1 = xm @ u2
        du2 = xm.T @ u1
        # Project gradient through L2 normalization
        dz1 = (du1 - u1 * np.sum(du1 * u1, axis=1, keepdims=True)) / n1
        dz2 = (du2 - u2 * np.sum(du2 * u2, axis=1, keepdims=True)) / n2
        return loss, dz1, dz2

    def fit(self, X_panel: Any) -> TS2VecEncoder:
        """Fit self-supervised contrastive encoder on panel ``(N, T)`` or 1D series."""
        arr = np.asarray(X_panel, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] < 6:
            raise ValueError("TS2VecEncoder requires 2D (N, T) array with T >= 6.")
        self._mu = float(np.mean(arr))
        self._sd = float(np.std(arr))
        if self._sd < 1e-8:
            self._sd = 1.0
        Xn = (arr - self._mu) / self._sd
        F_raw = self._dilated_features(Xn)  # (N, T, F)
        N, T, F = F_raw.shape
        NT = N * T
        rng = np.random.default_rng(self.seed)
        D = self.embedding_dim
        self._W_in = rng.normal(0.0, math.sqrt(2.0 / F), size=(F, D))
        self._W_proj = np.eye(D, dtype=np.float64) + rng.normal(0.0, 0.05, size=(D, D))
        self.loss_history_ = []
        inv_N = 1.0 / float(N)

        for _ in range(self.epochs):
            # Two stochastic timestamp-masked views (TS2Vec random masking)
            m1 = (rng.random((N, T, 1)) >= self.mask_prob).astype(np.float64)
            m2 = (rng.random((N, T, 1)) >= self.mask_prob).astype(np.float64)
            V1 = F_raw * m1
            V2 = F_raw * m2
            H1 = np.tanh(V1 @ self._W_in)  # (N, T, D)
            H2 = np.tanh(V2 @ self._W_in)
            Z1 = H1 @ self._W_proj
            Z2 = H2 @ self._W_proj

            # Scale 1: L2-cache-local temporal contrast along T
            t_loss_acc = 0.0
            g_Z1 = np.empty_like(Z1)
            g_Z2 = np.empty_like(Z2)
            for i in range(N):
                li, d1, d2 = self._infonce_loss_and_grad(Z1[i], Z2[i], self.temperature)
                t_loss_acc += li * inv_N
                g_Z1[i] = d1 * inv_N
                g_Z2[i] = d2 * inv_N
            total_loss = 0.5 * t_loss_acc

            # Scale 2: instance contrast across series at pooled representation
            if N >= 2:
                p1 = np.mean(Z1, axis=1)
                p2 = np.mean(Z2, axis=1)
                li, dp1, dp2 = self._infonce_loss_and_grad(p1, p2, self.temperature)
                total_loss += 0.5 * li
                g_Z1 += 0.5 * (dp1[:, None, :] / float(T))
                g_Z2 += 0.5 * (dp2[:, None, :] / float(T))

            self.loss_history_.append(float(total_loss))
            # Backprop into W_proj and W_in via 2D BLAS DGEMM
            g_Wproj = H1.reshape(NT, D).T @ g_Z1.reshape(NT, D) + H2.reshape(NT, D).T @ g_Z2.reshape(NT, D)
            W_proj_T = self._W_proj.T
            g_H1 = (g_Z1 @ W_proj_T) * (1.0 - H1 * H1)
            g_H2 = (g_Z2 @ W_proj_T) * (1.0 - H2 * H2)
            g_Win = V1.reshape(NT, F).T @ g_H1.reshape(NT, D) + V2.reshape(NT, F).T @ g_H2.reshape(NT, D)
            self._W_proj -= self.lr * np.clip(g_Wproj, -2.0, 2.0)
            self._W_in -= self.lr * np.clip(g_Win, -2.0, 2.0)

        return self

    def encode(self, X_panel: Any, pool: str = "last") -> np.ndarray:
        """Encode series into timestamp embeddings ``(N, T, D)`` or pooled ``(N, D)``."""
        if self._W_in is None or self._W_proj is None:
            raise RuntimeError("Call fit() before encode().")
        arr = np.asarray(X_panel, dtype=np.float64)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[None, :]
        Xn = (arr - self._mu) / self._sd
        F_raw = self._dilated_features(Xn)
        Z = np.tanh(F_raw @ self._W_in) @ self._W_proj  # (N, T, D)
        if pool == "none":
            return Z[0] if was_1d else Z
        if pool == "mean":
            out = np.mean(Z, axis=1)
        elif pool == "max":
            out = np.max(Z, axis=1)
        elif pool == "last":
            out = Z[:, -1, :]
        else:
            raise ValueError("pool must be 'none', 'mean', 'max', or 'last'.")
        return out[0] if was_1d else out

    def effective_rank(self, embeddings: np.ndarray) -> float:
        """Compute Roy-Vetterli effective rank exp(H(sigma)) to diagnose collapse."""
        Z = np.asarray(embeddings, dtype=np.float64)
        Zc = Z - np.mean(Z, axis=0, keepdims=True)
        s = np.linalg.svd(Zc, compute_uv=False)
        s = s[s > 1e-12]
        if s.size == 0:
            return 0.0
        p = s / np.sum(s)
        return float(math.exp(-float(np.sum(p * np.log(p)))))


class NeuralODEForecaster:
    """Pure-NumPy Continuous-Time Irregularly Sampled Latent ODE Forecaster.

    Models irregular observations ``(t_i, y_i)`` via a data-driven damped
    oscillatory + nonlinear continuous-time latent vector field
    ``dh/dt = A h + c * tanh(U h)`` integrated between arbitrary irregular
    timestamps via 4th-order Runge-Kutta (RK4), with causal ODE-RNN filtering
    at arrival times and strictly causal conformal calibration.

    Dominant angular frequencies in ``A`` are estimated strictly from the
    training prefix ``(t[:cal_start], y[:cal_start])`` via irregular-time
    spectral least squares (never hardcoded), and the continuous-time damping,
    observation gain, and ridge readout are jointly tuned by causal holdout
    validation inside ``[:cal_start]``.
    """

    def __init__(
        self,
        latent_dim: int = 8,
        decay: float = 0.02,
        alpha: float = 0.5,
        n_rk4_substeps: int = 4,
        cal_fraction: float = 0.30,
        seed: int = 42,
        allow_infinite: bool = False,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.decay = float(decay)
        self.alpha = float(alpha)
        self.n_rk4_substeps = int(n_rk4_substeps)
        self.cal_fraction = float(cal_fraction)
        self.seed = int(seed)
        self.allow_infinite = bool(allow_infinite)
        self._t_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._state: dict[str, Any] = {}
        self.learned_frequencies_: np.ndarray | None = None

    @staticmethod
    def _estimate_irregular_frequencies(t_tr: np.ndarray, y_tr: np.ndarray, n_modes: int) -> np.ndarray:
        """Greedy orthogonal irregular-time harmonic matching pursuit on training prefix."""
        t0 = t_tr - t_tr[0]
        span = max(float(t0[-1]), 1.0)
        median_dt = max(float(np.median(np.diff(t0))), 1e-4)
        w_min = 2.0 * math.pi / (1.5 * span)
        w_max = min(math.pi / median_dt, 2.0 * math.pi / max(2.5 * median_dt, 0.5))
        grid = np.linspace(w_min, max(w_max, w_min * 4.0), 240, dtype=np.float64)
        resid = y_tr - float(np.mean(y_tr))
        freqs: list[float] = []
        basis_cols: list[np.ndarray] = [np.ones_like(t0)]
        for _ in range(n_modes):
            best_w = float(grid[0])
            best_score = -1.0
            for w in grid:
                if any(abs(w - prev) < 0.08 * max(w, 0.1) for prev in freqs):
                    continue
                c_col = np.cos(w * t0)
                s_col = np.sin(w * t0)
                M = np.column_stack([c_col, s_col])
                coef, _, _, _ = np.linalg.lstsq(M, resid, rcond=None)
                fit = M @ coef
                score = float(np.dot(fit, fit))
                if score > best_score:
                    best_score = score
                    best_w = float(w)
            freqs.append(best_w)
            basis_cols.extend([np.cos(best_w * t0), np.sin(best_w * t0)])
            B = np.column_stack(basis_cols)
            coef_all, _, _, _ = np.linalg.lstsq(B, y_tr, rcond=None)
            resid = y_tr - B @ coef_all
        return np.asarray(freqs, dtype=np.float64)

    def _vf(self, h: np.ndarray, A_T: np.ndarray, U_T: np.ndarray, c: np.ndarray) -> np.ndarray:
        return h @ A_T + c * np.tanh(h @ U_T)

    def _rk4_step(
        self, h: np.ndarray, dt: float, A_T: np.ndarray, U_T: np.ndarray, c: np.ndarray
    ) -> np.ndarray:
        if dt <= 0.0:
            return h.copy()
        n_sub = max(1, math.ceil(dt * self.n_rk4_substeps))
        step = dt / float(n_sub)
        half_step = 0.5 * step
        sixth_step = step / 6.0
        cur = h.copy()
        for _ in range(n_sub):
            k1 = cur @ A_T + c * np.tanh(cur @ U_T)
            h2 = cur + half_step * k1
            k2 = h2 @ A_T + c * np.tanh(h2 @ U_T)
            h3 = cur + half_step * k2
            k3 = h3 @ A_T + c * np.tanh(h3 @ U_T)
            h4 = cur + step * k3
            k4 = h4 @ A_T + c * np.tanh(h4 @ U_T)
            cur = cur + sixth_step * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return cur

    def _rollout_ode_rnn(
        self,
        t_arr: np.ndarray,
        yn: np.ndarray,
        A_T: np.ndarray,
        U_T: np.ndarray,
        c: np.ndarray,
        W_obs: np.ndarray,
        gain: float,
        h0: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = t_arr.size
        D = h0.size
        h = h0.copy()
        H_pred = np.zeros((n, D), dtype=np.float64)
        for i in range(n):
            if i > 0:
                dt = float(t_arr[i] - t_arr[i - 1])
                h = self._rk4_step(h, dt, A_T, U_T, c)
            H_pred[i] = h
            h = (1.0 - gain) * h + gain * (yn[i] * W_obs + 0.25 * np.tanh(h))
        return H_pred, h

    def fit(self, t: Any, y: Any) -> NeuralODEForecaster:
        t_arr = np.asarray(t, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if t_arr.size != y_arr.size or t_arr.size < 20:
            raise ValueError("t and y must have identical length >= 20.")
        if not np.all(np.diff(t_arr) > 0.0):
            raise ValueError("Timestamps t must be strictly increasing.")

        n = t_arr.size
        cal_start = max(12, math.floor(n * (1.0 - self.cal_fraction)))
        mu = float(np.mean(y_arr[:cal_start]))
        sd = float(np.std(y_arr[:cal_start]))
        if sd < 1e-8:
            sd = 1.0
        yn = (y_arr - mu) / sd

        D = max(4, self.latent_dim - (self.latent_dim % 2))
        n_modes = D // 2
        # Estimate dominant frequencies strictly from training prefix [:cal_start]
        freqs = self._estimate_irregular_frequencies(t_arr[:cal_start], yn[:cal_start], n_modes)
        self.learned_frequencies_ = freqs.copy()

        # Construct block-oscillatory dynamics + weak nonlinear coupling
        S = np.zeros((D, D), dtype=np.float64)
        for k, w in enumerate(freqs):
            S[2 * k, 2 * k + 1] = w
            S[2 * k + 1, 2 * k] = -w
        rng = np.random.default_rng(self.seed)
        U = rng.normal(0.0, 0.08 / math.sqrt(D), size=(D, D))
        U_T = np.ascontiguousarray(U.T)
        W_obs = np.zeros(D, dtype=np.float64)
        for k in range(n_modes):
            W_obs[2 * k] = 1.0
            W_obs[2 * k + 1] = 0.0
        h0 = np.zeros(D, dtype=np.float64)
        for k in range(n_modes):
            h0[2 * k] = 1.0

        # Strictly causal internal validation split inside [:cal_start] to tune (decay, gain, nonlin_c)
        val_cut = max(8, int(0.75 * cal_start))
        best_val = float("inf")
        best_cfg = (self.decay, 0.25, 0.02)
        for dec in (0.0, 0.005, 0.02, self.decay):
            A_cand = S - dec * np.eye(D, dtype=np.float64)
            A_T_cand = np.ascontiguousarray(A_cand.T)
            for gain in (0.0, 0.15, 0.35):
                for c_scale in (0.0, 0.03):
                    c_vec = np.full(D, c_scale, dtype=np.float64)
                    H_tr, h_end = self._rollout_ode_rnn(
                        t_arr[:val_cut], yn[:val_cut], A_T_cand, U_T, c_vec, W_obs, gain, h0
                    )
                    W_out_c, b_out_c = _ridge_solve(H_tr[1:], yn[1:val_cut, None], alpha=self.alpha)
                    # Multi-step open-loop validation on [val_cut : cal_start]
                    h_v = h_end.copy()
                    t_prev = float(t_arr[val_cut - 1])
                    preds_v = np.empty(cal_start - val_cut, dtype=np.float64)
                    for j, idx_v in enumerate(range(val_cut, cal_start)):
                        h_v = self._rk4_step(h_v, float(t_arr[idx_v] - t_prev), A_T_cand, U_T, c_vec)
                        preds_v[j] = float((h_v @ W_out_c + b_out_c)[0])
                        t_prev = float(t_arr[idx_v])
                    mse_v = float(np.mean((yn[val_cut:cal_start] - preds_v) ** 2))
                    if mse_v < best_val:
                        best_val = mse_v
                        best_cfg = (dec, gain, c_scale)

        best_dec, best_gain, best_c = best_cfg
        A = S - best_dec * np.eye(D, dtype=np.float64)
        A_T = np.ascontiguousarray(A.T)
        c = np.full(D, best_c, dtype=np.float64)

        H_pred, h_last = self._rollout_ode_rnn(t_arr, yn, A_T, U_T, c, W_obs, best_gain, h0)
        W_out, b_out = _ridge_solve(H_pred[1:cal_start], yn[1:cal_start, None], alpha=self.alpha)
        pred_cal = (H_pred[cal_start:] @ W_out + b_out)[:, 0] * sd + mu
        res_cal = y_arr[cal_start:] - pred_cal

        self._t_train = t_arr
        self._y_train = y_arr
        self._state = {
            "mu": mu,
            "sd": sd,
            "D": D,
            "A": A,
            "A_T": A_T,
            "U": U,
            "U_T": U_T,
            "c": c,
            "W_out": W_out,
            "b_out": b_out,
            "h_last": h_last.copy(),
            "t_last": float(t_arr[-1]),
            "res_cal": res_cal[:, None],
        }
        return self

    def forecast(self, t_query: Any, level: Sequence[float] | None = None) -> DLForecastOutput:
        if not self._state:
            raise RuntimeError("Call fit() before forecast().")
        tq = np.asarray(t_query, dtype=np.float64).ravel()
        if tq.size < 1 or np.any(tq <= self._state["t_last"]):
            raise ValueError("All query timestamps t_query must be strictly > last training timestamp.")
        if tq.size > 1 and not np.all(np.diff(tq) > 0.0):
            raise ValueError("t_query must be strictly increasing.")

        h = self._state["h_last"].copy()
        prev_t = self._state["t_last"]
        H_q = np.zeros((tq.size, self._state["D"]), dtype=np.float64)
        A_T = self._state["A_T"]
        U_T = self._state["U_T"]
        c_vec = self._state["c"]
        for j, tj in enumerate(tq):
            h = self._rk4_step(h, float(tj - prev_t), A_T, U_T, c_vec)
            H_q[j] = h
            prev_t = float(tj)

        preds = (H_q @ self._state["W_out"] + self._state["b_out"])[:, 0] * self._state["sd"] + self._state["mu"]
        cal_n = tuple(int(self._state["res_cal"].shape[0]) for _ in range(tq.size))
        if not level:
            return DLForecastOutput(predictions=preds, calibration_n=cal_n, architecture="NeuralODE")

        # Scale one-step calibration residuals smoothly with elapsed continuous lead time sqrt(dt / mean_dt)
        assert self._t_train is not None
        mean_dt = float(np.mean(np.diff(self._t_train)))
        dt_scales = np.sqrt(np.maximum((tq - self._state["t_last"]) / max(mean_dt, 1e-8), 1.0))
        res_2d = np.repeat(self._state["res_cal"], tq.size, axis=1)
        cal = HorizonAdaptiveConformal(symmetric=True, allow_infinite=self.allow_infinite).fit(res_2d)
        iv, lvls, lower, upper = cal.predict_intervals(preds, level=level, test_scales=dt_scales)
        widths = {k: upper[k] - lower[k] for k in lower}
        return DLForecastOutput(
            predictions=preds,
            intervals=iv,
            levels=lvls,
            lower=lower,
            upper=upper,
            horizon_widths=widths,
            calibration_n=cal_n,
            architecture="NeuralODE",
        )


class STGNNForecaster:
    """Pure-NumPy Spatio-Temporal Graph Diffusion Forecaster (DCRNN / STGCN family).

    Combines K-hop symmetrically normalized graph diffusion operators
    ``P^k = (D^{-1/2} (A + I) D^{-1/2})^k`` across ``N`` spatial nodes with
    strictly causal multi-lag temporal convolutions and closed-form ridge
    readout + per-horizon OOS conformal intervals on every node.
    """

    def __init__(
        self,
        lags: tuple[int, ...] = (1, 2, 3, 6, 12),
        diffusion_hops: int = 2,
        alpha: float = 2.0,
        cal_fraction: float = 0.30,
        allow_infinite: bool = False,
    ) -> None:
        self.lags = tuple(sorted(int(l) for l in lags))
        self.diffusion_hops = int(diffusion_hops)
        self.alpha = float(alpha)
        self.cal_fraction = float(cal_fraction)
        self.allow_infinite = bool(allow_infinite)
        self._Y: np.ndarray | None = None
        self._P_powers: list[np.ndarray] = []
        self._cache: dict[int, dict[str, Any]] = {}

    @staticmethod
    def normalized_adjacency(adj: np.ndarray) -> np.ndarray:
        A = np.asarray(adj, dtype=np.float64)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Adjacency matrix must be square (N, N).")
        A_hat = A + np.eye(A.shape[0], dtype=np.float64)
        deg = np.sum(A_hat, axis=1)
        d_inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(deg), 0.0)
        return (d_inv_sqrt[:, None] * A_hat) * d_inv_sqrt[None, :]

    def fit(self, Y: Any, adjacency: Any) -> STGNNForecaster:
        arr = np.asarray(Y, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("STGNNForecaster expects 2D (T, N_nodes) spatio-temporal matrix.")
        P = self.normalized_adjacency(np.asarray(adjacency, dtype=np.float64))
        if P.shape[0] != arr.shape[1]:
            raise ValueError("Adjacency dimension must match number of spatial nodes.")
        self._Y = arr
        self._P_powers = [np.eye(P.shape[0], dtype=np.float64)]
        cur = P.copy()
        for _ in range(self.diffusion_hops):
            self._P_powers.append(cur.copy())
            cur = cur @ P
        self._cache.clear()
        return self

    def _node_features(self, Y_norm: np.ndarray, t: int) -> np.ndarray:
        """Causal spatio-temporal feature matrix ``(N_nodes, len(lags)*(K+1))`` at origin ``t``."""
        blocks = []
        for lag in self.lags:
            vec = Y_norm[t - lag]  # (N_nodes,)
            for Pk in self._P_powers:
                blocks.append((Pk @ vec)[:, None])
        return np.hstack(blocks)

    def _fit_h(self, h: int) -> dict[str, Any]:
        if h in self._cache:
            return self._cache[h]
        assert self._Y is not None
        Y = self._Y
        T, N = Y.shape
        max_lag = max(self.lags)
        min_cal = max_lag + h + 4
        cal_start = max(min_cal, math.floor(T * (1.0 - self.cal_fraction)))
        if cal_start + h > T:
            raise ValueError("Series too short for STGNN OOS calibration.")

        mu, sd = _causal_norm(Y[:cal_start])
        Yn = (Y - mu) / sd

        # Pool across all N spatial nodes (parameter-sharing graph convolution)
        X_rows = []
        Y_rows = []
        for t in range(max_lag, cal_start - h + 1):
            X_rows.append(self._node_features(Yn, t))  # (N, F)
            Y_rows.append(Yn[t : t + h].T)  # (N, h)
        X_tr = np.vstack(X_rows)
        Y_tr = np.vstack(Y_rows)
        W, b = _ridge_solve(X_tr, Y_tr, alpha=self.alpha)

        # Strictly OOS calibration per node
        cal_origins = np.arange(cal_start, T - h + 1, dtype=np.int64)
        res_cal = np.empty((cal_origins.size, h, N), dtype=np.float64)
        for idx, o in enumerate(cal_origins):
            F_o = self._node_features(Yn, int(o))
            pred_o = (F_o @ W + b).T * sd + mu  # (h, N)
            res_cal[idx] = Y[int(o) : int(o) + h] - pred_o

        bundle = {"mu": mu, "sd": sd, "W": W, "b": b, "res_cal": res_cal}
        self._cache[h] = bundle
        return bundle

    def forecast(
        self, h: int, level: Sequence[float] | None = None, node_idx: int = 0
    ) -> tuple[np.ndarray, DLForecastOutput]:
        """Return full ``(h, N_nodes)`` forecast matrix plus conformal output for ``node_idx``."""
        if self._Y is None:
            raise RuntimeError("Call fit() before forecast().")
        h_int = int(h)
        bundle = self._fit_h(h_int)
        mu, sd = bundle["mu"], bundle["sd"]
        Yn = (self._Y - mu) / sd
        F_last = self._node_features(Yn, self._Y.shape[0])
        preds_all = (F_last @ bundle["W"] + bundle["b"]).T * sd + mu  # (h, N)
        preds_node = preds_all[:, int(node_idx)]
        res_node = bundle["res_cal"][:, :, int(node_idx)]
        cal_n = tuple(int(res_node.shape[0]) for _ in range(h_int))
        if not level:
            return preds_all, DLForecastOutput(
                predictions=preds_node, calibration_n=cal_n, architecture="STGNN"
            )
        cal = HorizonAdaptiveConformal(symmetric=True, allow_infinite=self.allow_infinite).fit(res_node)
        iv, lvls, lower, upper = cal.predict_intervals(preds_node, level=level)
        widths = {k: upper[k] - lower[k] for k in lower}
        return preds_all, DLForecastOutput(
            predictions=preds_node,
            intervals=iv,
            levels=lvls,
            lower=lower,
            upper=upper,
            horizon_widths=widths,
            calibration_n=cal_n,
            architecture="STGNN",
        )
