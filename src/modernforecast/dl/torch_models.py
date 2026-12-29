"""Optional PyTorch sequence/transformer forecasters with strict OOS conformal calibration.

PyTorch is imported lazily strictly inside ``fit()`` / ``_build_network()`` so
``import modernforecast.dl`` remains instant and NumPy-only when ``[dl]`` is absent.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from modernforecast.conformal import (
    ConformalQuantileRegressor,
    HorizonAdaptiveConformal,
)

__all__ = [
    "DLForecastOutput",
    "DeepQuantileForecaster",
    "PatchTSTForecaster",
    "iTransformerForecaster",
]


@dataclass
class DLForecastOutput:
    """Unified forecast output container for deep learning forecasters."""

    predictions: np.ndarray
    intervals: np.ndarray | None = None
    levels: tuple[float, ...] = ()
    lower: dict[int | float, np.ndarray] = field(default_factory=dict)
    upper: dict[int | float, np.ndarray] = field(default_factory=dict)
    horizon_widths: dict[int | float, np.ndarray] = field(default_factory=dict)
    calibration_n: tuple[int, ...] = ()
    architecture: str = ""


def _require_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ImportError(
            "This deep learning forecaster requires optional dependency 'torch'. "
            "Install with: pip install 'modernforecast[dl]'"
        ) from exc


def _as_2d_series(y: Any) -> tuple[np.ndarray, bool]:
    """Return ``(array[T, C], was_univariate)`` with strict finiteness validation."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("Input series must be non-empty and finite.")
        return arr[:, None], True
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("Multivariate input must be non-empty 2D (T, C) of finite numbers.")
        return arr, False
    raise ValueError(f"Expected 1D or 2D time series array, got shape {arr.shape}.")


def _build_windows(arr: np.ndarray, context_len: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal sliding windows ``(X[N, L, C], Y[N, h, C], origins[N])``."""
    T, C = arr.shape
    n_win = T - context_len - h + 1
    if n_win < 1:
        raise ValueError(f"Series length {T} too short for context_len={context_len} and h={h}.")
    X = np.empty((n_win, context_len, C), dtype=np.float64)
    Y = np.empty((n_win, h, C), dtype=np.float64)
    origins = np.arange(context_len, context_len + n_win, dtype=np.int64)
    for i, orig in enumerate(origins):
        t = int(orig)
        X[i] = arr[t - context_len : t]
        Y[i] = arr[t : t + h]
    return X, Y, origins


def _causal_norm(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean & std strictly from training prefix."""
    mean = np.mean(x_train, axis=0, keepdims=True)
    std = np.std(x_train, axis=0, keepdims=True)
    std = np.where(std > 1e-8, std, 1.0)
    return mean, std


def _sinusoidal_pos_encoding(n_pos: int, d_model: int, torch_mod: Any) -> Any:
    pos = torch_mod.arange(n_pos, dtype=torch_mod.float32).unsqueeze(1)
    div = torch_mod.exp(
        torch_mod.arange(0, d_model, 2, dtype=torch_mod.float32) * (-math.log(10000.0) / d_model)
    )
    pe = torch_mod.zeros(n_pos, d_model, dtype=torch_mod.float32)
    pe[:, 0::2] = torch_mod.sin(pos * div)
    pe[:, 1::2] = torch_mod.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0)


class _BaseTorchConformalForecaster:
    """Shared strictly causal training + OOS conformal calibration loop for PyTorch models."""

    _arch_name: str = "torch"

    def __init__(
        self,
        context_len: int = 32,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.0,
        epochs: int = 40,
        lr: float = 1e-3,
        batch_size: int = 32,
        cal_fraction: float = 0.30,
        seed: int = 42,
        device: str = "cpu",
        allow_infinite: bool = False,
    ) -> None:
        if int(context_len) < 4:
            raise ValueError("context_len must be >= 4.")
        if not 0.0 < float(cal_fraction) < 0.8:
            raise ValueError("cal_fraction must lie strictly in (0, 0.8).")
        if int(epochs) < 1 or int(batch_size) < 1:
            raise ValueError("epochs and batch_size must be >= 1.")
        if int(d_model) % int(n_heads) != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.context_len = int(context_len)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.cal_fraction = float(cal_fraction)
        self.seed = int(seed)
        self.device = str(device)
        self.allow_infinite = bool(allow_infinite)
        self._y_train: np.ndarray | None = None
        self._was_univariate: bool = True
        self._cache: dict[int, dict[str, Any]] = {}

    def _build_module(self, torch_mod: Any, n_channels: int, h: int) -> Any:
        raise NotImplementedError

    def _train_module(
        self,
        torch_mod: Any,
        net: Any,
        X_tr: np.ndarray,
        Y_tr: np.ndarray,
    ) -> Any:
        torch_mod.manual_seed(self.seed)
        dev = torch_mod.device(self.device)
        net = net.to(dev)
        net.train()
        opt = torch_mod.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = torch_mod.nn.MSELoss()

        xt = torch_mod.tensor(X_tr, dtype=torch_mod.float32, device=dev)
        yt = torch_mod.tensor(Y_tr, dtype=torch_mod.float32, device=dev)
        n = xt.shape[0]
        bs = min(self.batch_size, n)
        # Chronological mini-batches (no future shuffle leak inside training trace)
        for _ in range(self.epochs):
            for start in range(0, n, bs):
                xb = xt[start : start + bs]
                yb = yt[start : start + bs]
                opt.zero_grad(set_to_none=True)
                pred = net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch_mod.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        net.eval()
        return net

    def _predict_module(self, torch_mod: Any, net: Any, X: np.ndarray) -> np.ndarray:
        dev = torch_mod.device(self.device)
        with torch_mod.no_grad():
            xt = torch_mod.tensor(X, dtype=torch_mod.float32, device=dev)
            out = net(xt).detach().cpu().numpy().astype(np.float64)
        return out

    def fit(self, y: Any) -> _BaseTorchConformalForecaster:
        arr, was_uni = _as_2d_series(y)
        if arr.shape[0] <= self.context_len + 4:
            raise ValueError(
                f"Series length {arr.shape[0]} too short for context_len={self.context_len}."
            )
        self._y_train = arr
        self._was_univariate = was_uni
        self._cache.clear()
        return self

    def _ensure_fitted_for_h(self, h: int) -> dict[str, Any]:
        if h in self._cache:
            return self._cache[h]
        assert self._y_train is not None
        torch_mod = _require_torch()
        torch_mod.manual_seed(self.seed)

        arr = self._y_train
        T, C = arr.shape
        min_cal_start = self.context_len + h + 2
        cal_start = max(min_cal_start, math.floor(T * (1.0 - self.cal_fraction)))
        if cal_start + h > T:
            raise ValueError(
                f"Series length {T} too short for strictly OOS DL calibration "
                f"(context_len={self.context_len}, h={h}, cal_fraction={self.cal_fraction})."
            )

        # Normalization computed STRICTLY on fitting prefix y[:cal_start]
        mu, sd = _causal_norm(arr[:cal_start])
        arr_norm = (arr - mu) / sd
        X_tr, Y_tr, _ = _build_windows(arr_norm[:cal_start], self.context_len, h)

        net = self._build_module(torch_mod, C, h)
        net = self._train_module(torch_mod, net, X_tr, Y_tr)

        # Strictly out-of-sample calibration windows with origins >= cal_start
        cal_origins = np.arange(cal_start, T - h + 1, dtype=np.int64)
        X_cal = np.stack([arr_norm[int(o) - self.context_len : int(o)] for o in cal_origins], axis=0)
        Y_cal = np.stack([arr[int(o) : int(o) + h] for o in cal_origins], axis=0)
        pred_cal = self._predict_module(torch_mod, net, X_cal) * sd[None, :, :] + mu[None, :, :]
        # Target channel 0 for 1D calibration summary; store full (n_cal, h, C)
        res_cal = Y_cal - pred_cal

        bundle = {
            "net": net,
            "mu": mu,
            "sd": sd,
            "res_cal": res_cal,
            "cal_n": tuple(int(res_cal.shape[0]) for _ in range(h)),
            "torch_mod": torch_mod,
        }
        self._cache[h] = bundle
        return bundle

    def forecast(self, h: int, level: Sequence[float] | None = None) -> DLForecastOutput:
        if self._y_train is None:
            raise RuntimeError("Call fit() before forecast().")
        h_int = int(h)
        if h_int < 1:
            raise ValueError("h must be >= 1.")
        bundle = self._ensure_fitted_for_h(h_int)
        mu, sd = bundle["mu"], bundle["sd"]
        last_ctx = ((self._y_train[-self.context_len :] - mu) / sd)[None, :, :]
        pred_raw = self._predict_module(bundle["torch_mod"], bundle["net"], last_ctx)[0]
        preds_2d = pred_raw * sd + mu  # shape (h, C)

        if self._was_univariate:
            preds = preds_2d[:, 0]
            res_2d = bundle["res_cal"][:, :, 0]
        else:
            preds = preds_2d[:, 0]
            res_2d = bundle["res_cal"][:, :, 0]

        if not level:
            return DLForecastOutput(
                predictions=preds,
                calibration_n=bundle["cal_n"],
                architecture=self._arch_name,
            )

        cal = HorizonAdaptiveConformal(symmetric=True, allow_infinite=self.allow_infinite).fit(res_2d)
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
            architecture=self._arch_name,
        )


class PatchTSTForecaster(_BaseTorchConformalForecaster):
    """Patch-based channel-independent Transformer forecaster (Nie et al., ICLR 2023).

    Splits lookback context into overlapping patches, embeds each patch into
    ``d_model`` dimensions with sinusoidal positional encodings, runs multi-head
    self-attention, and projects to direct multi-horizon outputs calibrated by
    strictly out-of-sample ``HorizonAdaptiveConformal`` quantiles.
    """

    _arch_name = "PatchTST"

    def __init__(
        self,
        patch_len: int = 8,
        stride: int = 4,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if int(patch_len) < 2 or int(stride) < 1:
            raise ValueError("patch_len must be >= 2 and stride >= 1.")
        if int(patch_len) > self.context_len:
            raise ValueError("patch_len cannot exceed context_len.")
        self.patch_len = int(patch_len)
        self.stride = int(stride)

    def _build_module(self, torch_mod: Any, n_channels: int, h: int) -> Any:
        nn = torch_mod.nn
        patch_len = self.patch_len
        stride = self.stride
        n_patches = (self.context_len - patch_len) // stride + 1
        d_model = self.d_model
        n_heads = self.n_heads
        n_layers = self.n_layers
        dropout = self.dropout

        class _PatchTSTNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_proj = nn.Linear(patch_len, d_model)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=2 * d_model,
                    dropout=dropout,
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
                self.head = nn.Linear(n_patches * d_model, h)
                self.register_buffer("pos_enc", _sinusoidal_pos_encoding(n_patches, d_model, torch_mod))

            def forward(self, x: Any) -> Any:
                # x: (B, L, C) -> channel-independent (B*C, n_patches, patch_len)
                B, _L, C = x.shape
                xc = x.permute(0, 2, 1).reshape(B * C, _L)
                patches = xc.unfold(dimension=1, size=patch_len, step=stride)
                z = self.patch_proj(patches) + self.pos_enc
                z = self.encoder(z)
                out = self.head(z.reshape(B * C, -1))
                return out.reshape(B, C, h).permute(0, 2, 1)

        return _PatchTSTNet()


class iTransformerForecaster(_BaseTorchConformalForecaster):
    """Inverted Transformer forecaster (Liu et al., ICLR 2024).

    Embeds each series variate's full lookback sequence as one token, applies
    attention across variates, and maps each token directly to horizon ``h``.
    """

    _arch_name = "iTransformer"

    def _build_module(self, torch_mod: Any, n_channels: int, h: int) -> Any:
        nn = torch_mod.nn
        ctx = self.context_len
        d_model = self.d_model
        n_heads = self.n_heads
        n_layers = self.n_layers
        dropout = self.dropout

        class _ITransformerNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Linear(ctx, d_model)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=2 * d_model,
                    dropout=dropout,
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
                self.head = nn.Linear(d_model, h)

            def forward(self, x: Any) -> Any:
                # x: (B, L, C) -> invert to (B, C, L) variate tokens
                tokens = self.embed(x.permute(0, 2, 1))
                encoded = self.encoder(tokens)
                out = self.head(encoded)  # (B, C, h)
                return out.permute(0, 2, 1)

        return _ITransformerNet()


class DeepQuantileForecaster(_BaseTorchConformalForecaster):
    """Residual MLP multi-horizon quantile forecaster with non-crossing CQR calibration.

    Predicts median + tail quantiles simultaneously under strictly proper pinball
    loss, enforces isotonic ordering to prevent quantile crossing, and applies
    per-horizon Romano-Patterson-Candes (2019) CQR calibration on strictly
    disjoint chronological out-of-sample residuals.
    """

    _arch_name = "DeepQuantile"

    def __init__(
        self,
        hidden_dim: int = 64,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.hidden_dim = int(hidden_dim)

    def _fit_quantile_net(
        self,
        torch_mod: Any,
        X_tr: np.ndarray,
        Y_tr: np.ndarray,
        quantiles: tuple[float, ...],
        h: int,
    ) -> Any:
        nn = torch_mod.nn
        torch_mod.manual_seed(self.seed)
        dev = torch_mod.device(self.device)
        n_q = len(quantiles)
        ctx = self.context_len
        hid = self.hidden_dim

        class _QuantileNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(ctx, hid),
                    nn.GELU(),
                    nn.Linear(hid, hid),
                    nn.GELU(),
                    nn.Linear(hid, h * n_q),
                )

            def forward(self, x: Any) -> Any:
                out = self.net(x.squeeze(-1))
                return out.view(x.shape[0], h, n_q)

        net = _QuantileNet().to(dev)
        net.train()
        opt = torch_mod.optim.Adam(net.parameters(), lr=self.lr)
        q_t = torch_mod.tensor(quantiles, dtype=torch_mod.float32, device=dev).view(1, 1, n_q)
        xt = torch_mod.tensor(X_tr, dtype=torch_mod.float32, device=dev)
        yt = torch_mod.tensor(Y_tr[:, :, 0:1], dtype=torch_mod.float32, device=dev)
        n = xt.shape[0]
        bs = min(self.batch_size, n)

        for _ in range(self.epochs):
            for start in range(0, n, bs):
                xb = xt[start : start + bs]
                yb = yt[start : start + bs]
                opt.zero_grad(set_to_none=True)
                preds = net(xb)
                diff = yb - preds
                loss = torch_mod.maximum(q_t * diff, (q_t - 1.0) * diff).mean()
                loss.backward()
                torch_mod.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        net.eval()
        return net

    def forecast(self, h: int, level: Sequence[float] | None = None) -> DLForecastOutput:
        if self._y_train is None:
            raise RuntimeError("Call fit() before forecast().")
        h_int = int(h)
        if h_int < 1:
            raise ValueError("h must be >= 1.")
        torch_mod = _require_torch()
        arr = self._y_train
        T = arr.shape[0]
        lvls = tuple(sorted(float(lv) for lv in level)) if level else ()
        q_set = {0.5}
        for lv in lvls:
            if not 0.0 < lv < 100.0:
                raise ValueError(f"Coverage level must lie strictly in (0, 100), got {lv}.")
            a = 1.0 - lv / 100.0
            q_set.add(round(a / 2.0, 10))
            q_set.add(round(1.0 - a / 2.0, 10))
        q_grid = tuple(sorted(q_set))
        q_idx = {q: i for i, q in enumerate(q_grid)}

        min_cal_start = self.context_len + h_int + 2
        cal_start = max(min_cal_start, math.floor(T * (1.0 - self.cal_fraction)))
        if cal_start + h_int > T:
            raise ValueError(f"Series length {T} too short for DeepQuantile OOS calibration.")

        mu, sd = _causal_norm(arr[:cal_start])
        arr_norm = (arr - mu) / sd
        X_tr, Y_tr, _ = _build_windows(arr_norm[:cal_start], self.context_len, h_int)
        net = self._fit_quantile_net(torch_mod, X_tr, Y_tr, q_grid, h_int)

        cal_origins = np.arange(cal_start, T - h_int + 1, dtype=np.int64)
        X_cal = np.stack([arr_norm[int(o) - self.context_len : int(o)] for o in cal_origins], axis=0)
        Y_cal = np.stack([arr[int(o) : int(o) + h_int, 0] for o in cal_origins], axis=0)
        raw_cal = self._predict_module(torch_mod, net, X_cal) * sd[0, 0] + mu[0, 0]
        # Explicit isotonic sorting prevents crossing base quantiles before CQR
        raw_cal = np.sort(raw_cal, axis=2)

        last_ctx = ((arr[-self.context_len :] - mu) / sd)[None, :, :]
        raw_test = self._predict_module(torch_mod, net, last_ctx)[0] * sd[0, 0] + mu[0, 0]
        raw_test = np.sort(raw_test, axis=1)
        preds = raw_test[:, q_idx[0.5]]

        cal_n = tuple(int(Y_cal.shape[0]) for _ in range(h_int))
        if not lvls:
            return DLForecastOutput(predictions=preds, calibration_n=cal_n, architecture=self._arch_name)

        iv = np.empty((h_int, 2, len(lvls)), dtype=np.float64)
        lower: dict[int | float, np.ndarray] = {}
        upper: dict[int | float, np.ndarray] = {}
        widths: dict[int | float, np.ndarray] = {}

        for k in range(h_int):
            prev_lo = float(preds[k])
            prev_hi = float(preds[k])
            for j, lv in enumerate(lvls):
                a = 1.0 - lv / 100.0
                lo_q = q_idx[round(a / 2.0, 10)]
                hi_q = q_idx[round(1.0 - a / 2.0, 10)]
                cqr = ConformalQuantileRegressor(alpha=a)
                try:
                    cqr.calibrate(Y_cal[:, k], raw_cal[:, k, lo_q], raw_cal[:, k, hi_q])
                    lo_k, hi_k = cqr.predict_interval(raw_test[k : k + 1, lo_q], raw_test[k : k + 1, hi_q])
                    lo_v, hi_v = float(lo_k[0]), float(hi_k[0])
                except ValueError:
                    if not self.allow_infinite:
                        raise
                    lo_v, hi_v = float("-inf"), float("inf")
                lo_v = min(lo_v, prev_lo)
                hi_v = max(hi_v, prev_hi)
                prev_lo, prev_hi = lo_v, hi_v
                iv[k, 0, j] = lo_v
                iv[k, 1, j] = hi_v

        for j, lv in enumerate(lvls):
            key: int | float = int(lv) if lv.is_integer() else lv
            lower[key] = iv[:, 0, j]
            upper[key] = iv[:, 1, j]
            widths[key] = upper[key] - lower[key]

        return DLForecastOutput(
            predictions=preds,
            intervals=iv,
            levels=lvls,
            lower=lower,
            upper=upper,
            horizon_widths=widths,
            calibration_n=cal_n,
            architecture=self._arch_name,
        )
