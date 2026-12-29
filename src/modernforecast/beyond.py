"""Beyond-forecasting time-series primitives: MiniROCKET, DTW & Matrix Profile (TSAD).

Pure-NumPy implementations for time-series classification, elastic similarity
matching, motif discovery, and unsupervised discord anomaly detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

__all__ = [
    "MatrixProfileResult",
    "MiniRocketClassifier",
    "MiniRocketTransformer",
    "dtw_distance",
    "matrix_profile",
]

# Exact 84 canonical length-9 kernels with three +2 weights and six -1 weights
_KERNELS_84 = np.full((84, 9), -1.0, dtype=np.float64)
for _idx, _pos in enumerate(combinations(range(9), 3)):
    _KERNELS_84[_idx, list(_pos)] = 2.0


class MiniRocketTransformer:
    """Deterministic pure-NumPy MiniROCKET dilated convolutional PPV extractor."""

    def __init__(self, n_features: int = 840, seed: int = 42) -> None:
        self.n_features = max(84, int(n_features))
        self.seed = int(seed)
        self._dilations: np.ndarray | None = None
        self._biases: list[np.ndarray] | None = None

    def _compute_dilations(self, length: int) -> np.ndarray:
        max_dil = max(1, (length - 1) // 8)
        n_dils = min(max_dil, max(1, min(8, int(np.log2(max_dil)) + 1)))
        dils = np.unique(np.geomspace(1, max_dil, num=n_dils).astype(int))
        return dils

    @staticmethod
    def _convolve_batch(X: np.ndarray, dilation: int) -> np.ndarray:
        """Apply all 84 kernels at given dilation across (N, T) via vectorized striding."""
        N, T = X.shape
        span = 8 * dilation + 1
        if span > T:
            return np.zeros((N, 84, 1), dtype=np.float64)
        L_out = T - span + 1
        idx = np.arange(L_out)[:, None] + np.arange(9)[None, :] * dilation  # (L_out, 9)
        windows = X[:, idx]  # (N, L_out, 9)
        # (N, L_out, 9) @ (9, 84) -> (N, L_out, 84) -> transpose to (N, 84, L_out)
        return np.einsum("nlk,mk->nml", windows, _KERNELS_84)

    def fit(self, X: Any) -> MiniRocketTransformer:
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim != 2 or Xa.shape[1] < 9:
            raise ValueError("X must have shape (N, T) with T >= 9.")
        self._dilations = self._compute_dilations(Xa.shape[1])
        per_kd = max(1, self.n_features // (84 * self._dilations.size))
        rng = np.random.default_rng(self.seed)
        q_grid = np.linspace(0.1, 0.9, per_kd) if per_kd > 1 else np.array([0.5])

        biases: list[np.ndarray] = []
        sample_idx = rng.choice(Xa.shape[0], size=min(Xa.shape[0], 32), replace=False)
        X_sub = Xa[sample_idx]
        for d in self._dilations:
            conv = self._convolve_batch(X_sub, int(d))  # (Ns, 84, L)
            flat = conv.transpose(1, 0, 2).reshape(84, -1)  # (84, Ns*L)
            b = np.quantile(flat, q_grid, axis=1).T  # (84, per_kd)
            biases.append(b)
        self._biases = biases
        return self

    def transform(self, X: Any) -> np.ndarray:
        if self._dilations is None or self._biases is None:
            raise RuntimeError("Call fit() before transform().")
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        blocks = []
        for d, b in zip(self._dilations, self._biases):
            conv = self._convolve_batch(Xa, int(d))  # (N, 84, L)
            # Proportion of positive values (PPV): (N, 84, per_kd)
            ppv = np.mean(conv[:, :, :, None] > b[None, :, None, :], axis=2)
            blocks.append(ppv.reshape(Xa.shape[0], -1))
        return np.hstack(blocks)

    def fit_transform(self, X: Any) -> np.ndarray:
        return self.fit(X).transform(X)


class MiniRocketClassifier:
    """Pure-NumPy MiniROCKET + Standardized Multi-Class Ridge Classifier."""

    def __init__(self, n_features: int = 840, ridge_alpha: float = 10.0, seed: int = 42) -> None:
        self.transformer = MiniRocketTransformer(n_features=n_features, seed=seed)
        self.ridge_alpha = float(ridge_alpha)

    def fit(self, X: Any, y: Any) -> MiniRocketClassifier:
        ya = np.asarray(y).ravel()
        self.classes_ = np.unique(ya)
        F = self.transformer.fit_transform(X)
        self._f_mean = np.mean(F, axis=0)
        sd = np.std(F, axis=0)
        self._f_std = np.where(sd > 1e-12, sd, 1.0)
        Z = (F - self._f_mean) / self._f_std

        Y_oh = np.zeros((ya.size, self.classes_.size), dtype=np.float64)
        for j, c in enumerate(self.classes_):
            Y_oh[ya == c, j] = 1.0
        p = Z.shape[1]
        A = Z.T @ Z
        A[np.diag_indices(p)] += self.ridge_alpha
        self._W = np.linalg.solve(A, Z.T @ (Y_oh - np.mean(Y_oh, axis=0, keepdims=True)))
        self._b = np.mean(Y_oh, axis=0)
        return self

    def predict(self, X: Any) -> np.ndarray:
        F = self.transformer.transform(X)
        Z = (F - self._f_mean) / self._f_std
        scores = Z @ self._W + self._b[None, :]
        return self.classes_[np.argmax(scores, axis=1)]


def dtw_distance(a: Any, b: Any, window: int | None = None) -> float:
    """Exact Sakoe-Chiba banded Dynamic Time Warping (DTW) Euclidean distance."""
    xa = np.asarray(a, dtype=np.float64).ravel()
    xb = np.asarray(b, dtype=np.float64).ravel()
    n, m = xa.size, xb.size
    if n == 0 or m == 0:
        raise ValueError("Input series must be non-empty.")
    w = max(abs(n - m), int(window)) if window is not None else max(n, m)

    inf = float("inf")
    prev = np.full(m + 1, inf, dtype=np.float64)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr = np.full(m + 1, inf, dtype=np.float64)
        j_lo = max(1, i - w)
        j_hi = min(m, i + w)
        for j in range(j_lo, j_hi + 1):
            cost = (xa[i - 1] - xb[j - 1]) ** 2
            curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return float(np.sqrt(prev[m]))


@dataclass(frozen=True)
class MatrixProfileResult:
    """Z-normalized Euclidean Matrix Profile for motif & discord anomaly detection."""

    profile: np.ndarray
    profile_index: np.ndarray
    motif_pair: tuple[int, int]
    motif_distance: float
    top_discord_idx: int
    top_discord_distance: float


def matrix_profile(y: Any, window: int, exclusion_zone: int | None = None) -> MatrixProfileResult:
    """Fast vectorized z-normalized Euclidean Matrix Profile (exact self-join).

    Uses BLAS Gram matrix ``Z @ Z.T`` on z-normalized sliding subsequences,
    identifying the closest motif pair and the highest-distance discord anomaly.
    """
    ya = np.asarray(y, dtype=np.float64).ravel()
    m = int(window)
    n = ya.size
    if m < 4 or m >= n // 2:
        raise ValueError("window m must satisfy 4 <= m < len(y) // 2.")
    n_sub = n - m + 1
    excl = int(exclusion_zone) if exclusion_zone is not None else max(1, m // 2)

    sub = np.lib.stride_tricks.sliding_window_view(ya, window_shape=m)  # (n_sub, m)
    mu = np.mean(sub, axis=1, keepdims=True)
    sd = np.std(sub, axis=1, keepdims=True)
    Z = (sub - mu) / np.maximum(sd, 1e-12)

    # Exact squared z-normalized Euclidean distance: d^2(i,j) = 2m - 2 * Z_i . Z_j
    dot = Z @ Z.T
    dist2 = np.maximum(0.0, 2.0 * m - 2.0 * dot)
    # Apply trivial-match exclusion band |i - j| <= excl
    idx = np.arange(n_sub)
    mask = np.abs(idx[:, None] - idx[None, :]) <= excl
    dist2[mask] = np.inf

    nn_idx = np.argmin(dist2, axis=1)
    mp = np.sqrt(dist2[idx, nn_idx])

    motif_i = int(np.argmin(mp))
    motif_j = int(nn_idx[motif_i])
    discord_i = int(np.argmax(mp))

    return MatrixProfileResult(
        profile=mp,
        profile_index=nn_idx,
        motif_pair=(min(motif_i, motif_j), max(motif_i, motif_j)),
        motif_distance=float(mp[motif_i]),
        top_discord_idx=discord_i,
        top_discord_distance=float(mp[discord_i]),
    )
