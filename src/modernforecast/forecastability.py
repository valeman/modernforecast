"""17-metric pre-modeling Forecastability Diagnostics & Exact Nonlinear Fano Bound.

Pure-NumPy implementation (zero SciPy/statsmodels/Nixtla dependencies) covering
the complete Chapter 2 Forecastability suite of *Mastering Modern Time Series
Forecasting, 2nd Edition (Vol. I)*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "ForecastabilityReport",
    "acf_signal_energy",
    "acf_values",
    "approximate_entropy",
    "assess_forecastability",
    "fano_predictability_bound",
    "foreca_omega",
    "hurst_exponent",
    "intermittency_profile",
    "lempel_ziv_complexity",
    "naive_skill_snr",
    "permutation_entropy",
    "sample_entropy",
    "spectral_entropy",
    "spectral_flatness",
    "trend_seasonal_strength",
    "turning_point_zscore",
    "weighted_permutation_entropy",
]


def _clean_series(y: Any) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64).ravel()
    if arr.size < 4 or not np.all(np.isfinite(arr)):
        raise ValueError("y must be a finite 1D array with at least 4 observations.")
    return arr


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def fano_predictability_bound(entropy_rate_bits: float, n_states: int) -> float:
    """Exact theoretical maximum predictability Pi_max via Fano's inequality.

    Solves the nonlinear Song et al. (2010) / Fano limiting equation:
        H_rate = H_2(Pi_max) + (1 - Pi_max) * log2(N - 1)
    for Pi_max in [1/N, 1], where H_2 is binary Shannon entropy in bits.

    Unlike the erroneous linear approximation ``1 - H / log2(N)``, this exact
    solution returns ``Pi_max = 1/N`` (e.g., 0.50 for a fair coin with N=2,
    H_rate=1.0 bit) at maximal entropy and ``Pi_max = 1.0`` at H_rate = 0.
    """
    n = int(n_states)
    if n < 2:
        raise ValueError("n_states must be an integer >= 2.")
    h_max = math.log2(n)
    h = float(entropy_rate_bits)
    if h <= 0.0:
        return 1.0
    if h >= h_max:
        return 1.0 / n

    log_nm1 = math.log2(n - 1) if n > 2 else 0.0
    # g(pi) = H_2(pi) + (1 - pi) * log2(N - 1) is strictly decreasing on [1/N, 1]
    lo = 1.0 / n
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = _binary_entropy(mid) + (1.0 - mid) * log_nm1
        if val > h:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def permutation_entropy(y: Any, order: int = 3, delay: int = 1, normalize: bool = True) -> float:
    """Bandt & Pompe (2002) permutation entropy in [0, 1] (when normalized)."""
    arr = _clean_series(y)
    m = int(order)
    d = int(delay)
    n_patterns = arr.size - (m - 1) * d
    if m < 2 or n_patterns < 2:
        return 0.0
    idx = np.arange(n_patterns)[:, None] + np.arange(m)[None, :] * d
    windows = arr[idx]
    ranks = np.argsort(windows, axis=1, kind="mergesort")
    # Encode permutation rows into unique integer hashes
    mult = (m ** np.arange(m, dtype=np.int64))
    codes = ranks @ mult
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / counts.sum()
    ent = -float(np.sum(probs * np.log2(probs)))
    if normalize:
        denom = math.log2(math.factorial(m))
        return float(np.clip(ent / denom, 0.0, 1.0)) if denom > 0 else 0.0
    return ent


def weighted_permutation_entropy(y: Any, order: int = 3, delay: int = 1, normalize: bool = True) -> float:
    """Fadlallah et al. (2013) amplitude-weighted permutation entropy."""
    arr = _clean_series(y)
    m = int(order)
    d = int(delay)
    n_patterns = arr.size - (m - 1) * d
    if m < 2 or n_patterns < 2:
        return 0.0
    idx = np.arange(n_patterns)[:, None] + np.arange(m)[None, :] * d
    windows = arr[idx]
    weights = np.var(windows, axis=1)
    if float(np.sum(weights)) <= 1e-15:
        return 0.0
    ranks = np.argsort(windows, axis=1, kind="mergesort")
    mult = (m ** np.arange(m, dtype=np.int64))
    codes = ranks @ mult
    uniq, inv = np.unique(codes, return_inverse=True)
    w_sum = np.bincount(inv, weights=weights, minlength=uniq.size)
    probs = w_sum / np.sum(w_sum)
    probs = probs[probs > 0]
    ent = -float(np.sum(probs * np.log2(probs)))
    if normalize:
        denom = math.log2(math.factorial(m))
        return float(np.clip(ent / denom, 0.0, 1.0)) if denom > 0 else 0.0
    return ent


def spectral_entropy(y: Any, normalize: bool = True) -> float:
    """Normalized Shannon entropy of the power spectral density (FFT periodogram)."""
    arr = _clean_series(y)
    centered = arr - np.mean(arr)
    if float(np.std(centered)) <= 1e-12:
        return 0.0
    spec = np.abs(np.fft.rfft(centered)) ** 2
    # Exclude DC component (index 0)
    psd = spec[1:]
    total = float(np.sum(psd))
    if total <= 1e-15 or psd.size < 2:
        return 0.0
    p = psd / total
    p = p[p > 0]
    ent = -float(np.sum(p * np.log2(p)))
    if normalize:
        return float(np.clip(ent / math.log2(psd.size), 0.0, 1.0))
    return ent


def foreca_omega(y: Any) -> float:
    """Goerg (2013) ForeCA forecastability Omega = 1 - H_spectral in [0, 1]."""
    return float(np.clip(1.0 - spectral_entropy(y, normalize=True), 0.0, 1.0))


def spectral_flatness(y: Any) -> float:
    """Wiener entropy (geometric mean / arithmetic mean of PSD) in [0, 1]."""
    arr = _clean_series(y)
    centered = arr - np.mean(arr)
    if float(np.std(centered)) <= 1e-12:
        return 0.0
    psd = (np.abs(np.fft.rfft(centered)) ** 2)[1:]
    arith = float(np.mean(psd))
    if arith <= 1e-15:
        return 0.0
    geom = float(np.exp(np.mean(np.log(np.maximum(psd, 1e-30)))))
    return float(np.clip(geom / arith, 0.0, 1.0))


def _fused_apen_sampen(arr: np.ndarray, m: int = 2, r_factor: float = 0.2) -> tuple[float, float]:
    """Exact single-pass 2D boolean recurrence computing both ApEn(m, r) and SampEn(m, r).

    Replaces four 3D Chebyshev tensor passes with one O(n^2) 1D distance mask D = |x_i - x_j| <= r
    and diagonal AND-shifts M_{k+1} = M_k[:-1, :-1] & D[k:, k:].
    """
    sd = float(np.std(arr))
    if sd <= 1e-12 or arr.size <= m + 2:
        return 0.0, 0.0
    if arr.size > 1500:
        arr = arr[-1500:]
    r = float(r_factor) * sd
    D = np.abs(arr[:, None] - arr[None, :]) <= r
    # Build length-m match matrix M_m (shape (n - m + 1, n - m + 1))
    M = D
    for step in range(1, m):
        M = M[:-1, :-1] & D[step:, step:]
    c_m = np.sum(M, axis=1, dtype=np.float64)
    # Build length-(m+1) match matrix M_{m+1} (shape (n - m, n - m))
    M1 = M[:-1, :-1] & D[m:, m:]
    c_m1 = np.sum(M1, axis=1, dtype=np.float64)

    # ApEn includes self-matches
    phi_m = float(np.mean(np.log(np.maximum(c_m / c_m.size, 1e-15))))
    phi_m1 = float(np.mean(np.log(np.maximum(c_m1 / c_m1.size, 1e-15))))
    apen = float(max(0.0, phi_m - phi_m1))

    # SampEn excludes self-matches and restricts length-m templates to the first n - m indices
    b_counts = np.sum(M[:-1, :-1], axis=1, dtype=np.float64) - 1.0
    a_counts = c_m1 - 1.0
    B = float(np.sum(np.maximum(0.0, b_counts)))
    A = float(np.sum(np.maximum(0.0, a_counts)))
    if B <= 0.0 or A <= 0.0:
        sampen = float(math.log(max(2, arr.size - m)))
    else:
        sampen = float(max(0.0, -math.log(A / B)))
    return apen, sampen


def approximate_entropy(y: Any, m: int = 2, r_factor: float = 0.2) -> float:
    """Pincus (1991) Approximate Entropy (ApEn)."""
    return _fused_apen_sampen(_clean_series(y), m=m, r_factor=r_factor)[0]


def sample_entropy(y: Any, m: int = 2, r_factor: float = 0.2) -> float:
    """Richman & Moorman (2000) Sample Entropy (SampEn)."""
    return _fused_apen_sampen(_clean_series(y), m=m, r_factor=r_factor)[1]


def lempel_ziv_complexity(y: Any) -> float:
    """Normalized Kaspar-Schuster Lempel-Ziv complexity on median-binarized series."""
    arr = _clean_series(y)
    med = float(np.median(arr))
    bits = "".join("1" if v > med else "0" for v in arr)
    n = len(bits)
    if n < 2:
        return 0.0
    i, k, l = 0, 1, 1
    c = 1
    k_max = 1
    while True:
        if i + k - 1 < n and l + k - 1 < n and bits[i + k - 1] == bits[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            k_max = max(k_max, k)
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    norm = n / math.log2(n)
    return float(c / norm)


def acf_values(y: Any, nlags: int = 24) -> np.ndarray:
    """Fast FFT autocorrelation function for lags 0..nlags."""
    arr = _clean_series(y)
    n = arr.size
    k = min(int(nlags), n - 1)
    x = arr - np.mean(arr)
    denom = float(np.dot(x, x))
    if denom <= 1e-15:
        out = np.zeros(k + 1, dtype=np.float64)
        out[0] = 1.0
        return out
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=nfft)
    ac = np.fft.irfft(fx * np.conj(fx), n=nfft)[: k + 1]
    return ac / denom


def acf_signal_energy(y: Any, nlags: int = 12) -> tuple[float, float]:
    """Return (sum of squared ACF lags 1..K, Ljung-Box Q statistic)."""
    arr = _clean_series(y)
    n = arr.size
    k = min(int(nlags), max(1, n // 3))
    r = acf_values(arr, nlags=k)[1:]
    energy = float(np.sum(r * r))
    lags = np.arange(1, r.size + 1, dtype=np.float64)
    q_lb = float(n * (n + 2.0) * np.sum((r * r) / np.maximum(1.0, n - lags)))
    return energy, q_lb


def trend_seasonal_strength(y: Any, season_length: int = 1) -> tuple[float, float]:
    """Wang, Smith & Hyndman (2006) trend strength F_T and seasonal strength F_S in [0, 1]."""
    arr = _clean_series(y)
    n = arr.size
    m = max(1, int(season_length))
    # Centered moving average trend estimate
    win = m if (m > 1 and n >= 2 * m) else max(3, min(n // 3, 7))
    if win % 2 == 0:
        # 2 x m centered moving average
        kernel = np.ones(win + 1, dtype=np.float64) / win
        kernel[0] *= 0.5
        kernel[-1] *= 0.5
    else:
        kernel = np.ones(win, dtype=np.float64) / win
    pad = kernel.size // 2
    padded = np.pad(arr, pad_width=pad, mode="edge")
    trend = np.convolve(padded, kernel, mode="valid")[:n]

    detrended = arr - trend
    if m > 1 and n >= 2 * m:
        seasonal = np.zeros(n, dtype=np.float64)
        for ph in range(m):
            seasonal[ph::m] = float(np.mean(detrended[ph::m]))
        seasonal -= float(np.mean(seasonal))
    else:
        seasonal = np.zeros(n, dtype=np.float64)

    rem = arr - trend - seasonal
    var_rem = float(np.var(rem))
    var_tr_rem = float(np.var(trend + rem))
    var_se_rem = float(np.var(seasonal + rem))

    ft = float(max(0.0, 1.0 - var_rem / var_tr_rem)) if var_tr_rem > 1e-15 else 0.0
    fs = float(max(0.0, 1.0 - var_rem / var_se_rem)) if (m > 1 and var_se_rem > 1e-15) else 0.0
    return ft, fs


def intermittency_profile(y: Any, zero_tol: float = 1e-12) -> tuple[float, float, str]:
    """Syntetos & Boylan (2005) ADI, CV^2, and demand quadrant classification."""
    arr = _clean_series(y)
    nz_idx = np.flatnonzero(np.abs(arr) > zero_tol)
    if nz_idx.size < 2:
        return float(arr.size), 0.0, "intermittent"
    intervals = np.diff(nz_idx).astype(np.float64)
    adi = float(np.mean(intervals))
    nz_vals = arr[nz_idx]
    mu = float(np.mean(nz_vals))
    cv2 = float(np.var(nz_vals) / (mu * mu)) if abs(mu) > 1e-15 else 0.0
    # Syntetos-Boylan thresholds: ADI = 1.32, CV^2 = 0.49
    if adi < 1.32 and cv2 < 0.49:
        quad = "smooth"
    elif adi < 1.32 and cv2 >= 0.49:
        quad = "erratic"
    elif adi >= 1.32 and cv2 < 0.49:
        quad = "intermittent"
    else:
        quad = "lumpy"
    return adi, cv2, quad


def hurst_exponent(y: Any) -> float:
    """Rescaled-range (R/S) Hurst exponent estimator (0.5 = random walk, >0.5 persistent)."""
    arr = _clean_series(y)
    n = arr.size
    if n < 20:
        return 0.5
    diffs = np.diff(arr)
    if float(np.std(diffs)) <= 1e-12:
        return 1.0
    lags = []
    rs_vals = []
    max_k = min(n // 2, 128)
    k = 4
    while k <= max_k:
        n_blocks = diffs.size // k
        if n_blocks >= 2:
            blocks = diffs[: n_blocks * k].reshape(n_blocks, k)
            means = np.mean(blocks, axis=1, keepdims=True)
            dev = np.cumsum(blocks - means, axis=1)
            r = np.max(dev, axis=1) - np.min(dev, axis=1)
            s = np.std(blocks, axis=1)
            valid = s > 1e-12
            if np.any(valid):
                lags.append(math.log(k))
                rs_vals.append(math.log(float(np.mean(r[valid] / s[valid]))))
        k = int(max(k + 2, round(k * 1.5)))
    if len(lags) < 2:
        return 0.5
    slope = float(np.polyfit(np.asarray(lags), np.asarray(rs_vals), 1)[0])
    return float(np.clip(slope, 0.0, 1.0))


def naive_skill_snr(y: Any, season_length: int = 1) -> tuple[float, float]:
    """Signal-to-noise ratio (dB) and naive-vs-mean variance reduction ratio."""
    arr = _clean_series(y)
    var_y = float(np.var(arr))
    if var_y <= 1e-15:
        return 60.0, 1.0
    m = max(1, int(season_length))
    if m > 1 and arr.size > m + 2:
        err = arr[m:] - arr[:-m]
    else:
        err = np.diff(arr)
    mse_naive = float(np.mean(err * err))
    ratio = float(np.clip(1.0 - mse_naive / var_y, -1.0, 1.0))
    snr_db = 10.0 * math.log10(max(var_y, 1e-15) / max(mse_naive, 1e-15))
    return float(snr_db), ratio


def turning_point_zscore(y: Any) -> float:
    """Kendall turning-point test z-score against i.i.d. white noise."""
    arr = _clean_series(y)
    n = arr.size
    if n < 5:
        return 0.0
    d1 = arr[1:-1] - arr[:-2]
    d2 = arr[1:-1] - arr[2:]
    tp = int(np.sum((d1 * d2) > 0.0))
    mu = 2.0 * (n - 2.0) / 3.0
    var = (16.0 * n - 29.0) / 90.0
    return float((tp - mu) / math.sqrt(max(var, 1e-12)))


@dataclass
class ForecastabilityReport:
    """Structured 17-metric pre-modeling forecastability diagnostic report."""

    n_obs: int
    season_length: int
    fano_pi_max: float
    permutation_entropy: float
    weighted_permutation_entropy: float
    spectral_entropy: float
    foreca_omega: float
    approximate_entropy: float
    sample_entropy: float
    lempel_ziv_complexity: float
    spectral_flatness: float
    acf_energy: float
    ljung_box_q: float
    trend_strength: float
    seasonal_strength: float
    adi: float
    cv2: float
    demand_quadrant: str
    hurst_exponent: float
    snr_db: float
    naive_skill_ratio: float
    turning_point_z: float
    zero_share: float
    excess_kurtosis: float
    regime: str

    def summary(self) -> str:
        return (
            f"ForecastabilityReport(n={self.n_obs}, m={self.season_length}, regime={self.regime!r})\n"
            f"  Fano Pi_max (m=3 perm states): {self.fano_pi_max:.3f}\n"
            f"  ForeCA Omega (1 - H_spec)    : {self.foreca_omega:.3f} (H_spec={self.spectral_entropy:.3f}, flatness={self.spectral_flatness:.3f})\n"
            f"  Permutation Entropy (norm)   : {self.permutation_entropy:.3f} (weighted={self.weighted_permutation_entropy:.3f})\n"
            f"  ApEn / SampEn / LZC          : {self.approximate_entropy:.3f} / {self.sample_entropy:.3f} / {self.lempel_ziv_complexity:.3f}\n"
            f"  Trend F_T / Seasonal F_S     : {self.trend_strength:.3f} / {self.seasonal_strength:.3f}\n"
            f"  ACF Energy / Ljung-Box Q     : {self.acf_energy:.3f} / {self.ljung_box_q:.1f}\n"
            f"  Intermittency (ADI / CV^2)   : {self.adi:.2f} / {self.cv2:.2f} [{self.demand_quadrant}] (zeros={self.zero_share:.1%})\n"
            f"  Hurst / SNR(dB) / NaiveSkill : {self.hurst_exponent:.3f} / {self.snr_db:.2f} dB / {self.naive_skill_ratio:.3f}\n"
            f"  Turning-Point Z / Kurtosis   : {self.turning_point_z:.2f} / {self.excess_kurtosis:.2f}"
        )


def assess_forecastability(y: Any, season_length: int = 1, order: int = 3) -> ForecastabilityReport:
    """Compute the complete 17-metric ForecastabilityReport for a 1D time series."""
    arr = _clean_series(y)
    pe = permutation_entropy(arr, order=order, normalize=True)
    wpe = weighted_permutation_entropy(arr, order=order, normalize=True)
    se = spectral_entropy(arr, normalize=True)
    omega = 1.0 - se
    apen, sampen = _fused_apen_sampen(arr)
    lzc = lempel_ziv_complexity(arr)
    flat = spectral_flatness(arr)
    acf_e, q_lb = acf_signal_energy(arr, nlags=max(12, int(season_length)))
    ft, fs = trend_seasonal_strength(arr, season_length=season_length)
    adi, cv2, quad = intermittency_profile(arr)
    hurst = hurst_exponent(arr)
    snr_db, naive_skill = naive_skill_snr(arr, season_length=season_length)
    tp_z = turning_point_zscore(arr)
    zero_share = float(np.mean(np.abs(arr) <= 1e-12))

    # Exact Fano predictability ceiling on the order! ordinal symbol alphabet
    n_states = math.factorial(int(order))
    h_bits = pe * math.log2(n_states)
    pi_max = fano_predictability_bound(h_bits, n_states=n_states)

    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    kurt = float(np.mean(((arr - mu) / sd) ** 4) - 3.0) if sd > 1e-12 else 0.0

    # Regime classification
    if quad in {"intermittent", "lumpy"} and zero_share >= 0.25:
        regime = "intermittent_lumpy"
    elif omega >= 0.35 or max(ft, fs) >= 0.65:
        regime = "highly_forecastable"
    elif omega >= 0.12 or max(ft, fs) >= 0.30 or q_lb >= 25.0:
        regime = "moderately_forecastable"
    else:
        regime = "near_white_noise"

    return ForecastabilityReport(
        n_obs=int(arr.size),
        season_length=int(season_length),
        fano_pi_max=pi_max,
        permutation_entropy=pe,
        weighted_permutation_entropy=wpe,
        spectral_entropy=se,
        foreca_omega=omega,
        approximate_entropy=apen,
        sample_entropy=sampen,
        lempel_ziv_complexity=lzc,
        spectral_flatness=flat,
        acf_energy=acf_e,
        ljung_box_q=q_lb,
        trend_strength=ft,
        seasonal_strength=fs,
        adi=adi,
        cv2=cv2,
        demand_quadrant=quad,
        hurst_exponent=hurst,
        snr_db=snr_db,
        naive_skill_ratio=naive_skill,
        turning_point_z=tp_z,
        zero_share=zero_share,
        excess_kurtosis=kurt,
        regime=regime,
    )
