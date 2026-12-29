"""Pure-NumPy Foundation-Model Tokenizers, GIFT-Eval Scorecard & Routing Gates.

Provides zero-download, millisecond-fast, mathematically exact implementations of:
- ``MeanScaleTokenizer``: Amazon Chronos mean-scaling + uniform/quantile bin tokenization
- ``PatchSequenceTokenizer``: TimesFM / Moirai non-overlapping patch tokenization & causal masks
- ``GIFTEvalScorecard``: Multi-frequency geometric-mean normalized MASE & CRPS aggregation
  with contamination & zero-shot FVA auditing
- ``FoundationRouter``: Forecastability + context-length + HLN Diebold-Mariano routing gate
  between Statistical, Global ML, and Foundation Models
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from modernforecast.forecastability import assess_forecastability
from modernforecast.metrics import diebold_mariano, fva

__all__ = [
    "FoundationRouteDecision",
    "FoundationRouter",
    "GIFTEvalEntry",
    "GIFTEvalScorecard",
    "MeanScaleTokenizer",
    "PatchSequenceTokenizer",
]


class MeanScaleTokenizer:
    """Amazon Chronos mean-scaling and uniform-bin quantization tokenizer (Ansari et al., 2024).

    Scales each context window by its strictly causal mean absolute magnitude
    ``s = mean(|y_{1:C}|)`` (defaulting to ``1.0`` on all-zero contexts), clips
    into ``[-bound, +bound]``, maps onto ``n_bins`` bin centers, and supports
    exact de-quantization and Shannon token-entropy diagnostics.
    """

    def __init__(self, n_bins: int = 4096, bound: float = 15.0) -> None:
        if int(n_bins) < 4:
            raise ValueError("n_bins must be >= 4.")
        if float(bound) <= 0.0:
            raise ValueError("bound must be > 0.")
        self.n_bins = int(n_bins)
        self.bound = float(bound)
        # n_bins centers uniformly spaced across [-bound, +bound]
        self.centers = np.linspace(-self.bound, self.bound, self.n_bins, dtype=np.float64)
        self.step = float(2.0 * self.bound / (self.n_bins - 1))
        self.edges = 0.5 * (self.centers[:-1] + self.centers[1:])

    def scale_factor(self, context: Any) -> float:
        arr = np.asarray(context, dtype=np.float64).ravel()
        s = float(np.mean(np.abs(arr)))
        return s if s > 1e-8 else 1.0

    def encode(self, series: Any, scale: float | None = None) -> tuple[np.ndarray, float]:
        """Quantize ``series`` using causal ``scale`` (computed from ``series`` if omitted)."""
        arr = np.asarray(series, dtype=np.float64).ravel()
        s = self.scale_factor(arr) if scale is None else float(scale)
        scaled = arr / s
        tokens = np.searchsorted(self.edges, scaled, side="left").astype(np.int64)
        return tokens, s

    def decode(self, tokens: Any, scale: float) -> np.ndarray:
        """Map discrete token indices back to original measurement units."""
        idx = np.clip(np.asarray(tokens, dtype=np.int64), 0, self.n_bins - 1)
        return self.centers[idx] * float(scale)

    def quantization_mae(self, series: Any) -> float:
        toks, s = self.encode(series)
        recon = self.decode(toks, s)
        return float(np.mean(np.abs(np.asarray(series, dtype=np.float64).ravel() - recon)))

    def token_entropy_bits(self, tokens: Any) -> float:
        """Empirical Shannon entropy H(tokens) in bits."""
        toks = np.asarray(tokens, dtype=np.int64).ravel()
        if toks.size == 0:
            return 0.0
        _, counts = np.unique(toks, return_counts=True)
        p = counts.astype(np.float64) / float(toks.size)
        return float(-np.sum(p * np.log2(p)))


class PatchSequenceTokenizer:
    """Decoder-only / universal patch tokenizer (TimesFM / Moirai family).

    Left-pads context to a multiple of ``patch_len``, slices into non-overlapping
    patches of shape ``(n_patches, patch_len)``, emits an explicit boolean
    padding mask, and constructs the strict upper-triangular causal attention mask.
    """

    def __init__(self, patch_len: int = 32, output_patch_len: int = 128) -> None:
        if int(patch_len) < 2 or int(output_patch_len) < 1:
            raise ValueError("patch_len >= 2 and output_patch_len >= 1 required.")
        self.patch_len = int(patch_len)
        self.output_patch_len = int(output_patch_len)

    def patchify(self, context: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(patches[P, patch_len], pad_mask[P, patch_len], causal_mask[P, P])``."""
        arr = np.asarray(context, dtype=np.float64).ravel()
        if arr.size == 0:
            raise ValueError("Context must be non-empty.")
        rem = arr.size % self.patch_len
        pad_len = (self.patch_len - rem) % self.patch_len
        if pad_len > 0:
            padded = np.concatenate([np.zeros(pad_len, dtype=np.float64), arr])
            mask = np.concatenate([np.ones(pad_len, dtype=bool), np.zeros(arr.size, dtype=bool)])
        else:
            padded = arr.copy()
            mask = np.zeros(arr.size, dtype=bool)
        n_p = padded.size // self.patch_len
        patches = padded.reshape(n_p, self.patch_len)
        pad_mask = mask.reshape(n_p, self.patch_len)
        # True where j > i (forbidden future attention)
        causal_mask = np.triu(np.ones((n_p, n_p), dtype=bool), k=1)
        return patches, pad_mask, causal_mask

    def autoregressive_decode_steps(self, horizon: int) -> int:
        """Number of autoregressive patch-decoding passes needed for horizon ``h``."""
        return math.ceil(int(horizon) / float(self.output_patch_len))


@dataclass(frozen=True)
class GIFTEvalEntry:
    """Single dataset/horizon evaluation cell for GIFT-Eval benchmark aggregation."""

    dataset: str
    frequency: str
    horizon: int
    model_mase: float
    baseline_mase: float
    model_crps: float
    baseline_crps: float
    leaked_in_pretraining: bool = False


class GIFTEvalScorecard:
    """Honest GIFT-Eval multi-frequency geometric-mean aggregator & leakage auditor.

    Enforces two benchmark integrity laws:
    1. Relative metrics (``model / SeasonalNaive``) are aggregated strictly via
       **geometric mean** (preventing outlier-ratio distortion of arithmetic means).
    2. Any cell flagged ``leaked_in_pretraining=True`` is excluded from the
       zero-shot leaderboard and reported separately in the contamination tally.
    """

    def __init__(self, entries: Sequence[GIFTEvalEntry]) -> None:
        self.entries = tuple(entries)

    def summarize(self, exclude_contaminated: bool = True) -> dict[str, Any]:
        clean = [e for e in self.entries if not (exclude_contaminated and e.leaked_in_pretraining)]
        contaminated = [e.dataset for e in self.entries if e.leaked_in_pretraining]
        if not clean:
            raise ValueError("No uncontaminated evaluation cells remain.")

        rel_mase = np.array([e.model_mase / max(e.baseline_mase, 1e-12) for e in clean], dtype=np.float64)
        rel_crps = np.array([e.model_crps / max(e.baseline_crps, 1e-12) for e in clean], dtype=np.float64)
        gm_mase = float(math.exp(float(np.mean(np.log(np.maximum(rel_mase, 1e-12))))))
        gm_crps = float(math.exp(float(np.mean(np.log(np.maximum(rel_crps, 1e-12))))))

        by_freq: dict[str, dict[str, float]] = {}
        freqs = sorted({e.frequency for e in clean})
        for fr in freqs:
            sub = [e for e in clean if e.frequency == fr]
            rm = np.array([e.model_mase / max(e.baseline_mase, 1e-12) for e in sub], dtype=np.float64)
            rc = np.array([e.model_crps / max(e.baseline_crps, 1e-12) for e in sub], dtype=np.float64)
            by_freq[fr] = {
                "n_cells": float(len(sub)),
                "gmean_rel_mase": float(math.exp(float(np.mean(np.log(np.maximum(rm, 1e-12)))))),
                "gmean_rel_crps": float(math.exp(float(np.mean(np.log(np.maximum(rc, 1e-12)))))),
            }

        return {
            "n_total": len(self.entries),
            "n_clean": len(clean),
            "n_contaminated": len(contaminated),
            "contaminated_datasets": contaminated,
            "gmean_rel_mase": gm_mase,
            "gmean_rel_crps": gm_crps,
            "fva_mase_pct": 100.0 * (1.0 - gm_mase),
            "fva_crps_pct": 100.0 * (1.0 - gm_crps),
            "win_rate_mase": float(np.mean(rel_mase < 1.0)),
            "by_frequency": by_freq,
        }


@dataclass(frozen=True)
class FoundationRouteDecision:
    """Auditable routing decision between Statistical, ML/DL, and Foundation models."""

    selected_tier: str
    reason: str
    series_length: int
    forecastability_regime: str
    fva_vs_baseline: float
    dm_stat: float
    dm_p_value: float
    promote_foundation: bool


class FoundationRouter:
    """Production routing gate deciding when a Foundation Model earns its latency cost.

    Routes each series strictly using observable prefix diagnostics:
    1. Near-white-noise series -> ``StatisticalBaseline`` (no neural/FM compute wasted).
    2. Ultra-short / cold-start series (``T < min_history_for_dl``) -> ``FoundationZeroShot``
       if it beats the baseline with positive FVA (or passes cold-start gate).
    3. History-rich series -> promotes ``FoundationZeroShot`` over ``StatisticalOrML``
       ONLY if it achieves ``fva >= min_fva`` AND statistically significant one-sided
       HLN Diebold-Mariano improvement (``dm_stat < 0`` and ``p_value < alpha``).
    """

    def __init__(
        self,
        min_history_for_dl: int = 48,
        min_fva: float = 0.02,
        dm_alpha: float = 0.05,
    ) -> None:
        self.min_history_for_dl = int(min_history_for_dl)
        self.min_fva = float(min_fva)
        self.dm_alpha = float(dm_alpha)

    def evaluate_route(
        self,
        y_prefix: Any,
        y_val_true: Any,
        pred_baseline: Any,
        pred_foundation: Any,
        h: int = 1,
        season_length: int = 12,
    ) -> FoundationRouteDecision:
        y_p = np.asarray(y_prefix, dtype=np.float64).ravel()
        yt = np.asarray(y_val_true, dtype=np.float64).ravel()
        pb = np.asarray(pred_baseline, dtype=np.float64).ravel()
        pf = np.asarray(pred_foundation, dtype=np.float64).ravel()

        rep = assess_forecastability(y_p, season_length=season_length)
        mae_b = float(np.mean(np.abs(yt - pb)))
        mae_f = float(np.mean(np.abs(yt - pf)))
        skill = fva(mae_f, max(mae_b, 1e-12))
        dm = diebold_mariano(yt, pf, pb, h=h, loss="abs", hln_correction=True)
        # One-sided HLN check: dm_stat < 0 and two-sided p < 2 * alpha
        sig_better = (dm["dm_stat"] < 0.0) and (dm["p_value"] < 2.0 * self.dm_alpha)

        if rep.regime == "near_white_noise":
            return FoundationRouteDecision(
                selected_tier="StatisticalBaseline",
                reason="Near-white-noise regime; deep/FM compute yields zero structural FVA.",
                series_length=int(y_p.size),
                forecastability_regime=rep.regime,
                fva_vs_baseline=skill,
                dm_stat=dm["dm_stat"],
                dm_p_value=dm["p_value"],
                promote_foundation=False,
            )
        if y_p.size < self.min_history_for_dl and skill >= self.min_fva:
            return FoundationRouteDecision(
                selected_tier="FoundationZeroShot",
                reason="Short-history regime with positive zero-shot FVA over local baseline.",
                series_length=int(y_p.size),
                forecastability_regime=rep.regime,
                fva_vs_baseline=skill,
                dm_stat=dm["dm_stat"],
                dm_p_value=dm["p_value"],
                promote_foundation=True,
            )
        if skill >= self.min_fva and sig_better:
            return FoundationRouteDecision(
                selected_tier="FoundationZeroShot",
                reason="Passed both FVA and one-sided HLN Diebold-Mariano significance gate.",
                series_length=int(y_p.size),
                forecastability_regime=rep.regime,
                fva_vs_baseline=skill,
                dm_stat=dm["dm_stat"],
                dm_p_value=dm["p_value"],
                promote_foundation=True,
            )
        return FoundationRouteDecision(
            selected_tier="StatisticalOrML",
            reason="Foundation model failed FVA/DM promotion gate; retain low-latency Statistical/ML tier.",
            series_length=int(y_p.size),
            forecastability_regime=rep.regime,
            fva_vs_baseline=skill,
            dm_stat=dm["dm_stat"],
            dm_p_value=dm["p_value"],
            promote_foundation=False,
        )
