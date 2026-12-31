# Foundation models, tokenizers, GIFT-Eval scorecard & routing

Pure-NumPy tokenizers for Chronos and TimesFM/Moirai architectures, contamination-aware GIFT-Eval aggregation, an FVA + HLN Diebold–Mariano routing gate, and zero-download lazy conformal wrappers around official time-series foundation models.

| | |
|---|---|
| **Use it when** | Inspecting foundation-model tokenization mechanics, auditing zero-shot benchmarks for pretraining contamination, deciding whether a foundation model earns its latency cost over statistical/ML baselines, or wrapping Chronos, TimesFM, Moirai, or TabPFN-TS in strictly causal finite-sample conformal intervals. |
| **Dependencies** | Tokenizers, `GIFTEvalScorecard`, `FoundationRouter`, `diagnose_regime_shift`, and all wrappers with injectable `predictor=` require **core only** (`numpy`). Loading default upstream checkpoints requires the respective optional runtime (`chronos-forecasting`, `timesfm`, `uni2ts`, `tabpfn-time-series` + `torch`). Zero weights are ever downloaded on import. |
| **In the library** | `modernforecast.foundation`: `MeanScaleTokenizer`, `PatchSequenceTokenizer`, `GIFTEvalEntry`, `GIFTEvalScorecard`, `FoundationRouter`, `FoundationRouteDecision`, `ChronosConformal`, `TimesFMConformal`, `MoiraiConformal`, `TabPFNTSConformal`, `FoundationForecastOutput`, `diagnose_regime_shift` |
| **Companion book** | *Mastering Modern Time Series Forecasting, 2nd Ed.*, Vol. III, Ch. 4–8 |

## Engines & governance

### Tokenizers (`MeanScaleTokenizer`, `PatchSequenceTokenizer`)

- **`MeanScaleTokenizer(n_bins=4096, bound=15.0)`:** Implements Chronos-style causal mean-absolute scaling $s = \frac{1}{C}\sum_{t=1}^{C}|y_t|$ (defaulting to `1.0` on all-zero contexts), uniform quantization across $[-\text{bound}, +\text{bound}]$, exact de-quantization, quantization MAE, and empirical Shannon token entropy (`token_entropy_bits`).
- **`PatchSequenceTokenizer(patch_len=32, output_patch_len=128)`:** Left-pads context to a multiple of `patch_len`, constructs `(patches, pad_mask, causal_mask)` with a strict upper-triangular future-attention mask, and computes autoregressive decode steps (`autoregressive_decode_steps(horizon)`).

### Leakage-aware GIFT-Eval scorecard (`GIFTEvalScorecard`)

Enforces two benchmark integrity laws:

1. Aggregates relative metrics ($\text{model} / \text{SeasonalNaive}$) strictly via **geometric mean** across datasets and frequencies (preventing outlier ratios from distorting arithmetic means).
2. Excludes every cell marked `leaked_in_pretraining=True` from the zero-shot leaderboard (`exclude_contaminated=True`) and reports contamination counts separately.

### Production routing gate (`FoundationRouter`)

Decides per series whether a foundation model justifies its inference cost using strictly observable prefix diagnostics:

1. `near_white_noise` series $\to$ `StatisticalBaseline` (no neural/FM compute wasted).
2. Short-history series (`T < min_history_for_dl`) with positive FVA $\ge$ `min_fva` $\to$ `FoundationZeroShot`.
3. History-rich series $\to$ promotes `FoundationZeroShot` over `StatisticalOrML` **only** if both `fva >= min_fva` and one-sided Student-$t$ HLN Diebold–Mariano significance (`dm_stat < 0`, `p_value < 2 * dm_alpha`) hold.

### Zero-download conformal wrappers

`ChronosConformal`, `TimesFMConformal`, `MoiraiConformal`, and `TabPFNTSConformal` wrap any `(context, h) -> preds` point or `(n_samples, h)` sample-draw callable (or official upstream checkpoints loaded lazily on demand) in rolling-origin `HorizonAdaptiveConformal` intervals with volatility-shift monitoring (`diagnose_regime_shift` -> `regime_shift_flag`, `volatility_shift_ratio`).

## Minimal example

```python
import numpy as np
from modernforecast.foundation import (
    ChronosConformal,
    FoundationRouter,
    GIFTEvalEntry,
    GIFTEvalScorecard,
    MeanScaleTokenizer,
    PatchSequenceTokenizer,
)

rng = np.random.default_rng(31)
y = 100.0 + 15.0 * np.sin(2.0 * np.pi * np.arange(120) / 12.0) + rng.normal(0.0, 1.0, 120)

# 1) Chronos-style mean-scale tokenization & entropy
tok = MeanScaleTokenizer(n_bins=4096, bound=15.0)
ids, scale = tok.encode(y)
print("Quantization MAE:", round(tok.quantization_mae(y), 4), "Entropy (bits):", round(tok.token_entropy_bits(ids), 2))

# 2) Patch tokenization with causal attention mask
ptok = PatchSequenceTokenizer(patch_len=16, output_patch_len=32)
patches, pad_mask, causal_mask = ptok.patchify(y[:50])
print("Patches shape:", patches.shape, "Decode passes for h=48:", ptok.autoregressive_decode_steps(48))

# 3) Contamination-aware GIFT-Eval scorecard
summary = GIFTEvalScorecard([
    GIFTEvalEntry("retail_wk", "W", 12, 0.80, 1.00, 0.75, 1.00, leaked_in_pretraining=False),
    GIFTEvalEntry("energy_hr", "H", 24, 0.90, 1.00, 0.85, 1.00, leaked_in_pretraining=False),
    GIFTEvalEntry("leaked_ds", "D", 14, 0.10, 1.00, 0.10, 1.00, leaked_in_pretraining=True),
]).summarize(exclude_contaminated=True)
print("Clean gmean rel-MASE:", round(summary["gmean_rel_mase"], 4), "Contaminated:", summary["n_contaminated"])

# 4) Causal conformal wrapper with injectable predictor (zero weight download)
def mock_sample_fm(ctx: np.ndarray, h: int) -> np.ndarray:
    return np.repeat(ctx[-12:][:h][None, :], 16, axis=0) + rng.normal(0.0, 0.5, size=(16, h))

fc = ChronosConformal(predictor=mock_sample_fm, min_context=24, n_cal_origins=24).fit(y[:108]).forecast(h=6, level=[80, 90])
print("Regime shift flag:", fc.regime_shift_flag, "Preds:", np.round(fc.predictions, 2))

# 5) Production FVA + HLN DM routing gate
decision = FoundationRouter(min_history_for_dl=48, min_fva=0.02, dm_alpha=0.05).evaluate_route(
    y_prefix=y[:96],
    y_val_true=y[96:120],
    pred_baseline=np.full(24, y[95]),
    pred_foundation=y[84:108],
    h=1,
    season_length=12,
)
print("Route decision:", decision.selected_tier, "promote:", decision.promote_foundation)
```

## More

- Full signatures & wrapper options: [API reference](../api.md#foundation-models)
