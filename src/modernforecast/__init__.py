"""modernforecast: Unified, mathematically verified Python forecasting stack.

Subpackages (lazily loaded via PEP 562 for <15 ms import latency)
-----------------------------------------------------------------
- ``modernforecast.beyond``: MiniROCKET classification, Sakoe-Chiba DTW & STOMP Matrix Profile (TSAD).
- ``modernforecast.causal``: Double ML elasticity with HAC SEs, Synthetic Control & Difference-in-Differences.
- ``modernforecast.conformal``: Exact rational finite-sample Vovk quantiles, Split Conformal, Horizon-Adaptive, unbounded ACI, EnbPI, CQR & causal certification.
- ``modernforecast.dl``: Pure-NumPy RevIN, DLinear, TSMixer, PatchAttention, TS2Vec, NeuralODE, STGNN, analytical N-BEATS/N-HiTS & optional PyTorch wrappers.
- ``modernforecast.forecastability``: 17-metric forecastability diagnostics + exact nonlinear Fano bound.
- ``modernforecast.foundation``: MeanScale/PatchSequence tokenizers, GIFT-Eval scorecard, FoundationRouter & lazy conformal wrappers for Chronos, TimesFM, Moirai & TabPFN-TS.
- ``modernforecast.hierarchical``: Bottom-Up, Top-Down, OLS, MinT (Schäfer-Strimmer shrinkage) & coherent Conformal reconciliation.
- ``modernforecast.metrics``: Strictly proper & scale-free metrics (MASE, RMSSE, WIS, CRPS, Pinball, FVA, exact Student-t HLN DM test) + strict rolling-origin backtesting.
- ``modernforecast.ml``: Leak-free temporal features, Direct/Recursive/DirRec/MIMO, Ridge/CatBoost/LightGBM/XGBoost forecasters & extrapolation diagnostics.
- ``modernforecast.mlops``: Cold-start donor pooling, retraining-cadence economics & champion/challenger shadow-mode gating.
- ``modernforecast.multivariate``: VAR with IRF/FEVD/Granger causality, Hamilton Markov-Switching AR & Conjugate Bayesian DLM.
- ``modernforecast.stats``: Fast baselines, classical/statistical, ETS, ARIMA, intermittent & MSSA models.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "1.0.0"

_SUBMODULES = {
    "beyond",
    "causal",
    "conformal",
    "dl",
    "forecastability",
    "foundation",
    "hierarchical",
    "metrics",
    "ml",
    "mlops",
    "multivariate",
    "stats",
}

__all__ = [
    "__version__",
    "beyond",
    "causal",
    "conformal",
    "dl",
    "forecastability",
    "foundation",
    "hierarchical",
    "metrics",
    "ml",
    "mlops",
    "multivariate",
    "stats",
]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"modernforecast.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module 'modernforecast' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _SUBMODULES)
