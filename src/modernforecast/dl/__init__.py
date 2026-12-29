"""Deep learning, transformer, representation & continuous-time forecasters.

Provides:
- Pure-NumPy analytical & conformalized forecasters (zero PyTorch required):
  ``RevIN``, ``DLinearForecaster``, ``TSMixerForecaster``, ``PatchAttentionForecaster``,
  ``TS2VecEncoder``, ``NeuralODEForecaster``, ``STGNNForecaster``, plus lazily
  re-exported analytical ``NBEATS`` and ``NHITS``.
- Optional ``[dl]`` PyTorch wrappers calibrated strictly out-of-sample:
  ``PatchTSTForecaster``, ``iTransformerForecaster``, ``DeepQuantileForecaster``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from modernforecast.dl.numpy_models import (
    DLinearForecaster,
    NeuralODEForecaster,
    PatchAttentionForecaster,
    RevIN,
    STGNNForecaster,
    TS2VecEncoder,
    TSMixerForecaster,
)
from modernforecast.dl.torch_models import (
    DeepQuantileForecaster,
    DLForecastOutput,
    PatchTSTForecaster,
    iTransformerForecaster,
)

if TYPE_CHECKING:
    from conformalforecasting.nbeats import (
        ConformalNBEATS as NBEATS,
    )
    from conformalforecasting.nbeats import (
        ConformalNBEATSConfig as NBEATSConfig,
    )
    from conformalforecasting.nbeats import (
        ConformalNHITS as NHITS,
    )
    from conformalforecasting.nbeats import (
        ConformalNHITSConfig as NHITSConfig,
    )

_ANALYTICAL_EXPORTS = {
    "NBEATS": ("conformalforecasting.nbeats", "ConformalNBEATS"),
    "NBEATSConfig": ("conformalforecasting.nbeats", "ConformalNBEATSConfig"),
    "NHITS": ("conformalforecasting.nbeats", "ConformalNHITS"),
    "NHITSConfig": ("conformalforecasting.nbeats", "ConformalNHITSConfig"),
}

__all__ = [
    "NBEATS",
    "NHITS",
    "DLForecastOutput",
    "DLinearForecaster",
    "DeepQuantileForecaster",
    "NBEATSConfig",
    "NHITSConfig",
    "NeuralODEForecaster",
    "PatchAttentionForecaster",
    "PatchTSTForecaster",
    "RevIN",
    "STGNNForecaster",
    "TS2VecEncoder",
    "TSMixerForecaster",
    "iTransformerForecaster",
]


def __getattr__(name: str) -> Any:
    if name in _ANALYTICAL_EXPORTS:
        mod_path, cls_name = _ANALYTICAL_EXPORTS[name]
        mod = importlib.import_module(mod_path)
        obj = getattr(mod, cls_name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module 'modernforecast.dl' has no attribute {name!r}")
