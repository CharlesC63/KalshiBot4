"""v2 calibration package — Stages 1–5.

Stage 1: Seasonal EMOS    — :mod:`kalshibot4.shared.calibration.v2.seasonal`
Stage 2: Microclimate     — :mod:`kalshibot4.shared.calibration.v2.microclimate`
Stage 3: Regime-dependent — :mod:`kalshibot4.shared.calibration.v2.regimes`
Stage 4: EMOS-GB          — :mod:`kalshibot4.shared.calibration.v2.gbm`
Stage 5: Non-Gaussian     — :mod:`kalshibot4.shared.calibration.v2.distributions`

Public API (stable):
    fit_seasonal       — Stage 1 fit
    predict_seasonal   — Stage 1 predict
    SeasonalEMOSConfig — Stage 1 config dataclass
    predict_v2         — unified dispatcher for all stages
"""

from __future__ import annotations

from kalshibot4.shared.calibration.v2.predict import predict_v2
from kalshibot4.shared.calibration.v2.seasonal import (
    SeasonalEMOSConfig,
    fit_seasonal,
    predict_seasonal,
)

__all__ = [
    "SeasonalEMOSConfig",
    "fit_seasonal",
    "predict_seasonal",
    "predict_v2",
]
