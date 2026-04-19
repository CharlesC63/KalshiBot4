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

Predict-API convention (see GitHub issue #7)
--------------------------------------------
Each per-stage prediction surface is exposed in two flavours:

* Low-level ``predict_*`` functions (``predict_seasonal``,
  ``predict_microclimate``, ``predict_gbm``, ``predict_per_regime``,
  ``predict_non_gaussian``) return lightweight tuples — ``(mu, sigma)`` for
  the Gaussian stages, ``(mu, sigma, regime)`` for :func:`predict_per_regime`,
  and a scalar threshold-exceedance probability for
  :func:`predict_non_gaussian`. These are the **hot-path** surfaces used by
  fit/optimizer loops and CRPS evaluation where a ``CalibratedForecast``
  allocation per call would be wasteful.

* Sibling ``predict_*_as_forecast`` functions (and the top-level
  :func:`predict_v2` dispatcher) return
  :class:`kalshibot4.shared.models.CalibratedForecast` — the external,
  Redis-written contract consumed by Agent 1 / Agent 2. These wrappers
  delegate to the tuple predictors and share the dispatcher's
  :func:`_make_forecast` helper so the schema (sigma floor, ``params_used``,
  station, raw-ensemble passthrough) is byte-for-byte identical across
  every surface.

Callers bypassing :func:`predict_v2` should prefer the ``_as_forecast``
sibling for the stage they know they are on. Tuple predictors remain the
correct choice inside inner numerical loops.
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
