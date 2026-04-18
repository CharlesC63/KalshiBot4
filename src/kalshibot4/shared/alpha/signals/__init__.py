"""All eight KB4 alpha signals as pure `AlphaSignal` constants.

Importing this module has no side effects — no auto-registration. Agents
call `register_default_signals(registry)` from `shared.alpha` to wire these
into an `AlphaRegistry` instance.
"""

from __future__ import annotations

from kalshibot4.shared.alpha.registry import AlphaSignal
from kalshibot4.shared.alpha.signals.asos_rounding import SIGNAL as ASOS_ROUNDING
from kalshibot4.shared.alpha.signals.intraday_trend import SIGNAL as INTRADAY_TREND
from kalshibot4.shared.alpha.signals.microstructure import (
    SIGNAL as STALE_MARKET_DETECTOR,
)
from kalshibot4.shared.alpha.signals.model_divergence import (
    SIGNAL as GFS_ECMWF_DIVERGENCE,
)
from kalshibot4.shared.alpha.signals.nbm_bias import SIGNAL as NBM_BIAS
from kalshibot4.shared.alpha.signals.observation import SIGNAL as METAR_MOMENTUM
from kalshibot4.shared.alpha.signals.opening_odds import SIGNAL as OPENING_ODDS
from kalshibot4.shared.alpha.signals.settlement_hour import SIGNAL as SETTLEMENT_HOUR

ALL_SIGNALS: list[AlphaSignal] = [
    GFS_ECMWF_DIVERGENCE,
    NBM_BIAS,
    METAR_MOMENTUM,
    ASOS_ROUNDING,
    SETTLEMENT_HOUR,
    INTRADAY_TREND,
    STALE_MARKET_DETECTOR,
    OPENING_ODDS,
]

__all__ = [
    "ALL_SIGNALS",
    "ASOS_ROUNDING",
    "GFS_ECMWF_DIVERGENCE",
    "INTRADAY_TREND",
    "METAR_MOMENTUM",
    "NBM_BIAS",
    "OPENING_ODDS",
    "SETTLEMENT_HOUR",
    "STALE_MARKET_DETECTOR",
]
