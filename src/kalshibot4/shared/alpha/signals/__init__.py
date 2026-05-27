"""All nine KB4 alpha signals as pure `AlphaSignal` constants.

Importing this module has no side effects — no auto-registration. Agents
call `register_default_signals(registry)` from `shared.alpha` to wire these
into an `AlphaRegistry` instance.
"""

from __future__ import annotations

from kalshibot4.shared.alpha.registry import AlphaSignal
from kalshibot4.shared.alpha.signals.asos_rounding import SIGNAL as ASOS_ROUNDING
from kalshibot4.shared.alpha.signals.candidates.cand_ratio_lead_time_days_hour_local_city import (
    SIGNAL as CAND_RATIO_LEAD_TIME_DAYS_HOUR_LOCAL_CITY,
)
from kalshibot4.shared.alpha.signals.candidates.cand_ratio_mid_prob_lead_time_days import (
    SIGNAL as CAND_RATIO_MID_PROB_LEAD_TIME_DAYS,
)
from kalshibot4.shared.alpha.signals.emos_edge import SIGNAL as EMOS_EDGE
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
    EMOS_EDGE,
    GFS_ECMWF_DIVERGENCE,
    NBM_BIAS,
    METAR_MOMENTUM,
    ASOS_ROUNDING,
    SETTLEMENT_HOUR,
    INTRADAY_TREND,
    STALE_MARKET_DETECTOR,
    OPENING_ODDS,
    CAND_RATIO_LEAD_TIME_DAYS_HOUR_LOCAL_CITY,
    CAND_RATIO_MID_PROB_LEAD_TIME_DAYS,
]

__all__ = [
    "ALL_SIGNALS",
    "ASOS_ROUNDING",
    "CAND_RATIO_LEAD_TIME_DAYS_HOUR_LOCAL_CITY",
    "CAND_RATIO_MID_PROB_LEAD_TIME_DAYS",
    "EMOS_EDGE",
    "GFS_ECMWF_DIVERGENCE",
    "INTRADAY_TREND",
    "METAR_MOMENTUM",
    "NBM_BIAS",
    "OPENING_ODDS",
    "SETTLEMENT_HOUR",
    "STALE_MARKET_DETECTOR",
]
