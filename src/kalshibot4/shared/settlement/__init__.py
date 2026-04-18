"""Settlement intelligence — bridge forecasts to Kalshi market settlement probabilities.

Two modules:
  - `parsing`: pure ticker/title parser → `MarketStructure` (lookup tables,
     comparison types, station resolution). No numpy, no stats.
  - `intelligence`: the probability computation pipeline — ASOS rounding,
     DST windows, NWS bias — taking a calibrated Gaussian forecast and
     returning P(market settles YES).
"""

from __future__ import annotations

from .intelligence import (
    HARDCODED_BIAS_TABLE,
    STATION_BIAS_OVERRIDES,
    SettlementProbability,
    apply_asos_range_correction,
    apply_asos_rounding_correction,
    compute_settlement_probability,
    get_dst_observation_window,
    get_nws_bias_correction,
)
from .parsing import (
    CITY_TO_ICAO,
    STATION_TIMEZONE,
    TICKER_PREFIX_TO_ICAO,
    ComparisonType,
    MarketStructure,
    SettlementSource,
    parse_kalshi_market_structure,
)

__all__ = [
    "CITY_TO_ICAO",
    "HARDCODED_BIAS_TABLE",
    "STATION_BIAS_OVERRIDES",
    "STATION_TIMEZONE",
    "TICKER_PREFIX_TO_ICAO",
    "ComparisonType",
    "MarketStructure",
    "SettlementProbability",
    "SettlementSource",
    "apply_asos_range_correction",
    "apply_asos_rounding_correction",
    "compute_settlement_probability",
    "get_dst_observation_window",
    "get_nws_bias_correction",
    "parse_kalshi_market_structure",
]
