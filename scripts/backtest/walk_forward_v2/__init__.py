"""Dual walk-forward harness for the KB4 EMOS rebuild project.

This package provides a forecast-skill harness, a trading-PnL harness, and
a walk-forward driver that together evaluate calibration artifacts (v1
production today, v1.5/v2 candidates later) on the §4 backtest corpus.

The harness is read-only against production calibration. The decision-side
constants (``MAX_EDGE_ABS``, ``MIN_EDGE_PCT``, the ``mid_prob<0.15`` filter,
the v1 fitter source) are NOT modified by anything in this package.
"""

from .forecast_skill import compute_forecast_skill
from .trading_pnl import compute_trading_pnl

__all__ = ["compute_forecast_skill", "compute_trading_pnl"]
