"""Pure-function risk checks + Kelly sizing.

All functions are stateless — the agent hydrates state from Redis and
passes it in. No file persistence; no instance state.
"""

from __future__ import annotations

from kalshibot4.shared.risk.controls import (
    CONSECUTIVE_LOSS_PAUSE,
    DAILY_DEPLOY_CAP_PCT,
    DAILY_LOSS_LIMIT_PCT,
    DRAWDOWN_CAUTION_PCT,
    DRAWDOWN_HALT_PCT,
    DRAWDOWN_REDUCE_PCT,
    MAX_PER_CITY_PCT,
    WEEKLY_LOSS_LIMIT_PCT,
    CanTradeDecision,
    DeploymentDecision,
    LiveRiskState,
    can_trade,
    check_deployment_limits,
    get_size_multiplier,
)
from kalshibot4.shared.risk.conviction import (
    CITY_OVERRIDES,
    MIN_CONVICTION,
    ConvictionResult,
    score,
)
from kalshibot4.shared.risk.kelly import (
    KALSHI_MAKER_FEE,
    KALSHI_TAKER_FEE,
    KELLY_FRACTION,
    BetOpportunity,
    KellyResult,
    SizedOrder,
    apply_risk_controls,
    compute_fee_aware_kelly,
    compute_portfolio_kelly,
    compute_single_bet_kelly,
)
from kalshibot4.shared.risk.trade_filter import (
    MAX_BRACKETS_PER_CITY_DATE,
    MAX_CONCURRENT_POSITIONS,
    MAX_COST_PER_CONTRACT,
    FilterResult,
    check,
)

__all__ = [
    "CITY_OVERRIDES",
    "CONSECUTIVE_LOSS_PAUSE",
    "DAILY_DEPLOY_CAP_PCT",
    "DAILY_LOSS_LIMIT_PCT",
    "DRAWDOWN_CAUTION_PCT",
    "DRAWDOWN_HALT_PCT",
    "DRAWDOWN_REDUCE_PCT",
    "KALSHI_MAKER_FEE",
    "KALSHI_TAKER_FEE",
    "KELLY_FRACTION",
    "MAX_BRACKETS_PER_CITY_DATE",
    "MAX_CONCURRENT_POSITIONS",
    "MAX_COST_PER_CONTRACT",
    "MAX_PER_CITY_PCT",
    "MIN_CONVICTION",
    "WEEKLY_LOSS_LIMIT_PCT",
    "BetOpportunity",
    "CanTradeDecision",
    "ConvictionResult",
    "DeploymentDecision",
    "FilterResult",
    "KellyResult",
    "LiveRiskState",
    "SizedOrder",
    "apply_risk_controls",
    "can_trade",
    "check",
    "check_deployment_limits",
    "compute_fee_aware_kelly",
    "compute_portfolio_kelly",
    "compute_single_bet_kelly",
    "get_size_multiplier",
    "score",
]
