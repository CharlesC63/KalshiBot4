"""Trade filter — multi-layer reject for low-quality trades.

Ported from KB3 `src/risk/trade_filter.py`. KB3 kept `_active_tickers` /
`_active_cities` as instance state on `TradeFilter`; KB4 accepts them as
parameters so the function is pure — Agent 2 hydrates both sets from
Redis on each tick.

Layers:
  1. Fee-adjusted edge gate (net edge > 3% after 7% Kalshi taker fee)
  2. Max concurrent positions (5)
  3. Per-city bracket limit (3 per city per settlement date)
  4. Max cost per contract (85c)
  5. Min contracts per order (5) — skip if min cost > 5% of bankroll
"""

from __future__ import annotations

from dataclasses import dataclass

KALSHI_TAKER_FEE = 0.07
MIN_NET_EDGE = 0.03

MAX_CONCURRENT_POSITIONS = 5
MAX_BRACKETS_PER_CITY_DATE = 3
MAX_COST_PER_CONTRACT = 85
MIN_CONTRACTS = 5


@dataclass
class FilterResult:
    passed: bool
    rejected_by: str = ""
    rejection_reason: str = ""


def _fee_drag(side: str, market_price_yes: float) -> float:
    if side == "YES":
        return KALSHI_TAKER_FEE * (1.0 - market_price_yes)
    if side == "NO":
        return KALSHI_TAKER_FEE * market_price_yes
    return KALSHI_TAKER_FEE * max(market_price_yes, 1.0 - market_price_yes)


def check(
    ticker: str,
    city: str,
    side: str,
    raw_edge: float,
    market_price_yes: float,
    bankroll_cents: int,
    active_tickers: set[str] | None = None,
    city_date_brackets: dict[str, int] | None = None,
) -> FilterResult:
    """Apply five filter layers. All state is passed in explicitly."""
    active_tickers = active_tickers or set()
    city_date_brackets = city_date_brackets or {}

    fee_drag = _fee_drag(side, market_price_yes)
    net_edge = raw_edge - fee_drag
    if net_edge <= MIN_NET_EDGE:
        return FilterResult(
            passed=False,
            rejected_by="fee_adjusted_edge",
            rejection_reason=(
                f"Net edge {net_edge:.1%} <= {MIN_NET_EDGE:.0%} "
                f"(raw={raw_edge:.1%}, fee_drag={fee_drag:.1%})"
            ),
        )

    if len(active_tickers) >= MAX_CONCURRENT_POSITIONS and ticker not in active_tickers:
        return FilterResult(
            passed=False,
            rejected_by="max_concurrent_positions",
            rejection_reason=(
                f"Already at {len(active_tickers)}/{MAX_CONCURRENT_POSITIONS} positions"
            ),
        )

    if city_date_brackets and city:
        settle_date = ticker.split("-")[1] if "-" in ticker else "UNK"
        bracket_key = f"{city}:{settle_date}"
        bracket_count = city_date_brackets.get(bracket_key, 0)
        if bracket_count >= MAX_BRACKETS_PER_CITY_DATE:
            return FilterResult(
                passed=False,
                rejected_by="bracket_limit",
                rejection_reason=(
                    f"{city} already has {bracket_count}/{MAX_BRACKETS_PER_CITY_DATE} "
                    f"brackets for {settle_date}"
                ),
            )

    if side == "YES":
        cost_per_contract = int(market_price_yes * 100)
    else:
        cost_per_contract = int((1.0 - market_price_yes) * 100)

    if cost_per_contract > MAX_COST_PER_CONTRACT:
        return FilterResult(
            passed=False,
            rejected_by="max_cost_per_contract",
            rejection_reason=(
                f"Cost {cost_per_contract}c > max {MAX_COST_PER_CONTRACT}c (bad risk/reward)"
            ),
        )

    if bankroll_cents > 0 and cost_per_contract > 0:
        min_cost = MIN_CONTRACTS * cost_per_contract
        if min_cost > bankroll_cents * 0.05:
            return FilterResult(
                passed=False,
                rejected_by="min_contracts_unaffordable",
                rejection_reason=(
                    f"Min {MIN_CONTRACTS} contracts @ {cost_per_contract}c = "
                    f"${min_cost / 100:.2f} > 5% of ${bankroll_cents / 100:.2f}"
                ),
            )

    return FilterResult(passed=True)
