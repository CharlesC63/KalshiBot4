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
  5. Max cost per ticker per UTC day (defense-in-depth, default $10)
  6. Min contracts per order (5) — skip if min cost > 5% of bankroll
"""

from __future__ import annotations

from dataclasses import dataclass

KALSHI_TAKER_FEE = 0.07
MIN_NET_EDGE = 0.03

# Module-level defaults. Actual values are read via _get_limits() from Pydantic
# settings on every check(), so env vars (EnvironmentFile=/etc/kb4/kb4.env)
# take effect without code changes or redeploys.
MAX_CONCURRENT_POSITIONS = 5
MAX_BRACKETS_PER_CITY_DATE = 3
MAX_COST_PER_CONTRACT = 85
MIN_CONTRACTS = 5
# Per-ticker daily $ cap (defense-in-depth, see 2026-05-01 MIA incident).
MAX_COST_PER_TICKER_DOLLARS = 10.0


def _get_limits() -> tuple[int, int, int, int, float]:
    """Read limits from settings at call time so env overrides take effect.

    Falls back to module-level defaults if settings import fails.
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        return (
            int(_s.MAX_CONCURRENT_POSITIONS),
            int(_s.MAX_BRACKETS_PER_CITY_DATE),
            int(_s.MAX_COST_PER_CONTRACT),
            int(_s.MIN_CONTRACTS),
            float(_s.MAX_COST_PER_TICKER_DOLLARS),
        )
    except Exception:  # noqa: BLE001
        return (
            MAX_CONCURRENT_POSITIONS,
            MAX_BRACKETS_PER_CITY_DATE,
            MAX_COST_PER_CONTRACT,
            MIN_CONTRACTS,
            MAX_COST_PER_TICKER_DOLLARS,
        )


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
    ticker_deployed_cents: int = 0,
    proposed_cost_cents: int = 0,
) -> FilterResult:
    """Apply six filter layers. All state is passed in explicitly.

    Args:
        ticker_deployed_cents: cents already deployed against `ticker` today
            (since SoD). Pulled from `ticker_deployed_cents:{ticker}` in Redis.
        proposed_cost_cents: cents this order would add (price_cents * qty).
            If 0 (caller can't pre-compute), the cap rejects when the
            already-deployed amount alone exceeds the cap.
    """
    active_tickers = active_tickers or set()
    city_date_brackets = city_date_brackets or {}

    (
        max_concurrent,
        max_brackets,
        max_cost,
        min_contracts,
        max_cost_per_ticker_dollars,
    ) = _get_limits()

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

    if len(active_tickers) >= max_concurrent and ticker not in active_tickers:
        return FilterResult(
            passed=False,
            rejected_by="max_concurrent_positions",
            rejection_reason=(
                f"Already at {len(active_tickers)}/{max_concurrent} positions"
            ),
        )

    if city_date_brackets and city:
        settle_date = ticker.split("-")[1] if "-" in ticker else "UNK"
        bracket_key = f"{city}:{settle_date}"
        bracket_count = city_date_brackets.get(bracket_key, 0)
        if bracket_count >= max_brackets:
            return FilterResult(
                passed=False,
                rejected_by="bracket_limit",
                rejection_reason=(
                    f"{city} already has {bracket_count}/{max_brackets} "
                    f"brackets for {settle_date}"
                ),
            )

    if side == "YES":
        cost_per_contract = int(market_price_yes * 100)
    else:
        cost_per_contract = int((1.0 - market_price_yes) * 100)

    if cost_per_contract > max_cost:
        return FilterResult(
            passed=False,
            rejected_by="max_cost_per_contract",
            rejection_reason=(
                f"Cost {cost_per_contract}c > max {max_cost}c (bad risk/reward)"
            ),
        )

    # Layer 5: per-ticker daily $ cap (defense-in-depth).
    # Reject if (already deployed today) + (proposed) exceeds the cap.
    # When `proposed_cost_cents` is 0, the cap fires only on the already-
    # deployed total — still useful as a ceiling against the duplicate-orders
    # bug pattern observed on 2026-05-01.
    cap_cents = int(max_cost_per_ticker_dollars * 100)
    projected = int(ticker_deployed_cents) + max(0, int(proposed_cost_cents))
    if cap_cents > 0 and projected > cap_cents:
        return FilterResult(
            passed=False,
            rejected_by="max_cost_per_ticker",
            rejection_reason=(
                f"Per-ticker daily deploy ${projected / 100:.2f} would exceed "
                f"cap ${cap_cents / 100:.2f} "
                f"(already=${ticker_deployed_cents / 100:.2f}, "
                f"adding=${proposed_cost_cents / 100:.2f})"
            ),
        )

    if bankroll_cents > 0 and cost_per_contract > 0:
        min_cost = min_contracts * cost_per_contract
        if min_cost > bankroll_cents * 0.05:
            return FilterResult(
                passed=False,
                rejected_by="min_contracts_unaffordable",
                rejection_reason=(
                    f"Min {min_contracts} contracts @ {cost_per_contract}c = "
                    f"${min_cost / 100:.2f} > 5% of ${bankroll_cents / 100:.2f}"
                ),
            )

    return FilterResult(passed=True)
