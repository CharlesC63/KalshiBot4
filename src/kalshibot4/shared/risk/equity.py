"""Equity (cash + mark-to-market of open positions) computation.

**Why this exists:** drawdown must be computed from *total equity*, not from
cash. When capital is deployed into positions, cash drops — but equity is
unchanged (the cash just moved into contract inventory worth ~the same).

Using cash alone for drawdown produces a spurious "drawdown halt" that
forces the conviction threshold up (60 → 85) even though the bot hasn't
lost money. This module fixes that by marking positions to market.

Equity formula:

    equity_cents = cash_balance_cents
                 + sum(contracts * current_mark_cents  for each position)

Where `current_mark_cents` for a position is:

  1. `Position.market_price_cents` if the Kalshi positions API populated it
     (>0), else
  2. the caller-supplied `get_mark_fn(ticker, side)` (e.g. a WS orderbook
     cache), else
  3. `Position.avg_price_cents` — the fill price (conservative fallback:
     marks the position at what we paid for it, so equity === deployed
     capital and drawdown reflects only *realized* losses).

This fallback ladder is safe: an underestimate of current mark can only
understate equity (trigger *more* caution); an overestimate would hide
real drawdown. The fill-price fallback assumes "unknown mark ≈ entry" —
the most neutral choice we can make without live quotes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from loguru import logger

from kalshibot4.shared.redis import keys as K


class _PositionLike(Protocol):
    """Minimal shape we need from a Kalshi position.

    Matches `shared.kalshi.client.Position` but typed as a Protocol so
    tests can pass plain dataclasses / SimpleNamespaces without importing
    the real class.
    """

    ticker: str
    side: str
    contracts: int
    avg_price_cents: float
    market_price_cents: float


MarkFn = Callable[[str, str], float | None]
"""A `(ticker, side) -> mark_cents | None` lookup. Return None to fall back."""


def position_mark_cents(
    position: _PositionLike,
    get_mark_fn: MarkFn | None = None,
) -> float:
    """Return the best current per-contract mark (cents) for `position`.

    Fallback ladder: market_price_cents (if >0) → get_mark_fn → avg_price_cents.
    Never returns None; always produces a usable mark.
    """
    mpc = float(getattr(position, "market_price_cents", 0.0) or 0.0)
    if mpc > 0:
        return mpc

    if get_mark_fn is not None:
        try:
            mark = get_mark_fn(position.ticker, position.side)
        except Exception as exc:  # noqa: BLE001 — mark lookup must never crash risk
            logger.warning(
                "equity: get_mark_fn({}, {}) raised {!r}; using avg_price fallback",
                position.ticker,
                position.side,
                exc,
            )
            mark = None
        if mark is not None and mark > 0:
            return float(mark)

    # Conservative fallback: fill price. Equity == deployed capital.
    return float(getattr(position, "avg_price_cents", 0.0) or 0.0)


def positions_market_value_cents(
    positions: list[_PositionLike] | None,
    get_mark_fn: MarkFn | None = None,
) -> int:
    """Sum mark-to-market value across `positions` in cents (rounded)."""
    if not positions:
        return 0
    total = 0.0
    for pos in positions:
        contracts = int(getattr(pos, "contracts", 0) or 0)
        if contracts <= 0:
            continue
        mark = position_mark_cents(pos, get_mark_fn=get_mark_fn)
        total += contracts * mark
    return int(round(total))


def compute_equity_cents(
    rc: Any,
    get_positions_fn: Callable[[], list[_PositionLike]] | None = None,
    get_mark_fn: MarkFn | None = None,
) -> int:
    """Compute total equity = cash (bankroll) + mark-to-market of positions.

    Parameters
    ----------
    rc:
        A `RedisClient`-like object exposing `get_int(key, default=0)`.
    get_positions_fn:
        Zero-arg callable returning a list of Kalshi `Position`-like
        objects. Defaults to `shared.kalshi.client.get_positions`. If
        the call raises (network blip, auth expiry), we log and proceed
        with cash-only equity — safer than crashing the risk gate.
    get_mark_fn:
        Optional `(ticker, side) -> mark_cents | None` lookup used when
        `Position.market_price_cents` is 0. E.g. a WS orderbook cache.

    Returns
    -------
    Total equity in cents. Always >= 0 (bankroll is non-negative; position
    marks are non-negative).
    """
    cash = int(rc.get_int(K.BANKROLL_KEY, default=0) or 0)

    if get_positions_fn is None:
        # Lazy import so this module stays usable in tests without the
        # full Kalshi client chain.
        from kalshibot4.shared.kalshi import client as _kalshi_client

        get_positions_fn = _kalshi_client.get_positions

    try:
        positions = get_positions_fn() or []
    except Exception as exc:  # noqa: BLE001 — position fetch must never crash risk gate
        logger.warning(
            "equity: get_positions failed ({!r}); falling back to cash-only equity",
            exc,
        )
        positions = []

    mtm = positions_market_value_cents(positions, get_mark_fn=get_mark_fn)
    return cash + mtm


def update_peak_equity(rc: Any, equity_cents: int) -> int:
    """Bump `PEAK_EQUITY_KEY` if `equity_cents` is a new high-water mark.

    Returns the (possibly unchanged) peak. Safe to call on every risk
    check — idempotent when equity is flat or below peak.
    """
    peak = int(rc.get_int(K.PEAK_EQUITY_KEY, default=0) or 0)
    if equity_cents > peak:
        rc.set_int(K.PEAK_EQUITY_KEY, equity_cents)
        return equity_cents
    return peak
