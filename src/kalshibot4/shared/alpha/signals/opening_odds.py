"""Opening-odds momentum — market drift since first observed price for a ticker.

Cross-tick opening prices live on `inputs.context["opening_odds"]`. Agent 2
owns the dict; KB3 kept this in a module global.
"""

from __future__ import annotations

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

MAX_EDGE = 0.08
MIN_MOVE_CENTS = 3

_CTX_KEY = "opening_odds"


def _context_state(ctx: dict) -> dict[str, float]:
    return ctx.setdefault(_CTX_KEY, {})


# FIX-R3B-3: persist opening price per ticker in Redis so the anchor
# survives process restarts. Without this, every restart wipes the
# in-memory {ticker: opening_price} dict, the next tick re-records the
# current price as the "open", and the signal contributes 0 until the
# market moves more than MIN_MOVE_CENTS (which often never happens in a
# single session). Key shape: opening_odds:{ticker}; TTL = 36h covers a
# full daily-high market lifecycle (open <24h before close).
_REDIS_KEY_PREFIX = "opening_odds"
_REDIS_TTL_SECONDS = 36 * 3600


def _redis_load_opening(ticker: str, ctx: dict) -> float | None:
    """Load opening price from Redis; cache into per-process ctx."""
    rc = ctx.get("redis_client")
    if rc is None:
        return None
    try:
        raw = rc.conn.get(f"{_REDIS_KEY_PREFIX}:{ticker}")
    except Exception:  # noqa: BLE001 — never block alpha on Redis
        return None
    if raw is None:
        return None
    try:
        if isinstance(raw, bytes):
            raw = raw.decode()
        return float(raw)
    except Exception:  # noqa: BLE001
        return None


def _redis_store_opening(ticker: str, price: float, ctx: dict) -> None:
    """Persist opening price to Redis if a redis_client is available."""
    rc = ctx.get("redis_client")
    if rc is None:
        return
    try:
        rc.conn.setex(f"{_REDIS_KEY_PREFIX}:{ticker}", _REDIS_TTL_SECONDS, str(price))
    except Exception:  # noqa: BLE001
        pass


def compute(inputs: SignalInputs) -> float:
    ticker = inputs.market_ticker
    if not ticker:
        return 0.0

    current_price = inputs.market_price_yes
    if current_price <= 0 or current_price >= 1:
        return 0.0

    opening_prices = _context_state(inputs.context)
    if ticker not in opening_prices:
        # FIX-R3B-3: hydrate from Redis before recording the current price.
        # If Redis has an earlier anchor, use it; otherwise this tick becomes
        # the anchor and we persist it.
        cached = _redis_load_opening(ticker, inputs.context)
        if cached is not None:
            opening_prices[ticker] = cached
        else:
            opening_prices[ticker] = current_price
            _redis_store_opening(ticker, current_price, inputs.context)
            return 0.0

    opening_price = opening_prices[ticker]
    price_move = current_price - opening_price
    abs_move_cents = abs(price_move) * 100
    if abs_move_cents < MIN_MOVE_CENTS:
        return 0.0

    cf = inputs.calibrated_forecast
    if cf is None:
        edge = min(0.015 * (abs_move_cents / 5.0), MAX_EDGE)
        return edge if price_move > 0 else -edge

    forecast_mean = getattr(cf, "mean", None)
    if forecast_mean is None:
        edge = min(0.015 * (abs_move_cents / 5.0), MAX_EDGE)
        return edge if price_move > 0 else -edge

    forecast_edge = float(forecast_mean) - 75.0
    agrees = (price_move > 0 and forecast_edge > 0) or (price_move < 0 and forecast_edge < 0)

    if agrees:
        edge = min(0.02 + 0.01 * (abs_move_cents / 5.0), MAX_EDGE)
    else:
        edge = min(0.01 + 0.005 * (abs_move_cents / 5.0), MAX_EDGE * 0.5)
        price_move = -price_move

    return edge if price_move > 0 else -edge


SIGNAL = AlphaSignal(
    signal_id="opening_odds",
    family=SignalFamily.MICROSTRUCTURE.value,
    description="Opening odds anchor — momentum from market price drift since open",
    compute=compute,
    weight=0.55,
)
