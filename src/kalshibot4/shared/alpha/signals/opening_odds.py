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


def compute(inputs: SignalInputs) -> float:
    ticker = inputs.market_ticker
    if not ticker:
        return 0.0

    current_price = inputs.market_price_yes
    if current_price <= 0 or current_price >= 1:
        return 0.0

    opening_prices = _context_state(inputs.context)
    if ticker not in opening_prices:
        opening_prices[ticker] = current_price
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
