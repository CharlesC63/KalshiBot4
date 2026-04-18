"""Stale market — wide orderbook spread + forecast shift = mispriced quote.

Cross-tick state (prior forecast means per station, with their timestamps)
lives on `inputs.context` under the `"microstructure"` key. Agent 2 owns the
dict's lifecycle; KB3 used module globals which did not survive process restarts.
"""

from __future__ import annotations

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

STALE_SPREAD_CENTS = 8
MIN_FORECAST_SHIFT_F = 0.8
MAX_EDGE = 0.12

_CTX_KEY = "microstructure"


def _context_state(ctx: dict) -> dict:
    state = ctx.setdefault(
        _CTX_KEY,
        {"prior_forecast_means": {}, "forecast_timestamps": {}},
    )
    return state


def compute(inputs: SignalInputs) -> float:
    ob = inputs.orderbook
    if ob is None:
        return 0.0
    cf = inputs.calibrated_forecast
    if cf is None:
        return 0.0

    best_bid = getattr(ob, "best_bid", None)
    best_ask = getattr(ob, "best_ask", None)
    if best_bid is None or best_ask is None:
        return 0.0

    spread_cents = best_ask - best_bid
    if spread_cents < STALE_SPREAD_CENTS:
        return 0.0

    forecast_mean = getattr(cf, "mean", None)
    if forecast_mean is None:
        return 0.0
    forecast_mean = float(forecast_mean)

    station = inputs.station
    state = _context_state(inputs.context)
    prior_means = state["prior_forecast_means"]
    prior_ts = state["forecast_timestamps"]

    current_ts = inputs.forecast_timestamp
    prior_mean = prior_means.get(station)

    if current_ts is not None and current_ts != prior_ts.get(station):
        prior_means[station] = forecast_mean
        prior_ts[station] = current_ts
    elif current_ts is None and prior_mean is None:
        prior_means[station] = forecast_mean

    if prior_mean is None:
        return 0.0

    forecast_shift = abs(forecast_mean - prior_mean)
    if forecast_shift < MIN_FORECAST_SHIFT_F:
        return 0.0

    sigma = float(getattr(cf, "std", 0) or 3.0) or 3.0
    shift_z = forecast_shift / sigma
    edge = min(0.02 + 0.04 * shift_z, MAX_EDGE)
    return edge if forecast_mean > prior_mean else -edge


SIGNAL = AlphaSignal(
    signal_id="stale_market_detector",
    family=SignalFamily.MICROSTRUCTURE.value,
    description="Stale market — wide spread + forecast shift = mispriced market",
    compute=compute,
    weight=0.70,
)
