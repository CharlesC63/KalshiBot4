"""Settlement-hour precision — amplify model edge as settlement approaches."""

from __future__ import annotations

from datetime import UTC, datetime

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

MAX_EDGE = 0.12


def _estimate_hours_to_close(ticker: str) -> float | None:
    """Parse `KXHIGH-26APR16-T75` style ticker → hours until ~6 UTC on that date."""
    parts = ticker.split("-")
    if len(parts) < 2:
        return None
    try:
        settle_date = datetime.strptime(parts[1], "%d%b%y").replace(tzinfo=UTC)
        settle_time = settle_date.replace(hour=6)
        delta = (settle_time - datetime.now(tz=UTC)).total_seconds() / 3600.0
        return 0.1 if delta < 0 else delta
    except (ValueError, IndexError):
        return None


def compute(inputs: SignalInputs) -> float:
    cf = inputs.calibrated_forecast
    if cf is None:
        return 0.0
    ticker = inputs.market_ticker
    if not ticker:
        return 0.0
    hours_to_close = _estimate_hours_to_close(ticker)
    if hours_to_close is None:
        return 0.0

    forecast_mean = getattr(cf, "mean", None)
    if forecast_mean is None:
        return 0.0

    market_price = inputs.market_price_yes
    if market_price <= 0 or market_price >= 1:
        return 0.0

    if hours_to_close <= 2:
        time_multiplier = 1.5
    elif hours_to_close <= 6:
        time_multiplier = 1.0
    elif hours_to_close <= 12:
        time_multiplier = 0.5
    else:
        return 0.0

    sigma = float(getattr(cf, "std", 0) or 3.0) or 3.0
    forecast_z = abs(float(forecast_mean) - 75.0) / sigma
    base_edge = min(0.02 + 0.015 * forecast_z, 0.06)
    edge = min(base_edge * time_multiplier, MAX_EDGE)

    if market_price < 0.45:
        return edge
    if market_price > 0.55:
        return -edge
    return 0.0


SIGNAL = AlphaSignal(
    signal_id="settlement_hour",
    family=SignalFamily.OBSERVATION.value,
    description="Settlement hour precision — amplify edge as settlement approaches",
    compute=compute,
    weight=0.80,
)
