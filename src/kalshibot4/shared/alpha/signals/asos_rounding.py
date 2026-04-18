"""ASOS rounding exploit — integer-rounded obs create bias near settlement boundaries."""

from __future__ import annotations

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

MAX_EDGE = 0.08


def _extract_threshold(ticker: str) -> float | None:
    """Pull settlement threshold from `KXHIGH-26APR16-T75` / `-B72.5` style tickers."""
    if not ticker:
        return None
    for part in ticker.split("-"):
        if part.startswith(("T", "B")):
            try:
                return float(part[1:])
            except (ValueError, IndexError):
                continue
    return None


def compute(inputs: SignalInputs) -> float:
    cf = inputs.calibrated_forecast
    if cf is None:
        return 0.0
    forecast_mean = getattr(cf, "mean", None)
    if forecast_mean is None:
        return 0.0
    forecast_mean = float(forecast_mean)

    threshold = _extract_threshold(inputs.market_ticker)
    if threshold is None:
        return 0.0

    distance_to_threshold = forecast_mean - threshold
    if abs(distance_to_threshold) > 2.0:
        return 0.0

    sigma = float(getattr(cf, "std", 0) or 3.0) or 3.0
    rounding_sensitivity = 1.0 / max(sigma, 0.5)

    frac_dist = distance_to_threshold - round(distance_to_threshold)
    if abs(frac_dist) < 0.05:
        return 0.0

    edge = frac_dist * rounding_sensitivity * 0.03
    return max(-MAX_EDGE, min(MAX_EDGE, edge))


SIGNAL = AlphaSignal(
    signal_id="asos_rounding",
    family=SignalFamily.OBSERVATION.value,
    description="ASOS integer rounding exploit — bias near settlement boundaries",
    compute=compute,
    weight=0.65,
)
