"""METAR momentum — recent observations trending away from EMOS forecast."""

from __future__ import annotations

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

MIN_OBS = 3
MIN_TREND_F = 1.0
MAX_EDGE = 0.10


def _extract_temps(obs_list, limit: int) -> list[float]:
    temps: list[float] = []
    for obs in obs_list[:limit]:
        t = None
        if isinstance(obs, dict):
            t = obs.get("temp_f") or obs.get("temperature_f") or obs.get("tmpf")
        else:
            t = getattr(obs, "temp_f", None) or getattr(obs, "temperature_f", None)
        if t is not None:
            try:
                temps.append(float(t))
            except (TypeError, ValueError):
                continue
    return temps


def compute(inputs: SignalInputs) -> float:
    obs_list = inputs.metar_obs
    if not obs_list or len(obs_list) < MIN_OBS:
        return 0.0
    cf = inputs.calibrated_forecast
    if cf is None:
        return 0.0
    forecast_mean = getattr(cf, "mean", None)
    if forecast_mean is None:
        return 0.0

    temps = _extract_temps(obs_list, MIN_OBS)
    if len(temps) < MIN_OBS:
        return 0.0

    latest_temp = temps[0]
    trend = latest_temp - temps[-1]  # positive = warming
    deltas = [temps[i] - temps[i + 1] for i in range(len(temps) - 1)]
    if not (all(d > 0 for d in deltas) or all(d < 0 for d in deltas)):
        return 0.0

    gap = latest_temp - float(forecast_mean)
    if abs(gap) < MIN_TREND_F:
        return 0.0

    sigma = float(getattr(cf, "std", 0) or 3.0) or 3.0
    gap_z = abs(gap) / sigma
    trend_consistent = (gap > 0 and trend > 0) or (gap < 0 and trend < 0)

    base_edge = 0.03 + 0.025 * gap_z
    if trend_consistent:
        base_edge *= 1.4
    edge = min(base_edge, MAX_EDGE)
    return -edge if gap < 0 else edge


SIGNAL = AlphaSignal(
    signal_id="metar_momentum",
    family=SignalFamily.OBSERVATION.value,
    description="METAR observation momentum — real-time obs trending away from forecast",
    compute=compute,
    weight=0.85,
)
