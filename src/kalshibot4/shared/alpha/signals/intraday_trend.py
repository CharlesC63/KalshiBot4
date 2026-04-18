"""Intraday trend persistence - 3-6 hour linear temperature trend for daily extremes."""

from __future__ import annotations

import numpy as np

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

MIN_OBS = 4
MAX_EDGE = 0.08
MIN_TREND_F = 1.5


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

    temps = _extract_temps(obs_list, 6)
    if len(temps) < MIN_OBS:
        return 0.0

    total_trend = temps[0] - temps[-1]
    if abs(total_trend) < MIN_TREND_F:
        return 0.0

    x = np.arange(len(temps), dtype=np.float64)
    y = np.array(temps[::-1], dtype=np.float64)
    correlation = np.corrcoef(x, y)[0, 1]
    if np.isnan(correlation):
        return 0.0

    r_squared = correlation**2
    if r_squared < 0.5:
        return 0.0

    sigma = float(getattr(cf, "std", 0) or 3.0) or 3.0
    trend_z = abs(total_trend) / sigma
    edge = min(0.02 + 0.02 * trend_z * r_squared, MAX_EDGE)
    return -edge if total_trend < 0 else edge


SIGNAL = AlphaSignal(
    signal_id="intraday_trend",
    family=SignalFamily.OBSERVATION.value,
    description="Intraday trend persistence — 3-6 hour temperature trend for daily extremes",
    compute=compute,
    weight=0.70,
)
