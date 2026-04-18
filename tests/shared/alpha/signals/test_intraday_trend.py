"""Tests for `shared.alpha.signals.intraday_trend`."""

from __future__ import annotations

from dataclasses import dataclass

from kalshibot4.shared.alpha.registry import SignalInputs
from kalshibot4.shared.alpha.signals.intraday_trend import MAX_EDGE, compute


@dataclass
class _CF:
    mean: float = 75.0
    std: float = 3.0


def test_too_few_obs_returns_zero() -> None:
    inputs = SignalInputs(
        metar_obs=[{"temp_f": 80}],
        calibrated_forecast=_CF(),
    )
    assert compute(inputs) == 0.0


def test_no_forecast_returns_zero() -> None:
    obs = [{"temp_f": t} for t in (80, 78, 76, 74)]
    inputs = SignalInputs(metar_obs=obs)
    assert compute(inputs) == 0.0


def test_strong_warming_trend_positive_edge() -> None:
    # obs_list[0] = latest, reversed for regression: older → newer
    obs = [{"temp_f": t} for t in (82, 80, 78, 76, 74, 72)]
    inputs = SignalInputs(metar_obs=obs, calibrated_forecast=_CF())
    edge = compute(inputs)
    assert edge > 0
    assert edge <= MAX_EDGE


def test_strong_cooling_trend_negative_edge() -> None:
    obs = [{"temp_f": t} for t in (70, 72, 74, 76, 78, 80)]
    inputs = SignalInputs(metar_obs=obs, calibrated_forecast=_CF())
    assert compute(inputs) < 0


def test_flat_trend_returns_zero() -> None:
    obs = [{"temp_f": t} for t in (75.1, 75.0, 74.9, 75.0)]
    inputs = SignalInputs(metar_obs=obs, calibrated_forecast=_CF())
    assert compute(inputs) == 0.0


def test_noisy_trend_low_r_squared_returns_zero() -> None:
    # Zig-zag — no linear trend
    obs = [{"temp_f": t} for t in (80, 72, 79, 73, 80, 72)]
    inputs = SignalInputs(metar_obs=obs, calibrated_forecast=_CF())
    assert compute(inputs) == 0.0
