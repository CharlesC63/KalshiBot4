"""Tests for `shared.alpha.signals.observation` (metar_momentum)."""

from __future__ import annotations

from dataclasses import dataclass

from kalshibot4.shared.alpha.registry import SignalInputs
from kalshibot4.shared.alpha.signals.observation import MAX_EDGE, compute


@dataclass
class _CF:
    mean: float = 75.0
    std: float = 3.0


def test_empty_obs_returns_zero() -> None:
    assert compute(SignalInputs(calibrated_forecast=_CF())) == 0.0


def test_missing_forecast_returns_zero() -> None:
    inputs = SignalInputs(
        metar_obs=[{"temp_f": 80}, {"temp_f": 78}, {"temp_f": 76}],
    )
    assert compute(inputs) == 0.0


def test_warming_trend_above_forecast_yields_positive_edge() -> None:
    inputs = SignalInputs(
        metar_obs=[{"temp_f": 80}, {"temp_f": 78}, {"temp_f": 76}],
        calibrated_forecast=_CF(),
    )
    edge = compute(inputs)
    assert edge > 0
    assert edge <= MAX_EDGE


def test_cooling_trend_below_forecast_yields_negative_edge() -> None:
    inputs = SignalInputs(
        metar_obs=[{"temp_f": 70}, {"temp_f": 72}, {"temp_f": 74}],
        calibrated_forecast=_CF(),
    )
    assert compute(inputs) < 0


def test_non_monotonic_trend_returns_zero() -> None:
    inputs = SignalInputs(
        metar_obs=[{"temp_f": 78}, {"temp_f": 74}, {"temp_f": 76}],
        calibrated_forecast=_CF(),
    )
    assert compute(inputs) == 0.0


def test_tiny_gap_returns_zero() -> None:
    inputs = SignalInputs(
        metar_obs=[{"temp_f": 75.3}, {"temp_f": 75.1}, {"temp_f": 74.9}],
        calibrated_forecast=_CF(),
    )
    assert compute(inputs) == 0.0
