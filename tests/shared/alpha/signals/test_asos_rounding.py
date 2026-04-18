"""Tests for `shared.alpha.signals.asos_rounding`."""

from __future__ import annotations

from dataclasses import dataclass

from kalshibot4.shared.alpha.registry import SignalInputs
from kalshibot4.shared.alpha.signals.asos_rounding import MAX_EDGE, compute


@dataclass
class _CF:
    mean: float = 75.0
    std: float = 3.0


def test_missing_forecast_returns_zero() -> None:
    assert compute(SignalInputs(market_ticker="KXHIGH-26APR16-T75")) == 0.0


def test_no_threshold_in_ticker_returns_zero() -> None:
    inputs = SignalInputs(market_ticker="UNKNOWN", calibrated_forecast=_CF())
    assert compute(inputs) == 0.0


def test_forecast_far_from_threshold_returns_zero() -> None:
    inputs = SignalInputs(
        market_ticker="KXHIGH-26APR16-T75",
        calibrated_forecast=_CF(mean=85.0),
    )
    assert compute(inputs) == 0.0


def test_fractional_distance_drives_signed_edge() -> None:
    # Forecast 76.3 vs threshold 75 → frac_dist = 0.3 → positive edge
    inputs = SignalInputs(
        market_ticker="KXHIGH-26APR16-T75",
        calibrated_forecast=_CF(mean=76.3),
    )
    edge = compute(inputs)
    assert edge > 0
    assert edge <= MAX_EDGE


def test_negative_frac_dist_negative_edge() -> None:
    # Forecast 74.7 vs threshold 75 → frac_dist = -0.3 → negative edge
    inputs = SignalInputs(
        market_ticker="KXHIGH-26APR16-T75",
        calibrated_forecast=_CF(mean=74.7),
    )
    assert compute(inputs) < 0


def test_b_prefix_threshold_parsed() -> None:
    inputs = SignalInputs(
        market_ticker="KXHIGH-26APR16-B72.5",
        calibrated_forecast=_CF(mean=73.8),
    )
    # distance = 1.3, |dist| <= 2.0 → edge computed
    assert compute(inputs) != 0.0
