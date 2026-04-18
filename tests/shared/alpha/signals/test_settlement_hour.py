"""Tests for `shared.alpha.signals.settlement_hour`."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

from kalshibot4.shared.alpha.registry import SignalInputs
from kalshibot4.shared.alpha.signals import settlement_hour
from kalshibot4.shared.alpha.signals.settlement_hour import compute


@dataclass
class _CF:
    mean: float = 82.0  # 7°F above threshold 75 → z ≈ 2.3
    std: float = 3.0


def test_no_forecast_returns_zero() -> None:
    assert compute(SignalInputs(market_ticker="KXHIGH-26APR16-T75")) == 0.0


def test_no_ticker_returns_zero() -> None:
    assert compute(SignalInputs(calibrated_forecast=_CF())) == 0.0


def test_unparseable_ticker_returns_zero() -> None:
    inputs = SignalInputs(market_ticker="junk", calibrated_forecast=_CF())
    assert compute(inputs) == 0.0


def test_close_to_settlement_amplifies_edge() -> None:
    with patch.object(settlement_hour, "_estimate_hours_to_close", return_value=1.0):
        inputs = SignalInputs(
            market_ticker="KXHIGH-26APR16-T75",
            market_price_yes=0.40,  # < 0.45 → buy yes
            calibrated_forecast=_CF(),
        )
        close_edge = compute(inputs)

    with patch.object(settlement_hour, "_estimate_hours_to_close", return_value=10.0):
        inputs = SignalInputs(
            market_ticker="KXHIGH-26APR16-T75",
            market_price_yes=0.40,
            calibrated_forecast=_CF(),
        )
        far_edge = compute(inputs)

    assert close_edge > far_edge > 0


def test_beyond_12h_returns_zero() -> None:
    with patch.object(settlement_hour, "_estimate_hours_to_close", return_value=24.0):
        inputs = SignalInputs(
            market_ticker="KXHIGH-26APR16-T75",
            market_price_yes=0.40,
            calibrated_forecast=_CF(),
        )
        assert compute(inputs) == 0.0


def test_market_price_in_band_returns_zero() -> None:
    with patch.object(settlement_hour, "_estimate_hours_to_close", return_value=1.0):
        inputs = SignalInputs(
            market_ticker="KXHIGH-26APR16-T75",
            market_price_yes=0.50,  # between 0.45 and 0.55
            calibrated_forecast=_CF(),
        )
        assert compute(inputs) == 0.0


def test_high_price_triggers_sell_edge() -> None:
    with patch.object(settlement_hour, "_estimate_hours_to_close", return_value=1.0):
        inputs = SignalInputs(
            market_ticker="KXHIGH-26APR16-T75",
            market_price_yes=0.70,
            calibrated_forecast=_CF(),
        )
        assert compute(inputs) < 0
