"""Tests for `shared.alpha.signals.opening_odds` — cross-tick context state."""

from __future__ import annotations

from dataclasses import dataclass

from kalshibot4.shared.alpha.registry import SignalInputs
from kalshibot4.shared.alpha.signals.opening_odds import compute


@dataclass
class _CF:
    mean: float = 76.0
    std: float = 3.0


def test_no_ticker_returns_zero() -> None:
    assert compute(SignalInputs(market_price_yes=0.5)) == 0.0


def test_first_tick_primes_opening_price() -> None:
    ctx: dict = {}
    inputs = SignalInputs(
        market_ticker="KXHIGH-26APR16-T75",
        market_price_yes=0.50,
        context=ctx,
    )
    assert compute(inputs) == 0.0
    assert ctx["opening_odds"]["KXHIGH-26APR16-T75"] == 0.50


def test_small_move_returns_zero() -> None:
    ctx: dict = {"opening_odds": {"KXHIGH-26APR16-T75": 0.50}}
    inputs = SignalInputs(
        market_ticker="KXHIGH-26APR16-T75",
        market_price_yes=0.52,  # 2 cents
        context=ctx,
    )
    assert compute(inputs) == 0.0


def test_upward_move_positive_edge_when_forecast_agrees() -> None:
    ctx: dict = {"opening_odds": {"KXHIGH-26APR16-T75": 0.40}}
    inputs = SignalInputs(
        market_ticker="KXHIGH-26APR16-T75",
        market_price_yes=0.55,  # 15 cents up
        calibrated_forecast=_CF(mean=78.0),  # agrees above threshold 75
        context=ctx,
    )
    assert compute(inputs) > 0


def test_downward_move_negative_edge() -> None:
    ctx: dict = {"opening_odds": {"KXHIGH-26APR16-T75": 0.60}}
    inputs = SignalInputs(
        market_ticker="KXHIGH-26APR16-T75",
        market_price_yes=0.45,
        calibrated_forecast=_CF(mean=73.0),
        context=ctx,
    )
    assert compute(inputs) < 0


def test_context_per_ticker_isolation() -> None:
    ctx: dict = {}
    compute(SignalInputs(market_ticker="TICKER-A", market_price_yes=0.50, context=ctx))
    compute(SignalInputs(market_ticker="TICKER-B", market_price_yes=0.60, context=ctx))
    state = ctx["opening_odds"]
    assert state["TICKER-A"] == 0.50
    assert state["TICKER-B"] == 0.60
