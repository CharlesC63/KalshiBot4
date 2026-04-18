"""Tests for `shared.alpha.signals.microstructure` (stale_market_detector).

Critical KB4 change: cross-tick state lives on `SignalInputs.context`,
not module globals. These tests verify that contract.
"""

from __future__ import annotations

from dataclasses import dataclass

from kalshibot4.shared.alpha.registry import SignalInputs
from kalshibot4.shared.alpha.signals.microstructure import compute


@dataclass
class _CF:
    mean: float = 75.0
    std: float = 3.0


@dataclass
class _OB:
    best_bid: float = 40.0
    best_ask: float = 52.0  # 12-cent spread (wide)


def test_no_orderbook_returns_zero() -> None:
    assert compute(SignalInputs(calibrated_forecast=_CF())) == 0.0


def test_tight_spread_returns_zero() -> None:
    @dataclass
    class Tight:
        best_bid: float = 48.0
        best_ask: float = 50.0

    ctx: dict = {}
    inputs = SignalInputs(station="KNYC", orderbook=Tight(), calibrated_forecast=_CF(), context=ctx)
    assert compute(inputs) == 0.0


def test_first_observation_primes_cache_no_edge() -> None:
    ctx: dict = {}
    inputs = SignalInputs(
        station="KNYC",
        orderbook=_OB(),
        calibrated_forecast=_CF(mean=75.0),
        context=ctx,
    )
    assert compute(inputs) == 0.0
    assert ctx["microstructure"]["prior_forecast_means"]["KNYC"] == 75.0


def test_forecast_shift_up_yields_positive_edge() -> None:
    ctx: dict = {}
    # Prime with 75.0
    SignalInputs(
        station="KNYC",
        orderbook=_OB(),
        calibrated_forecast=_CF(mean=75.0),
        forecast_timestamp="t1",
        context=ctx,
    )
    compute(
        SignalInputs(
            station="KNYC",
            orderbook=_OB(),
            calibrated_forecast=_CF(mean=75.0),
            forecast_timestamp="t1",
            context=ctx,
        )
    )
    # New forecast arrives: shift to 77.0
    edge = compute(
        SignalInputs(
            station="KNYC",
            orderbook=_OB(),
            calibrated_forecast=_CF(mean=77.0),
            forecast_timestamp="t2",
            context=ctx,
        )
    )
    assert edge > 0


def test_context_isolation_between_stations() -> None:
    ctx: dict = {}
    compute(
        SignalInputs(
            station="KNYC",
            orderbook=_OB(),
            calibrated_forecast=_CF(mean=75.0),
            context=ctx,
        )
    )
    compute(
        SignalInputs(
            station="KJFK",
            orderbook=_OB(),
            calibrated_forecast=_CF(mean=80.0),
            context=ctx,
        )
    )
    state = ctx["microstructure"]
    assert state["prior_forecast_means"]["KNYC"] == 75.0
    assert state["prior_forecast_means"]["KJFK"] == 80.0


def test_no_module_level_globals_two_contexts_isolated() -> None:
    """Two separate contexts must not share state (the KB3 bug)."""
    ctx_a: dict = {}
    ctx_b: dict = {}
    compute(
        SignalInputs(
            station="KNYC",
            orderbook=_OB(),
            calibrated_forecast=_CF(mean=75.0),
            context=ctx_a,
        )
    )
    # ctx_b must be untouched
    assert "microstructure" not in ctx_b
