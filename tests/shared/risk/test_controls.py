"""Tests for `shared.risk.controls`."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from kalshibot4.shared.risk.controls import (
    CONSECUTIVE_LOSS_PAUSE,
    LiveRiskState,
    can_trade,
    check_deployment_limits,
    get_size_multiplier,
)


def _base_state(**overrides) -> LiveRiskState:
    defaults = {
        "current_balance_cents": 100_000,
        "peak_balance_cents": 100_000,
        "daily_pnl_cents": 0,
        "weekly_pnl_cents": 0,
        "consecutive_losses": 0,
        "paused_until": "",
    }
    defaults.update(overrides)
    return LiveRiskState(**defaults)


def test_happy_path_allowed() -> None:
    d = can_trade(_base_state(), conviction_score=80)
    assert d.allowed


def test_paused_until_blocks() -> None:
    future = (datetime.now(tz=UTC) + timedelta(hours=1)).isoformat()
    d = can_trade(_base_state(paused_until=future), conviction_score=80)
    assert not d.allowed
    assert "Paused" in d.reason


def test_expired_pause_does_not_block() -> None:
    past = (datetime.now(tz=UTC) - timedelta(hours=1)).isoformat()
    d = can_trade(_base_state(paused_until=past), conviction_score=80)
    assert d.allowed


def test_consecutive_losses_triggers_new_pause() -> None:
    d = can_trade(_base_state(consecutive_losses=CONSECUTIVE_LOSS_PAUSE), conviction_score=80)
    assert not d.allowed
    assert d.pause_now_until  # agent must write this to Redis


def test_daily_loss_limit_blocks() -> None:
    d = can_trade(_base_state(daily_pnl_cents=-6000), conviction_score=80)
    assert not d.allowed
    assert "Daily loss" in d.reason


def test_weekly_loss_limit_blocks() -> None:
    d = can_trade(_base_state(weekly_pnl_cents=-13_000), conviction_score=80)
    assert not d.allowed
    assert "Weekly" in d.reason


def test_drawdown_halt_blocks() -> None:
    d = can_trade(
        _base_state(current_balance_cents=40_000, peak_balance_cents=100_000),
        conviction_score=90,
    )
    assert not d.allowed
    assert "HALT" in d.reason


def test_drawdown_caution_requires_high_conviction() -> None:
    # 25% drawdown - allowed only with conviction >= 85
    state = _base_state(current_balance_cents=75_000, peak_balance_cents=100_000)
    low = can_trade(state, conviction_score=70)
    high = can_trade(state, conviction_score=90)
    assert not low.allowed
    assert high.allowed


def test_no_balance_blocks() -> None:
    d = can_trade(_base_state(current_balance_cents=0), conviction_score=80)
    assert not d.allowed


def test_deployment_daily_cap_shrinks_position() -> None:
    state = _base_state(daily_deployed_cents=60_000)  # 60% used, 10% left of 70%
    d = check_deployment_limits(state, position_cents=20_000, city="CHI")
    assert d.allowed
    assert d.adjusted_position_cents == 10_000


def test_deployment_daily_cap_exhausted() -> None:
    state = _base_state(daily_deployed_cents=70_000)
    d = check_deployment_limits(state, position_cents=5_000, city="CHI")
    assert not d.allowed


def test_deployment_city_cap_shrinks() -> None:
    state = _base_state(city_deployed_cents={"CHI": 30_000})  # 30%, cap 35%
    d = check_deployment_limits(state, position_cents=10_000, city="CHI")
    assert d.allowed
    assert d.adjusted_position_cents == 5_000


def test_size_multiplier_normal() -> None:
    assert get_size_multiplier(_base_state()) == 1.0


def test_size_multiplier_reduce_at_35pct_drawdown() -> None:
    state = _base_state(current_balance_cents=60_000, peak_balance_cents=100_000)
    assert get_size_multiplier(state) == 0.5


def test_size_multiplier_halt_at_50pct_drawdown() -> None:
    state = _base_state(current_balance_cents=40_000, peak_balance_cents=100_000)
    assert get_size_multiplier(state) == 0.0


def test_daily_limit_has_minimum_floor() -> None:
    """On tiny balances the daily-loss gate floors at 500c; 5% of $1 is only
    5c and would let a single-fill loss exceed the cap before it fires."""
    # $5 balance → 5% = 25c → floor applied = 500c. Peak matches balance so
    # no drawdown gate fires first.
    state = _base_state(current_balance_cents=500, peak_balance_cents=500, daily_pnl_cents=-400)
    d = can_trade(state, conviction_score=80)
    assert d.allowed  # -400c is still above the 500c floor


def test_daily_limit_floor_triggers_at_cap() -> None:
    state = _base_state(current_balance_cents=500, peak_balance_cents=500, daily_pnl_cents=-600)
    d = can_trade(state, conviction_score=80)
    assert not d.allowed
    assert "Daily" in d.reason


def test_drawdown_35pct_high_conviction_still_allowed() -> None:
    """Between caution (20%) and halt (50%), high conviction still trades —
    the size multiplier (0.5) is what scales the risk down."""
    state = _base_state(current_balance_cents=65_000, peak_balance_cents=100_000)
    d = can_trade(state, conviction_score=90)
    assert d.allowed
    assert get_size_multiplier(state) == 0.5
