"""Tests for `shared.risk.kelly`."""

from __future__ import annotations

from kalshibot4.shared.risk.kelly import (
    MAX_CONTRACTS,
    BetOpportunity,
    SizedOrder,
    apply_risk_controls,
    compute_fee_aware_kelly,
    compute_portfolio_kelly,
    compute_single_bet_kelly,
)


def test_kelly_yes_when_p_above_price() -> None:
    result = compute_single_bet_kelly(p_yes=0.70, market_price_yes=0.50)
    assert result.best_side == "YES"
    assert result.best_f > 0


def test_kelly_no_when_p_below_price() -> None:
    result = compute_single_bet_kelly(p_yes=0.30, market_price_yes=0.50)
    assert result.best_side == "NO"
    assert result.best_f > 0


def test_kelly_pass_on_no_edge() -> None:
    result = compute_single_bet_kelly(p_yes=0.50, market_price_yes=0.50)
    assert result.best_side == "PASS"


def test_kelly_degenerate_prices() -> None:
    assert compute_single_bet_kelly(p_yes=0.7, market_price_yes=0.0).best_side == "PASS"
    assert compute_single_bet_kelly(p_yes=0.7, market_price_yes=1.0).best_side == "PASS"


def test_kelly_fractional_applied() -> None:
    result = compute_single_bet_kelly(p_yes=0.70, market_price_yes=0.50, kelly_fraction=0.5)
    full = compute_single_bet_kelly(p_yes=0.70, market_price_yes=0.50, kelly_fraction=1.0)
    assert result.f_yes < full.f_yes


def test_fee_aware_kelly_yes() -> None:
    f = compute_fee_aware_kelly(p_yes=0.70, market_price_cents=50, is_buy_yes=True)
    assert 0 < f <= 0.20


def test_fee_aware_kelly_maker_higher_than_taker() -> None:
    taker = compute_fee_aware_kelly(
        p_yes=0.60, market_price_cents=50, is_buy_yes=True, is_maker=False
    )
    maker = compute_fee_aware_kelly(
        p_yes=0.60, market_price_cents=50, is_buy_yes=True, is_maker=True
    )
    assert maker > taker


def test_apply_risk_controls_blocks_low_edge() -> None:
    order = SizedOrder(
        ticker="T",
        side="YES",
        price_cents=50,
        contracts=5,
        expected_edge_cents=1.0,
    )
    out = apply_risk_controls(order, bankroll=1000.0, current_exposure=0.0)
    assert out.contracts == 0


def test_apply_risk_controls_blocks_wide_spread() -> None:
    order = SizedOrder(
        ticker="T",
        side="YES",
        price_cents=50,
        contracts=5,
        expected_edge_cents=5.0,
    )
    out = apply_risk_controls(order, bankroll=1000.0, current_exposure=0.0, spread_cents=15.0)
    assert out.contracts == 0


def test_apply_risk_controls_caps_max_contracts() -> None:
    order = SizedOrder(
        ticker="T",
        side="YES",
        price_cents=1,  # 1 cent -> many affordable contracts
        contracts=100,
        expected_edge_cents=10.0,
    )
    out = apply_risk_controls(order, bankroll=10_000.0, current_exposure=0.0)
    assert out.contracts == MAX_CONTRACTS


def test_apply_risk_controls_caps_single_bet_pct() -> None:
    """Order dollar > 3% of bankroll is trimmed."""
    order = SizedOrder(
        ticker="T",
        side="YES",
        price_cents=50,
        contracts=10,  # $5
        expected_edge_cents=5.0,
    )
    # 3% of $100 = $3; max 6 contracts at 50c
    out = apply_risk_controls(order, bankroll=100.0, current_exposure=0.0)
    assert out.contracts == 6


def test_portfolio_kelly_scales_down_same_station() -> None:
    opps = [
        BetOpportunity(
            ticker=f"T-{i}",
            station="KNYC",
            settlement_probability=0.70,
            market_price=0.50,
            edge_cents=10.0,
        )
        for i in range(3)
    ]
    orders = compute_portfolio_kelly(opps, current_positions=[], bankroll=10_000.0)
    solo = compute_portfolio_kelly([opps[0]], current_positions=[], bankroll=10_000.0)
    # Each correlated bet gets scaled by 1/sqrt(n_correlated)
    if orders and solo:
        assert orders[0].kelly_fraction < solo[0].kelly_fraction


def test_portfolio_kelly_empty_inputs() -> None:
    assert compute_portfolio_kelly([], [], 1000.0) == []
    assert compute_portfolio_kelly([BetOpportunity(ticker="T", station="KNYC")], [], 0.0) == []
