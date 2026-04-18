"""Tests for `shared.risk.trade_filter`."""

from __future__ import annotations

from kalshibot4.shared.risk.trade_filter import (
    MAX_BRACKETS_PER_CITY_DATE,
    MAX_CONCURRENT_POSITIONS,
    check,
)


def test_passes_happy_path() -> None:
    result = check(
        ticker="KXHIGH-26APR16-T75",
        city="CHI",
        side="YES",
        raw_edge=0.15,
        market_price_yes=0.50,
        bankroll_cents=100_000,
    )
    assert result.passed


def test_rejects_low_net_edge() -> None:
    result = check(
        ticker="KXHIGH-26APR16-T75",
        city="CHI",
        side="YES",
        raw_edge=0.04,  # 4% raw - fee at c=0.5 is 3.5% -> net 0.5%
        market_price_yes=0.50,
        bankroll_cents=100_000,
    )
    assert not result.passed
    assert result.rejected_by == "fee_adjusted_edge"


def test_rejects_max_concurrent_positions() -> None:
    active = {f"TICK-{i}" for i in range(MAX_CONCURRENT_POSITIONS)}
    result = check(
        ticker="NEW-TICKER",
        city="CHI",
        side="YES",
        raw_edge=0.20,
        market_price_yes=0.50,
        bankroll_cents=100_000,
        active_tickers=active,
    )
    assert not result.passed
    assert result.rejected_by == "max_concurrent_positions"


def test_allows_existing_ticker_at_cap() -> None:
    """If already holding the ticker, the cap doesn't fire."""
    active = {f"TICK-{i}" for i in range(MAX_CONCURRENT_POSITIONS - 1)}
    active.add("KXHIGH-26APR16-T75")
    result = check(
        ticker="KXHIGH-26APR16-T75",
        city="CHI",
        side="YES",
        raw_edge=0.20,
        market_price_yes=0.50,
        bankroll_cents=100_000,
        active_tickers=active,
    )
    assert result.passed


def test_rejects_city_bracket_limit() -> None:
    brackets = {"CHI:26APR16": MAX_BRACKETS_PER_CITY_DATE}
    result = check(
        ticker="KXHIGH-26APR16-T75",
        city="CHI",
        side="YES",
        raw_edge=0.20,
        market_price_yes=0.50,
        bankroll_cents=100_000,
        city_date_brackets=brackets,
    )
    assert not result.passed
    assert result.rejected_by == "bracket_limit"


def test_rejects_expensive_contract() -> None:
    result = check(
        ticker="KXHIGH-26APR16-T75",
        city="CHI",
        side="YES",
        raw_edge=0.20,
        market_price_yes=0.90,  # 90c > 85c cap
        bankroll_cents=100_000,
    )
    assert not result.passed
    assert result.rejected_by == "max_cost_per_contract"


def test_rejects_expensive_no_side() -> None:
    result = check(
        ticker="KXHIGH-26APR16-T75",
        city="CHI",
        side="NO",
        raw_edge=0.20,
        market_price_yes=0.10,  # NO cost = 90c
        bankroll_cents=100_000,
    )
    assert not result.passed
    assert result.rejected_by == "max_cost_per_contract"


def test_contract_at_exact_max_cost_passes() -> None:
    """85c is the inclusive cap; 86c fails. Boundary is `cost > 85`."""
    result = check(
        ticker="KXHIGH-26APR16-T75",
        city="CHI",
        side="YES",
        raw_edge=0.20,
        market_price_yes=0.85,
        bankroll_cents=100_000,
    )
    assert result.passed


def test_rejects_min_contracts_unaffordable() -> None:
    result = check(
        ticker="KXHIGH-26APR16-T75",
        city="CHI",
        side="YES",
        raw_edge=0.20,
        market_price_yes=0.50,
        bankroll_cents=1000,  # 5 contracts @ 50c = $2.50 > 5% of $10
    )
    assert not result.passed
    assert result.rejected_by == "min_contracts_unaffordable"
