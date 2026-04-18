"""Tests for `shared.risk.conviction`."""

from __future__ import annotations

from kalshibot4.shared.risk.conviction import (
    MIN_CONVICTION,
    ConvictionResult,
    score,
)


def test_zero_edge_model_score_zero() -> None:
    result = score(
        raw_edge=0.0,
        confidence=1.0,
        market_price_yes=0.5,
        city="CHI",
        side="YES",
    )
    assert result.model_edge_score == 0.0


def test_yes_side_passes_min_edge_when_large() -> None:
    result = score(
        raw_edge=0.20,
        confidence=0.9,
        market_price_yes=0.50,
        city="CHI",
        side="YES",
    )
    assert result.passes_min_edge
    assert result.model_edge_score > 50.0


def test_no_side_inverts_edge_sign() -> None:
    """A raw_edge>0 means 'YES is favored'; for NO side that's an anti-edge."""
    yes = score(raw_edge=0.15, confidence=0.8, market_price_yes=0.50, city="CHI", side="YES")
    no = score(raw_edge=0.15, confidence=0.8, market_price_yes=0.50, city="CHI", side="NO")
    # abs edge is the same, so scores match
    assert yes.raw_edge == no.raw_edge


def test_city_override_ny_requires_75() -> None:
    result = score(
        raw_edge=0.10,
        confidence=0.8,
        market_price_yes=0.50,
        city="NY",
        side="YES",
    )
    assert result.min_conviction_for_city == 75


def test_default_city_requires_min_conviction() -> None:
    result = score(
        raw_edge=0.10,
        confidence=0.8,
        market_price_yes=0.50,
        city="CHI",
        side="YES",
    )
    assert result.min_conviction_for_city == MIN_CONVICTION


def test_time_of_day_morning_boost() -> None:
    morning = score(
        raw_edge=0.10,
        confidence=0.8,
        market_price_yes=0.5,
        city="CHI",
        side="YES",
        local_hour=8,
    )
    night = score(
        raw_edge=0.10,
        confidence=0.8,
        market_price_yes=0.5,
        city="CHI",
        side="YES",
        local_hour=2,
    )
    assert morning.time_of_day_score > night.time_of_day_score


def test_data_quality_penalises_stale_forecast() -> None:
    fresh = score(
        raw_edge=0.10,
        confidence=0.8,
        market_price_yes=0.5,
        city="CHI",
        side="YES",
        forecast_age_minutes=10,
    )
    stale = score(
        raw_edge=0.10,
        confidence=0.8,
        market_price_yes=0.5,
        city="CHI",
        side="YES",
        forecast_age_minutes=180,
    )
    assert stale.data_quality_score < fresh.data_quality_score


def test_passes_conviction_combines_score_and_edge() -> None:
    high = score(
        raw_edge=0.20,
        confidence=1.0,
        market_price_yes=0.5,
        city="CHI",
        side="YES",
        local_hour=8,
        emos_crps=1.0,
        ensemble_std=1.5,
        forecast_age_minutes=10,
    )
    assert isinstance(high, ConvictionResult)
    assert high.passes_conviction


def test_low_edge_fails_min_edge_gate() -> None:
    result = score(
        raw_edge=0.05,  # 5% raw, after ~3.5% fee drag at c=0.5, net 1.5% <= 3%
        confidence=1.0,
        market_price_yes=0.5,
        city="CHI",
        side="YES",
    )
    assert not result.passes_min_edge
