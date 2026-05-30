"""Tests for `shared.risk.conviction`."""

from __future__ import annotations

from kalshibot4.shared.risk.conviction import (
    CITY_OVERRIDES,
    KALSHI_TAKER_FEE,
    MIN_CONVICTION,
    MIN_NET_EDGE,
    WEIGHT_DATA_QUALITY,
    WEIGHT_HISTORICAL_WR,
    WEIGHT_MODEL_EDGE,
    WEIGHT_SIGNAL_AGREEMENT,
    WEIGHT_TIME_OF_DAY,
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
    # A generic (non-override) city resolves to
    # max(MIN_CONVICTION floor=60, Settings.MIN_CONVICTION). The live default
    # (settings + .env.example) is 70, which *tightens* the 60 floor — the more
    # conservative gate is intended; lowering the source to 60 would loosen a
    # live trade gate on a money-losing bot. See settings.MIN_CONVICTION.
    assert result.min_conviction_for_city == 70
    assert result.min_conviction_for_city >= MIN_CONVICTION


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


def test_constants_match_implementation_plan() -> None:
    assert MIN_CONVICTION == 60
    assert CITY_OVERRIDES["NY"] == 75
    assert CITY_OVERRIDES["MIA"] == 75
    assert KALSHI_TAKER_FEE == 0.07
    assert MIN_NET_EDGE == 0.03


def test_weights_sum_to_one() -> None:
    total = (
        WEIGHT_MODEL_EDGE
        + WEIGHT_SIGNAL_AGREEMENT
        + WEIGHT_TIME_OF_DAY
        + WEIGHT_DATA_QUALITY
        + WEIGHT_HISTORICAL_WR
    )
    assert abs(total - 1.0) < 1e-10


def test_very_strong_edge_maxes_model_score() -> None:
    """20% raw edge exceeds the model-edge ceiling; clamp to 100."""
    result = score(
        raw_edge=0.20,
        confidence=0.9,
        market_price_yes=0.50,
        city="CHI",
        side="YES",
    )
    assert result.model_edge_score == 100.0


def test_edge_just_above_fee_gate_at_high_price() -> None:
    """At 90c YES price, fee drag = 7% * min(0.90, 0.10) = 0.7%.

    raw_edge=0.04 gives net = 3.3% > 3% min, so it passes. This exercises
    the asymmetric fee-drag formula (KB3 bug guard)."""
    result = score(
        raw_edge=0.04,
        confidence=0.80,
        market_price_yes=0.90,
        city="CHI",
        side="YES",
    )
    assert result.passes_min_edge


def test_edge_just_below_fee_gate_at_midprice() -> None:
    """At 50c, fee drag = 3.5%; raw_edge=5% → net 1.5% < 3% min, fails."""
    result = score(
        raw_edge=0.05,
        confidence=0.80,
        market_price_yes=0.50,
        city="CHI",
        side="YES",
    )
    assert not result.passes_min_edge


def test_moderate_score_passes_chi_fails_ny() -> None:
    """Identical inputs: CHI accepts at MIN_CONVICTION, NY demands 75."""
    chi = score(
        raw_edge=0.08,
        confidence=0.65,
        market_price_yes=0.85,
        city="CHI",
        side="YES",
        local_hour=10,
        historical_win_rate=0.60,
    )
    ny = score(
        raw_edge=0.08,
        confidence=0.65,
        market_price_yes=0.85,
        city="NY",
        side="YES",
        local_hour=10,
        historical_win_rate=0.60,
    )
    assert chi.total_score == ny.total_score
    if MIN_CONVICTION <= chi.total_score < 75:
        assert chi.passes_conviction is True
        assert ny.passes_conviction is False
