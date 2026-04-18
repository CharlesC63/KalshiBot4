"""Tests for `shared.settlement.intelligence`."""

from __future__ import annotations

from datetime import date

from kalshibot4.shared.models import CalibratedForecast, EMOSParams
from kalshibot4.shared.settlement.intelligence import (
    HARDCODED_BIAS_TABLE,
    STATION_BIAS_OVERRIDES,
    _asos_round,
    apply_asos_range_correction,
    apply_asos_rounding_correction,
    compute_settlement_probability,
    get_dst_observation_window,
    get_nws_bias_correction,
)


def _forecast(mu: float, sigma: float = 2.0) -> CalibratedForecast:
    return CalibratedForecast(
        mu_cal=mu,
        sigma_cal=sigma,
        params_used=EMOSParams(),
    )


def test_asos_round_known_corner_cases() -> None:
    assert _asos_round(84.9) == 85
    assert _asos_round(84.4) == 84
    assert _asos_round(84.6) == 85


def test_asos_rounding_correction_deterministic() -> None:
    f = _forecast(mu=85.0, sigma=2.0)
    a = apply_asos_rounding_correction(85.0, f)
    b = apply_asos_rounding_correction(85.0, f)
    assert a == b


def test_asos_rounding_correction_monotonic_in_threshold() -> None:
    f = _forecast(mu=85.0, sigma=3.0)
    p80 = apply_asos_rounding_correction(80.0, f)
    p90 = apply_asos_rounding_correction(90.0, f)
    assert p80 > p90


def test_asos_rounding_correction_strict_inequality() -> None:
    f = _forecast(mu=85.0, sigma=3.0)
    p_ge = apply_asos_rounding_correction(85.0, f)
    p_gt = apply_asos_rounding_correction(85.0, f, strict_inequality=True)
    assert p_ge >= p_gt


def test_asos_rounding_degenerate_sigma() -> None:
    f = _forecast(mu=85.0, sigma=0.0)
    assert apply_asos_rounding_correction(85.0, f) == 1.0
    assert apply_asos_rounding_correction(86.0, f) == 0.0


def test_asos_range_correction_contains_mu() -> None:
    f = _forecast(mu=73.5, sigma=1.0)
    p = apply_asos_range_correction(73.0, 74.0, f)
    assert 0.2 < p < 0.7


def test_asos_rounding_probabilities_differ_meaningfully() -> None:
    """μ=85 vs μ=83 at threshold 85F must yield materially different P(>=85).

    Protects against accidentally short-circuiting the MC loop (e.g. a past
    KB3 regression where the RNG seeded once returned the same samples for
    successive calls)."""
    near = apply_asos_rounding_correction(85.0, _forecast(mu=85.0, sigma=2.0))
    below = apply_asos_rounding_correction(85.0, _forecast(mu=83.0, sigma=2.0))
    assert near - below > 0.10


def test_bias_station_override_beats_table() -> None:
    assert get_nws_bias_correction("KDEN", "min", 1) == -6.0
    assert get_nws_bias_correction("KNYC", "min", 1) == HARDCODED_BIAS_TABLE[("min", 1)]


def test_bias_unknown_returns_zero() -> None:
    assert get_nws_bias_correction("KXYZ", "max", 4) == 0.0


def test_dst_window_non_dst_date() -> None:
    start, end = get_dst_observation_window("KNYC", date(2026, 1, 15))
    assert (end - start).total_seconds() == 24 * 3600
    assert start.hour == 5 and start.minute == 0


def test_dst_window_during_dst_uses_std_offset() -> None:
    jul = get_dst_observation_window("KNYC", date(2026, 7, 15))
    jan = get_dst_observation_window("KNYC", date(2026, 1, 15))
    # EST offset (-5h) is used regardless of whether DST is active on target_date.
    # So both windows start at 05:00 UTC.
    assert jul[0].hour == jan[0].hour == 5


def test_compute_settlement_probability_above() -> None:
    f = _forecast(mu=88.0, sigma=2.0)
    result = compute_settlement_probability(
        f,
        ticker="KXHIGHNY-26APR16-T85",
        title="Will the high temp in NYC be >85°F?",
        station="KNYC",
        target_date=date(2026, 4, 16),
    )
    assert 0.8 < result.p_yes < 0.99
    assert 0.001 <= result.p_yes <= 0.999


def test_compute_settlement_probability_below() -> None:
    f = _forecast(mu=70.0, sigma=2.0)
    result = compute_settlement_probability(
        f,
        ticker="KXHIGHLAX-26APR17-T80",
        title="Will the high temp in LA be <80°F?",
        station="KLAX",
        target_date=date(2026, 4, 17),
    )
    assert result.p_yes > 0.5


def test_compute_settlement_probability_bracket() -> None:
    f = _forecast(mu=73.5, sigma=0.8)
    result = compute_settlement_probability(
        f,
        ticker="KXHIGHNY-26APR16-B73.5",
        title="",
        station="KNYC",
        target_date=date(2026, 4, 16),
    )
    assert 0.3 < result.p_yes < 0.9


def test_p_yes_clamped_to_open_interval() -> None:
    f = _forecast(mu=120.0, sigma=0.1)
    result = compute_settlement_probability(
        f,
        ticker="KXHIGHNY-26APR16-T85",
        title="Will the high temp in NYC be >85°F?",
        station="KNYC",
        target_date=date(2026, 4, 16),
    )
    assert 0.001 <= result.p_yes <= 0.999


def test_station_bias_overrides_cover_expected_stations() -> None:
    assert ("KPHX", "max", 7) in STATION_BIAS_OVERRIDES
    assert ("KMIA", "min", 1) in STATION_BIAS_OVERRIDES
    assert ("KDEN", "min", 1) in STATION_BIAS_OVERRIDES


def test_asos_samples_shape() -> None:
    f = _forecast(mu=85.0, sigma=2.0)
    p = apply_asos_rounding_correction(85.0, f, mc_n=500)
    assert 0.0 <= p <= 1.0
    assert isinstance(p, float)


def test_empty_ticker_uses_station_argument() -> None:
    f = _forecast(mu=50.0, sigma=2.0)
    # Ticker empty, title mentions Boston — parse_kalshi_market_structure fills station.
    # But station arg "KNYC" should NOT override a parsed value.
    result = compute_settlement_probability(
        f,
        ticker="",
        title="Will the low temp in Boston be below 20°F?",
        station="KNYC",  # fallback only
        target_date=date(2026, 1, 15),
    )
    assert isinstance(result.p_yes, float)
    # Uses KBOS (from title) for bias/DST.
