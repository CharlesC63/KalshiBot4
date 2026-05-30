"""Tests for `shared.settlement.parsing`."""

from __future__ import annotations

from datetime import date

from kalshibot4.shared.settlement.parsing import (
    TICKER_PREFIX_TO_ICAO,
    ComparisonType,
    parse_kalshi_market_structure,
)


def test_parse_threshold_ticker_above() -> None:
    s = parse_kalshi_market_structure(
        "KXHIGHNY-26APR16-T85",
        "Will the high temp in NYC be >85°F?",
    )
    assert s.threshold_f == 85.0
    assert s.comparison == ComparisonType.ABOVE
    assert s.station_icao == "KNYC"
    assert s.market_type == "high_temp"
    # Kalshi ticker dates are YYMMMDD (see parsing.py): "26APR16" → year 2026,
    # April, day 16 → 2026-04-16 (NOT DDMMMYY / 2016-04-26).
    assert s.target_date == date(2026, 4, 16)
    assert s.threshold_upper_f is None


def test_parse_threshold_ticker_below_from_title() -> None:
    s = parse_kalshi_market_structure(
        "KXHIGHLAX-26APR17-T78",
        "Will the high temp in LA be <78°F?",
    )
    assert s.comparison == ComparisonType.BELOW
    assert s.station_icao == "KLAX"


def test_parse_low_ticker_defaults_below_without_angle() -> None:
    s = parse_kalshi_market_structure("LOWNY-26APR16-T32", "")
    assert s.comparison == ComparisonType.BELOW
    assert s.market_type == "low_temp"
    assert s.station_icao == "KNYC"


def test_parse_bracket_ticker() -> None:
    s = parse_kalshi_market_structure("KXHIGHNY-26APR16-B73.5", "")
    assert s.comparison == ComparisonType.RANGE
    assert s.threshold_f == 73.0
    assert s.threshold_upper_f == 74.0


def test_parse_eight_digit_date() -> None:
    s = parse_kalshi_market_structure("HIGHNY-20260416-T85", "")
    assert s.target_date == date(2026, 4, 16)


def test_parse_falls_back_to_title_when_ticker_empty() -> None:
    s = parse_kalshi_market_structure(
        "",
        "Will the high temp in Phoenix exceed 105°F on July 15, 2026?",
    )
    assert s.threshold_f == 105.0
    assert s.comparison == ComparisonType.ABOVE
    assert s.station_icao == "KPHX"
    assert s.target_date == date(2026, 7, 15)


def test_parse_title_below_keywords() -> None:
    s = parse_kalshi_market_structure(
        "",
        "Will the low temp in Boston be below 20°F?",
    )
    assert s.comparison == ComparisonType.BELOW
    assert s.station_icao == "KBOS"
    assert s.market_type == "low_temp"


def test_all_ticker_prefixes_resolve() -> None:
    for prefix, icao in TICKER_PREFIX_TO_ICAO.items():
        s = parse_kalshi_market_structure(f"{prefix}-26APR16-T50", "")
        assert s.station_icao == icao, f"{prefix} → {s.station_icao}, want {icao}"


def test_unknown_ticker_returns_defaults() -> None:
    s = parse_kalshi_market_structure("GARBAGE", "")
    assert s.threshold_f == 0.0
    assert s.station_icao == ""
    assert s.target_date is None
