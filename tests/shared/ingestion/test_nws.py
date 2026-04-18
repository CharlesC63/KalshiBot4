"""Unit tests for `kalshibot4.shared.ingestion.nws` — CLI parser + bias lookup.
Network fetches are covered in integration tests."""

from __future__ import annotations

from datetime import date

from kalshibot4.shared.ingestion.nws import (
    NWS_BIAS_TABLE,
    _parse_cli_text,
    detect_nws_warm_bias,
    get_seasonal_correction,
)

SAMPLE_CLI_TEXT = """
CLIMATE REPORT
NATIONAL WEATHER SERVICE NEW YORK NY
CLIMATE REPORT FOR NEW YORK CENTRAL PARK NY ... 04/18/2026

WEATHER ITEM                                OBSERVED
MAXIMUM TEMPERATURE (F)        72
MINIMUM TEMPERATURE (F)        48
AVERAGE TEMPERATURE (F)        60.0
PRECIPITATION (INCHES)         0.25
"""


def test_parse_cli_text_extracts_temps_and_date():
    report = _parse_cli_text("KNYC", SAMPLE_CLI_TEXT)
    assert report is not None
    assert report.station == "KNYC"
    assert report.report_date == date(2026, 4, 18)
    assert report.max_temp_f == 72.0
    assert report.min_temp_f == 48.0
    assert report.avg_temp_f == 60.0
    assert report.precip_inches == 0.25
    assert report.parsed_successfully is True


def test_parse_cli_text_handles_trace_precipitation():
    text = SAMPLE_CLI_TEXT.replace("0.25", "T")
    report = _parse_cli_text("KNYC", text)
    # Trace precip → encoded as a very small positive number
    assert report is not None
    assert 0 < (report.precip_inches or 0) < 0.01


def test_parse_cli_text_handles_negative_temps():
    text = """
CLIMATE REPORT FOR SOME STATION ... 01/15/2026

MAXIMUM TEMPERATURE (F)        -5
MINIMUM TEMPERATURE (F)        -20
"""
    report = _parse_cli_text("KMSP", text)
    assert report is not None
    assert report.max_temp_f == -5.0
    assert report.min_temp_f == -20.0


def test_parse_cli_text_no_temps_returns_unparsed_flag():
    report = _parse_cli_text("KNYC", "garbage text without fields")
    # Object is returned but parsed_successfully is False
    assert report is not None
    assert report.parsed_successfully is False
    assert report.max_temp_f is None


def test_get_seasonal_correction_winter_min_is_warm_biased():
    # January min has the strongest documented warm bias (-3.0°F)
    assert get_seasonal_correction("min", 1) == -3.0
    assert get_seasonal_correction("min", 12) == -3.0
    # Summer min is unbiased
    assert get_seasonal_correction("min", 7) == 0.0


def test_get_seasonal_correction_summer_max_slightly_cold_biased():
    assert get_seasonal_correction("max", 7) == 0.5  # July max = slight cold bias


def test_get_seasonal_correction_unknown_returns_zero():
    assert get_seasonal_correction("max", 13) == 0.0
    assert get_seasonal_correction("bogus", 6) == 0.0


def test_detect_nws_warm_bias_delegates_to_table():
    # Function currently returns the table lookup; guard against regression.
    assert detect_nws_warm_bias(35.0, "min", 1) == NWS_BIAS_TABLE["min"][1]
    assert detect_nws_warm_bias(95.0, "max", 7) == NWS_BIAS_TABLE["max"][7]
