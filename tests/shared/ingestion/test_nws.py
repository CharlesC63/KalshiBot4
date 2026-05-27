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

# Simplified fixture used by legacy tests — the observed-temperature block is implicit
# (the `MAXIMUM/MINIMUM TEMPERATURE (F)` lines fall under the TEMPERATURE (F) header).
SAMPLE_CLI_TEXT = """
CLIMATE REPORT
NATIONAL WEATHER SERVICE NEW YORK NY
CLIMATE REPORT FOR NEW YORK CENTRAL PARK NY ... 04/18/2026

WEATHER ITEM                                OBSERVED
TEMPERATURE (F)
MAXIMUM        72
MINIMUM        48
AVERAGE TEMPERATURE (F)        60.0
PRECIPITATION (INCHES)         0.25
"""

# Realistic NWS CLI excerpt that contains BOTH the observed-temperature block AND the
# climate-normals-for-tomorrow block. The bug was that the parser was matching the
# normals block ("MAXIMUM TEMPERATURE (F)") instead of the observed block ("MAXIMUM 80").
# This fixture pins the correct behaviour: parsed values must be the OBSERVED values
# (80/54), NOT the normals (76/48).
REALISTIC_CLI_TEXT = """
CLIMATE SUMMARY FOR MAY 26 2026
NATIONAL WEATHER SERVICE DENVER/BOULDER CO

................................................

WEATHER ITEM   OBSERVED    TIME   RECORD YEAR NORMAL DEPARTURE LAST
                VALUE      (LST)  VALUE       VALUE  FROM       YEAR
                                                     NORMAL
................................................
TEMPERATURE (F)
 MAXIMUM         80    202 PM  95    1942  76      4       62
 MINIMUM         54    422 AM  29    1875  48      6       40
 AVERAGE         67                        62      5       51

PRECIPITATION (IN)
   TODAY          0.00

................................................
CLIMATE NORMALS FOR TOMORROW
NORMAL HIGH                      76
NORMAL LOW                       48
MAXIMUM TEMPERATURE (F)          76        93      2006
MINIMUM TEMPERATURE (F)          48        24      1992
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
    # Use realistic CLI structure with TEMPERATURE (F) / TODAY block + climate normals.
    # Observed values are -5 / -20; normals are 25 / 5 (must NOT be picked up).
    text = """
CLIMATE SUMMARY FOR JANUARY 15 2026

TEMPERATURE (F)
 MAXIMUM         -5    300 PM
 MINIMUM        -20    600 AM

PRECIPITATION (IN)
   TODAY          0.00

CLIMATE NORMALS FOR TOMORROW
MAXIMUM TEMPERATURE (F)          25
MINIMUM TEMPERATURE (F)           5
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


def test_parse_cli_text_extracts_observed_not_climate_normals():
    """Regression guard for the 2026-05-27 production bug.

    The old regex `MAXIMUM\\s+TEMPERATURE\\s*\\(F\\)\\s+(-?\\d+)` matched the
    `CLIMATE NORMALS FOR TOMORROW` block at the bottom of every CLI product, so
    every "observation" patched into training_samples was actually the seasonal
    normal high for the NEXT day rather than today's observed value. This test
    pins the post-fix behaviour: the parser must read 80/54 (observed), not
    76/48 (climate normals)."""
    report = _parse_cli_text("KDEN", REALISTIC_CLI_TEXT)
    assert report is not None
    assert report.report_date == date(2026, 5, 26)
    # OBSERVED values from the TEMPERATURE (F) / TODAY block
    assert report.max_temp_f == 80.0
    assert report.min_temp_f == 54.0
    # MUST NOT equal the climate-normals values (76 / 48)
    assert report.max_temp_f != 76.0
    assert report.min_temp_f != 48.0
    assert report.parsed_successfully is True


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
