"""Unit tests for `kalshibot4.shared.ingestion.nws_metar` — pure translation,
visibility/wind parsing, and an httpx.MockTransport-based batch-fetch test.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from urllib.parse import parse_qs, urlparse

import httpx
import numpy as np
import pytest

from kalshibot4.shared.ingestion import nws_metar
from kalshibot4.shared.ingestion.nws_metar import (
    _float_or_none,
    _int_or_none,
    _parse_visibility,
    _parse_wind_dir,
    _translate_nws_response,
    fetch_recent_metars_batch,
)
from kalshibot4.shared.models import MetarObs

# ---------- translator ----------


def test_translate_handles_missing_dewp_vrb_wdir_and_plus_vis():
    records = [
        {
            "icaoId": "KNYC",
            "obsTime": 1734567890,  # 2024-12-18 23:04:50 UTC
            "temp": 12.2,
            "dewp": 8.0,
            "wspd": 10,
            "wdir": 240,
            "visib": "10+",
            "rawOb": "METAR KNYC 181200Z 24010KT 10SM CLR 12/08 A3000",
        },
        {
            "icaoId": "KNYC",
            "obsTime": 1734571490,
            "temp": 11.0,
            # dewp missing
            "wspd": 5,
            "wdir": "VRB",
            "visib": "P6SM",
            "rawOb": "SPECI KNYC 181300Z VRB05KT 6SM CLR 11/",
        },
    ]
    obs = _translate_nws_response(records)
    assert len(obs) == 2
    assert all(isinstance(o, MetarObs) for o in obs)

    first, second = obs
    assert first.station == "KNYC"
    assert first.obs_time_utc == datetime.fromtimestamp(1734567890, tz=UTC)
    # 12.2°C → 53.96°F
    assert abs(first.temp_f - (12.2 * 9 / 5 + 32)) < 1e-6
    # 8.0°C → 46.4°F
    assert abs(first.dewpoint_f - (8.0 * 9 / 5 + 32)) < 1e-6
    assert first.wind_dir_deg == 240
    assert first.wind_speed_kt == 10.0
    assert first.visibility_sm == 10.0
    assert first.is_speci is False

    # Missing dewp → NaN, VRB → None, P6SM → 6.0, is_speci True
    assert np.isnan(second.dewpoint_f)
    assert second.wind_dir_deg is None
    assert second.visibility_sm == 6.0
    assert second.is_speci is True


def test_translate_skips_records_missing_temp():
    records = [
        {"icaoId": "KNYC", "obsTime": 1734567890, "temp": None, "rawOb": ""},
        {
            "icaoId": "KNYC",
            "obsTime": 1734571490,
            "temp": 22.0,
            "rawOb": "METAR KNYC ...",
        },
    ]
    out = _translate_nws_response(records)
    assert len(out) == 1
    assert abs(out[0].temp_f - (22.0 * 9 / 5 + 32)) < 1e-6


def test_translate_negative_celsius_conversion():
    # -10°C → 14°F (classic conversion sanity check)
    records = [
        {
            "icaoId": "KMSP",
            "obsTime": 1700000000,
            "temp": -10.0,
            "dewp": -15.0,
            "rawOb": "METAR KMSP 010000Z",
        }
    ]
    out = _translate_nws_response(records)
    assert len(out) == 1
    assert abs(out[0].temp_f - 14.0) < 1e-6
    assert abs(out[0].dewpoint_f - 5.0) < 1e-6


def test_translate_falls_back_to_report_time_when_obsTime_missing():
    records = [
        {
            "icaoId": "KNYC",
            "reportTime": "2026-04-18 12:00:00",
            "temp": 10.0,
            "rawOb": "METAR KNYC",
        }
    ]
    out = _translate_nws_response(records)
    assert len(out) == 1
    assert out[0].obs_time_utc == datetime(2026, 4, 18, 12, 0, tzinfo=UTC)


# ---------- field parsers ----------


def test_parse_visibility_variants():
    assert _parse_visibility("10+") == 10.0
    assert _parse_visibility("6") == 6.0
    assert _parse_visibility("P6SM") == 6.0
    assert _parse_visibility(None) is None
    assert _parse_visibility("") is None
    assert _parse_visibility(7.5) == 7.5
    # Unparseable (e.g. "M1/4SM") → None
    assert _parse_visibility("M1/4SM") is None


def test_parse_wind_dir_variants():
    assert _parse_wind_dir("VRB") is None
    assert _parse_wind_dir("vrb") is None
    assert _parse_wind_dir(240) == 240
    assert _parse_wind_dir("360") == 360
    assert _parse_wind_dir(None) is None
    assert _parse_wind_dir(179.6) == 180  # rounds


def test_float_and_int_helpers():
    assert _float_or_none(None) is None
    assert _float_or_none("bogus") is None
    assert _float_or_none("7.5") == 7.5
    assert _int_or_none("45") == 45
    assert _int_or_none(None) is None


# ---------- batch fetch with MockTransport ----------


def _make_transport(
    captured: dict,
    status_codes: list[int],
    payload: list[dict],
) -> httpx.MockTransport:
    """Build a MockTransport that serves `status_codes` in order, then payload."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["last_url"] = str(request.url)
        captured["calls"] = captured.get("calls", 0) + 1
        idx = min(calls["n"], len(status_codes) - 1)
        code = status_codes[idx]
        calls["n"] += 1
        if code >= 500:
            return httpx.Response(code, text="service unavailable")
        return httpx.Response(code, content=json.dumps(payload).encode())

    return httpx.MockTransport(handler)


def test_fetch_batch_assembles_correct_url_and_parses():
    captured: dict = {}
    payload = [
        {
            "icaoId": "KNYC",
            "obsTime": 1734567890,
            "temp": 10.0,
            "dewp": 5.0,
            "wspd": 8,
            "wdir": 180,
            "visib": "10+",
            "rawOb": "METAR KNYC",
        },
        {
            "icaoId": "KMDW",
            "obsTime": 1734567900,
            "temp": 0.0,
            "dewp": None,
            "wspd": None,
            "wdir": "VRB",
            "visib": "P6SM",
            "rawOb": "METAR KMDW",
        },
    ]
    transport = _make_transport(captured, [200], payload)
    with httpx.Client(transport=transport) as client:
        result = fetch_recent_metars_batch(["KNYC", "KMDW", "KLAX"], hours_back=6, client=client)

    parsed = urlparse(captured["last_url"])
    qs = parse_qs(parsed.query)
    assert parsed.path == "/api/data/metar"
    assert qs["ids"] == ["KNYC,KMDW,KLAX"]
    assert qs["hours"] == ["6"]
    assert qs["format"] == ["json"]
    assert qs["taf"] == ["false"]

    # Every requested station appears, even the one with no records.
    assert set(result.keys()) == {"KNYC", "KMDW", "KLAX"}
    assert len(result["KNYC"]) == 1
    assert len(result["KMDW"]) == 1
    assert result["KLAX"] == []
    # KMDW record has VRB wdir and P6SM vis → None / 6.0
    kmdw = result["KMDW"][0]
    assert kmdw.wind_dir_deg is None
    assert kmdw.visibility_sm == 6.0
    assert np.isnan(kmdw.dewpoint_f)


def test_fetch_batch_retries_on_503_then_succeeds(monkeypatch):
    # Avoid real sleeps during retry backoff.
    monkeypatch.setattr(nws_metar.time, "sleep", lambda _s: None)

    captured: dict = {}
    payload = [
        {
            "icaoId": "KNYC",
            "obsTime": 1734567890,
            "temp": 15.0,
            "dewp": 10.0,
            "rawOb": "METAR KNYC",
        }
    ]
    # 503 first, then 200.
    transport = _make_transport(captured, [503, 200], payload)
    with httpx.Client(transport=transport) as client:
        result = fetch_recent_metars_batch(["KNYC"], hours_back=6, client=client)

    assert captured["calls"] == 2
    assert len(result["KNYC"]) == 1


def test_fetch_batch_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(nws_metar.time, "sleep", lambda _s: None)
    captured: dict = {}
    transport = _make_transport(captured, [503], [])
    with httpx.Client(transport=transport) as client:
        result = fetch_recent_metars_batch(["KNYC"], hours_back=6, client=client)

    # MAX_RETRIES=2 means 3 total attempts.
    assert captured["calls"] == nws_metar.MAX_RETRIES + 1
    assert result == {"KNYC": []}


def test_fetch_batch_empty_icao_list_short_circuits():
    # No HTTP client needed — should return {} immediately.
    assert fetch_recent_metars_batch([], hours_back=6) == {}


# ---------- single-station wrapper ----------


def test_fetch_recent_metars_wrapper_delegates_to_batch():
    captured: dict = {}
    payload = [
        {
            "icaoId": "KNYC",
            "obsTime": 1734567890,
            "temp": 10.0,
            "rawOb": "METAR KNYC",
        }
    ]
    transport = _make_transport(captured, [200], payload)
    with httpx.Client(transport=transport) as client:
        out = nws_metar.fetch_recent_metars("KNYC", hours_back=6, client=client)
    assert len(out) == 1
    assert out[0].station == "KNYC"


if __name__ == "__main__":
    pytest.main([__file__, "-xvs"])
