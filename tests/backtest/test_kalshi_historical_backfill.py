"""Tests for ``scripts.backtest.backfill_kalshi_historical``.

All tests run fully offline:

* ``TestOfflineRoundTrip`` exercises the end-to-end pipeline using the
  committed JSON fixtures at ``tests/backtest/fixtures/kalshi_historical/``.
* ``TestKalshiClientRetry`` and ``TestKalshiClientPagination`` stub out
  httpx with tiny fakes — no network traffic and no credentials required.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_kalshi_historical import (  # noqa: E402
    DEFAULT_STATIONS,
    OUTPUT_COLUMNS,
    STATION_TO_SERIES_FALLBACK,
    KalshiClient,
    OfflineKalshi,
    _strike_type_from_kalshi,
    backfill_kalshi_historical,
    infer_target_from_title,
    market_to_row,
    parse_strike,
    rows_to_dataframe,
    write_partitioned,
)

FIXTURE_DIR = (
    _REPO / "tests" / "backtest" / "fixtures" / "kalshi_historical"
)


# ---------------------------------------------------------------------------
# Pure-function unit tests
# ---------------------------------------------------------------------------


class TestDefaults:
    def test_fifteen_stations(self):
        assert len(DEFAULT_STATIONS) == 15
        assert all(len(s) == 4 and s.startswith("K") for s in DEFAULT_STATIONS)

    def test_fallback_covers_all_defaults(self):
        missing = [s for s in DEFAULT_STATIONS if s not in STATION_TO_SERIES_FALLBACK]
        assert missing == []

    def test_output_schema(self):
        expected = {
            "ticker", "event_ticker", "series_ticker", "station", "target",
            "strike", "strike_type", "strike_upper", "open_time", "close_time",
            "settle_time", "resolution", "volume", "open_interest_peak",
            "yes_settlement_price",
        }
        assert set(OUTPUT_COLUMNS) == expected


class TestTargetInference:
    @pytest.mark.parametrize(
        "title,expected",
        [
            ("Highest temperature in NYC", "high"),
            ("Low temperature Dallas", "low"),
            ("Average temperature July", "avg"),
            ("HIGH TEMP CHI", "high"),
            ("rainfall monthly", "unknown"),
        ],
    )
    def test_inference(self, title, expected):
        assert infer_target_from_title(title) == expected


class TestStrikeParsing:
    def test_above_uses_floor_strike(self):
        mkt = {"strike_type": "greater", "floor_strike": 84, "ticker": "KXHIGHNY-26APR17-T84"}
        strike, upper = parse_strike(mkt)
        assert strike == 84.0
        assert upper is None

    def test_below_uses_cap_strike(self):
        mkt = {"strike_type": "less", "cap_strike": 77, "ticker": "KXHIGHNY-26APR17-T77"}
        strike, upper = parse_strike(mkt)
        assert strike == 77.0
        assert upper is None

    def test_between_uses_floor_and_cap(self):
        mkt = {
            "strike_type": "between",
            "floor_strike": 81,
            "cap_strike": 82,
            "ticker": "KXHIGHNY-26APR17-B81.5",
        }
        strike, upper = parse_strike(mkt)
        assert strike == 81.0
        assert upper == 82.0

    def test_between_falls_back_to_subtitle(self):
        mkt = {
            "strike_type": "between",
            "subtitle": "83\u00b0 to 84\u00b0",
            "ticker": "KXHIGHNY-26APR17-B83.5",
        }
        strike, upper = parse_strike(mkt)
        assert (strike, upper) == (83.0, 84.0)

    def test_ticker_suffix_fallback(self):
        mkt = {"strike_type": "greater", "ticker": "KXHIGHNY-26APR17-T91"}
        strike, _ = parse_strike(mkt)
        assert strike == 91.0

    def test_strike_type_normalisation(self):
        assert _strike_type_from_kalshi("greater") == "above"
        assert _strike_type_from_kalshi("less") == "below"
        assert _strike_type_from_kalshi("between") == "between"


class TestMarketToRow:
    def test_yes_resolution_maps_to_100(self):
        mkt = {
            "ticker": "KXHIGHNY-26APR17-T84",
            "event_ticker": "KXHIGHNY-26APR17",
            "result": "yes",
            "strike_type": "greater",
            "floor_strike": 84,
            "volume_fp": "123.4",
            "open_interest_fp": "999",
            "open_time": "2026-04-16T14:00:00Z",
            "close_time": "2026-04-18T04:59:00Z",
            "settlement_ts": "2026-04-18T12:02:54Z",
        }
        row = market_to_row(mkt, station="KNYC", series_ticker="KXHIGHNY", target="high")
        assert row["yes_settlement_price"] == 100.0
        assert row["resolution"] == "yes"
        assert row["volume"] == 123
        assert row["open_interest_peak"] == 999
        assert row["strike_type"] == "above"
        assert row["target"] == "high"
        assert row["station"] == "KNYC"

    def test_no_resolution_maps_to_zero(self):
        mkt = {
            "ticker": "KXHIGHNY-26APR17-T77",
            "result": "no",
            "strike_type": "less",
            "cap_strike": 77,
        }
        row = market_to_row(mkt, station="KNYC", series_ticker="KXHIGHNY", target="high")
        assert row["yes_settlement_price"] == 0.0
        assert row["resolution"] == "no"


# ---------------------------------------------------------------------------
# Offline round-trip via committed fixtures
# ---------------------------------------------------------------------------


class TestOfflineRoundTrip:
    def test_fixture_files_committed(self):
        assert (FIXTURE_DIR / "series.json").exists()
        assert (FIXTURE_DIR / "events_KXHIGHNY.json").exists()
        assert (FIXTURE_DIR / "events_KXHIGHCHI.json").exists()
        assert any(FIXTURE_DIR.glob("markets_KXHIGHNY-*.json"))
        assert any(FIXTURE_DIR.glob("markets_KXHIGHCHI-*.json"))

    def test_offline_kalshi_returns_empty_for_unknown(self):
        off = OfflineKalshi(FIXTURE_DIR)
        payload = off.get("/trade-api/v2/markets", {"event_ticker": "UNKNOWN"})
        assert payload == {"cursor": "", "markets": []}

    def test_full_pipeline_two_stations(self, tmp_path):
        out = tmp_path / "parquet"
        summary = backfill_kalshi_historical(
            stations=["KNYC", "KMDW"],
            start="2020-01-01",
            end="2030-12-31",
            out_dir=out,
            offline=True,
            fixture_dir=FIXTURE_DIR,
        )
        assert summary["stations_requested"] == 2
        assert summary["stations_resolved"] == 2
        assert summary["rows_written"] > 0
        # Two stations × 2 events × 5 markets = 20 rows max — we trimmed.
        assert summary["rows_written"] <= 20

        # Check partition layout.
        nyc = list((out / "station=KNYC").rglob("*.parquet"))
        chi = list((out / "station=KMDW").rglob("*.parquet"))
        assert nyc, "no KNYC parquet written"
        assert chi, "no KMDW parquet written"

        # Schema validation on one of the files.
        df = pd.read_parquet(nyc[0])
        assert list(df.columns) == OUTPUT_COLUMNS
        assert df["station"].iloc[0] == "KNYC"
        assert df["series_ticker"].iloc[0] == "KXHIGHNY"
        assert df["target"].iloc[0] in {"high", "low", "avg", "unknown"}
        assert df["resolution"].isin(["yes", "no", ""]).all()

        # Station status recorded both cities.
        status = summary["station_status"]
        assert status["KNYC"]["series_ticker"] == "KXHIGHNY"
        assert status["KMDW"]["series_ticker"] == "KXHIGHCHI"
        assert status["KNYC"]["markets"] > 0

        # Rules captured — each station should have at least primary text.
        rules = summary["rules_by_station"]
        assert "KNYC" in rules
        assert "Central Park" in rules["KNYC"]["rules_primary_verbatim"]

    def test_unknown_station_falls_through(self, tmp_path):
        out = tmp_path / "parquet"
        # ``KXYZ`` has no fixture, no fallback — backfill should not crash.
        summary = backfill_kalshi_historical(
            stations=["KXYZ"],
            start="2020-01-01",
            end="2030-12-31",
            out_dir=out,
            offline=True,
            fixture_dir=FIXTURE_DIR,
        )
        assert summary["stations_resolved"] == 0
        assert summary["rows_written"] == 0


# ---------------------------------------------------------------------------
# Pagination + retry — stub httpx
# ---------------------------------------------------------------------------


class _FakeResp:
    def __init__(self, status: int, payload: dict[str, Any]):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class _FakeClient:
    """httpx-like client driven by a pre-scripted list of responses."""

    def __init__(self, responses: list[_FakeResp]):
        self._responses = list(responses)
        self.calls: list[str] = []

    def get(self, url: str, headers: dict[str, str] | None = None):
        self.calls.append(url)
        if not self._responses:
            raise AssertionError(f"unexpected call #{len(self.calls)} to {url}")
        return self._responses.pop(0)

    def close(self):
        pass


class _StubSigner:
    """Drop-in replacement for :class:`KalshiSigner` in stub-only tests."""

    key_id = "stub"

    def __call__(self, method: str, path: str) -> dict[str, str]:
        return {
            "KALSHI-ACCESS-KEY": "stub",
            "KALSHI-ACCESS-SIGNATURE": "sig",
            "KALSHI-ACCESS-TIMESTAMP": "1",
            "accept": "application/json",
        }


class TestKalshiClientPagination:
    def test_paginate_walks_cursor_until_empty(self):
        responses = [
            _FakeResp(200, {
                "events": [{"event_ticker": "A"}, {"event_ticker": "B"}],
                "cursor": "c1",
            }),
            _FakeResp(200, {
                "events": [{"event_ticker": "C"}],
                "cursor": "",
            }),
        ]
        client = KalshiClient(
            signer=_StubSigner(),
            http_client=_FakeClient(responses),
            request_delay_s=0.0,
        )
        items = list(client.paginate(
            "/trade-api/v2/events",
            {"series_ticker": "KXHIGHNY", "status": "settled"},
            "events",
        ))
        assert [i["event_ticker"] for i in items] == ["A", "B", "C"]
        # Second call must carry the cursor.
        assert "cursor=c1" in client.http_client.calls[1]


class TestKalshiClientRetry:
    def test_backs_off_on_429(self, monkeypatch):
        # Patch sleep so the test runs instantly.
        import scripts.backtest.backfill_kalshi_historical as mod
        monkeypatch.setattr(mod.time, "sleep", lambda _s: None)

        responses = [
            _FakeResp(429, {}),
            _FakeResp(500, {}),
            _FakeResp(200, {"series": [], "cursor": ""}),
        ]
        client = KalshiClient(
            signer=_StubSigner(),
            http_client=_FakeClient(responses),
            request_delay_s=0.0,
        )
        payload = client.get("/trade-api/v2/series")
        assert payload == {"series": [], "cursor": ""}
        assert len(client.http_client.calls) == 3

    def test_raises_after_exhaustion(self, monkeypatch):
        import scripts.backtest.backfill_kalshi_historical as mod
        monkeypatch.setattr(mod.time, "sleep", lambda _s: None)

        responses = [_FakeResp(503, {}) for _ in range(10)]
        client = KalshiClient(
            signer=_StubSigner(),
            http_client=_FakeClient(responses),
            max_retries=3,
            request_delay_s=0.0,
        )
        with pytest.raises(RuntimeError):
            client.get("/trade-api/v2/series")


# ---------------------------------------------------------------------------
# Write-partitioned smoke test
# ---------------------------------------------------------------------------


class TestWritePartitioned:
    def test_partition_by_station_and_year_month(self, tmp_path):
        rows = [
            {
                "ticker": "T1", "event_ticker": "E1", "series_ticker": "S1",
                "station": "KNYC", "target": "high", "strike": 80.0,
                "strike_type": "above", "strike_upper": float("nan"),
                "open_time": pd.Timestamp("2024-07-01T00:00", tz="UTC"),
                "close_time": pd.Timestamp("2024-07-01T04:59", tz="UTC"),
                "settle_time": pd.Timestamp("2024-07-01T12:00", tz="UTC"),
                "resolution": "yes", "volume": 10, "open_interest_peak": 5,
                "yes_settlement_price": 100.0,
            },
            {
                "ticker": "T2", "event_ticker": "E2", "series_ticker": "S1",
                "station": "KNYC", "target": "high", "strike": 82.0,
                "strike_type": "above", "strike_upper": float("nan"),
                "open_time": pd.Timestamp("2024-08-01T00:00", tz="UTC"),
                "close_time": pd.Timestamp("2024-08-01T04:59", tz="UTC"),
                "settle_time": pd.Timestamp("2024-08-01T12:00", tz="UTC"),
                "resolution": "no", "volume": 3, "open_interest_peak": 1,
                "yes_settlement_price": 0.0,
            },
        ]
        df = rows_to_dataframe(rows)
        n = write_partitioned(df, tmp_path)
        assert n == 2
        assert (tmp_path / "station=KNYC" / "2024-07" / "data.parquet").exists()
        assert (tmp_path / "station=KNYC" / "2024-08" / "data.parquet").exists()
