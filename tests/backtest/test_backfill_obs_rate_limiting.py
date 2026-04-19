"""Tests for ``scripts.backtest.backfill_obs`` — issue #31.

Covers:

- Synoptic (primary) 200 → rows written, IEM not called.
- Synoptic 500 → falls back to IEM, rows written.
- IEM 429 → backs off, retries, eventually succeeds.
- IEM 429 exhausted → logged warning, row count 0, no crash.
- Rate-limit test: 5 sequential IEM calls take ≥ 24s wall-clock
  equivalent (6s × 4 gaps) using an injectable time-mock.
- Checkpoint: re-running the driver skips chunks with a ``.done``
  sentinel and reads the cached parquet instead.

All tests run offline — no real HTTP traffic.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_obs import (  # noqa: E402
    IEM_BACKOFF_SCHEDULE_S,
    OUTPUT_COLUMNS,
    RateLimitConfig,
    asos_to_daily,
    backfill_observations,
    checkpoint_exists,
    checkpoint_paths,
    fetch_chunk_with_fallback,
    fetch_iem_chunk,
    iter_day_chunks,
    parse_synoptic_hourly,
)


# ---------------------------------------------------------------------------
# Fake session / response helpers
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status_code: int, text: str = "", json_data: Any = None):
        self.status_code = status_code
        self.text = text
        self._json = json_data

    def json(self) -> Any:
        if self._json is None:
            raise ValueError("no json")
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    """Simple request-capturing fake ``requests.Session``.

    ``responder`` is a callable ``(url, params) -> FakeResponse`` invoked
    on every ``.get(...)``.
    """

    def __init__(self, responder):
        self._responder = responder
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None):
        params = dict(params or {})
        self.calls.append((url, params))
        return self._responder(url, params)

    def close(self) -> None:
        pass


def _build_synoptic_payload(station: str, timestamps: list[str], temps_c: list[float]) -> dict:
    return {
        "STATION": [
            {
                "STID": station.lstrip("K"),
                "OBSERVATIONS": {
                    "date_time": timestamps,
                    "air_temp_set_1": temps_c,
                },
            }
        ]
    }


def _build_iem_csv(station: str, samples: list[tuple[str, float]]) -> str:
    header = "# comment from IEM\nstation,valid,tmpf\n"
    body = "\n".join(f"{station},{ts},{t}" for ts, t in samples)
    return header + body + "\n"


# ---------------------------------------------------------------------------
# Parsing helpers (pure functions)
# ---------------------------------------------------------------------------


class TestDayChunks:
    def test_single_chunk(self):
        chunks = list(iter_day_chunks("2024-07-01", "2024-07-05", 7))
        assert chunks == [("2024-07-01", "2024-07-05")]

    def test_multiple_chunks(self):
        chunks = list(iter_day_chunks("2024-07-01", "2024-07-15", 7))
        assert [c[0] for c in chunks] == ["2024-07-01", "2024-07-08", "2024-07-15"]
        assert [c[1] for c in chunks] == ["2024-07-07", "2024-07-14", "2024-07-15"]


class TestSynopticParse:
    def test_basic_parse(self):
        payload = _build_synoptic_payload(
            "KNYC",
            ["2024-07-01T00:00:00Z", "2024-07-01T01:00:00Z"],
            [20.0, 25.0],
        )
        df = parse_synoptic_hourly(payload, "KNYC")
        assert list(df.columns) == ["station", "valid", "tmpf"]
        assert len(df) == 2
        # Celsius → Fahrenheit: 20C = 68F, 25C = 77F.
        assert df.iloc[0]["tmpf"] == pytest.approx(68.0)
        assert df.iloc[1]["tmpf"] == pytest.approx(77.0)

    def test_empty_station_list(self):
        df = parse_synoptic_hourly({"STATION": []}, "KNYC")
        assert df.empty
        assert list(df.columns) == ["station", "valid", "tmpf"]

    def test_none_temperatures_skipped(self):
        payload = _build_synoptic_payload(
            "KNYC",
            ["2024-07-01T00:00:00Z", "2024-07-01T01:00:00Z"],
            [None, 10.0],
        )
        df = parse_synoptic_hourly(payload, "KNYC")
        assert len(df) == 1
        assert df.iloc[0]["tmpf"] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Synoptic primary path
# ---------------------------------------------------------------------------


class TestSynopticPrimary:
    def test_synoptic_200_writes_rows_no_iem(self, tmp_path):
        """Mock Synoptic 200 → writes rows, IEM session must not be called."""
        payload = _build_synoptic_payload(
            "KNYC",
            ["2024-07-01T00:00:00Z", "2024-07-01T12:00:00Z"],
            [15.0, 30.0],
        )
        synoptic = FakeSession(lambda url, params: FakeResponse(200, json_data=payload))

        def iem_fail(url, params):  # pragma: no cover — asserts via .calls
            raise AssertionError("IEM should not be called when Synoptic succeeds")

        iem = FakeSession(iem_fail)
        sleeps: list[float] = []

        result = backfill_observations(
            stations=["KNYC"],
            start="2024-07-01",
            end="2024-07-01",
            output=tmp_path / "obs.parquet",
            synoptic_apikey="fake-key",
            synoptic_session=synoptic,
            iem_session=iem,
            sleep_func=sleeps.append,
            chunk_days=7,
        )

        assert list(result.columns) == OUTPUT_COLUMNS
        # 1 max + 1 min row for 2024-07-01 = 2 rows.
        assert len(result) == 2
        assert set(result["target"]) == {"max", "min"}
        assert len(synoptic.calls) == 1
        assert iem.calls == []
        # No IEM sleeps incurred.
        assert sleeps == []

    def test_synoptic_500_falls_back_to_iem(self, tmp_path):
        """Mock Synoptic 500 → falls back to IEM, rows written."""
        synoptic = FakeSession(lambda url, params: FakeResponse(500, text="err"))

        csv_body = _build_iem_csv(
            "KNYC",
            [
                ("2024-07-01 00:00", 60.0),
                ("2024-07-01 12:00", 80.0),
            ],
        )
        iem = FakeSession(lambda url, params: FakeResponse(200, text=csv_body))
        sleeps: list[float] = []

        result = backfill_observations(
            stations=["KNYC"],
            start="2024-07-01",
            end="2024-07-01",
            output=tmp_path / "obs.parquet",
            synoptic_apikey="fake-key",
            synoptic_session=synoptic,
            iem_session=iem,
            sleep_func=sleeps.append,
            chunk_days=7,
        )

        assert len(synoptic.calls) == 1
        assert len(iem.calls) == 1
        assert len(result) == 2  # max + min
        # max = 80F, min = 60F
        max_row = result[result["target"] == "max"].iloc[0]
        min_row = result[result["target"] == "min"].iloc[0]
        assert float(max_row["obs"]) == pytest.approx(80.0)
        assert float(min_row["obs"]) == pytest.approx(60.0)
        # At least one throttle sleep occurred before the IEM call.
        assert any(abs(s - 6.0) < 0.01 for s in sleeps)


# ---------------------------------------------------------------------------
# IEM backoff / rate-limit path
# ---------------------------------------------------------------------------


class TestIEMBackoff:
    def test_iem_429_then_success(self):
        """IEM 429 → backs off, retries, eventually succeeds."""
        responses = [
            FakeResponse(429, text=""),
            FakeResponse(429, text=""),
            FakeResponse(
                200,
                text=_build_iem_csv("KNYC", [("2024-07-01 00:00", 72.0)]),
            ),
        ]
        idx = {"i": 0}

        def responder(url, params):
            r = responses[idx["i"]]
            idx["i"] += 1
            return r

        session = FakeSession(responder)
        sleeps: list[float] = []
        hourly = fetch_iem_chunk(
            "KNYC",
            "2024-07-01",
            "2024-07-01",
            session=session,
            rate_limit=RateLimitConfig(rpm=10, max_retries=5),
            sleep_func=sleeps.append,
            jitter_func=lambda: 0.0,
        )

        assert len(session.calls) == 3
        assert len(hourly) == 1
        assert float(hourly.iloc[0]["tmpf"]) == pytest.approx(72.0)
        # Sleeps recorded: 3 throttle sleeps (6s each) + 2 backoff sleeps (30s, 60s).
        throttle_sleeps = [s for s in sleeps if abs(s - 6.0) < 0.01]
        backoff_sleeps = [s for s in sleeps if s >= 29.9]
        assert len(throttle_sleeps) == 3
        assert len(backoff_sleeps) == 2
        assert backoff_sleeps[0] == pytest.approx(IEM_BACKOFF_SCHEDULE_S[0])
        assert backoff_sleeps[1] == pytest.approx(IEM_BACKOFF_SCHEDULE_S[1])

    def test_iem_429_exhausted_returns_empty(self):
        """IEM 429 exhausted → logged warning, empty frame, no crash."""
        session = FakeSession(lambda url, params: FakeResponse(429, text=""))
        sleeps: list[float] = []
        hourly = fetch_iem_chunk(
            "KNYC",
            "2024-07-01",
            "2024-07-01",
            session=session,
            rate_limit=RateLimitConfig(rpm=10, max_retries=3),
            sleep_func=sleeps.append,
            jitter_func=lambda: 0.0,
        )

        assert hourly.empty
        assert list(hourly.columns) == ["station", "valid", "tmpf"]
        # All 3 attempts fired → 3 throttle sleeps + 3 backoff sleeps.
        assert len(session.calls) == 3
        throttle_sleeps = [s for s in sleeps if abs(s - 6.0) < 0.01]
        backoff_sleeps = [s for s in sleeps if s >= 29.9]
        assert len(throttle_sleeps) == 3
        assert len(backoff_sleeps) == 3

    def test_iem_429_then_fallback_chunk_exhausted_row_count_zero(self, tmp_path):
        """End-to-end: Synoptic 500, IEM 429 exhausted, driver still completes."""
        synoptic = FakeSession(lambda url, params: FakeResponse(500, text="err"))
        iem = FakeSession(lambda url, params: FakeResponse(429, text=""))
        sleeps: list[float] = []

        result = backfill_observations(
            stations=["KNYC"],
            start="2024-07-01",
            end="2024-07-01",
            output=tmp_path / "obs.parquet",
            synoptic_apikey="fake-key",
            synoptic_session=synoptic,
            iem_session=iem,
            rate_limit=RateLimitConfig(rpm=10, max_retries=3),
            sleep_func=sleeps.append,
            chunk_days=7,
        )

        # No rows, but output file exists and has the right schema.
        assert list(result.columns) == OUTPUT_COLUMNS
        assert len(result) == 0
        out = tmp_path / "obs.parquet"
        assert out.exists()
        disk = pd.read_parquet(out)
        assert list(disk.columns) == OUTPUT_COLUMNS
        # Checkpoint sentinel was written so a rerun wouldn't re-hammer IEM.
        assert checkpoint_exists(tmp_path / "obs.parquet", "KNYC", "2024-07-01")


# ---------------------------------------------------------------------------
# Rate-limit wall-clock test (using a simulated clock via sleep accumulator)
# ---------------------------------------------------------------------------


class TestRateLimitBudget:
    def test_five_sequential_iem_calls_take_at_least_24s(self):
        """5 sequential IEM calls at rpm=10 → ≥ 24s (6s × 4 gaps).

        We use an injectable ``sleep_func`` that accumulates virtual
        elapsed time rather than actually sleeping. The assertion is
        that the *total throttle-sleep* budget across 5 calls is
        ≥ 24s (which is what the real wall-clock would be).
        """
        # Each call returns 200 immediately so we only incur throttle sleeps.
        csv_body = _build_iem_csv("KNYC", [("2024-07-01 00:00", 70.0)])
        session = FakeSession(lambda url, params: FakeResponse(200, text=csv_body))

        total_sleep = {"t": 0.0}

        def fake_sleep(s: float) -> None:
            total_sleep["t"] += s

        for _ in range(5):
            fetch_iem_chunk(
                "KNYC",
                "2024-07-01",
                "2024-07-01",
                session=session,
                rate_limit=RateLimitConfig(rpm=10, max_retries=5),
                sleep_func=fake_sleep,
                jitter_func=lambda: 0.0,
            )

        # 5 calls × one 6s pre-sleep each = 30s of simulated throttle time,
        # which comfortably exceeds the ≥24s budget (6s × 4 gaps = 24s) the
        # issue's acceptance criterion asks for.
        assert total_sleep["t"] >= 24.0
        assert len(session.calls) == 5


# ---------------------------------------------------------------------------
# Checkpoint resume
# ---------------------------------------------------------------------------


class TestCheckpointResume:
    def test_rerun_skips_completed_chunks(self, tmp_path):
        """After first run writes a checkpoint, a rerun reads cache and
        doesn't call Synoptic or IEM again."""
        payload = _build_synoptic_payload(
            "KNYC",
            ["2024-07-01T00:00:00Z", "2024-07-01T12:00:00Z"],
            [10.0, 20.0],
        )
        synoptic = FakeSession(lambda url, params: FakeResponse(200, json_data=payload))
        iem = FakeSession(lambda url, params: FakeResponse(200, text=""))

        out = tmp_path / "obs.parquet"

        # Run 1: hits Synoptic.
        r1 = backfill_observations(
            stations=["KNYC"],
            start="2024-07-01",
            end="2024-07-01",
            output=out,
            synoptic_apikey="fake-key",
            synoptic_session=synoptic,
            iem_session=iem,
            sleep_func=lambda s: None,
            chunk_days=7,
        )
        assert len(r1) == 2
        assert len(synoptic.calls) == 1
        assert checkpoint_exists(out, "KNYC", "2024-07-01")
        cache_parquet, done = checkpoint_paths(out, "KNYC", "2024-07-01")
        assert cache_parquet.exists() and done.exists()

        # Run 2: MUST NOT call either session.
        def boom(url, params):  # pragma: no cover
            raise AssertionError("Checkpoint resume should skip network")

        synoptic2 = FakeSession(boom)
        iem2 = FakeSession(boom)

        r2 = backfill_observations(
            stations=["KNYC"],
            start="2024-07-01",
            end="2024-07-01",
            output=out,
            synoptic_apikey="fake-key",
            synoptic_session=synoptic2,
            iem_session=iem2,
            sleep_func=lambda s: None,
            chunk_days=7,
        )
        assert len(r2) == 2
        assert synoptic2.calls == [] and iem2.calls == []
        assert list(r2.columns) == OUTPUT_COLUMNS


# ---------------------------------------------------------------------------
# IEM-only mode when SYNOPTIC_TOKEN missing
# ---------------------------------------------------------------------------


class TestIemOnlyMode:
    def test_no_synoptic_token_uses_iem_only(self, tmp_path, monkeypatch):
        monkeypatch.delenv("SYNOPTIC_TOKEN", raising=False)

        def synoptic_should_not_be_called(url, params):  # pragma: no cover
            raise AssertionError("Synoptic must not be called in IEM-only mode")

        synoptic = FakeSession(synoptic_should_not_be_called)

        csv_body = _build_iem_csv(
            "KNYC",
            [("2024-07-01 00:00", 55.0), ("2024-07-01 18:00", 85.0)],
        )
        iem = FakeSession(lambda url, params: FakeResponse(200, text=csv_body))

        result = backfill_observations(
            stations=["KNYC"],
            start="2024-07-01",
            end="2024-07-01",
            output=tmp_path / "obs.parquet",
            synoptic_apikey=None,  # env also clears it
            synoptic_session=synoptic,
            iem_session=iem,
            sleep_func=lambda s: None,
            chunk_days=7,
        )

        assert len(result) == 2
        assert synoptic.calls == []
        assert len(iem.calls) == 1


# ---------------------------------------------------------------------------
# Schema preservation
# ---------------------------------------------------------------------------


class TestSchemaPreservation:
    def test_asos_to_daily_empty_schema(self):
        df = asos_to_daily(pd.DataFrame(columns=["station", "valid", "tmpf"]))
        assert list(df.columns) == OUTPUT_COLUMNS

    def test_fetch_chunk_with_fallback_schema(self):
        payload = _build_synoptic_payload(
            "KNYC", ["2024-07-01T00:00:00Z"], [0.0]
        )
        synoptic = FakeSession(lambda url, params: FakeResponse(200, json_data=payload))
        iem = FakeSession(lambda url, params: FakeResponse(200, text=""))

        df = fetch_chunk_with_fallback(
            "KNYC",
            "2024-07-01",
            "2024-07-01",
            synoptic_apikey="fake",
            synoptic_session=synoptic,
            iem_session=iem,
            sleep_func=lambda s: None,
        )
        assert list(df.columns) == OUTPUT_COLUMNS
        # 0°C = 32°F, a single hour produces a max+min both equal to 32.
        assert len(df) == 2
        for v in df["obs"]:
            assert float(v) == pytest.approx(32.0)
