"""Tests for the GribStream-backed NBM + GEFS backfill scripts.

All tests are offline. Every ``requests.post`` call is mocked via
``monkeypatch`` so no HTTP traffic ever reaches GribStream.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Module imports (scripts/backtest is not on sys.path by default)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_NBM_GS_PATH = _REPO_ROOT / "scripts" / "backtest" / "backfill_gribstream_nbm.py"
_GEFS_GS_PATH = _REPO_ROOT / "scripts" / "backtest" / "backfill_gribstream_gefs.py"
_NBM_RAW_PATH = _REPO_ROOT / "scripts" / "backtest" / "backfill_nbm.py"


def _load(name: str, path: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gs_nbm = _load("kb4_backfill_gribstream_nbm_test", _NBM_GS_PATH)
gs_gefs = _load("kb4_backfill_gribstream_gefs_test", _GEFS_GS_PATH)
raw_nbm = _load("kb4_backfill_nbm_test", _NBM_RAW_PATH)


# ---------------------------------------------------------------------------
# Fake requests.Response supporting iter_lines + raise_for_status
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(
        self,
        status_code: int,
        body: str = "",
        *,
        text: str | None = None,
    ) -> None:
        self.status_code = status_code
        self._body = body
        self.text = text if text is not None else body

    def iter_lines(self, decode_unicode: bool = True) -> Iterable[str]:
        for line in self._body.splitlines():
            yield line if decode_unicode else line.encode("utf-8")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests  # type: ignore[import-untyped]

            raise requests.HTTPError(f"{self.status_code}")

    def close(self) -> None:
        pass


class FakeSession:
    """A minimal requests.Session replacement that replays a scripted queue."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        if not self._responses:
            raise AssertionError("FakeSession ran out of scripted responses.")
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# Sample CSV payloads
# ---------------------------------------------------------------------------


NBM_CSV_SERVER_K2F = (
    "forecasted_at,forecasted_time,lat,lon,name,member,temp_k,t_f\n"
    "2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,40.7789,-73.9692,KNYC,0,273.15,32.0\n"
    "2025-01-01T00:00:00Z,2025-01-01T01:00:00Z,40.7789,-73.9692,KNYC,0,283.15,50.0\n"
    "2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,33.9425,-118.408,KLAX,0,293.15,68.0\n"
)


NBM_CSV_KELVIN_ONLY = (
    "forecasted_at,forecasted_time,lat,lon,name,member,temp_k\n"
    "2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,40.7789,-73.9692,KNYC,0,273.15\n"
    "2025-01-01T00:00:00Z,2025-01-01T01:00:00Z,40.7789,-73.9692,KNYC,0,283.15\n"
)


GEFS_CSV_SERVER_K2F = (
    "forecasted_at,forecasted_time,lat,lon,name,member,temp_k,t_f\n"
    "2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,40.7789,-73.9692,KNYC,0,273.15,32.0\n"
    "2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,40.7789,-73.9692,KNYC,1,274.15,33.8\n"
    "2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,40.7789,-73.9692,KNYC,30,272.15,30.2\n"
)


# ---------------------------------------------------------------------------
# Payload construction
# ---------------------------------------------------------------------------


def test_build_payload_includes_kelvin_to_fahrenheit_expression() -> None:
    payload = gs_nbm.build_payload(
        stations=["KNYC", "KLAX"],
        from_time=datetime(2025, 1, 1, tzinfo=UTC),
        until_time=datetime(2025, 1, 2, tzinfo=UTC),
    )
    # Core TMP variable is aliased as temp_k.
    var_aliases = [v.get("alias") for v in payload["variables"]]
    assert "temp_k" in var_aliases
    # Server-side K→F expression present with alias t_f.
    expr_aliases = [e.get("alias") for e in payload.get("expressions", [])]
    assert "t_f" in expr_aliases
    # 2 stations with name fields.
    names = {c["name"] for c in payload["coordinates"]}
    assert names == {"KNYC", "KLAX"}


def test_build_payload_as_of_propagates() -> None:
    as_of = datetime(2025, 4, 1, 12, 0, 0, tzinfo=UTC)
    payload = gs_nbm.build_payload(
        stations=["KNYC"],
        from_time=datetime(2025, 1, 1, tzinfo=UTC),
        until_time=datetime(2025, 1, 2, tzinfo=UTC),
        as_of=as_of,
    )
    assert payload["asOf"] == "2025-04-01T12:00:00Z"


def test_build_payload_no_server_conversion_drops_expressions() -> None:
    payload = gs_nbm.build_payload(
        stations=["KNYC"],
        from_time=datetime(2025, 1, 1, tzinfo=UTC),
        until_time=datetime(2025, 1, 2, tzinfo=UTC),
        server_side_conversion=False,
    )
    assert "expressions" not in payload


def test_build_payload_members_propagates() -> None:
    payload = gs_nbm.build_payload(
        stations=["KNYC"],
        from_time=datetime(2025, 1, 1, tzinfo=UTC),
        until_time=datetime(2025, 1, 2, tzinfo=UTC),
        members=[0, 1, 2, 30],
    )
    assert payload["members"] == [0, 1, 2, 30]


# ---------------------------------------------------------------------------
# CSV parsing + schema parity
# ---------------------------------------------------------------------------


def test_parse_csv_stream_yields_dicts() -> None:
    rows = list(gs_nbm.parse_csv_stream(NBM_CSV_SERVER_K2F.splitlines()))
    assert len(rows) == 3
    assert rows[0]["name"] == "KNYC"
    assert rows[0]["t_f"] == "32.0"


def test_rows_to_nbm_frame_schema_matches_backfill_nbm() -> None:
    """Output schema must match backfill_nbm.py so downstream consumers work."""
    rows = gs_nbm.parse_csv_stream(NBM_CSV_SERVER_K2F.splitlines())
    df = gs_nbm.rows_to_nbm_frame(rows, server_side_conversion=True)
    expected_cols = [
        "issue_time_utc", "valid_time_utc", "lead_h", "station",
        "t_f", "source", "product", "nbm_version",
    ]
    assert list(df.columns) == expected_cols
    # Dtypes match backfill_nbm._write_partitioned.
    assert df["lead_h"].dtype == "int16"
    assert df["t_f"].dtype == "float32"
    assert str(df["issue_time_utc"].dtype).startswith("datetime64")
    assert str(df["valid_time_utc"].dtype).startswith("datetime64")
    # source / product labels.
    assert (df["source"] == "NBM").all()
    assert (df["product"] == "core").all()
    # nbm_version uses blend.YYYYMMDD pattern.
    assert df["nbm_version"].iloc[0] == "blend.20250101"


def test_rows_to_nbm_frame_client_side_kelvin_conversion() -> None:
    """With server_side_conversion=False we must convert K→F ourselves."""
    rows = gs_nbm.parse_csv_stream(NBM_CSV_KELVIN_ONLY.splitlines())
    df = gs_nbm.rows_to_nbm_frame(rows, server_side_conversion=False)
    # 273.15 K → 32 °F, 283.15 K → 50 °F
    assert df["t_f"].iloc[0] == pytest.approx(32.0, abs=1e-3)
    assert df["t_f"].iloc[1] == pytest.approx(50.0, abs=1e-3)


def test_lead_h_derived_from_issue_and_valid_times() -> None:
    rows = gs_nbm.parse_csv_stream(NBM_CSV_SERVER_K2F.splitlines())
    df = gs_nbm.rows_to_nbm_frame(rows)
    assert df["lead_h"].tolist() == [0, 1, 0]


# ---------------------------------------------------------------------------
# GEFS schema + member parsing
# ---------------------------------------------------------------------------


def test_gefs_member_labels() -> None:
    assert gs_gefs.member_label(0) == "c00"
    assert gs_gefs.member_label(1) == "p01"
    assert gs_gefs.member_label(30) == "p30"


def test_gefs_parse_member_value() -> None:
    assert gs_gefs.parse_member_value(0) == (0, "c00")
    assert gs_gefs.parse_member_value("0") == (0, "c00")
    assert gs_gefs.parse_member_value("c00") == (0, "c00")
    assert gs_gefs.parse_member_value("p01") == (1, "p01")
    assert gs_gefs.parse_member_value("30") == (30, "p30")


def test_rows_to_gefs_frame_schema() -> None:
    rows = gs_nbm.parse_csv_stream(GEFS_CSV_SERVER_K2F.splitlines())
    df = gs_gefs.rows_to_gefs_frame(rows, server_side_conversion=True)
    expected = [
        "issue_time_utc", "valid_time_utc", "lead_h", "station",
        "member", "member_idx", "t_f", "source",
    ]
    assert list(df.columns) == expected
    assert df["member_idx"].dtype == "int8"
    assert df["t_f"].dtype == "float32"
    assert (df["source"] == "GEFS").all()
    assert df["member"].tolist() == ["c00", "p01", "p30"]
    assert df["member_idx"].tolist() == [0, 1, 30]


def test_gefs_default_members_is_31() -> None:
    assert gs_gefs.DEFAULT_MEMBERS == list(range(31))
    assert len(gs_gefs.DEFAULT_MEMBERS) == 31


# ---------------------------------------------------------------------------
# HTTP retry / 429 backoff
# ---------------------------------------------------------------------------


def test_429_then_200_succeeds_with_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    session = FakeSession([
        FakeResponse(429, body=""),
        FakeResponse(200, body=NBM_CSV_SERVER_K2F),
    ])
    payload = gs_nbm.build_payload(
        stations=["KNYC"],
        from_time=datetime(2025, 1, 1, tzinfo=UTC),
        until_time=datetime(2025, 1, 2, tzinfo=UTC),
    )
    lines = list(
        gs_nbm.post_timeseries_stream(
            gs_nbm.GRIBSTREAM_NBM_URL,
            payload,
            token="fake-token",
            session=session,  # type: ignore[arg-type]
            sleep_fn=sleeps.append,
            # Use a deterministic "random" that returns zero jitter.
            rand=type("R", (), {"uniform": staticmethod(lambda a, b: 0.0)})(),
        )
    )
    # One retry → exactly one sleep of the first backoff value.
    assert sleeps == [float(gs_nbm.RETRY_BACKOFFS_S[0])]
    # Second call returned the CSV → we should have rows.
    rows = list(gs_nbm.parse_csv_stream(lines))
    assert len(rows) == 3


def test_429_exhausts_retries_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession([FakeResponse(429) for _ in range(3)])
    payload = gs_nbm.build_payload(
        stations=["KNYC"],
        from_time=datetime(2025, 1, 1, tzinfo=UTC),
        until_time=datetime(2025, 1, 2, tzinfo=UTC),
    )
    import requests  # type: ignore[import-untyped]

    with pytest.raises(requests.HTTPError):
        list(
            gs_nbm.post_timeseries_stream(
                gs_nbm.GRIBSTREAM_NBM_URL,
                payload,
                token="fake-token",
                session=session,  # type: ignore[arg-type]
                max_retries=3,
                sleep_fn=lambda *_: None,
                rand=type("R", (), {"uniform": staticmethod(lambda a, b: 0.0)})(),
            )
        )


def test_authorization_header_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeSession([FakeResponse(200, body=NBM_CSV_SERVER_K2F)])
    payload = gs_nbm.build_payload(
        stations=["KNYC"],
        from_time=datetime(2025, 1, 1, tzinfo=UTC),
        until_time=datetime(2025, 1, 2, tzinfo=UTC),
    )
    list(
        gs_nbm.post_timeseries_stream(
            gs_nbm.GRIBSTREAM_NBM_URL,
            payload,
            token="secret-xyz",
            session=session,  # type: ignore[arg-type]
            sleep_fn=lambda *_: None,
        )
    )
    assert session.calls, "no POST was made"
    call = session.calls[0]
    assert call["headers"]["Authorization"] == "Bearer secret-xyz"
    assert call["headers"]["Accept"] == "text/csv"
    # stream=True must be set so memory stays bounded.
    assert call["stream"] is True


# ---------------------------------------------------------------------------
# Chunking + checkpointing
# ---------------------------------------------------------------------------


def test_iter_chunks_bounded_to_end() -> None:
    chunks = list(gs_nbm.iter_chunks(date(2025, 1, 1), date(2025, 1, 10), 3))
    # [1-3], [4-6], [7-9], [10-10]
    assert chunks == [
        (date(2025, 1, 1), date(2025, 1, 3)),
        (date(2025, 1, 4), date(2025, 1, 6)),
        (date(2025, 1, 7), date(2025, 1, 9)),
        (date(2025, 1, 10), date(2025, 1, 10)),
    ]


def test_backfill_resumes_from_done_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-populating .done + .parquet should skip the POST entirely."""
    output = tmp_path / "nbm.parquet"

    # Pre-populate the checkpoint for the first (and only) chunk.
    chunk_start = date(2025, 1, 1)
    ck_parquet, ck_done = gs_nbm.checkpoint_paths(output, chunk_start)
    ck_parquet.parent.mkdir(parents=True, exist_ok=True)
    pre_df = pd.DataFrame({
        "issue_time_utc": pd.to_datetime(["2025-01-01T00:00:00Z"], utc=True),
        "valid_time_utc": pd.to_datetime(["2025-01-01T00:00:00Z"], utc=True),
        "lead_h": pd.Series([0], dtype="int16"),
        "station": ["KNYC"],
        "t_f": pd.Series([32.0], dtype="float32"),
        "source": ["NBM"],
        "product": ["core"],
        "nbm_version": ["blend.20250101"],
    })
    pre_df.to_parquet(ck_parquet, index=False)
    ck_done.touch()

    # Session with NO responses — any POST attempt fails the test.
    session = FakeSession([])

    df = gs_nbm.backfill_gribstream_nbm(
        stations=["KNYC"],
        start=chunk_start,
        end=chunk_start,
        output=output,
        chunk_days=30,
        token="fake",
        session=session,  # type: ignore[arg-type]
        sleep_fn=lambda *_: None,
    )
    assert session.calls == []  # no POST was issued
    assert len(df) == 1
    assert df["station"].iloc[0] == "KNYC"


def test_backfill_end_to_end_writes_output_and_partitioned(
    tmp_path: Path,
) -> None:
    output = tmp_path / "nbm.parquet"
    session = FakeSession([FakeResponse(200, body=NBM_CSV_SERVER_K2F)])

    df = gs_nbm.backfill_gribstream_nbm(
        stations=["KNYC", "KLAX"],
        start=date(2025, 1, 1),
        end=date(2025, 1, 1),
        output=output,
        chunk_days=30,
        token="fake",
        session=session,  # type: ignore[arg-type]
        sleep_fn=lambda *_: None,
    )
    assert output.exists()
    # Schema parity with backfill_nbm.
    on_disk = pd.read_parquet(output)
    assert list(on_disk.columns) == [
        "issue_time_utc", "valid_time_utc", "lead_h", "station",
        "t_f", "source", "product", "nbm_version",
    ]
    assert len(on_disk) == len(df) == 3
    # Partitioned layout mirrors backfill_nbm's directory structure.
    partitioned_root = output.parent / f"{output.stem}_partitioned"
    assert (
        partitioned_root
        / "station=KNYC"
        / "issue_date=2025-01-01"
        / "cycle=00"
        / "data.parquet"
    ).exists()


# ---------------------------------------------------------------------------
# as_of propagation through the full backfill
# ---------------------------------------------------------------------------


def test_as_of_is_sent_in_post_body(tmp_path: Path) -> None:
    output = tmp_path / "nbm.parquet"
    session = FakeSession([FakeResponse(200, body=NBM_CSV_SERVER_K2F)])
    as_of = datetime(2025, 4, 1, 12, 0, 0, tzinfo=UTC)
    gs_nbm.backfill_gribstream_nbm(
        stations=["KNYC"],
        start=date(2025, 1, 1),
        end=date(2025, 1, 1),
        output=output,
        as_of=as_of,
        chunk_days=30,
        token="fake",
        session=session,  # type: ignore[arg-type]
        sleep_fn=lambda *_: None,
    )
    assert session.calls, "no POST was made"
    sent_json = session.calls[0]["json"]
    assert sent_json["asOf"] == "2025-04-01T12:00:00Z"


# ---------------------------------------------------------------------------
# GEFS end-to-end with members=31
# ---------------------------------------------------------------------------


def test_gefs_backfill_sends_members_and_writes_schema(tmp_path: Path) -> None:
    output = tmp_path / "gefs.parquet"
    session = FakeSession([FakeResponse(200, body=GEFS_CSV_SERVER_K2F)])
    df = gs_gefs.backfill_gribstream_gefs(
        stations=["KNYC"],
        start=date(2025, 1, 1),
        end=date(2025, 1, 1),
        output=output,
        chunk_days=30,
        token="fake",
        session=session,  # type: ignore[arg-type]
        sleep_fn=lambda *_: None,
    )
    assert session.calls
    sent_json = session.calls[0]["json"]
    assert sent_json["members"] == list(range(31))
    assert output.exists()
    assert list(df.columns) == [
        "issue_time_utc", "valid_time_utc", "lead_h", "station",
        "member", "member_idx", "t_f", "source",
    ]
    assert set(df["member"].tolist()) == {"c00", "p01", "p30"}


# ---------------------------------------------------------------------------
# STATION_COORDS parity — must re-use the raw backfill's table
# ---------------------------------------------------------------------------


def test_station_coords_reused_from_raw_nbm() -> None:
    assert gs_nbm.STATION_COORDS == raw_nbm.STATION_COORDS
    assert gs_gefs.STATION_COORDS == raw_nbm.STATION_COORDS


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------


def test_cli_parser_nbm() -> None:
    ns = gs_nbm.build_arg_parser().parse_args([
        "--start", "2024-04-19",
        "--end", "2025-04-19",
        "--output", "/tmp/nbm.parquet",
        "--stations", "KNYC", "KLAX",
        "--as-of", "2025-04-01T12:00:00Z",
        "--chunk-days", "15",
    ])
    assert ns.start == date(2024, 4, 19)
    assert ns.end == date(2025, 4, 19)
    assert ns.stations == ["KNYC", "KLAX"]
    assert ns.as_of == "2025-04-01T12:00:00Z"
    assert ns.chunk_days == 15


def test_cli_parser_gefs_default_members() -> None:
    ns = gs_gefs.build_arg_parser().parse_args([
        "--start", "2024-04-19",
        "--end", "2025-04-19",
        "--output", "/tmp/gefs.parquet",
    ])
    assert list(ns.members) == list(range(31))
