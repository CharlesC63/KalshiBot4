"""Tests for upstream-bug fixes in backfill scripts (#108, #109, #111, #112)."""

from __future__ import annotations

import pathlib
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest import backfill_obs  # noqa: E402
from scripts.backtest.backfill_ensembles import backfill_ensembles  # noqa: E402
from scripts.backtest.backfill_era5 import ensure_cdsapirc  # noqa: E402
from scripts.backtest.backfill_gribstream_nbm import build_arg_parser  # noqa: E402


def test_ensure_cdsapirc_writes_when_env_set_and_rc_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("CDS_API_URL", "https://test.example/api")
    monkeypatch.setenv("CDS_API_KEY", "test:abc")

    ensure_cdsapirc()

    rc = tmp_path / ".cdsapirc"
    assert rc.exists()
    content = rc.read_text()
    assert "url: https://test.example/api" in content
    assert "key: test:abc" in content
    assert (rc.stat().st_mode & 0o777) == 0o600


def test_ensure_cdsapirc_noop_when_rc_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rc = tmp_path / ".cdsapirc"
    rc.write_text("EXISTING")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("CDS_API_URL", "https://other.example/api")
    monkeypatch.setenv("CDS_API_KEY", "other:xyz")

    ensure_cdsapirc()

    assert rc.read_text() == "EXISTING"


def test_nbm_stations_argparse_splits_csv() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--start", "2025-01-01",
            "--end", "2025-01-02",
            "--output", "/tmp/out.parquet",
            "--stations", "kmia,knyc , klax",
        ]
    )
    assert args.stations == ["KMIA", "KNYC", "KLAX"]


def test_obs_provider_hard_errors_on_zero_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#112 Part 2: refuse to write parquet when provider returns 0 usable rows."""

    class _EmptyProvider:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def fetch_all(self, *args, **kwargs):
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )

        def to_daily(self, hourly_df):
            return pd.DataFrame(columns=backfill_obs.OUTPUT_COLUMNS)

    monkeypatch.setattr(backfill_obs, "ISDProvider", _EmptyProvider)
    output = tmp_path / "obs.parquet"
    mapping = tmp_path / "mapping.csv"
    mapping.write_text("icao,usaf,wban\nKNYC,725030,14732\n")

    with pytest.raises(RuntimeError, match="0 usable obs rows"):
        backfill_obs._run_isd_provider(
            stations=["KNYC"],
            start="2026-01-01",
            end="2026-01-02",
            output=output,
            mapping_path=mapping,
        )
    assert not output.exists()


def test_ensembles_horizon_guard_raises_for_archive_dates(tmp_path: Path) -> None:
    """#111: ensemble provider must raise when end is older than horizon."""
    output = tmp_path / "ens.parquet"
    with pytest.raises(RuntimeError, match="gribstream_gefs"):
        backfill_ensembles(
            stations=["KNYC"],
            start="2025-01-01",
            end="2025-01-02",
            output=output,
            offline=False,
            provider="ensemble",
            now=date(2026, 5, 6),
        )
    assert not output.exists()


# ---------------------------------------------------------------------------
# #112 Part 1 — IEM-ASOS provider + auto-fallback
# ---------------------------------------------------------------------------


_IEM_CSV = (
    "station,valid,tmpf,dwpf,drct,sknt,alti,vsby\n"
    "MIA,2026-04-21 00:00,70.0,60.0,90,5,30.00,10\n"
    "MIA,2026-04-21 06:00,65.0,58.0,80,4,30.00,10\n"
    "MIA,2026-04-21 12:00,75.0,62.0,100,6,30.00,10\n"
    "MIA,2026-04-21 18:00,85.0,65.0,110,7,30.00,10\n"
)


class _FakeResp:
    def __init__(self, text: str, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise AssertionError(f"HTTP {self.status_code}")


class _FakeSession:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return _FakeResp(self.text)

    def close(self) -> None:
        pass


def test_iem_asos_provider_fetches_and_collapses_to_daily() -> None:
    """#112 Part 1: IEM provider fetches, parses, and produces daily max/min °F."""
    session = _FakeSession(_IEM_CSV)
    provider = backfill_obs.IEMASOSProvider(http_session=session)
    hourly = provider.fetch_range(
        "KMIA", date(2026, 4, 21), date(2026, 4, 21)
    )

    assert list(hourly.columns) == [
        "station", "timestamp", "tmp_c", "tmp_qc",
        "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
        "slp_hpa", "vis_m",
    ]
    assert (hourly["station"] == "KMIA").all()
    assert len(hourly) == 4
    # IEM URL got 'MIA' (K-stripped) as the station code.
    assert session.calls[0]["params"]["station"] == "MIA"

    daily = provider.to_daily(hourly)
    assert set(daily["target"]) == {"max", "min"}
    max_row = daily[daily["target"] == "max"].iloc[0]
    min_row = daily[daily["target"] == "min"].iloc[0]
    assert max_row["obs"] == pytest.approx(85.0, abs=1e-3)
    assert min_row["obs"] == pytest.approx(65.0, abs=1e-3)
    assert max_row["station"] == "KMIA"
    assert max_row["date"] == "2026-04-21"


def test_obs_provider_auto_fallback_isd_to_iem_for_current_year(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#112 Part 1: --provider isd auto-flips to iem-asos when end_year >= today."""
    output = tmp_path / "obs.parquet"

    isd_called: list[bool] = []
    iem_called: list[bool] = []

    def _fake_isd(**kw):
        isd_called.append(True)
        return pd.DataFrame()

    def _fake_iem(**kw):
        iem_called.append(True)
        return pd.DataFrame()

    monkeypatch.setattr(backfill_obs, "_run_isd_provider", _fake_isd)
    monkeypatch.setattr(backfill_obs, "_run_iem_asos_provider", _fake_iem)

    class _FakeDate(date):
        @classmethod
        def today(cls) -> date:
            return date(2026, 5, 6)

    monkeypatch.setattr(backfill_obs, "date", _FakeDate)

    argv = [
        "backfill_obs",
        "--stations", "KMIA",
        "--start", "2026-01-01",
        "--end", "2026-04-30",
        "--output", str(output),
        "--provider", "isd",
    ]
    with patch.object(sys, "argv", argv):
        backfill_obs.main()

    assert iem_called == [True]
    assert isd_called == []


def test_obs_provider_no_fallback_for_past_year(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#112 Part 1: --provider isd stays ISD when end is in a past year."""
    output = tmp_path / "obs.parquet"

    isd_called: list[bool] = []
    iem_called: list[bool] = []

    def _fake_isd(**kw):
        isd_called.append(True)
        return pd.DataFrame()

    def _fake_iem(**kw):
        iem_called.append(True)
        return pd.DataFrame()

    monkeypatch.setattr(backfill_obs, "_run_isd_provider", _fake_isd)
    monkeypatch.setattr(backfill_obs, "_run_iem_asos_provider", _fake_iem)

    class _FakeDate(date):
        @classmethod
        def today(cls) -> date:
            return date(2026, 5, 6)

    monkeypatch.setattr(backfill_obs, "date", _FakeDate)

    argv = [
        "backfill_obs",
        "--stations", "KMIA",
        "--start", "2025-01-01",
        "--end", "2025-12-31",
        "--output", str(output),
        "--provider", "isd",
    ]
    with patch.object(sys, "argv", argv):
        backfill_obs.main()

    assert isd_called == [True]
    assert iem_called == []
