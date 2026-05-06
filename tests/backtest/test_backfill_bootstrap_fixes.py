"""Tests for upstream-bug fixes in backfill scripts (#108, #109, #111, #112)."""

from __future__ import annotations

import pathlib
import sys
from datetime import date
from pathlib import Path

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
