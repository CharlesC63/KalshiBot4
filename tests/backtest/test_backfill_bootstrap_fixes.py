"""Tests for upstream-bug fixes in backfill scripts (#108, #109)."""

from __future__ import annotations

import pathlib
import sys
from pathlib import Path

import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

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
