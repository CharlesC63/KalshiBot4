"""Tests for scripts/backtest/backfill_nbm.py.

All tests are offline / fixture-driven — no network or AWS access.

The module itself emits a DeprecationWarning on import (issue #45) pointing
at ``backfill_gribstream_nbm.py`` as the preferred replacement. The raw
grib2 path is retained as a safety-net for GribStream outages / air-gapped
runs, so its tests must keep passing. We assert the warning fires on the
first import below, then silence it module-wide so later tests stay green.
"""

from __future__ import annotations

import importlib.util
import pickle
import sys
import warnings
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Keep the deprecation warning from failing any `-W error` test run.
pytestmark = pytest.mark.filterwarnings(
    "ignore:scripts/backtest/backfill_nbm.py is deprecated:DeprecationWarning"
)

# Import the script as a module (not on sys.path by default). Assert the
# module-level DeprecationWarning (issue #45) fires exactly here.
SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "backtest" / "backfill_nbm.py"
spec = importlib.util.spec_from_file_location("kb4_backfill_nbm", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
backfill_nbm = importlib.util.module_from_spec(spec)
sys.modules["kb4_backfill_nbm"] = backfill_nbm
with warnings.catch_warnings(record=True) as _caught:
    warnings.simplefilter("always")
    spec.loader.exec_module(backfill_nbm)
assert any(
    issubclass(w.category, DeprecationWarning)
    and "backfill_nbm.py is deprecated" in str(w.message)
    for w in _caught
), "backfill_nbm.py must emit a DeprecationWarning on import (issue #45)"


def test_backfill_nbm_emits_deprecation_warning_on_import() -> None:
    """Re-import the module fresh and confirm the DeprecationWarning fires."""
    fresh_spec = importlib.util.spec_from_file_location(
        "kb4_backfill_nbm_reimport", SCRIPT_PATH
    )
    assert fresh_spec is not None and fresh_spec.loader is not None
    fresh_mod = importlib.util.module_from_spec(fresh_spec)
    with pytest.warns(DeprecationWarning, match="backfill_nbm.py is deprecated"):
        fresh_spec.loader.exec_module(fresh_mod)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "nbm" / "tiny_nbm.pkl"


# ---------------------------------------------------------------------------
# Nearest gridpoint
# ---------------------------------------------------------------------------

def test_station_nearest_gridpoint() -> None:
    """On a 3×3 grid, verify nearest-neighbour lookup for 2 test stations."""
    lat1d = np.array([30.0, 40.0, 50.0])
    lon1d = np.array([-120.0, -90.0, -60.0])
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    ds = xr.Dataset(
        data_vars={"t2m": (("y", "x"), np.zeros_like(lat2d, dtype=np.float32))},
        coords={
            "latitude": (("y", "x"), lat2d),
            "longitude": (("y", "x"), lon2d),
        },
    )
    idx = backfill_nbm.build_grid_index(ds)

    # Station A near (40, -90) → centre of the grid (y=1, x=1).
    y, x = idx.nearest(40.5, -89.5)
    assert (y, x) == (1, 1)

    # Station B near (30, -60) → corner (y=0, x=2).
    y, x = idx.nearest(29.5, -61.0)
    assert (y, x) == (0, 2)

    # Station C closer to (50, -120) corner (y=2, x=0).
    y, x = idx.nearest(49.0, -121.0)
    assert (y, x) == (2, 0)


# ---------------------------------------------------------------------------
# CLI arg parsing
# ---------------------------------------------------------------------------

def test_cli_arg_parsing() -> None:
    parser = backfill_nbm.build_arg_parser()
    ns = parser.parse_args([
        "--stations", "KNYC,KLAX",
        "--start", "2023-01-01",
        "--end", "2023-01-03",
        "--cycles", "00,12",
        "--max-lead", "48",
        "--output", "/tmp/nbm_out.parquet",
        "--offline",
        "--fixture", str(FIXTURE_PATH),
    ])
    assert ns.stations == "KNYC,KLAX"
    assert ns.start == date(2023, 1, 1)
    assert ns.end == date(2023, 1, 3)
    assert ns.cycles == "00,12"
    assert ns.max_lead == 48
    assert ns.offline is True
    assert Path(ns.fixture) == FIXTURE_PATH

    # --stations all expands.
    assert backfill_nbm._parse_stations("all") == list(backfill_nbm.STATION_COORDS.keys())

    # Cycle parsing.
    assert backfill_nbm._parse_cycles("00,06,12,18") == [0, 6, 12, 18]


# ---------------------------------------------------------------------------
# Key construction + version parsing
# ---------------------------------------------------------------------------

def test_build_nbm_key_and_version() -> None:
    k = backfill_nbm.build_nbm_key(date(2024, 1, 15), 12, 6)
    assert k == "blend.20240115/12/core/blend.t12z.core.f006.co.grib2"

    assert backfill_nbm.parse_nbm_version(k) == "blend.20240115"
    assert backfill_nbm.parse_nbm_version("not-a-key") == "unknown"


# ---------------------------------------------------------------------------
# Offline end-to-end smoke
# ---------------------------------------------------------------------------

def test_backfill_nbm_offline_smoke(tmp_path: Path) -> None:
    out = tmp_path / "nbm_out"
    df = backfill_nbm.run_offline(
        fixture=FIXTURE_PATH,
        stations=["KNYC", "KLAX"],
        start=date(2024, 1, 1),
        end=date(2024, 1, 1),
        cycles=[0, 12],
        max_lead=3,
        output_root=out,
    )
    # Expect 2 stations × 2 cycles × 4 lead hours (0..3 inclusive) = 16 rows.
    assert len(df) == 16

    expected_cols = {
        "issue_time_utc",
        "valid_time_utc",
        "lead_h",
        "station",
        "t_f",
        "source",
        "product",
        "nbm_version",
    }
    assert expected_cols.issubset(df.columns)
    assert set(df["station"].unique()) == {"KNYC", "KLAX"}
    assert set(df["source"].unique()) == {"NBM"}
    assert set(df["product"].unique()) == {"core"}
    assert df["lead_h"].min() == 0
    assert df["lead_h"].max() == 3

    # Partitioned output layout: station=.../issue_date=.../cycle=.../data.parquet
    parts = sorted(out.rglob("data.parquet"))
    assert len(parts) == 4  # 2 stations × 2 cycles × 1 issue_date
    sample = pd.read_parquet(parts[0])
    assert set(sample.columns).issuperset(expected_cols)
    # Dtypes persisted correctly.
    assert sample["lead_h"].dtype == np.int16
    assert sample["t_f"].dtype == np.float32

    # Parsed directory names encode partition values.
    rel = [str(p.relative_to(out)) for p in parts]
    assert any("station=KNYC" in r for r in rel)
    assert any("station=KLAX" in r for r in rel)
    assert any("cycle=00" in r for r in rel)
    assert any("cycle=12" in r for r in rel)


# ---------------------------------------------------------------------------
# Lead-hour filter
# ---------------------------------------------------------------------------

def test_lead_hour_filter(tmp_path: Path) -> None:
    """Rows with lead_h > --max-lead must be excluded."""
    out = tmp_path / "nbm_filter"
    df = backfill_nbm.run_offline(
        fixture=FIXTURE_PATH,
        stations=["KNYC"],
        start=date(2024, 1, 1),
        end=date(2024, 1, 1),
        cycles=[0],
        max_lead=5,
        output_root=out,
    )
    # 0..5 inclusive = 6 rows for one station × one cycle.
    assert len(df) == 6
    assert df["lead_h"].max() == 5
    assert not (df["lead_h"] > 5).any()

    # Manually stuff an out-of-range row and confirm the writer drops it.
    extra = pd.DataFrame([
        {
            "issue_time_utc": datetime(2024, 1, 1, 0, tzinfo=UTC),
            "valid_time_utc": datetime(2024, 1, 4, 0, tzinfo=UTC),
            "lead_h": 999,
            "station": "KNYC",
            "t_f": 55.0,
            "source": "NBM",
            "product": "core",
            "nbm_version": "blend.20240101",
        }
    ])
    out2 = tmp_path / "nbm_filter2"
    out2.mkdir()
    rows = df.to_dict("records") + extra.to_dict("records")
    backfill_nbm._write_partitioned(rows, out2, max_lead=5)
    persisted = pd.concat(
        [pd.read_parquet(p) for p in out2.rglob("data.parquet")], ignore_index=True
    )
    assert persisted["lead_h"].max() <= 5
    assert (persisted["lead_h"] == 999).sum() == 0


# ---------------------------------------------------------------------------
# Checkpoint skip
# ---------------------------------------------------------------------------

def test_checkpoint_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pre-existing checkpoint sentinel must cause process_cycle to bail out."""
    out = tmp_path / "nbm_ckpt"
    out.mkdir()
    ckpt_dir = out / "_checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "2024-01-01_00.done").touch()

    # If process_cycle tried to reach S3, it would hit this stub and fail the test.
    class ExplodingClient:
        def download_file(self, *a: object, **kw: object) -> None:  # pragma: no cover
            raise AssertionError("checkpoint should have short-circuited S3 access")

    rows = backfill_nbm.process_cycle(
        issue_date=date(2024, 1, 1),
        cycle=0,
        stations=["KNYC"],
        max_lead=1,
        output_root=out,
        s3_client=ExplodingClient(),
        tmp_root=tmp_path / "tmp",
    )
    assert rows == 0


# ---------------------------------------------------------------------------
# Fixture-loader format support
# ---------------------------------------------------------------------------

def test_load_fixture_pickle_roundtrip(tmp_path: Path) -> None:
    # Re-save the fixture under a .pickle suffix and make sure it still loads.
    with FIXTURE_PATH.open("rb") as fh:
        ds = pickle.load(fh)
    alt = tmp_path / "tiny.pickle"
    with alt.open("wb") as fh:
        pickle.dump(ds, fh)
    ds2 = backfill_nbm.load_fixture_dataset(alt)
    assert "t2m" in ds2.data_vars
    assert ds2["t2m"].shape == ds["t2m"].shape


# ---------------------------------------------------------------------------
# Unsigned S3 client (sanity — ensures no ambient AWS creds are attached).
# ---------------------------------------------------------------------------

def test_s3_client_is_unsigned() -> None:
    boto3 = pytest.importorskip("boto3")
    from botocore import UNSIGNED

    client = backfill_nbm._make_s3_client()
    # Introspect the signer configured on the client.
    sv = client.meta.config.signature_version
    assert sv is UNSIGNED or sv == UNSIGNED  # identity comparison on the sentinel
    assert client.meta.region_name == backfill_nbm.NBM_REGION
    # Silence unused-import lint.
    assert boto3 is not None
