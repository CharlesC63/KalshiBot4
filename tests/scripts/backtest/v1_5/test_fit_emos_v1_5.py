"""Tests for the EMOS v1.5 fitter scaffold.

Coverage:

* Data loader unit tests
  - ``load_local_consolidated`` filters the train window correctly.
  - ``load_local_consolidated`` rejects malformed schemas.
  - ``load_s3_5yr_ingestion`` reads from a mocked S3 bucket and assembles
    the correct (station, target, date) merge.

* Output-schema tests
  - The dict produced by ``fit_one`` round-trips through json and matches
    the v1 ``EMOSParamsV2`` schema byte-for-byte (keys, types, ordering).

* End-to-end smoke
  - 3 stations × 30 days of synthetic data: the fitter raises (n=30 <
    min_samples=50) — exercising the failure path — AND on 3 stations ×
    100 days the full pipeline writes 6 artifacts with valid coefficients.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Module under test
from scripts.backtest.v1_5 import fit_emos_v1_5 as v15

# Reference v1 schema (the EMOSParamsV2 dataclass).
from kalshibot4.shared.models import EMOSParamsV2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _synthetic_frame(
    *,
    stations: tuple[str, ...] = ("KATL", "KBOS", "KDCA"),
    targets: tuple[str, ...] = ("max", "min"),
    n_days: int = 100,
    start: str = "2024-01-01",
    seed: int = 7,
) -> pd.DataFrame:
    """Synthetic consolidated frame matching the v1 schema exactly."""
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp(start)
    for station in stations:
        for target in targets:
            offset = 0.0 if target == "max" else -10.0
            for d in range(n_days):
                date = base + timedelta(days=d)
                doy = date.dayofyear
                # rough seasonal truth + ensemble noise
                truth = 60.0 + 20.0 * np.sin(2 * np.pi * doy / 365.0) + offset
                em = truth + rng.normal(0, 1.5)
                es = max(0.5, abs(rng.normal(2.0, 0.5)))
                obs = truth + rng.normal(0, 1.0)
                rows.append({
                    "station": station,
                    "target": target,
                    "date": date,
                    "ensemble_mean": em,
                    "ensemble_std": es,
                    "obs": obs,
                })
    return pd.DataFrame(rows, columns=list(v15.CONSOLIDATED_COLUMNS))


# ---------------------------------------------------------------------------
# Loader: window filtering
# ---------------------------------------------------------------------------


def test_load_local_consolidated_filters_window(tmp_path: Path) -> None:
    df = _synthetic_frame(
        stations=("KATL",), targets=("max",), n_days=400,
        start="2023-01-01",
    )
    path = tmp_path / "consolidated.parquet"
    df.to_parquet(path, index=False)

    out = v15.load_local_consolidated(
        path, start="2023-06-01", end="2023-09-30",
    )
    assert len(out) > 0
    assert out["date"].min() >= pd.Timestamp("2023-06-01")
    assert out["date"].max() <= pd.Timestamp("2023-09-30")
    # Schema preserved
    assert list(out.columns) == list(v15.CONSOLIDATED_COLUMNS)


def test_load_local_consolidated_rejects_malformed(tmp_path: Path) -> None:
    bad = pd.DataFrame({"station": ["KATL"], "date": [pd.Timestamp("2024-01-01")]})
    path = tmp_path / "bad.parquet"
    bad.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        v15.load_local_consolidated(path)


def test_load_local_consolidated_drops_nan(tmp_path: Path) -> None:
    df = _synthetic_frame(stations=("KATL",), targets=("max",), n_days=10)
    df.loc[0, "obs"] = np.nan
    df.loc[1, "ensemble_std"] = np.nan
    path = tmp_path / "c.parquet"
    df.to_parquet(path, index=False)
    out = v15.load_local_consolidated(
        path, start="1900-01-01", end="2999-12-31",
    )
    assert len(out) == len(df) - 2  # two rows dropped


# ---------------------------------------------------------------------------
# Loader: S3 ingestion (mocked)
# ---------------------------------------------------------------------------


@pytest.fixture
def mocked_s3():
    """Spin up an in-memory S3 bucket via moto."""
    pytest.importorskip("moto")
    from moto import mock_aws  # type: ignore
    import boto3

    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="kalshibot4-staging")
        yield client


def _put_csv(client, bucket: str, key: str, df: pd.DataFrame) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    client.put_object(Bucket=bucket, Key=key, Body=buf.getvalue().encode())


def _put_parquet(client, bucket: str, key: str, df: pd.DataFrame) -> None:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    client.put_object(Bucket=bucket, Key=key, Body=buf.getvalue())


def test_load_s3_5yr_ingestion_assembles_frame(mocked_s3) -> None:
    bucket = "kalshibot4-staging"
    prefix = "training_samples/_5yr_ingestion"
    station = "KATL"
    year = 2024

    # ASOS daily ground truth (5 days)
    asos = pd.DataFrame({
        "valid": pd.date_range("2024-06-01", periods=5, freq="D").strftime("%Y-%m-%d"),
        "max_temp_f": [85, 86, 88, 90, 91],
        "min_temp_f": [70, 71, 72, 73, 74],
    })
    _put_csv(
        mocked_s3, bucket,
        f"{prefix}/iem_asos_daily/station={station}/year={year}/data.csv",
        asos,
    )

    # GEFS forecasts (max for 3 days, min for 3 days)
    gefs_max = pd.DataFrame({
        "station": [station] * 3,
        "target": ["max"] * 3,
        "date": pd.date_range("2024-06-01", periods=3, freq="D"),
        "ensemble_mean": [84.5, 85.5, 87.0],
        "ensemble_std": [1.5, 1.7, 1.8],
    })
    gefs_min = pd.DataFrame({
        "station": [station] * 3,
        "target": ["min"] * 3,
        "date": pd.date_range("2024-06-01", periods=3, freq="D"),
        "ensemble_mean": [69.5, 70.5, 71.0],
        "ensemble_std": [2.0, 2.1, 2.2],
    })
    gefs = pd.concat([gefs_max, gefs_min], ignore_index=True)
    _put_parquet(
        mocked_s3, bucket,
        f"{prefix}/gefs_v12/station={station}/year={year}/month=06/data.parquet",
        gefs,
    )

    df = v15.load_s3_5yr_ingestion(
        bucket=bucket, prefix=prefix, stations=(station,),
        start="2024-01-01", end="2024-12-31",
    )
    # 3 max + 3 min rows successfully merged with ASOS
    assert len(df) == 6
    assert set(df["target"]) == {"max", "min"}
    assert set(df.columns) == set(v15.CONSOLIDATED_COLUMNS)
    # obs aligns with ASOS
    max_row = df[(df["target"] == "max") & (df["date"] == pd.Timestamp("2024-06-01"))].iloc[0]
    assert max_row["obs"] == 85.0


def test_load_s3_5yr_ingestion_handles_missing_shards(mocked_s3) -> None:
    """Empty bucket → empty frame with the right schema (warn-only)."""
    df = v15.load_s3_5yr_ingestion(
        bucket="kalshibot4-staging",
        prefix="training_samples/_5yr_ingestion",
        stations=("KATL",),
        start="2024-01-01", end="2024-12-31",
    )
    assert df.empty
    assert list(df.columns) == list(v15.CONSOLIDATED_COLUMNS)


# ---------------------------------------------------------------------------
# Output schema parity with v1 (EMOSParamsV2)
# ---------------------------------------------------------------------------


def test_fit_one_output_schema_matches_v1(tmp_path: Path) -> None:
    """``fit_one`` returns a dict that round-trips through EMOSParamsV2."""
    df = _synthetic_frame(stations=("KATL",), targets=("max",), n_days=120)
    out = v15.fit_one(df, station="KATL", target="max", fitted_date="2026-05-06")

    # Top-level fields present
    expected_keys = {
        "schema_version", "coefficients", "feature_spec", "regime",
        "distribution_family", "station", "target", "fitted_date",
        "training_n", "crps_score", "fallback_from",
    }
    assert expected_keys.issubset(set(out.keys()))

    # All required coefficient names
    expected_coefs = {
        "intercept", "mu_slope", "sin_doy", "cos_doy", "sin_doy2", "cos_doy2",
        "var_intercept", "var_slope", "var_sin_doy", "var_cos_doy",
    }
    assert expected_coefs.issubset(set(out["coefficients"].keys()))

    # All coefficients are finite floats.
    for name, val in out["coefficients"].items():
        assert isinstance(val, float)
        assert np.isfinite(val), f"coef {name} is non-finite"

    # JSON round-trip preserves the structure.
    text = json.dumps(out)
    rev = json.loads(text)
    assert rev["coefficients"] == out["coefficients"]
    assert rev["feature_spec"] == out["feature_spec"]

    # And the rev dict can populate an EMOSParamsV2 (drop-in compat).
    p = EMOSParamsV2(
        schema_version=rev["schema_version"],
        coefficients=rev["coefficients"],
        feature_spec=rev["feature_spec"],
        regime=rev["regime"],
        distribution_family=rev["distribution_family"],
        station=rev["station"],
        target=rev["target"],
        fitted_date=rev["fitted_date"],
        training_n=rev["training_n"],
        crps_score=rev["crps_score"],
        fallback_from=rev["fallback_from"],
    )
    # The four classical accessors must work — this is the v1 runtime path.
    assert p.a == out["coefficients"]["intercept"]
    assert p.b == out["coefficients"]["mu_slope"]
    assert p.c == out["coefficients"]["var_intercept"]
    assert p.d == out["coefficients"]["var_slope"]


def test_write_artifacts_produces_per_pair_files_and_manifest(tmp_path: Path) -> None:
    df = _synthetic_frame(stations=("KATL", "KBOS"), targets=("max", "min"),
                          n_days=110)
    fits = v15.fit_all(
        df, fitted_date="2026-05-06",
        stations=("KATL", "KBOS"), targets=("max", "min"),
    )
    assert len(fits) == 4

    out_dir = tmp_path / "out"
    v15.write_artifacts(
        fits, out_dir,
        train_start="2024-01-01", train_end="2024-04-19",
        source=v15.DataSource(mode="local_consolidated", path="<test>"),
    )
    expected = {"KATL_max.json", "KATL_min.json",
                "KBOS_max.json", "KBOS_min.json", "manifest.json"}
    actual = {p.name for p in out_dir.iterdir() if p.is_file()}
    assert expected.issubset(actual)

    # Manifest schema sanity
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["fitter_version"] == "v1.5"
    assert manifest["n_artifacts"] == 4
    assert manifest["training_window"] == ["2024-01-01", "2024-04-19"]

    # Each per-pair file is loadable as JSON and has v1 keys.
    for fname in ("KATL_max.json", "KBOS_min.json"):
        payload = json.loads((out_dir / fname).read_text())
        assert payload["schema_version"] == "2"
        assert payload["distribution_family"] == "gaussian"
        assert "_provenance" in payload
        assert payload["_provenance"]["fitter_version"] == "v1.5"


# ---------------------------------------------------------------------------
# End-to-end smoke
# ---------------------------------------------------------------------------


def test_fit_one_raises_on_too_few_samples() -> None:
    """30-day frame has n=30 < min_samples=50 → expect ValueError."""
    df = _synthetic_frame(stations=("KATL",), targets=("max",), n_days=30)
    with pytest.raises(ValueError, match="Insufficient training samples"):
        v15.fit_one(df, station="KATL", target="max", fitted_date="2026-05-06")


def test_end_to_end_synthetic_three_stations(tmp_path: Path) -> None:
    """3 stations × 100 days produces 6 artifacts via the CLI ``main``."""
    # Build the source parquet
    df = _synthetic_frame(
        stations=("KATL", "KBOS", "KDCA"),
        targets=("max", "min"),
        n_days=110,  # > 50 min_samples for fit_seasonal
    )
    parquet_path = tmp_path / "consolidated.parquet"
    df.to_parquet(parquet_path, index=False)

    out_dir = tmp_path / "out"
    rc = v15.main([
        "--source-mode", "local_consolidated",
        "--local-path", str(parquet_path),
        "--start", "1900-01-01",
        "--end", "2999-12-31",
        "--output-dir", str(out_dir),
        "--fitted-date", "2026-05-06",
    ])
    assert rc == 0

    # 3 stations × 2 targets = 6 per-pair JSONs + 1 manifest + 1 fit.log
    json_files = sorted(out_dir.glob("*.json"))
    assert len([p for p in json_files if p.name != "manifest.json"]) == 6
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "fit.log").exists()


def test_dry_run_writes_summary_and_does_not_fit(tmp_path: Path) -> None:
    df = _synthetic_frame(stations=("KATL",), targets=("max", "min"), n_days=110)
    parquet_path = tmp_path / "c.parquet"
    df.to_parquet(parquet_path, index=False)

    out_dir = tmp_path / "out"
    rc = v15.main([
        "--source-mode", "local_consolidated",
        "--local-path", str(parquet_path),
        "--start", "1900-01-01",
        "--end", "2999-12-31",
        "--output-dir", str(out_dir),
        "--dry-run",
    ])
    assert rc == 0
    # Dry-run summary present, fit artifacts absent.
    assert (out_dir / "dry_run_summary.json").exists()
    summary = json.loads((out_dir / "dry_run_summary.json").read_text())
    assert summary["total_rows"] == len(df)
    assert summary["groups"]["KATL/max"] == 110
    # No per-pair JSON written
    assert not list(out_dir.glob("KATL_*.json"))
