"""Unit test for §4.1a predictions concatenation helper.

Verifies:
* schema is preserved with an added ``source`` tag,
* Stage-2 microclimate beats Stage-1 seasonal on overlapping
  ``(date, station, target)`` keys,
* gap-fill rows are appended when the gap parquet is present and
  out-of-overlap with Stage 2,
* the helper still works when no gap parquet exists on disk.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.backtest.section4_concat_predictions import (
    REQUIRED_COLUMNS,
    concat_predictions,
)


def _row(
    *,
    date: str,
    station: str,
    target: str,
    mu_cal: float,
    sigma_cal: float,
    fold_idx: int = 0,
    ensemble_mean: float = 75.0,
    ensemble_std: float = 3.0,
    obs: float = 76.0,
    crps: float = 0.5,
    family: str = "normal",
) -> dict[str, object]:
    return {
        "date": date,
        "station": station,
        "target": target,
        "fold_idx": fold_idx,
        "ensemble_mean": ensemble_mean,
        "ensemble_std": ensemble_std,
        "mu_cal": mu_cal,
        "sigma_cal": sigma_cal,
        "obs": obs,
        "crps": crps,
        "distribution_family": family,
    }


def _write(tmp_path: Path, name: str, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS)).to_parquet(path, index=False)
    return path


def test_stage2_overrides_stage1_on_overlap(tmp_path: Path) -> None:
    """Stage-2 mu_cal must win on shared keys; Stage-1-only stations survive."""
    stage2 = _write(
        tmp_path,
        "stage2/predictions.parquet",
        [
            _row(date="2026-04-15", station="KDEN", target="max",
                 mu_cal=80.0, sigma_cal=2.0),
        ],
    )
    stage1 = _write(
        tmp_path,
        "stage1/predictions.parquet",
        [
            _row(date="2026-04-15", station="KDEN", target="max",
                 mu_cal=70.0, sigma_cal=4.0),  # should be displaced
            _row(date="2026-04-15", station="KSEA", target="max",
                 mu_cal=65.0, sigma_cal=3.0),  # KSEA only in Stage 1
        ],
    )

    df = concat_predictions(stage2, stage1, gap_path=None)

    # Stage-2 win for KDEN
    den = df[(df["station"] == "KDEN") & (df["target"] == "max")]
    assert len(den) == 1
    assert den.iloc[0]["mu_cal"] == pytest.approx(80.0)
    assert den.iloc[0]["source"] == "stage2"

    # Stage-1 fallback for KSEA
    sea = df[(df["station"] == "KSEA") & (df["target"] == "max")]
    assert len(sea) == 1
    assert sea.iloc[0]["mu_cal"] == pytest.approx(65.0)
    assert sea.iloc[0]["source"] == "stage1"


def test_gap_appended_when_present(tmp_path: Path) -> None:
    """Gap-fill rows for new dates must appear with source='gap'."""
    stage2 = _write(
        tmp_path, "stage2/predictions.parquet",
        [
            _row(date="2026-04-15", station="KDEN", target="max",
                 mu_cal=80.0, sigma_cal=2.0),
        ],
    )
    stage1 = _write(
        tmp_path, "stage1/predictions.parquet",
        [
            _row(date="2026-04-15", station="KSEA", target="max",
                 mu_cal=65.0, sigma_cal=3.0),
        ],
    )
    gap = _write(
        tmp_path, "gap/predictions.parquet",
        [
            _row(date="2026-04-25", station="KDEN", target="max",
                 mu_cal=82.0, sigma_cal=2.5),
            _row(date="2026-04-25", station="KSEA", target="max",
                 mu_cal=68.0, sigma_cal=3.5),
        ],
    )

    df = concat_predictions(stage2, stage1, gap)

    apr25 = df[df["date"] == pd.Timestamp("2026-04-25")]
    assert len(apr25) == 2
    assert set(apr25["station"]) == {"KDEN", "KSEA"}
    assert all(apr25["source"] == "gap")

    # Pre-existing rows retained
    assert df[(df["station"] == "KDEN") & (df["date"] == pd.Timestamp("2026-04-15"))].iloc[0]["source"] == "stage2"
    assert df[(df["station"] == "KSEA") & (df["date"] == pd.Timestamp("2026-04-15"))].iloc[0]["source"] == "stage1"


def test_missing_gap_parquet_is_ok(tmp_path: Path) -> None:
    """When the gap parquet doesn't exist on disk, helper still produces a result."""
    stage2 = _write(
        tmp_path, "stage2/predictions.parquet",
        [_row(date="2026-04-15", station="KDEN", target="max", mu_cal=80.0, sigma_cal=2.0)],
    )
    stage1 = _write(
        tmp_path, "stage1/predictions.parquet",
        [_row(date="2026-04-15", station="KSEA", target="max", mu_cal=65.0, sigma_cal=3.0)],
    )

    nonexistent = tmp_path / "no_such_gap" / "predictions.parquet"
    df = concat_predictions(stage2, stage1, gap_path=nonexistent)

    assert "gap" not in df["source"].unique().tolist()
    assert set(df["source"].unique()) == {"stage2", "stage1"}
    assert len(df) == 2


def test_schema_preserved(tmp_path: Path) -> None:
    """Output must contain all canonical columns plus 'source'."""
    stage2 = _write(
        tmp_path, "stage2/predictions.parquet",
        [_row(date="2026-04-15", station="KDEN", target="max", mu_cal=80.0, sigma_cal=2.0)],
    )
    stage1 = _write(
        tmp_path, "stage1/predictions.parquet",
        [_row(date="2026-04-15", station="KSEA", target="max", mu_cal=65.0, sigma_cal=3.0)],
    )

    df = concat_predictions(stage2, stage1, gap_path=None)
    expected = set(REQUIRED_COLUMNS) | {"source"}
    assert set(df.columns) == expected
