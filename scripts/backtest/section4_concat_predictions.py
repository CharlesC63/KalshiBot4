"""§4.1a EMOS predictions concatenation helper.

Merges the per-stage Stage-2 microclimate and Stage-1 seasonal predictions
parquets (and, when present, the §4.1a Apr 21 – May 4 gap-fill parquet)
into a single ``section4_unified_predictions.parquet``.

Deduplication policy
--------------------
For overlapping ``(date, station, target)`` rows, Stage-2 microclimate wins
over Stage-1 seasonal — i.e., the §3.5 winner takes precedence and Stage 1
fills in only when Stage 2 has no row. The gap-fill parquet (if present) is
treated as "newest writable", but the same Stage-2-over-Stage-1 preference
applies within the gap parquet via its own ``stage`` column when available;
otherwise rows are taken as-is.

Inputs (canonical paths)
------------------------
* Stage-2 backbone:
  ``data/backtest/results/phase3_20260504_stage2_fixed/stage2_microclimate/predictions.parquet``
* Stage-1 fallback (covers KSEA/KSFO and other non-stage2 stations):
  ``data/backtest/results/phase2_20260504/stage1_seasonal/predictions.parquet``
* Optional gap-fill (§4.1a output, may not exist yet):
  ``data/backtest/results/section4_gap_20260421_20260504/predictions.parquet``

Output
------
``data/backtest/results/section4_unified_predictions.parquet``

Schema preserved
----------------
``[date, station, target, fold_idx, ensemble_mean, ensemble_std, mu_cal,
sigma_cal, obs, crps, distribution_family]`` — plus an added ``source``
column tagging the originating parquet (``stage2`` / ``stage1`` / ``gap``)
for downstream §4.1b debugging.

Usage
-----
::

    python scripts/backtest/section4_concat_predictions.py [--out PATH]

Read-only with respect to v1 fitter, ``decision_pipeline.py``,
``emos_edge.py``, and ``conviction.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_STAGE2 = (
    REPO_ROOT
    / "data/backtest/results/phase3_20260504_stage2_fixed/stage2_microclimate/predictions.parquet"
)
DEFAULT_STAGE1 = (
    REPO_ROOT
    / "data/backtest/results/phase2_20260504/stage1_seasonal/predictions.parquet"
)
DEFAULT_GAP = (
    REPO_ROOT
    / "data/backtest/results/section4_gap_20260421_20260504/predictions.parquet"
)
DEFAULT_OUT = (
    REPO_ROOT
    / "data/backtest/results/section4_unified_predictions.parquet"
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "station",
    "target",
    "fold_idx",
    "ensemble_mean",
    "ensemble_std",
    "mu_cal",
    "sigma_cal",
    "obs",
    "crps",
    "distribution_family",
)


def _load(path: Path, source_tag: str) -> pd.DataFrame:
    """Load a predictions parquet and tag it with its ``source``."""
    df = pd.read_parquet(path)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    # Normalise date dtype to pd.Timestamp so dedup keys align across inputs.
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["source"] = source_tag
    return df[list(REQUIRED_COLUMNS) + ["source"]]


def concat_predictions(
    stage2_path: Path = DEFAULT_STAGE2,
    stage1_path: Path = DEFAULT_STAGE1,
    gap_path: Path | None = DEFAULT_GAP,
) -> pd.DataFrame:
    """Merge the predictions parquets with Stage-2 > gap > Stage-1 priority.

    The priority order, for any ``(date, station, target)`` key:

    1. Stage-2 microclimate (the §3.5 winner; in-universe stations only)
    2. §4.1a gap-fill (when present; covers Apr 21 – May 4 only)
    3. Stage-1 seasonal (broader station coverage; older window)

    Rationale: the gap parquet should take precedence over Stage 1 within
    its window because its dates are post-Stage-1's last training day; but
    Stage 2's calibrator has empirically lower CRPS (per §3.5), so it
    still wins over the gap fill on dates where both happen to overlap.

    Returns the unified DataFrame; does NOT write to disk.
    """
    frames: list[pd.DataFrame] = []
    frames.append(_load(stage2_path, "stage2"))
    if gap_path is not None and Path(gap_path).exists():
        frames.append(_load(gap_path, "gap"))
    frames.append(_load(stage1_path, "stage1"))

    # Concatenate in priority order (highest priority first).  Then
    # drop_duplicates(keep='first') will retain the highest-priority row.
    unified = pd.concat(frames, ignore_index=True)
    unified = unified.drop_duplicates(
        subset=["date", "station", "target"], keep="first"
    ).sort_values(["station", "target", "date"]).reset_index(drop=True)
    return unified


def write_unified(
    out_path: Path = DEFAULT_OUT,
    stage2_path: Path = DEFAULT_STAGE2,
    stage1_path: Path = DEFAULT_STAGE1,
    gap_path: Path | None = DEFAULT_GAP,
) -> Path:
    """Concatenate and write the unified parquet to ``out_path``."""
    df = concat_predictions(stage2_path, stage1_path, gap_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return out_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concatenate §4 EMOS predictions parquets (stage2 > gap > stage1)."
    )
    parser.add_argument("--stage2", type=Path, default=DEFAULT_STAGE2)
    parser.add_argument("--stage1", type=Path, default=DEFAULT_STAGE1)
    parser.add_argument(
        "--gap",
        type=Path,
        default=DEFAULT_GAP,
        help="Optional §4.1a gap-fill parquet (skipped if missing).",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    gap = args.gap if args.gap and args.gap.exists() else None
    if args.gap and not args.gap.exists():
        print(f"[info] gap parquet not present: {args.gap} — skipping")
    out = write_unified(args.out, args.stage2, args.stage1, gap)
    df = pd.read_parquet(out)
    print(f"wrote {len(df):,} rows → {out}")
    print(
        f"  date range: {df['date'].min().date()} → {df['date'].max().date()}"
    )
    print(f"  stations:   {sorted(df['station'].unique())}")
    print(f"  by source:  {df['source'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
