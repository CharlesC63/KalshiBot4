"""Phase 1 exit-gate data-assembly orchestrator.

Runs each Phase 1 backfill as an isolated subprocess, merges the daily
ensemble + observation outputs into a single consolidated parquet that
``run_backtest.py`` can consume, and emits an ``assembly_report.json``
describing what was assembled, how long each source took, and any gaps.

This script is **orchestration only** — it never imports from the
individual backfill modules and never modifies their output schemas. If
a backfill's CLI or output layout changes, only the per-source
``SourceSpec`` in this file needs updating.

Usage
-----
::

    python scripts/backtest/assemble_backtest_dataset.py \\
        --stations KNYC,KLAX,KDEN \\
        --start 2024-07-01 --end 2024-08-29 \\
        --output-dir data/backtest/validation_60d

Flags
-----
``--skip-live-if-cached``
    (default: on) skip any backfill whose sentinel output already exists.
``--only ensembles,obs,...``
    run only the listed backfills.
``--dry-run``
    print the plan and exit; no subprocesses launched.
``--per-source-timeout-s N``
    per-backfill wall-clock cap (default 1200 s / 20 min, per brief).
``--nbm-source {gribstream,raw-grib2}``
    which NBM backfill to run (default ``gribstream``). The ``raw-grib2`` path
    invokes the legacy, deprecated ``backfill_nbm.py`` that pulls ~180 MB-per-
    lead-hour CONUS core grib2 files from the public ``noaa-nbm-grib2-pds``
    S3 bucket; it is retained only as a fallback for GribStream outages,
    air-gapped environments, and provenance audits. See issue #45.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

# Load .env.local if present (credentials for live backfills). Never log values.
try:
    import dotenv

    _ENV_PATH = Path(".env.local")
    if _ENV_PATH.exists():
        dotenv.load_dotenv(_ENV_PATH)
except Exception:  # pragma: no cover — dotenv is a soft dep for live runs only
    pass


# ---------------------------------------------------------------------------
# Per-source configuration
# ---------------------------------------------------------------------------


@dataclass
class SourceSpec:
    """Description of one backfill and how to invoke it.

    Attributes
    ----------
    name
        Short identifier used in the assembly report and log filename.
    script
        Path to the backfill script (relative to repo root).
    output_kind
        ``"file"`` for a single parquet file; ``"dir"`` for a partitioned
        directory tree (``station=.../date=...`` or similar).
    output_subpath
        Output location under ``--output-dir``.
    build_argv
        Callable that returns the CLI argv (excluding ``python`` and the
        script path itself) given the run parameters.
    klax_only
        If True, this source runs only if KLAX is in the station list.
    required_env
        Environment variables that must be set for the live run. Missing
        vars cause the source to be recorded as ``skipped:no-credentials``.
    """

    name: str
    script: str
    output_kind: str  # "file" | "dir"
    output_subpath: str
    build_argv: Any  # Callable[[RunParams, Path], list[str]]
    klax_only: bool = False
    required_env: list[str] = field(default_factory=list)


@dataclass
class RunParams:
    """Orchestrator run parameters.

    Attributes
    ----------
    stations, start, end
        Window + station list.
    output_dir
        Writable root where the consolidated parquet + assembly_report.json
        land. Also the default root under which each backfill writes its
        own subdir (``obs/``, ``ensembles/``, ...) — i.e. the input_root
        for the subsequent consolidation step.
    data_root
        Optional override for the input root that the backfill
        subprocesses write to, and that consolidation reads from. When
        ``None`` (default), falls back to ``output_dir`` so the pre-flag
        behaviour is preserved bit-for-bit. Setting this lets a single
        assembler run target ``full_2yr/`` inputs while writing its
        reports elsewhere.
    """

    stations: list[str]
    start: str
    end: str
    output_dir: Path
    data_root: Path | None = None

    @property
    def input_root(self) -> Path:
        """Where per-source backfill outputs are expected to live."""
        return self.data_root if self.data_root is not None else self.output_dir


def _ensembles_argv(p: RunParams, out: Path) -> list[str]:
    return [
        "--stations",
        ",".join(p.stations),
        "--start",
        p.start,
        "--end",
        p.end,
        "--output",
        str(out),
    ]


def _obs_argv(p: RunParams, out: Path) -> list[str]:
    return [
        "--stations",
        ",".join(p.stations),
        "--start",
        p.start,
        "--end",
        p.end,
        "--output",
        str(out),
    ]


def _hf_asos_argv(p: RunParams, out: Path) -> list[str]:
    return [
        "--stations",
        ",".join(p.stations),
        "--start",
        p.start,
        "--end",
        p.end,
        "--out",
        str(out),
    ]


def _era5_argv(p: RunParams, out: Path) -> list[str]:
    return [
        "--stations",
        ",".join(p.stations),
        "--start",
        p.start,
        "--end",
        p.end,
        "--output",
        str(out),
    ]


def _nbm_argv(p: RunParams, out: Path) -> list[str]:
    return [
        "--stations",
        ",".join(p.stations),
        "--start",
        p.start,
        "--end",
        p.end,
        "--output",
        str(out),
    ]


def _goes_argv(p: RunParams, out: Path) -> list[str]:
    # goes_marine has no --stations flag (KLAX-only by design).
    return [
        "--start",
        p.start,
        "--end",
        p.end,
        "--output",
        str(out),
    ]


def _kalshi_argv(p: RunParams, out: Path) -> list[str]:
    return [
        "--stations",
        ",".join(p.stations),
        "--start",
        p.start,
        "--end",
        p.end,
        "--out",
        str(out),
    ]


SOURCES: list[SourceSpec] = [
    SourceSpec(
        name="ensembles",
        script="scripts/backtest/backfill_ensembles.py",
        output_kind="file",
        output_subpath="ensembles/ensembles.parquet",
        build_argv=_ensembles_argv,
        # Open-Meteo's historical-forecast endpoint works without an API key
        # (non-commercial free tier); OPEN_METEO_API_KEY is used only when
        # present. We don't block on it here.
        required_env=[],
    ),
    SourceSpec(
        name="obs",
        script="scripts/backtest/backfill_obs.py",
        output_kind="file",
        output_subpath="obs/obs.parquet",
        build_argv=_obs_argv,
    ),
    SourceSpec(
        name="hf_asos",
        script="scripts/backtest/backfill_hf_asos.py",
        output_kind="dir",
        output_subpath="hf_asos",
        build_argv=_hf_asos_argv,
        required_env=["SYNOPTIC_TOKEN"],
    ),
    SourceSpec(
        name="era5",
        script="scripts/backtest/backfill_era5.py",
        output_kind="dir",
        output_subpath="era5",
        build_argv=_era5_argv,
        # CDS auth comes from ~/.cdsapirc or CDS_API_KEY; we don't enforce it
        # here because cdsapi supports several auth paths.
    ),
    SourceSpec(
        name="nbm",
        script="scripts/backtest/backfill_nbm.py",
        output_kind="dir",
        output_subpath="nbm",
        build_argv=_nbm_argv,
    ),
    SourceSpec(
        name="goes",
        script="scripts/backtest/backfill_goes_marine.py",
        output_kind="dir",
        output_subpath="goes",
        build_argv=_goes_argv,
        klax_only=True,
    ),
    SourceSpec(
        name="kalshi_historical",
        script="scripts/backtest/backfill_kalshi_historical.py",
        output_kind="dir",
        output_subpath="kalshi_historical",
        build_argv=_kalshi_argv,
        required_env=["KALSHI_API_KEY_ID", "KALSHI_PRIVATE_KEY_PATH"],
    ),
]


# ---------------------------------------------------------------------------
# Plan / execution
# ---------------------------------------------------------------------------


def _output_exists(kind: str, path: Path) -> bool:
    """Return True if an existing sentinel output is present for this source."""
    if kind == "file":
        return path.is_file() and path.stat().st_size > 0
    if kind == "dir":
        if not path.is_dir():
            return False
        # Any parquet file under the tree counts as a cached output.
        return any(path.rglob("*.parquet"))
    raise ValueError(f"Unknown output_kind: {kind}")


# NBM source selection (#45). The GribStream script ships in PR #44; if it is
# not yet present on disk we fall back to the legacy raw-grib2 path with a log
# warning so the orchestrator remains runnable regardless of merge order.
NBM_SOURCE_SCRIPTS: dict[str, str] = {
    "gribstream": "scripts/backtest/backfill_gribstream_nbm.py",
    "raw-grib2": "scripts/backtest/backfill_nbm.py",
}


def _resolve_nbm_script(nbm_source: str, repo_root: Path | None = None) -> str:
    """Resolve the NBM script path, falling back to raw-grib2 if needed.

    GribStream is the default (#45). If ``--nbm-source gribstream`` is chosen
    but the GribStream script isn't on disk yet (e.g. PR #44 not merged in this
    checkout), log a warning and fall back to the legacy raw-grib2 path so the
    orchestrator still runs.
    """
    if nbm_source not in NBM_SOURCE_SCRIPTS:
        raise ValueError(
            f"Unknown --nbm-source {nbm_source!r}; "
            f"expected one of {sorted(NBM_SOURCE_SCRIPTS)}"
        )
    script = NBM_SOURCE_SCRIPTS[nbm_source]
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    if not (root / script).exists():
        if nbm_source == "gribstream":
            logger.warning(
                "NBM source 'gribstream' requested but {} is missing; "
                "falling back to deprecated raw-grib2 path (issue #45). "
                "This usually means PR #44 hasn't merged yet in this checkout.",
                script,
            )
            return NBM_SOURCE_SCRIPTS["raw-grib2"]
        logger.warning(
            "NBM source {!r} script {} is missing; leaving path as-is.",
            nbm_source,
            script,
        )
    return script


def build_plan(
    params: RunParams,
    only: list[str] | None,
    skip_cached: bool,
    nbm_source: str = "gribstream",
) -> list[dict[str, Any]]:
    """Build the ordered execution plan.

    Each plan entry records the source name, argv, output path, and why
    it will run (``"execute"``) or not (``"skip:cached"``, ``"skip:only"``,
    ``"skip:klax-not-in-stations"``).

    ``nbm_source`` selects the NBM backfill script (``gribstream`` default
    or ``raw-grib2`` fallback). See issue #45.
    """
    plan: list[dict[str, Any]] = []
    only_set = {s.strip() for s in only} if only else None
    nbm_script = _resolve_nbm_script(nbm_source)

    for spec in SOURCES:
        # Swap in the selected NBM script without mutating the module-level
        # SourceSpec (keeps SOURCES immutable across calls / tests).
        script_path = nbm_script if spec.name == "nbm" else spec.script
        # Per-source outputs live under ``input_root`` so that a later
        # consolidation run with the same ``--data-root`` can pick them
        # up. When ``--data-root`` is not provided, ``input_root`` is
        # identical to ``output_dir``, preserving the legacy behaviour.
        out_path = params.input_root / spec.output_subpath
        entry: dict[str, Any] = {
            "name": spec.name,
            "script": script_path,
            "output": str(out_path),
            "output_kind": spec.output_kind,
        }

        if only_set is not None and spec.name not in only_set:
            entry["action"] = "skip:only"
            plan.append(entry)
            continue

        if spec.klax_only and "KLAX" not in params.stations:
            entry["action"] = "skip:klax-not-in-stations"
            plan.append(entry)
            continue

        if skip_cached and _output_exists(spec.output_kind, out_path):
            entry["action"] = "skip:cached"
            plan.append(entry)
            continue

        argv = [sys.executable, script_path, *spec.build_argv(params, out_path)]
        entry["argv"] = argv
        entry["action"] = "execute"
        entry["required_env"] = list(spec.required_env)
        plan.append(entry)

    return plan


def _missing_env_vars(names: list[str]) -> list[str]:
    return [n for n in names if not os.environ.get(n)]


def _count_rows(kind: str, path: Path) -> int:
    """Best-effort row count of a backfill output. Returns 0 on failure."""
    try:
        if kind == "file" and path.is_file():
            return len(pd.read_parquet(path, columns=None))
        if kind == "dir" and path.is_dir():
            parts = list(path.rglob("*.parquet"))
            if not parts:
                return 0
            total = 0
            for pth in parts:
                try:
                    total += len(pd.read_parquet(pth, columns=None))
                except Exception:
                    continue
            return total
    except Exception as exc:
        logger.warning("row count failed for {}: {}", path, exc)
    return 0


def execute_plan(
    plan: list[dict[str, Any]],
    log_dir: Path,
    per_source_timeout_s: int,
) -> dict[str, dict[str, Any]]:
    """Execute each ``"execute"`` plan entry, capturing stdout/stderr to logs."""
    log_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}

    for entry in plan:
        name = entry["name"]
        out_path = Path(entry["output"])
        log_path = log_dir / f"{name}.log"
        action = entry["action"]

        rec: dict[str, Any] = {
            "status": "skipped",
            "action": action,
            "log": str(log_path.relative_to(log_dir.parent))
            if log_dir.parent in log_path.parents
            else str(log_path),
            "wall_s": 0.0,
        }

        if action == "skip:cached":
            rec["status"] = "cached"
            rec["rows"] = _count_rows(entry["output_kind"], out_path)
            rec["output"] = entry["output"]
            results[name] = rec
            continue

        if action in {"skip:only", "skip:klax-not-in-stations"}:
            rec["status"] = "skipped"
            rec["output"] = entry["output"]
            results[name] = rec
            continue

        # action == "execute"
        required = list(entry.get("required_env", []))
        missing = _missing_env_vars(required)
        if missing:
            rec["status"] = "skipped:no-credentials"
            rec["missing_env_count"] = len(missing)
            rec["output"] = entry["output"]
            logger.warning(
                "{}: missing {} required env var(s); skipping.",
                name,
                len(missing),
            )
            results[name] = rec
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        argv: list[str] = entry["argv"]
        # Log a sanitized argv (no env values are ever in argv).
        logger.info("→ {}: {}", name, shlex.join(argv))

        t0 = time.monotonic()
        status = "ok"
        exit_code = 0
        try:
            with log_path.open("w") as log_fp:
                log_fp.write(f"# {name}\n# argv: {shlex.join(argv)}\n\n")
                log_fp.flush()
                proc = subprocess.run(
                    argv,
                    stdout=log_fp,
                    stderr=subprocess.STDOUT,
                    timeout=per_source_timeout_s,
                    check=False,
                )
            exit_code = proc.returncode
            if exit_code != 0:
                status = "error"
        except subprocess.TimeoutExpired:
            status = "timeout"
            exit_code = -1
            logger.warning(
                "{}: exceeded {}s wall-clock cap; continuing with remaining sources.",
                name,
                per_source_timeout_s,
            )
        except Exception as exc:
            status = "error"
            exit_code = -2
            logger.warning("{}: unexpected error {}", name, exc)

        wall_s = time.monotonic() - t0
        rows = _count_rows(entry["output_kind"], out_path)
        if status == "ok" and rows == 0:
            # Backfill exited 0 but produced no rows — partial gap.
            status = "partial"

        rec.update(
            {
                "status": status,
                "exit_code": exit_code,
                "wall_s": round(wall_s, 2),
                "rows": rows,
                "output": entry["output"],
            }
        )
        results[name] = rec

    return results


# ---------------------------------------------------------------------------
# Consolidation
# ---------------------------------------------------------------------------


def _derive_ensembles_from_nbm(nbm_root: Path) -> pd.DataFrame:
    """Collapse NBM hourly forecasts to daily max/min ensemble_mean/std.

    Fallback data source for when the Open-Meteo ensembles parquet is
    missing or empty. Reads every partition under ``nbm_root`` and, per
    ``(station, valid_date_utc)``, returns both the max and min of
    ``t_f`` (as ensemble_mean) plus the std across all lead-times (as a
    rough ensemble_std proxy). Writes no files.
    """
    parts = list(nbm_root.rglob("*.parquet")) if nbm_root.is_dir() else []
    if not parts:
        return pd.DataFrame(
            columns=["station", "date", "target", "ensemble_mean", "ensemble_std"]
        )
    frames = []
    for p in parts:
        try:
            frames.append(pd.read_parquet(p))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(
            columns=["station", "date", "target", "ensemble_mean", "ensemble_std"]
        )
    df = pd.concat(frames, ignore_index=True)
    required = {"station", "valid_time_utc", "t_f"}
    if not required.issubset(df.columns):
        return pd.DataFrame(
            columns=["station", "date", "target", "ensemble_mean", "ensemble_std"]
        )
    df["valid_time_utc"] = pd.to_datetime(df["valid_time_utc"], utc=True)
    df["date"] = df["valid_time_utc"].dt.strftime("%Y-%m-%d")
    rows: list[dict] = []
    for (station, date), grp in df.groupby(["station", "date"], sort=False):
        t_vals = grp["t_f"].dropna().to_numpy()
        if t_vals.size == 0:
            continue
        rows.append(
            {
                "station": station,
                "date": date,
                "target": "max",
                "ensemble_mean": float(t_vals.max()),
                "ensemble_std": float(max(t_vals.std(ddof=0), 1.5)),
            }
        )
        rows.append(
            {
                "station": station,
                "date": date,
                "target": "min",
                "ensemble_mean": float(t_vals.min()),
                "ensemble_std": float(max(t_vals.std(ddof=0), 1.5)),
            }
        )
    return pd.DataFrame(rows)


def _derive_obs_from_era5(era5_root: Path) -> pd.DataFrame:
    """Load ERA5 daily reanalysis as a fallback obs source.

    ERA5 produces ``t_high_f``/``t_low_f`` per ``(station, date)``; we
    reshape into the canonical obs schema
    ``[station, date, target, obs]``. Fallback used only when
    ``obs.parquet`` is missing or empty (e.g. IEM rate-limited).
    """
    parts = list(era5_root.rglob("*.parquet")) if era5_root.is_dir() else []
    if not parts:
        return pd.DataFrame(columns=["station", "date", "target", "obs"])
    frames = []
    for p in parts:
        try:
            frames.append(pd.read_parquet(p))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=["station", "date", "target", "obs"])
    df = pd.concat(frames, ignore_index=True)
    required = {"station", "date", "t_high_f", "t_low_f"}
    if not required.issubset(df.columns):
        return pd.DataFrame(columns=["station", "date", "target", "obs"])
    max_rows = df[["station", "date", "t_high_f"]].rename(columns={"t_high_f": "obs"})
    max_rows["target"] = "max"
    min_rows = df[["station", "date", "t_low_f"]].rename(columns={"t_low_f": "obs"})
    min_rows["target"] = "min"
    out = pd.concat([max_rows, min_rows], ignore_index=True)
    return out[["station", "date", "target", "obs"]]


def consolidate(
    output_dir: Path,
    stations: list[str],
    start: str,
    end: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Merge ensembles + obs into a single row-per-(station, date, target) frame.

    When the primary per-day sources (Open-Meteo ensembles, IEM obs) are
    missing rows, fall back to NBM (for ensemble_mean/std) and ERA5 (for
    obs) so that ``run_backtest.py`` still has usable inputs. All
    fallbacks are logged as gaps.

    Returns
    -------
    df, gaps
        ``df`` is the consolidated DataFrame (columns
        ``station, target, date, ensemble_mean, ensemble_std, obs``).
        ``gaps`` is a list of human-readable warning strings describing
        any missing rows and any fallback source promotions.
    """
    gaps: list[str] = []
    ens_path = output_dir / "ensembles" / "ensembles.parquet"
    obs_path = output_dir / "obs" / "obs.parquet"

    if not ens_path.is_file():
        gaps.append(f"ensembles parquet missing at {ens_path}")
        ens = pd.DataFrame(
            columns=["station", "date", "target", "ensemble_mean", "ensemble_std"]
        )
    else:
        ens = pd.read_parquet(ens_path)

    if ens.empty:
        # Fallback: derive ensemble stats from NBM forecasts if they exist.
        fallback = _derive_ensembles_from_nbm(output_dir / "nbm")
        if not fallback.empty:
            gaps.append(
                "ensembles: empty; derived from NBM forecasts as fallback "
                f"({len(fallback)} rows)"
            )
            ens = fallback

    if not obs_path.is_file():
        gaps.append(f"obs parquet missing at {obs_path}")
        obs = pd.DataFrame(columns=["station", "date", "target", "obs"])
    else:
        obs = pd.read_parquet(obs_path)

    # Augment obs with ERA5 reanalysis for any station that has no obs rows
    # (e.g. IEM rate-limited during the live run).
    era5_obs = _derive_obs_from_era5(output_dir / "era5")
    if not era5_obs.empty:
        have_stations = set(obs["station"].astype(str).unique()) if not obs.empty else set()
        # Canonicalise both sides to 4-letter ICAO before comparing.
        have_canon = {s if s.startswith("K") else "K" + s for s in have_stations if s}
        era5_canon = set(era5_obs["station"].astype(str).unique())
        promoted = era5_canon - have_canon
        if promoted:
            gaps.append(
                "obs: ERA5 fallback promoted for stations "
                f"{sorted(promoted)} ({len(era5_obs)} rows available)"
            )
            # Only add ERA5 rows for stations missing from obs.
            era5_add = era5_obs[era5_obs["station"].isin(promoted)]
            obs = pd.concat([obs, era5_add], ignore_index=True)

    # Normalize dtypes for a clean outer-join. The IEM ASOS backfill writes
    # bare 3-letter codes ("NYC") while Open-Meteo writes 4-letter ICAO
    # ("KNYC"); we canonicalise everything to ICAO 4-letter form here so the
    # downstream join is station-agnostic.
    def _canon_station(s: str) -> str:
        s = str(s).upper().strip()
        if len(s) == 3 and s.isalpha() and not s.startswith("K"):
            return "K" + s
        return s

    for frame in (ens, obs):
        if "date" in frame.columns and not frame.empty:
            frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        if "station" in frame.columns and not frame.empty:
            frame["station"] = frame["station"].map(_canon_station)
        if "target" in frame.columns and not frame.empty:
            frame["target"] = frame["target"].astype(str).str.lower()

    # Filter to the requested window + stations.
    start_d = start
    end_d = end
    stations_u = [s.upper() for s in stations]
    if not ens.empty:
        ens = ens[
            ens["station"].isin(stations_u)
            & (ens["date"] >= start_d)
            & (ens["date"] <= end_d)
        ]
    if not obs.empty:
        obs = obs[
            obs["station"].isin(stations_u)
            & (obs["date"] >= start_d)
            & (obs["date"] <= end_d)
        ]

    merged = ens.merge(
        obs,
        on=["station", "date", "target"],
        how="outer",
    )

    # Record gaps: per-station missing rows, per-column NaN counts.
    expected_days = (pd.to_datetime(end) - pd.to_datetime(start)).days + 1
    expected_rows_per_station = expected_days * 2  # max + min targets
    for st in stations_u:
        got = int((merged["station"] == st).sum()) if not merged.empty else 0
        if got < expected_rows_per_station:
            gaps.append(
                f"{st}: {got}/{expected_rows_per_station} (station-date-target) rows"
            )

    if not merged.empty:
        for col in ("ensemble_mean", "ensemble_std", "obs"):
            if col in merged.columns:
                missing = int(merged[col].isna().sum())
                if missing > 0:
                    gaps.append(f"{col}: {missing} NaN row(s)")

    # Stable column order for run_backtest.py.
    desired = ["station", "target", "date", "ensemble_mean", "ensemble_std", "obs"]
    for c in desired:
        if c not in merged.columns:
            merged[c] = pd.NA
    merged = merged[desired].sort_values(["station", "date", "target"]).reset_index(drop=True)

    return merged, gaps


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------


def _build_report(
    params: RunParams,
    plan: list[dict[str, Any]],
    per_source: dict[str, dict[str, Any]],
    consolidated_rows: int,
    consolidated_path: str,
    gaps: list[str],
) -> dict[str, Any]:
    return {
        "run_utc": datetime.now(UTC).isoformat(),
        "window": {"start": params.start, "end": params.end},
        "stations": params.stations,
        "sources": per_source,
        "plan": [
            {k: v for k, v in entry.items() if k != "argv"} for entry in plan
        ],
        "consolidated": {
            "rows": consolidated_rows,
            "path": consolidated_path,
            "gaps": gaps,
        },
        "backtest_run": {},
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 exit-gate data-assembly orchestrator."
    )
    parser.add_argument("--stations", required=True, help="Comma-separated ICAO codes")
    parser.add_argument("--start", required=True, help="YYYY-MM-DD (inclusive)")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD (inclusive)")
    parser.add_argument(
        "--output-dir",
        required=False,
        default=None,
        help=(
            "Root directory under which each backfill writes to its own subdir. "
            "If omitted, derived from --output-root, then --data-root."
        ),
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help=(
            "Input root for per-source parquet trees (obs/, ensembles/, era5/, "
            "microclimate/, nbm/, gefs/). When set, each backfill subprocess "
            "writes under this root and consolidation reads from it. Defaults "
            "to --output-dir (i.e. pre-flag behaviour is preserved bit-for-bit "
            "when --data-root is not specified)."
        ),
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help=(
            "Where the consolidated parquet + assembly_report.json + per-source "
            "logs land. Defaults to --output-dir, else --data-root. Kept "
            "separate from --data-root so a 2yr assembler run can write fresh "
            "reports without touching the input tree."
        ),
    )
    parser.add_argument(
        "--skip-live-if-cached",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip a backfill if its output already exists (default: on).",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated subset of sources to run "
        "(ensembles,obs,hf_asos,era5,nbm,goes,kalshi_historical).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and exit without running any subprocess.",
    )
    parser.add_argument(
        "--per-source-timeout-s",
        type=int,
        default=1200,
        help="Per-backfill wall-clock cap in seconds (default 1200 / 20 min).",
    )
    parser.add_argument(
        "--nbm-source",
        choices=sorted(NBM_SOURCE_SCRIPTS),
        default="gribstream",
        help=(
            "Which NBM backfill to run: 'gribstream' (default, ~100x faster "
            "HTTPS POST) or 'raw-grib2' (deprecated fallback, pulls ~180 MB "
            "per lead-hour from the public noaa-nbm-grib2-pds S3 bucket). "
            "See issue #45."
        ),
    )
    return parser.parse_args(argv)


def _resolve_roots(
    output_dir: str | None,
    data_root: str | None,
    output_root: str | None,
) -> tuple[Path, Path | None]:
    """Resolve the (output_dir, data_root) pair from the CLI triple.

    Rules (documented in ``--help``):

    * When all three are ``None``: raise — at least one writable root is
      required (legacy behaviour when ``--output-dir`` was
      ``required=True``).
    * ``output_dir`` wins as the writable root if supplied; otherwise
      falls back to ``output_root``, then ``data_root``.
    * ``data_root`` is the optional override for the input root; it
      remains ``None`` when not explicitly set, preserving the pre-flag
      behaviour where ``input_root == output_dir``.
    """
    if output_dir is None and output_root is None and data_root is None:
        raise SystemExit("At least one of --output-dir, --output-root, or --data-root must be set")

    if output_dir is not None:
        out_dir = Path(output_dir)
    elif output_root is not None:
        out_dir = Path(output_root)
    else:
        assert data_root is not None  # narrows type for mypy
        out_dir = Path(data_root)

    input_override = Path(data_root) if data_root is not None else None
    return out_dir, input_override


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    out_dir, data_root = _resolve_roots(args.output_dir, args.data_root, args.output_root)
    params = RunParams(
        stations=[s.strip().upper() for s in args.stations.split(",") if s.strip()],
        start=args.start,
        end=args.end,
        output_dir=out_dir,
        data_root=data_root,
    )
    params.output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = params.output_dir / "logs"

    only = [s.strip() for s in args.only.split(",")] if args.only else None
    plan = build_plan(
        params,
        only=only,
        skip_cached=args.skip_live_if_cached,
        nbm_source=args.nbm_source,
    )

    # Print the plan (always — serves as the dry-run output too).
    print("=== assemble_backtest_dataset.py plan ===")
    print(f"stations: {params.stations}")
    print(f"window:   {params.start} .. {params.end}")
    print(f"output:   {params.output_dir}")
    for entry in plan:
        print(f"  - {entry['name']:<18} {entry['action']:<30} {entry['output']}")
    print("=========================================")

    if args.dry_run:
        return 0

    per_source = execute_plan(plan, log_dir, per_source_timeout_s=args.per_source_timeout_s)

    # Consolidate. We read from ``input_root`` (where the backfills wrote)
    # and write the consolidated parquet to ``output_dir``. When
    # ``--data-root`` is not supplied, both roots coincide — the legacy
    # behaviour.
    consolidated_path = params.output_dir / "consolidated.parquet"
    merged, gaps = consolidate(
        params.input_root, params.stations, params.start, params.end
    )
    merged.to_parquet(consolidated_path, index=False)
    logger.info(
        "Consolidated {} rows → {}",
        len(merged),
        consolidated_path,
    )

    report = _build_report(
        params,
        plan,
        per_source,
        consolidated_rows=len(merged),
        consolidated_path=str(consolidated_path.relative_to(params.output_dir)),
        gaps=gaps,
    )

    report_path = params.output_dir / "assembly_report.json"
    with report_path.open("w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Wrote {}", report_path)

    # Summary to stdout (no credential values anywhere in the report).
    print("\n=== per-source summary ===")
    for name, rec in per_source.items():
        print(
            f"  {name:<18} status={rec.get('status'):<10} "
            f"rows={rec.get('rows', 0):<8} wall_s={rec.get('wall_s', 0):.1f}"
        )
    print(f"\nconsolidated rows: {len(merged)} → {consolidated_path}")
    if gaps:
        print("gaps:")
        for g in gaps:
            print(f"  - {g}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
