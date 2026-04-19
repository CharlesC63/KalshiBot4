"""GribStream-backed GEFS ensemble archive backfill — backtest-only (additive).

Companion to ``backfill_gribstream_nbm.py``. Pulls the full 31-member
NCEP GEFS ensemble (control + 30 perturbed) from GribStream's hosted
GEFS-Atmos timeseries endpoint and persists one row per (station,
``forecasted_at``, ``forecasted_time``, ``member``).

Endpoint
--------
``POST https://gribstream.com/api/v2/gefsatmos/timeseries``

Ensemble members
----------------
The ensemble-capable GribStream endpoints accept a ``members`` payload
field — an array of integers ``[0, 1, 2, …]`` where ``0`` is the
control and ``1..30`` are the perturbed members. We send
``list(range(31))`` by default; the GEFS CSV response includes a
``member`` column tagging each row.

Output schema (long / per-member rows)
--------------------------------------
The existing Open-Meteo ``backfill_ensembles.py`` reduces members client
side into daily ``(station, date, target, ensemble_mean, ensemble_std)``
rows. That reduction is lossy — for a proper 31-member GEFS archive we
persist the raw ensemble long-form and let downstream consumers reduce
as needed (CRPS, spread, per-lead skill, etc.):

    - ``issue_time_utc``  : ``datetime64[ns, UTC]``
    - ``valid_time_utc``  : ``datetime64[ns, UTC]``
    - ``lead_h``          : ``int16``
    - ``station``         : ``str``
    - ``member``          : ``str``  ("c00", "p01", …, "p30")
    - ``member_idx``      : ``int8`` (0..30; 0 == control)
    - ``t_f``             : ``float32``   (2 m TMP in °F)
    - ``source``          : ``str``       ("GEFS")

Optional extra-variable columns (see module-level
``EXTRA_VARIABLE_PRESETS`` imported from the NBM script) are additive
and do not disturb this core schema.

CLI / chunking / 429 handling / ``as_of`` semantics mirror the NBM
script; see ``backfill_gribstream_nbm.py`` for the full documentation.

Usage
-----
::

    python scripts/backtest/backfill_gribstream_gefs.py \\
        --start 2024-04-19 --end 2025-04-19 \\
        --output data/backtest/gefs_gribstream.parquet \\
        --stations KNYC KLAX \\
        --as-of 2025-04-01T12:00:00Z \\
        --chunk-days 30
"""

from __future__ import annotations

import argparse

# Reuse station table + shared helpers from the NBM GribStream script.
import importlib.util
import os
import sys
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests  # type: ignore[import-untyped]
from loguru import logger

_SCRIPT_DIR = Path(__file__).resolve().parent
_NBM_GS_PATH = _SCRIPT_DIR / "backfill_gribstream_nbm.py"
if "kb4_backfill_gribstream_nbm" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "kb4_backfill_gribstream_nbm", _NBM_GS_PATH
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["kb4_backfill_gribstream_nbm"] = _mod
        _spec.loader.exec_module(_mod)
_nbm_gs = sys.modules["kb4_backfill_gribstream_nbm"]

STATION_COORDS: dict[str, tuple[float, float]] = dict(_nbm_gs.STATION_COORDS)
EXTRA_VARIABLE_PRESETS = _nbm_gs.EXTRA_VARIABLE_PRESETS
DEFAULT_CHUNK_DAYS = _nbm_gs.DEFAULT_CHUNK_DAYS

GRIBSTREAM_GEFS_URL = "https://gribstream.com/api/v2/gefsatmos/timeseries"

# 31 members: 0 = control, 1..30 = perturbed.
DEFAULT_MEMBERS: list[int] = list(range(31))


# ---------------------------------------------------------------------------
# Member label helpers
# ---------------------------------------------------------------------------

def member_label(idx: int) -> str:
    """Return the canonical NCEP ensemble label for ``idx``.

    ``0`` → ``"c00"`` (control), ``1..30`` → ``"p01".."p30"``.
    Values outside ``[0, 30]`` are formatted generically.
    """
    if idx == 0:
        return "c00"
    if 1 <= idx <= 30:
        return f"p{idx:02d}"
    return f"m{idx:02d}"


def parse_member_value(raw: str | int | None) -> tuple[int, str]:
    """Parse a GribStream ``member`` CSV cell into ``(idx, label)``.

    Accepts either numeric ids (``0``, ``1``, …) or the NCEP string
    labels (``c00``, ``p01``, …). Unknown values fall back to
    ``(-1, raw)``.
    """
    if raw is None or raw == "":
        return -1, ""
    if isinstance(raw, int):
        return raw, member_label(raw)
    s = str(raw).strip()
    if s.isdigit():
        idx = int(s)
        return idx, member_label(idx)
    lower = s.lower()
    if lower.startswith("c"):
        try:
            return int(lower[1:]), "c00"
        except ValueError:
            return 0, "c00"
    if lower.startswith("p") or lower.startswith("m"):
        try:
            idx = int(lower[1:])
            return idx, member_label(idx)
        except ValueError:
            return -1, s
    return -1, s


# ---------------------------------------------------------------------------
# Row shaping → per-member long-form frame
# ---------------------------------------------------------------------------

_SOURCE_LABEL = "GEFS"


def rows_to_gefs_frame(
    rows: Iterable[dict[str, str]],
    *,
    server_side_conversion: bool = True,
    extra_variables: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Convert raw GribStream GEFS CSV dicts → long-form DataFrame."""
    collected: list[dict[str, Any]] = []
    extras = list(extra_variables or [])
    for r in rows:
        try:
            issue_time = pd.to_datetime(r.get("forecasted_at"), utc=True).to_pydatetime()
            valid_time = pd.to_datetime(r.get("forecasted_time"), utc=True).to_pydatetime()
        except Exception:
            continue
        station = (r.get("name") or "").upper()
        if not station:
            continue
        member_idx, mem_lbl = parse_member_value(r.get("member"))

        if server_side_conversion and "t_f" in r:
            try:
                t_f = float(r["t_f"])
            except (TypeError, ValueError):
                continue
        else:
            raw = r.get("temp_k") or r.get("t_f")
            if raw in (None, ""):
                continue
            try:
                t_f = _nbm_gs._kelvin_to_fahrenheit(float(raw))
            except ValueError:
                continue

        lead_h = round((valid_time - issue_time).total_seconds() / 3600.0)
        out: dict[str, Any] = {
            "issue_time_utc": issue_time,
            "valid_time_utc": valid_time,
            "lead_h": lead_h,
            "station": station,
            "member": mem_lbl,
            "member_idx": member_idx,
            "t_f": t_f,
            "source": _SOURCE_LABEL,
        }
        for token in extras:
            preset = EXTRA_VARIABLE_PRESETS.get(token)
            if preset is None:
                continue
            col_candidates: list[str] = []
            if server_side_conversion:
                col_candidates.extend(e.alias for e in preset.expressions)
            col_candidates.extend(v.alias for v in preset.variables if v.alias)
            for col in col_candidates:
                if col in r and r[col] not in (None, ""):
                    try:
                        out[col] = float(r[col])
                    except ValueError:
                        out[col] = r[col]
                    break
        collected.append(out)

    base_cols = [
        "issue_time_utc", "valid_time_utc", "lead_h", "station",
        "member", "member_idx", "t_f", "source",
    ]
    if not collected:
        return pd.DataFrame(columns=base_cols)
    df = pd.DataFrame(collected)
    df["issue_time_utc"] = pd.to_datetime(df["issue_time_utc"], utc=True)
    df["valid_time_utc"] = pd.to_datetime(df["valid_time_utc"], utc=True)
    df["lead_h"] = df["lead_h"].astype("int16")
    df["member_idx"] = df["member_idx"].astype("int8")
    df["t_f"] = df["t_f"].astype("float32")
    return df


# ---------------------------------------------------------------------------
# Chunk / orchestration helpers — same signature style as the NBM script
# ---------------------------------------------------------------------------

def checkpoint_paths(output: Path, chunk_start: date) -> tuple[Path, Path]:
    root = output.parent / "_checkpoints_gribstream_gefs"
    return root / f"{chunk_start.isoformat()}.parquet", root / f"{chunk_start.isoformat()}.done"


def fetch_chunk(
    stations: list[str],
    chunk_start: date,
    chunk_end: date,
    *,
    token: str,
    as_of: datetime | None,
    members: list[int],
    extra_variables: list[str],
    server_side_conversion: bool,
    session: requests.Session | None,
    sleep_fn: Any,
    url: str = GRIBSTREAM_GEFS_URL,
) -> pd.DataFrame:
    from_time = datetime(chunk_start.year, chunk_start.month, chunk_start.day, 0, 0, 0, tzinfo=UTC)
    until_time = datetime(chunk_end.year, chunk_end.month, chunk_end.day, 23, 59, 59, tzinfo=UTC)
    payload = _nbm_gs.build_payload(
        stations=stations,
        from_time=from_time,
        until_time=until_time,
        as_of=as_of,
        extra_variables=extra_variables,
        server_side_conversion=server_side_conversion,
        members=members,
    )
    logger.info(
        "GribStream GEFS POST {} → {} ({} stations × {} members × {} vars, as_of={})",
        chunk_start, chunk_end, len(stations), len(members),
        len(payload.get("variables", [])), payload.get("asOf"),
    )
    lines = _nbm_gs.post_timeseries_stream(
        url, payload, token, session=session, sleep_fn=sleep_fn,
    )
    rows = _nbm_gs.parse_csv_stream(lines)
    return rows_to_gefs_frame(
        rows,
        server_side_conversion=server_side_conversion,
        extra_variables=extra_variables,
    )


def backfill_gribstream_gefs(
    stations: list[str],
    start: date,
    end: date,
    output: Path,
    *,
    as_of: datetime | None = None,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
    members: list[int] | None = None,
    extra_variables: list[str] | None = None,
    server_side_conversion: bool = True,
    token: str | None = None,
    session: requests.Session | None = None,
    sleep_fn: Any = time.sleep,
    url: str = GRIBSTREAM_GEFS_URL,
) -> pd.DataFrame:
    token = token or os.environ.get("GRIBSTREAM_API_TOKEN")
    if not token:
        raise RuntimeError(
            "GRIBSTREAM_API_TOKEN is not set. Place it in .env.local and export it."
        )
    members = list(members if members is not None else DEFAULT_MEMBERS)
    extra_variables = list(extra_variables or [])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for chunk_start, chunk_end in _nbm_gs.iter_chunks(start, end, chunk_days):
        ck_parquet, ck_done = checkpoint_paths(output, chunk_start)
        if ck_done.exists() and ck_parquet.exists():
            logger.info("Checkpoint present for {}; skipping.", chunk_start)
            frames.append(pd.read_parquet(ck_parquet))
            continue
        df = fetch_chunk(
            stations,
            chunk_start,
            chunk_end,
            token=token,
            as_of=as_of,
            members=members,
            extra_variables=extra_variables,
            server_side_conversion=server_side_conversion,
            session=session,
            sleep_fn=sleep_fn,
            url=url,
        )
        ck_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(ck_parquet, index=False)
        ck_done.touch()
        frames.append(df)
        logger.info("Chunk {} → {} rows ({} total).",
                    chunk_start, len(df), sum(len(f) for f in frames))

    base_cols = [
        "issue_time_utc", "valid_time_utc", "lead_h", "station",
        "member", "member_idx", "t_f", "source",
    ]
    if not frames:
        return pd.DataFrame(columns=base_cols)
    full = pd.concat(frames, ignore_index=True)
    full.to_parquet(output, index=False)
    logger.info("Backfill complete — {} rows → {}", len(full), output)
    return full


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_members(s: str) -> list[int]:
    if s.strip().lower() == "all":
        return list(DEFAULT_MEMBERS)
    out: list[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(int(tok))
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="GribStream-backed GEFS ensemble backfill (31 members)."
    )
    p.add_argument("--start", type=_nbm_gs._parse_date, required=True)
    p.add_argument("--end", type=_nbm_gs._parse_date, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--stations",
        nargs="+",
        default=list(STATION_COORDS.keys()),
    )
    p.add_argument("--as-of", dest="as_of", type=str, default=None)
    p.add_argument("--chunk-days", type=int, default=DEFAULT_CHUNK_DAYS)
    p.add_argument(
        "--members",
        type=_parse_members,
        default=list(DEFAULT_MEMBERS),
        help="Comma-separated member indices or 'all' (default: 0..30).",
    )
    p.add_argument(
        "--extra-variables",
        nargs="*",
        default=[],
        choices=sorted(EXTRA_VARIABLE_PRESETS.keys()),
    )
    p.add_argument("--no-server-conversion", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    as_of = _nbm_gs._parse_as_of(args.as_of)
    stations = [s.upper() for s in args.stations]
    backfill_gribstream_gefs(
        stations=stations,
        start=args.start,
        end=args.end,
        output=Path(args.output),
        as_of=as_of,
        chunk_days=args.chunk_days,
        members=list(args.members),
        extra_variables=list(args.extra_variables),
        server_side_conversion=not args.no_server_conversion,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
