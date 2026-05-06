"""GribStream-backed NBM archive backfill — backtest-only (additive).

Drop-in, high-throughput replacement for the raw-grib2 ``backfill_nbm.py``
path. Instead of pulling ~180 MB CONUS grib2 files per lead hour from the
public ``noaa-nbm-grib2-pds`` S3 bucket and extracting nearest-gridpoint
values locally, this script POSTs to GribStream's hosted NBM timeseries
endpoint, which returns pre-extracted station-nearest values in CSV.

Endpoint
--------
``POST https://gribstream.com/api/v2/nbm/timeseries``

Auth
----
Bearer token in the ``Authorization`` header. The token is read from the
``GRIBSTREAM_API_TOKEN`` environment variable (normally loaded from
``.env.local`` by ``python-dotenv``). The token value is never logged.

Output schema parity
--------------------
This script writes the **same partitioned Parquet layout and column set**
as ``scripts/backtest/backfill_nbm.py`` so that downstream consumers
(``assemble_backtest_dataset`` from PR #28, ``compare_to_baseline`` from
PR #27, the CI regression workflow, etc.) continue to work unchanged:

    - ``issue_time_utc``  : ``datetime64[ns, UTC]``
    - ``valid_time_utc``  : ``datetime64[ns, UTC]``
    - ``lead_h``          : ``int16``
    - ``station``         : ``str``
    - ``t_f``             : ``float32``  (2m temperature in °F)
    - ``source``          : ``str``      ("NBM")
    - ``product``         : ``str``      ("core")
    - ``nbm_version``     : ``str``      (derived from issue_time)

Partitioned under
``{output}/station={STN}/issue_date=YYYY-MM-DD/cycle=HH/data.parquet``.

Variables
---------
Minimum: 2 m TMP (returned in Kelvin from the GRIB model; converted to °F
server-side via GribStream ``expressions`` when possible and client-side
otherwise).

The ``--extra-variables`` CLI flag (and the ``EXTRA_VARIABLE_PRESETS``
module-level mapping below) exposes the following optional variables. When
requested they are persisted as additional columns alongside ``t_f``:

    * ``dpt2m``   — 2 m dew-point temperature (°F)   — humidity proxy
    * ``wind10m`` — 10 m UGRD/VGRD magnitude (m/s)    — wind calibration
    * ``tcdc``    — total cloud cover (%)             — radiation proxy
    * ``dswrf``   — downward shortwave radiation (W/m²) — diurnal driver
    * ``apcp``    — 1-h accumulated precipitation (kg/m²) — event tag
    * ``tmax2m``  — 2 m max temperature (°F)          — daily-max target
    * ``tmin2m``  — 2 m min temperature (°F)          — daily-min target

Any extra columns are additive to the schema; downstream consumers that
only read the core columns (``issue_time_utc``/``valid_time_utc``/
``lead_h``/``station``/``t_f``/``source``/``product``/``nbm_version``)
are unaffected.

Windowed requests + checkpointing
---------------------------------
Because a full 1-year × 15-station 2m-temp pull is ~90k rows in ~96 s, we
still split the request into chunks (default 30 days, tunable via
``--chunk-days``) to:

* keep individual HTTP calls bounded (avoids server-side timeouts on
  very long windows),
* emit per-chunk parquet checkpoints so crashes resume cheaply.

Checkpoint layout (mirrors PR #39):

    {output.parent}/_checkpoints_gribstream_nbm/{chunk_start}.parquet
    {output.parent}/_checkpoints_gribstream_nbm/{chunk_start}.done

Re-runs skip chunks with a ``.done`` sentinel. After every chunk
succeeds the per-chunk parquets are concatenated into the final
``--output`` path AND written out to the PR #22 partitioned layout for
parity with ``backfill_nbm.py``.

Rate-limit / 429 handling
-------------------------
Exponential backoff with jitter: 30, 60, 120, 240, 300 s (plus up to
+10 s jitter). Max 5 retries by default, tunable via the
``KB4_GRIBSTREAM_MAX_RETRIES`` env var.

``as_of`` (look-ahead-free backtests)
-------------------------------------
Pass ``--as-of 2025-04-01T12:00:00Z`` to run a "time-travel" query — the
server only returns forecasts that were available by the given time.
This is critical for walk-forward backtests so the dataset never leaks
future information into a model training cut.

Streaming
---------
The CSV body is consumed with ``requests.iter_lines()`` so memory is
bounded even on multi-year windows.

Usage
-----
::

    python scripts/backtest/backfill_gribstream_nbm.py \\
        --start 2024-04-19 --end 2025-04-19 \\
        --output data/backtest/nbm_gribstream.parquet \\
        --stations KNYC KLAX \\
        --as-of 2025-04-01T12:00:00Z \\
        --chunk-days 30
"""

from __future__ import annotations

import argparse
import csv

# Reuse the station coordinate table from the raw backfill so there is a
# single source of truth. Import lazily (importlib) because
# ``scripts/backtest`` is not on ``sys.path`` by default.
import importlib.util
import os
import random
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests  # type: ignore[import-untyped]
from loguru import logger

_SCRIPT_DIR = Path(__file__).resolve().parent
_NBM_RAW_PATH = _SCRIPT_DIR / "backfill_nbm.py"
if "kb4_backfill_nbm_raw" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "kb4_backfill_nbm_raw", _NBM_RAW_PATH
    )
    if _spec is not None and _spec.loader is not None:
        _raw_mod = importlib.util.module_from_spec(_spec)
        sys.modules["kb4_backfill_nbm_raw"] = _raw_mod
        _spec.loader.exec_module(_raw_mod)
STATION_COORDS: dict[str, tuple[float, float]] = dict(
    sys.modules["kb4_backfill_nbm_raw"].STATION_COORDS
)


# Load .env.local if present (never log values).
try:
    import dotenv

    _ENV_PATH = Path(".env.local")
    if _ENV_PATH.exists():
        dotenv.load_dotenv(_ENV_PATH)
except Exception:  # pragma: no cover — dotenv is a soft dep
    pass


# ---------------------------------------------------------------------------
# Constants + configuration
# ---------------------------------------------------------------------------

GRIBSTREAM_NBM_URL = "https://gribstream.com/api/v2/nbm/timeseries"
DEFAULT_CHUNK_DAYS = 30
DEFAULT_MAX_RETRIES = 5
# Exponential backoff schedule in seconds — tuned for GribStream's typical
# rate-limit windows. Jitter (0..10s) added per retry.
RETRY_BACKOFFS_S: tuple[int, ...] = (30, 60, 120, 240, 300)
REQUEST_TIMEOUT_S = 900  # 15 min — long windows take ~90 s end-to-end


# Extra-variable presets. Each entry maps a short CLI token to a list of
# GribStream variable specs plus an optional list of server-side
# expressions that compute a friendlier unit/column. Aliases become
# columns in the returned CSV.
@dataclass(frozen=True)
class VariableSpec:
    name: str
    level: str
    info: str = ""
    alias: str | None = None

    def to_payload(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "level": self.level, "info": self.info}
        if self.alias:
            d["alias"] = self.alias
        return d


@dataclass(frozen=True)
class ExpressionSpec:
    expression: str
    alias: str

    def to_payload(self) -> dict[str, Any]:
        return {"expression": self.expression, "alias": self.alias}


@dataclass(frozen=True)
class VariablePreset:
    variables: list[VariableSpec]
    expressions: list[ExpressionSpec] = field(default_factory=list)
    # Map of (csv_column_alias → output_column_name). If missing, alias is
    # used verbatim.
    output_map: dict[str, str] = field(default_factory=dict)


# Server-side Kelvin → Fahrenheit: alias `temp_k` hides the raw K column,
# then an expression computes `(temp_k - 273.15) * 9/5 + 32` as `t_f`.
_TMP_F_EXPR = "(temp_k - 273.15) * 9.0 / 5.0 + 32.0"
_DPT_F_EXPR = "(dpt_k - 273.15) * 9.0 / 5.0 + 32.0"
_TMAX_F_EXPR = "(tmax_k - 273.15) * 9.0 / 5.0 + 32.0"
_TMIN_F_EXPR = "(tmin_k - 273.15) * 9.0 / 5.0 + 32.0"


EXTRA_VARIABLE_PRESETS: dict[str, VariablePreset] = {
    "dpt2m": VariablePreset(
        variables=[VariableSpec("DPT", "2 m above ground", alias="dpt_k")],
        expressions=[ExpressionSpec(_DPT_F_EXPR, "dpt_f")],
    ),
    "wind10m": VariablePreset(
        variables=[
            VariableSpec("UGRD", "10 m above ground", alias="u10"),
            VariableSpec("VGRD", "10 m above ground", alias="v10"),
        ],
        expressions=[ExpressionSpec("func.Hypot(u10, v10)", "wind10m_ms")],
    ),
    "tcdc": VariablePreset(
        variables=[VariableSpec("TCDC", "entire atmosphere", alias="tcdc_pct")],
    ),
    "dswrf": VariablePreset(
        variables=[VariableSpec("DSWRF", "surface", alias="dswrf_wm2")],
    ),
    "apcp": VariablePreset(
        variables=[VariableSpec("APCP", "surface", alias="apcp_mm")],
    ),
    "tmax2m": VariablePreset(
        variables=[VariableSpec("TMAX", "2 m above ground", alias="tmax_k")],
        expressions=[ExpressionSpec(_TMAX_F_EXPR, "tmax_f")],
    ),
    "tmin2m": VariablePreset(
        variables=[VariableSpec("TMIN", "2 m above ground", alias="tmin_k")],
        expressions=[ExpressionSpec(_TMIN_F_EXPR, "tmin_f")],
    ),
}


# ---------------------------------------------------------------------------
# Payload construction
# ---------------------------------------------------------------------------

def _core_variables() -> tuple[list[VariableSpec], list[ExpressionSpec]]:
    """Core 2 m TMP variables + server-side K→F expression."""
    return (
        [VariableSpec("TMP", "2 m above ground", alias="temp_k")],
        [ExpressionSpec(_TMP_F_EXPR, "t_f")],
    )


def build_payload(
    stations: list[str],
    from_time: datetime,
    until_time: datetime,
    as_of: datetime | None = None,
    extra_variables: Iterable[str] | None = None,
    server_side_conversion: bool = True,
    members: list[int] | None = None,
    min_horizon: int | None = None,
    max_horizon: int | None = None,
) -> dict[str, Any]:
    """Build a GribStream timeseries POST payload.

    ``server_side_conversion=False`` drops the K→F expression and forces
    client-side conversion (used by tests and as a fallback if the server
    ever stops accepting the expression).
    """
    coords: list[dict[str, Any]] = []
    for station in stations:
        key = station.upper()
        if key not in STATION_COORDS:
            logger.warning("Station {} missing from STATION_COORDS; skipping.", key)
            continue
        lat, lon = STATION_COORDS[key]
        coords.append({"lat": lat, "lon": lon, "name": key})

    core_vars, core_exprs = _core_variables()
    variables = list(core_vars)
    expressions: list[ExpressionSpec] = list(core_exprs) if server_side_conversion else []

    for token in extra_variables or []:
        preset = EXTRA_VARIABLE_PRESETS.get(token)
        if preset is None:
            logger.warning("Unknown extra variable {}; skipping.", token)
            continue
        variables.extend(preset.variables)
        if server_side_conversion:
            expressions.extend(preset.expressions)

    payload: dict[str, Any] = {
        "fromTime": from_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "untilTime": until_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "coordinates": coords,
        "variables": [v.to_payload() for v in variables],
    }
    if expressions:
        payload["expressions"] = [e.to_payload() for e in expressions]
    if as_of is not None:
        payload["asOf"] = as_of.strftime("%Y-%m-%dT%H:%M:%SZ")
    if members is not None:
        payload["members"] = list(members)
    if min_horizon is not None:
        payload["minHorizon"] = int(min_horizon)
    if max_horizon is not None:
        payload["maxHorizon"] = int(max_horizon)
    return payload


# ---------------------------------------------------------------------------
# HTTP with 429 / 5xx retry
# ---------------------------------------------------------------------------

def _max_retries() -> int:
    try:
        return max(1, int(os.environ.get("KB4_GRIBSTREAM_MAX_RETRIES", DEFAULT_MAX_RETRIES)))
    except ValueError:
        return DEFAULT_MAX_RETRIES


def _backoff_seconds(attempt: int, jitter_max: float = 10.0, rand: Any = None) -> float:
    """Return the sleep duration (seconds) for the given 1-based attempt."""
    idx = min(attempt - 1, len(RETRY_BACKOFFS_S) - 1)
    base = float(RETRY_BACKOFFS_S[idx])
    r = rand if rand is not None else random
    return base + r.uniform(0.0, jitter_max)


def post_timeseries_stream(
    url: str,
    payload: dict[str, Any],
    token: str,
    *,
    timeout: int = REQUEST_TIMEOUT_S,
    session: requests.Session | None = None,
    max_retries: int | None = None,
    sleep_fn: Any = time.sleep,
    rand: Any = None,
) -> Iterator[str]:
    """POST ``payload`` and yield decoded CSV lines, with 429/5xx retries.

    Uses ``stream=True`` + ``iter_lines`` so the full body is never held
    in memory. On a terminal failure (exhausted retries, non-retryable
    status) this raises ``requests.HTTPError``.
    """
    sess = session or requests.Session()
    attempts = max_retries if max_retries is not None else _max_retries()
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "text/csv",
        "Accept-Encoding": "gzip",
    }

    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            resp = sess.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
                stream=True,
            )
        except requests.RequestException as exc:
            last_exc = exc
            logger.warning("GribStream network error (attempt {}): {}", attempt, exc)
            if attempt >= attempts:
                raise
            sleep_fn(_backoff_seconds(attempt, rand=rand))
            continue

        status = resp.status_code
        if status == 200:
            # iter_lines decodes bytes → str.
            for line in resp.iter_lines(decode_unicode=True):
                if line is None:
                    continue
                yield line
            return
        if status == 429 or 500 <= status < 600:
            logger.warning(
                "GribStream status {} (attempt {}/{}) — retrying.",
                status, attempt, attempts,
            )
            try:
                resp.close()
            except Exception:
                pass
            if attempt >= attempts:
                resp.raise_for_status()
            sleep_fn(_backoff_seconds(attempt, rand=rand))
            continue
        # Non-retryable 4xx.
        body = ""
        try:
            body = resp.text[:500]
        except Exception:
            pass
        logger.error("GribStream non-retryable {}: {}", status, body)
        resp.raise_for_status()
    # If we exit the loop without returning or raising, surface the last exc.
    if last_exc is not None:
        raise last_exc


# ---------------------------------------------------------------------------
# CSV parsing (streaming)
# ---------------------------------------------------------------------------

def parse_csv_stream(lines: Iterable[str]) -> Iterator[dict[str, str]]:
    """Incrementally parse a GribStream CSV stream into dict rows.

    The first non-empty line is treated as the header. Blank lines are
    skipped. Returns an iterator of header→value dicts.
    """
    it = iter(lines)
    header: list[str] | None = None
    for line in it:
        if not line:
            continue
        header = next(csv.reader([line]))
        break
    if header is None:
        return
    for line in it:
        if not line:
            continue
        row = next(csv.reader([line]))
        if len(row) != len(header):
            logger.warning("CSV row length mismatch (got {}, expect {}); skipping.",
                           len(row), len(header))
            continue
        yield dict(zip(header, row, strict=False))


# ---------------------------------------------------------------------------
# Row shaping → schema-compatible DataFrame
# ---------------------------------------------------------------------------

_SOURCE_LABEL = "NBM"
_PRODUCT_LABEL = "core"


def _kelvin_to_fahrenheit(k: float) -> float:
    return (k - 273.15) * 9.0 / 5.0 + 32.0


def _nbm_version_for(issue_time_utc: datetime) -> str:
    return f"blend.{issue_time_utc.strftime('%Y%m%d')}"


def rows_to_nbm_frame(
    rows: Iterable[dict[str, str]],
    *,
    server_side_conversion: bool = True,
    extra_variables: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Convert raw GribStream CSV dict rows into the ``backfill_nbm`` schema.

    The GribStream CSV carries:
        forecasted_at  — model run / issue time (ISO-8601 UTC)
        forecasted_time — valid time (ISO-8601 UTC)
        lat, lon, name, member
        temp_k (or t_f when server-side K→F was requested)
        + any extra aliased variable/expression columns
    """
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
        if server_side_conversion and "t_f" in r:
            try:
                t_f = float(r["t_f"])
            except (TypeError, ValueError):
                continue
        else:
            # Client-side fallback from Kelvin column.
            raw = r.get("temp_k") or r.get("t_f")
            if raw in (None, ""):
                continue
            try:
                t_f = _kelvin_to_fahrenheit(float(raw))
            except ValueError:
                continue

        lead_h = round((valid_time - issue_time).total_seconds() / 3600.0)
        out: dict[str, Any] = {
            "issue_time_utc": issue_time,
            "valid_time_utc": valid_time,
            "lead_h": lead_h,
            "station": station,
            "t_f": t_f,
            "source": _SOURCE_LABEL,
            "product": _PRODUCT_LABEL,
            "nbm_version": _nbm_version_for(issue_time),
        }
        # Pass-through extra aliases (float cast best-effort).
        for token in extras:
            preset = EXTRA_VARIABLE_PRESETS.get(token)
            if preset is None:
                continue
            # Prefer expression alias if present, else the raw variable alias.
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

    if not collected:
        return pd.DataFrame(
            columns=[
                "issue_time_utc", "valid_time_utc", "lead_h", "station",
                "t_f", "source", "product", "nbm_version",
            ]
        )
    df = pd.DataFrame(collected)
    df["issue_time_utc"] = pd.to_datetime(df["issue_time_utc"], utc=True)
    df["valid_time_utc"] = pd.to_datetime(df["valid_time_utc"], utc=True)
    df["lead_h"] = df["lead_h"].astype("int16")
    df["t_f"] = df["t_f"].astype("float32")
    return df


# ---------------------------------------------------------------------------
# Chunking + checkpointing
# ---------------------------------------------------------------------------

def iter_chunks(start: date, end: date, chunk_days: int) -> Iterator[tuple[date, date]]:
    """Split ``[start, end]`` inclusive into chunks of ``chunk_days``.

    The last chunk is truncated at ``end``.
    """
    if chunk_days < 1:
        raise ValueError("chunk_days must be >= 1")
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=chunk_days - 1), end)
        yield cur, stop
        cur = stop + timedelta(days=1)


def checkpoint_paths(output: Path, chunk_start: date) -> tuple[Path, Path]:
    root = output.parent / "_checkpoints_gribstream_nbm"
    parquet = root / f"{chunk_start.isoformat()}.parquet"
    done = root / f"{chunk_start.isoformat()}.done"
    return parquet, done


# ---------------------------------------------------------------------------
# Partitioned writer (parity with backfill_nbm._write_partitioned)
# ---------------------------------------------------------------------------

def write_partitioned(df: pd.DataFrame, output_root: Path) -> None:
    """Emit ``station=.../issue_date=.../cycle=.../data.parquet`` files.

    Mirrors ``backfill_nbm._write_partitioned`` byte-for-byte at the
    directory layout level so downstream readers (the assembly
    orchestrator from PR #28, the baseline comparator from PR #27) work
    without code changes.
    """
    if df.empty:
        return
    output_root = Path(output_root)
    grouped = df.groupby(
        ["station", df["issue_time_utc"].dt.date, df["issue_time_utc"].dt.hour]
    )
    for (station, _issue_date, _cycle), sub in grouped:
        cycle = int(sub["issue_time_utc"].dt.hour.iloc[0])
        issue_date = sub["issue_time_utc"].dt.date.iloc[0]
        part_dir = (
            output_root
            / f"station={station}"
            / f"issue_date={issue_date.isoformat()}"
            / f"cycle={cycle:02d}"
        )
        part_dir.mkdir(parents=True, exist_ok=True)
        sub.reset_index(drop=True).to_parquet(part_dir / "data.parquet", index=False)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _get_token() -> str:
    token = os.environ.get("GRIBSTREAM_API_TOKEN")
    if not token:
        raise RuntimeError(
            "GRIBSTREAM_API_TOKEN is not set. Place it in .env.local and export it."
        )
    return token


def fetch_chunk(
    stations: list[str],
    chunk_start: date,
    chunk_end: date,
    *,
    token: str,
    as_of: datetime | None,
    extra_variables: list[str],
    server_side_conversion: bool,
    session: requests.Session | None,
    sleep_fn: Any,
    url: str = GRIBSTREAM_NBM_URL,
) -> pd.DataFrame:
    """Fetch and parse a single chunk, returning a schema-normalised frame."""
    from_time = datetime(
        chunk_start.year, chunk_start.month, chunk_start.day, 0, 0, 0, tzinfo=UTC
    )
    until_time = datetime(
        chunk_end.year, chunk_end.month, chunk_end.day, 23, 59, 59, tzinfo=UTC
    )
    payload = build_payload(
        stations=stations,
        from_time=from_time,
        until_time=until_time,
        as_of=as_of,
        extra_variables=extra_variables,
        server_side_conversion=server_side_conversion,
    )
    logger.info(
        "GribStream NBM POST {} → {} ({} stations, {} vars, as_of={})",
        chunk_start, chunk_end, len(stations),
        len(payload.get("variables", [])),
        payload.get("asOf"),
    )
    lines = post_timeseries_stream(
        url,
        payload,
        token,
        session=session,
        sleep_fn=sleep_fn,
    )
    rows = parse_csv_stream(lines)
    return rows_to_nbm_frame(
        rows,
        server_side_conversion=server_side_conversion,
        extra_variables=extra_variables,
    )


def backfill_gribstream_nbm(
    stations: list[str],
    start: date,
    end: date,
    output: Path,
    *,
    as_of: datetime | None = None,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
    extra_variables: list[str] | None = None,
    server_side_conversion: bool = True,
    token: str | None = None,
    session: requests.Session | None = None,
    sleep_fn: Any = time.sleep,
    url: str = GRIBSTREAM_NBM_URL,
) -> pd.DataFrame:
    """Run the full backfill and return the concatenated DataFrame."""
    token = token or _get_token()
    extra_variables = list(extra_variables or [])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for chunk_start, chunk_end in iter_chunks(start, end, chunk_days):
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
        logger.info("Chunk {} → {} rows ({} total so far).",
                    chunk_start, len(df), sum(len(f) for f in frames))

    if not frames:
        return pd.DataFrame(
            columns=[
                "issue_time_utc", "valid_time_utc", "lead_h", "station",
                "t_f", "source", "product", "nbm_version",
            ]
        )
    full = pd.concat(frames, ignore_index=True)
    # Emit concatenated parquet (single file, flat).
    full.to_parquet(output, index=False)
    # Also emit the partitioned layout used by backfill_nbm / downstream
    # consumers. ``output.parent / output.stem`` is used as the root so we
    # do not clobber the flat parquet.
    partitioned_root = output.parent / f"{output.stem}_partitioned"
    write_partitioned(full, partitioned_root)
    logger.info(
        "Backfill complete — {} rows → {} (+ partitioned {})",
        len(full), output, partitioned_root,
    )
    return full


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _parse_as_of(s: str | None) -> datetime | None:
    if not s:
        return None
    # Accept trailing Z.
    txt = s.replace("Z", "+00:00")
    dt = datetime.fromisoformat(txt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="GribStream-backed NBM backfill (drop-in for backfill_nbm.py)."
    )
    p.add_argument("--start", type=_parse_date, required=True)
    p.add_argument("--end", type=_parse_date, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--stations",
        type=lambda s: [t.strip().upper() for t in s.split(",") if t.strip()],
        default=list(STATION_COORDS.keys()),
        help="Comma-separated station identifiers, e.g. KMIA,KNYC,KLAX",
    )
    p.add_argument(
        "--as-of",
        dest="as_of",
        type=str,
        default=None,
        help="Look-ahead-free reference time (ISO-8601, e.g. 2025-04-01T12:00:00Z).",
    )
    p.add_argument("--chunk-days", type=int, default=DEFAULT_CHUNK_DAYS)
    p.add_argument(
        "--extra-variables",
        nargs="*",
        default=[],
        choices=sorted(EXTRA_VARIABLE_PRESETS.keys()),
        help="Optional extra variable presets (dpt2m, wind10m, tcdc, dswrf, apcp, tmax2m, tmin2m).",
    )
    p.add_argument(
        "--no-server-conversion",
        action="store_true",
        help="Disable server-side K→F expression; do client-side instead.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    as_of = _parse_as_of(args.as_of)
    stations = [s.upper() for s in args.stations]
    backfill_gribstream_nbm(
        stations=stations,
        start=args.start,
        end=args.end,
        output=Path(args.output),
        as_of=as_of,
        chunk_days=args.chunk_days,
        extra_variables=list(args.extra_variables),
        server_side_conversion=not args.no_server_conversion,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
