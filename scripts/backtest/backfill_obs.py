"""ASOS observation backfill — NOAA Integrated Surface Database (ISD).

Downloads hourly temperature observations from NOAA ISD's unsigned S3
mirror (``s3://noaa-global-hourly-pds``) with an HTTPS fallback to
``https://www.ncei.noaa.gov/data/global-hourly/access/``, then collapses
to daily max/min per station.

No API key or rate limit — the public ISD archive goes back to the 1940s,
removing the 1-year training-window ceiling we had with earlier obs
providers.

Schema (unchanged — downstream consumers depend on this)
--------------------------------------------------------
``[station, date, target, obs]``

- ``station``: ICAO (uppercase)
- ``date``: ``YYYY-MM-DD``
- ``target``: ``"max"`` or ``"min"``
- ``obs``: daily extreme temperature, **°F**

Usage
-----
::

    python scripts/backtest/backfill_obs.py \\
        --stations KNYC,KMDW \\
        --start 2024-01-01 --end 2024-12-31 \\
        --output data/backtest/obs.parquet

Citations
---------
- NOAA Integrated Surface Database: https://registry.opendata.aws/noaa-isd/
"""

from __future__ import annotations

import argparse
import io
from datetime import date
from io import StringIO
from pathlib import Path

import boto3
import botocore
import botocore.config
import botocore.exceptions
import pandas as pd
import requests
from loguru import logger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TIMEOUT_S = 30

# Output schema (do NOT change — downstream consumers depend on this).
OUTPUT_COLUMNS: list[str] = ["station", "date", "target", "obs"]


def _celsius_to_fahrenheit(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


# ---------------------------------------------------------------------------
# NOAA Integrated Surface Database (ISD) provider
# ---------------------------------------------------------------------------
#
# Why a dedicated provider class
# ------------------------------
# NOAA's ISD (https://registry.opendata.aws/noaa-isd/) exposes the full
# hourly METAR archive back to the 1940s through an unsigned S3 bucket
# (``s3://noaa-global-hourly-pds``), with a free HTTPS mirror at
# ``https://www.ncei.noaa.gov/data/global-hourly/access/``. This gives us
# multi-year backfills without any key or rate-limit gymnastics.
#
# The file format is the ``isd-lite`` *modernised CSV* layout (a.k.a.
# ``global-hourly``): one file per (station-year), 91 columns, UTF-8,
# uncompressed. We only need a handful of fields for daily max/min temp.
#
# NOTE: this implementation deliberately ignores a 6-point set of errata in
# the upstream NOAA-ISD report (files are ``.csv`` not ``.gz``; filename is
# ``{USAF}{WBAN}.csv`` with no dash; UTF-8 not latin-1; 91-col CSV not
# 277-col fixed-width; no ``isdparser`` package; station mapping values in
# the report sample table are unverified). See ``data/isd_station_mapping.csv``
# for the validated 15-station mapping.

ISD_S3_BUCKET = "noaa-global-hourly-pds"
ISD_HTTPS_BASE = "https://www.ncei.noaa.gov/data/global-hourly/access"
# ISD uses "+9999"/"-9999"/"9999" etc. as missing-value sentinels across
# numeric subfields. Normalise via strip + int compare against this set.
ISD_MISSING_SENTINELS = {9999, -9999, 999, -999, 99999, -99999}


def _parse_isd_numeric_field(
    raw: str,
    scale: float = 10.0,
    index: int = 0,
) -> float | None:
    """Extract one scaled numeric subfield from an ISD comma-group.

    ISD encodes each observation as a comma-separated group where the first
    subfield is usually the value (signed, zero-padded) and subsequent
    subfields are quality / type flags. Missing values are encoded as
    ``9999`` / ``+9999`` / ``-9999`` (or ``99999`` for pressure, etc.).

    Returns ``None`` on any parse failure or sentinel value; otherwise
    returns ``int(value) / scale``.
    """
    if raw is None:
        return None
    parts = str(raw).split(",")
    if index >= len(parts):
        return None
    token = parts[index].strip()
    if not token:
        return None
    try:
        ivalue = int(token)
    except ValueError:
        return None
    if ivalue in ISD_MISSING_SENTINELS:
        return None
    return ivalue / scale


def _parse_isd_tmp_field(raw: str) -> tuple[float | None, str | None]:
    """Parse an ISD ``TMP``/``DEW`` field → ``(celsius_or_None, qc_flag)``.

    Examples:
    ``"+0061,5"`` → ``(6.1, "5")``
    ``"-0037,1"`` → ``(-3.7, "1")``
    ``"+9999,9"`` → ``(None, "9")``
    """
    if raw is None:
        return (None, None)
    parts = str(raw).split(",")
    if len(parts) < 2:
        return (None, None)
    value_str, qc = parts[0].strip(), parts[1].strip()
    try:
        ivalue = int(value_str)
    except ValueError:
        return (None, qc or None)
    if ivalue in ISD_MISSING_SENTINELS:
        return (None, qc or None)
    return (ivalue / 10.0, qc or None)


class ISDProvider:
    """NOAA Integrated Surface Database provider (unsigned S3, HTTPS fallback).

    Parameters
    ----------
    station_mapping_path
        Path to ``isd_station_mapping.csv`` (columns ``icao,usaf,wban,...``).
    s3_client
        Optional pre-built boto3 S3 client (tests inject a mock). If
        ``None`` we build an unsigned client against the public bucket.
    http_session
        Optional ``requests.Session`` for the HTTPS fallback path.
    """

    def __init__(
        self,
        station_mapping_path: Path,
        *,
        s3_client=None,
        http_session: requests.Session | None = None,
    ) -> None:
        self.station_mapping_path = Path(station_mapping_path)
        mapping_df = pd.read_csv(
            self.station_mapping_path,
            dtype={"icao": str, "usaf": str, "wban": str},
        )
        # Normalise: uppercase ICAO, preserve left-zero-padded usaf/wban.
        self._mapping: dict[str, tuple[str, str]] = {}
        for _, row in mapping_df.iterrows():
            icao = str(row["icao"]).strip().upper()
            usaf = str(row["usaf"]).strip()
            wban = str(row["wban"]).strip()
            # WBAN is canonically 5 digits, USAF is 6; pad defensively.
            usaf = usaf.zfill(6)
            wban = wban.zfill(5)
            self._mapping[icao] = (usaf, wban)

        if s3_client is None:
            s3_client = boto3.client(
                "s3",
                config=botocore.config.Config(signature_version=botocore.UNSIGNED),
            )
        self._s3 = s3_client
        self._http = http_session  # lazily created on first fallback if None

    @property
    def mapping(self) -> dict[str, tuple[str, str]]:
        return dict(self._mapping)

    # ---- Download ---------------------------------------------------------

    def _download_year(self, usaf: str, wban: str, year: int) -> bytes:
        """Fetch one ``{year}/{usaf}{wban}.csv`` file.

        Primary path: unsigned S3 ``GetObject``. On any S3-side error
        (``ClientError``, ``EndpointConnectionError``, ...) we fall back to
        the NCEI HTTPS mirror. Returns the raw CSV bytes.
        """
        key = f"{year}/{usaf}{wban}.csv"
        try:
            resp = self._s3.get_object(Bucket=ISD_S3_BUCKET, Key=key)
            return resp["Body"].read()
        except (
            botocore.exceptions.ClientError,
            botocore.exceptions.EndpointConnectionError,
            botocore.exceptions.BotoCoreError,
            Exception,  # last-ditch: anything else (e.g. DNS) also falls through
        ) as exc:
            logger.warning(
                "ISD S3 fetch failed for {}/{} ({}); falling back to HTTPS",
                year, f"{usaf}{wban}", exc,
            )
            url = f"{ISD_HTTPS_BASE}/{year}/{usaf}{wban}.csv"
            session = self._http or requests.Session()
            try:
                resp = session.get(url, timeout=TIMEOUT_S)
                resp.raise_for_status()
                return resp.content
            finally:
                if self._http is None:
                    session.close()

    # ---- Parse ------------------------------------------------------------

    def _parse_year(self, csv_bytes: bytes) -> pd.DataFrame:
        """Parse one ISD year CSV into a tidy hourly DataFrame.

        Columns returned: ``station`` (USAF-WBAN concat), ``timestamp`` (UTC),
        ``tmp_c``, ``tmp_qc``, ``dew_c``, ``dew_qc``, ``wind_dir_deg``,
        ``wind_mps``, ``slp_hpa``, ``vis_m``. Only ``REPORT_TYPE == FM-15``
        (METAR routine) rows are kept.
        """
        if not csv_bytes:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )
        df = pd.read_csv(
            io.BytesIO(csv_bytes),
            dtype=str,
            keep_default_na=False,
        )
        if "REPORT_TYPE" not in df.columns:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )
        df = df[df["REPORT_TYPE"].str.strip() == "FM-15"].copy()
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )

        df["timestamp"] = pd.to_datetime(df["DATE"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])

        tmp_parsed = df.get("TMP", pd.Series([""] * len(df))).apply(_parse_isd_tmp_field)
        df["tmp_c"] = tmp_parsed.apply(lambda t: t[0])
        df["tmp_qc"] = tmp_parsed.apply(lambda t: t[1])

        dew_parsed = df.get("DEW", pd.Series([""] * len(df))).apply(_parse_isd_tmp_field)
        df["dew_c"] = dew_parsed.apply(lambda t: t[0])
        df["dew_qc"] = dew_parsed.apply(lambda t: t[1])

        # WND = "dir,dir_qc,type,speed,speed_qc"
        wnd_col = df.get("WND", pd.Series([""] * len(df)))
        df["wind_dir_deg"] = wnd_col.apply(
            lambda s: _parse_isd_numeric_field(s, scale=1.0, index=0)
        )
        df["wind_mps"] = wnd_col.apply(
            lambda s: _parse_isd_numeric_field(s, scale=10.0, index=3)
        )

        # SLP = "pressure_tenths_hpa,qc" (scale 10 → hPa)
        slp_col = df.get("SLP", pd.Series([""] * len(df)))
        df["slp_hpa"] = slp_col.apply(
            lambda s: _parse_isd_numeric_field(s, scale=10.0, index=0)
        )

        # VIS = "distance_m,qc,variability,variability_qc" (scale 1 → metres)
        vis_col = df.get("VIS", pd.Series([""] * len(df)))
        df["vis_m"] = vis_col.apply(
            lambda s: _parse_isd_numeric_field(s, scale=1.0, index=0)
        )

        # Station column: re-use STATION (USAF-WBAN concatenation) if present.
        if "STATION" in df.columns:
            df["station"] = df["STATION"].str.strip()
        else:
            df["station"] = ""

        return df[
            [
                "station", "timestamp", "tmp_c", "tmp_qc",
                "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                "slp_hpa", "vis_m",
            ]
        ].reset_index(drop=True)

    # ---- Fetch ------------------------------------------------------------

    def fetch_station(
        self, icao: str, start_date: date, end_date: date
    ) -> pd.DataFrame:
        """Fetch all FM-15 rows for one station across ``[start_date, end_date]``.

        Returns a tidy hourly DataFrame with a ``station`` column set to the
        upper-case ICAO (not the USAF-WBAN concat).
        """
        icao = icao.strip().upper()
        if icao not in self._mapping:
            logger.warning("ISD: unknown ICAO {} — no mapping entry", icao)
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )
        usaf, wban = self._mapping[icao]

        years = list(range(start_date.year, end_date.year + 1))
        frames: list[pd.DataFrame] = []
        for year in years:
            logger.info("ISD: fetching {} {} (usaf={} wban={})", icao, year, usaf, wban)
            try:
                raw = self._download_year(usaf, wban, year)
            except Exception as exc:
                logger.warning(
                    "ISD: download failed for {} {}: {} — skipping year",
                    icao, year, exc,
                )
                continue
            frame = self._parse_year(raw)
            if frame.empty:
                continue
            frames.append(frame)

        if not frames:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )

        out = pd.concat(frames, ignore_index=True)
        # Filter to the requested date window (UTC calendar date).
        start_ts = pd.Timestamp(start_date).tz_localize("UTC")
        end_ts = pd.Timestamp(end_date).tz_localize("UTC") + pd.Timedelta(
            hours=23, minutes=59, seconds=59
        )
        out = out[(out["timestamp"] >= start_ts) & (out["timestamp"] <= end_ts)]
        # Overwrite station column with ICAO; dedupe by timestamp.
        out["station"] = icao
        out = out.drop_duplicates(subset=["station", "timestamp"], keep="first")
        out = out.sort_values("timestamp").reset_index(drop=True)
        return out

    def fetch_all(
        self,
        icaos: list[str],
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        """Concatenate ``fetch_station`` across all ``icaos`` (serial)."""
        frames: list[pd.DataFrame] = []
        for icao in icaos:
            frames.append(self.fetch_station(icao, start_date, end_date))
        if not frames:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )
        return pd.concat(frames, ignore_index=True)

    # ---- Daily aggregation -----------------------------------------------

    def to_daily(self, hourly_df: pd.DataFrame) -> pd.DataFrame:
        """Collapse hourly ISD to daily max/min °F rows matching ``OUTPUT_COLUMNS``.

        v0 groups on the **UTC** calendar date. A future ``--tz`` flag can
        swap in local-time day boundaries; we deliberately keep this simple
        because all downstream backtest consumers already treat the schema
        as UTC-dated.
        """
        if hourly_df is None or hourly_df.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        df = hourly_df.copy()
        df = df.dropna(subset=["tmp_c"])
        if df.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        df["tmpf"] = df["tmp_c"].astype(float).apply(_celsius_to_fahrenheit)
        # Ensure timestamp is UTC-aware before extracting the date part.
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.assign(timestamp=ts).dropna(subset=["timestamp"])
        df["date"] = df["timestamp"].dt.date.astype(str)

        daily_max = (
            df.groupby(["station", "date"])["tmpf"]
            .max()
            .reset_index()
            .rename(columns={"tmpf": "obs"})
        )
        daily_max["target"] = "max"

        daily_min = (
            df.groupby(["station", "date"])["tmpf"]
            .min()
            .reset_index()
            .rename(columns={"tmpf": "obs"})
        )
        daily_min["target"] = "min"

        result = pd.concat([daily_max, daily_min], ignore_index=True)
        return result[OUTPUT_COLUMNS].reset_index(drop=True)




# ---------------------------------------------------------------------------
# Iowa Environmental Mesonet ASOS provider (current-year fallback)
# ---------------------------------------------------------------------------
#
# Used when NCEI's ISD year-file isn't yet published (typically the current
# calendar year). Fetches hourly METAR observations from
# ``mesonet.agron.iastate.edu`` and produces an hourly DataFrame matching
# ``ISDProvider``'s schema, so the same ``ISDProvider.to_daily()`` collapse
# applies (UTC day boundaries — see note in ``to_daily``).

IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


class IEMASOSProvider:
    """Iowa Environmental Mesonet ASOS hourly archive fetcher.

    Used as a fallback when NCEI's ISD year-file isn't yet published
    (typically for the current calendar year). Fetches hourly METAR
    observations and emits a DataFrame with the same hourly schema as
    ``ISDProvider`` so the shared daily-collapse logic works unchanged.
    """

    def __init__(
        self,
        *,
        http_session: requests.Session | None = None,
    ) -> None:
        self._http = http_session

    @staticmethod
    def _icao_to_iem(icao: str) -> str:
        # IEM uses 3-char codes for US ASOS (KMIA → MIA).
        s = icao.strip().upper()
        return s[1:] if s.startswith("K") else s

    def _fetch_csv(
        self, icao: str, start_date: date, end_date: date
    ) -> str:
        params = {
            "station": self._icao_to_iem(icao),
            "data": "tmpf,dwpf,drct,sknt,alti,vsby",
            "year1": start_date.year,
            "month1": start_date.month,
            "day1": start_date.day,
            "hour1": 0,
            "year2": end_date.year,
            "month2": end_date.month,
            "day2": end_date.day,
            "hour2": 23,
            "tz": "Etc/UTC",
            "format": "onlycomma",
            "latlon": "no",
            "elev": "no",
            "missing": "M",
            "trace": "T",
            "direct": "no",
            "report_type": "3",  # METAR + SPECI
        }
        session = self._http or requests.Session()
        try:
            resp = session.get(IEM_ASOS_URL, params=params, timeout=TIMEOUT_S)
            resp.raise_for_status()
            return resp.text
        finally:
            if self._http is None:
                session.close()

    def fetch_range(
        self, icao: str, start_date: date, end_date: date
    ) -> pd.DataFrame:
        """Fetch hourly observations for one station over ``[start, end]``.

        Returns a DataFrame with the same hourly columns ``ISDProvider``
        produces, so ``ISDProvider.to_daily`` applies directly.
        """
        icao = icao.strip().upper()
        empty_cols = [
            "station", "timestamp", "tmp_c", "tmp_qc",
            "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
            "slp_hpa", "vis_m",
        ]
        try:
            text = self._fetch_csv(icao, start_date, end_date)
        except (requests.RequestException, Exception) as exc:
            logger.warning("IEM-ASOS: fetch failed for {}: {}", icao, exc)
            return pd.DataFrame(columns=empty_cols)

        if not text or not text.strip():
            return pd.DataFrame(columns=empty_cols)
        df = pd.read_csv(StringIO(text), dtype=str, keep_default_na=False)
        if df.empty or "valid" not in df.columns:
            return pd.DataFrame(columns=empty_cols)

        df["timestamp"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])

        # tmpf/dwpf are °F strings with "M" sentinel; convert to °C to match ISD.
        def _f_to_c(s: pd.Series) -> pd.Series:
            x = pd.to_numeric(s.replace({"M": None, "": None}), errors="coerce")
            return (x - 32.0) * 5.0 / 9.0

        df["tmp_c"] = _f_to_c(df["tmpf"]) if "tmpf" in df.columns else pd.NA
        df["tmp_qc"] = None
        df["dew_c"] = _f_to_c(df["dwpf"]) if "dwpf" in df.columns else pd.NA
        df["dew_qc"] = None

        def _num(col: str) -> pd.Series:
            if col not in df.columns:
                return pd.Series([None] * len(df))
            return pd.to_numeric(
                df[col].replace({"M": None, "": None, "T": None}),
                errors="coerce",
            )

        df["wind_dir_deg"] = _num("drct")
        # sknt = wind speed in knots → m/s (1 knot = 0.514444 m/s).
        df["wind_mps"] = _num("sknt") * 0.514444
        # alti = altimeter in inHg → hPa (1 inHg = 33.8639 hPa).
        df["slp_hpa"] = _num("alti") * 33.8639
        # vsby = visibility in statute miles → metres (1 mi = 1609.34 m).
        df["vis_m"] = _num("vsby") * 1609.34
        df["station"] = icao

        df = df.dropna(subset=["tmp_c"])
        if df.empty:
            return pd.DataFrame(columns=empty_cols)
        df = df.drop_duplicates(subset=["station", "timestamp"], keep="first")
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df[empty_cols]

    def fetch_all(
        self,
        icaos: list[str],
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        frames = [self.fetch_range(icao, start_date, end_date) for icao in icaos]
        empty_cols = [
            "station", "timestamp", "tmp_c", "tmp_qc",
            "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
            "slp_hpa", "vis_m",
        ]
        if not frames:
            return pd.DataFrame(columns=empty_cols)
        return pd.concat(frames, ignore_index=True)

    # Reuse ISDProvider's daily-collapse semantics so settlement and EMOS
    # consumers see identical day-boundary behaviour across providers.
    def to_daily(self, hourly_df: pd.DataFrame) -> pd.DataFrame:
        return ISDProvider.to_daily(self, hourly_df)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


DEFAULT_ISD_STATION_MAPPING = Path("data/isd_station_mapping.csv")


def _run_isd_provider(
    stations: list[str],
    start: str,
    end: str,
    output: Path,
    mapping_path: Path,
) -> pd.DataFrame:
    """Driver for the NOAA ISD path.

    Writes a Parquet file at ``output`` with columns ``OUTPUT_COLUMNS``
    and returns the in-memory DataFrame. Checkpointing is not wired for
    ISD v0 — the public bucket is fast enough to re-fetch a full year
    in a few seconds.
    """
    start_d = pd.Timestamp(start).date()
    end_d = pd.Timestamp(end).date()
    logger.info(
        "ISD provider: stations={} start={} end={} mapping={}",
        stations, start_d, end_d, mapping_path,
    )
    provider = ISDProvider(mapping_path)
    hourly = provider.fetch_all(stations, start_d, end_d)
    daily = provider.to_daily(hourly)
    output.parent.mkdir(parents=True, exist_ok=True)
    for col in OUTPUT_COLUMNS:
        if col not in daily.columns:
            daily[col] = pd.Series(dtype="object")
    daily = daily[OUTPUT_COLUMNS]
    if daily.empty or daily["obs"].isna().all():
        raise RuntimeError(
            f"Provider 'isd' returned 0 usable obs rows for {start_d}..{end_d}. "
            "Refusing to write empty parquet. The ISD year-file may not yet be "
            "published for the requested year; check provider availability or "
            "date range."
        )
    daily.to_parquet(output, index=False)
    logger.info("Saved {} daily obs rows to {} (provider=isd)", len(daily), output)
    return daily


def _run_iem_asos_provider(
    stations: list[str],
    start: str,
    end: str,
    output: Path,
) -> pd.DataFrame:
    """Driver for the Iowa Environmental Mesonet ASOS path.

    Mirrors ``_run_isd_provider``: same return shape, same parquet schema.
    Used as the auto-fallback when the ISD year-file isn't yet published
    for the requested year.
    """
    start_d = pd.Timestamp(start).date()
    end_d = pd.Timestamp(end).date()
    logger.info(
        "IEM-ASOS provider: stations={} start={} end={}",
        stations, start_d, end_d,
    )
    provider = IEMASOSProvider()
    hourly = provider.fetch_all(stations, start_d, end_d)
    daily = provider.to_daily(hourly)
    output.parent.mkdir(parents=True, exist_ok=True)
    for col in OUTPUT_COLUMNS:
        if col not in daily.columns:
            daily[col] = pd.Series(dtype="object")
    daily = daily[OUTPUT_COLUMNS]
    if daily.empty or daily["obs"].isna().all():
        raise RuntimeError(
            f"Provider 'iem-asos' returned 0 usable obs rows for {start_d}..{end_d}. "
            "Refusing to write empty parquet. Check station identifiers and date range."
        )
    daily.to_parquet(output, index=False)
    logger.info("Saved {} daily obs rows to {} (provider=iem-asos)", len(daily), output)
    return daily


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill ASOS observations from NOAA Integrated Surface Database (ISD).",
    )
    parser.add_argument("--stations", default="KNYC,KMDW,KMIA,KLAX,KDEN")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--output", default="data/backtest/obs.parquet")
    parser.add_argument(
        "--provider",
        choices=["isd", "iem-asos"],
        default="isd",
        help="Observation data source. 'isd' auto-falls-back to 'iem-asos' "
        "when the requested end date is in the current calendar year "
        "(NCEI year-file not yet published).",
    )
    parser.add_argument(
        "--isd-station-mapping",
        default=str(DEFAULT_ISD_STATION_MAPPING),
        help="Path to ISD station mapping CSV (icao,usaf,wban,...).",
    )
    args = parser.parse_args()

    stations = [s.strip().upper() for s in args.stations.split(",")]

    provider = args.provider
    end_year = pd.Timestamp(args.end).year
    if provider == "isd" and end_year >= date.today().year:
        logger.warning(
            "ISD year-file not yet published for {}; falling back to iem-asos provider",
            end_year,
        )
        provider = "iem-asos"

    if provider == "iem-asos":
        _run_iem_asos_provider(
            stations=stations,
            start=args.start,
            end=args.end,
            output=Path(args.output),
        )
    else:
        _run_isd_provider(
            stations=stations,
            start=args.start,
            end=args.end,
            output=Path(args.output),
            mapping_path=Path(args.isd_station_mapping),
        )


if __name__ == "__main__":
    main()
