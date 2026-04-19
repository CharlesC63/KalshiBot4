"""Kalshi historical weather-markets backfill.

Pulls **settled** daily-high-temperature markets for the 15 core weather
stations, flattens each market into one row keyed by ICAO station and
month-of-settlement, and writes a partitioned Parquet dataset under
``{out}/station=<ICAO>/<YYYY-MM>/data.parquet``.

This is a **backtest-only** tool: it is additive under ``scripts/backtest/``
and does not touch the live-trading Kalshi client in ``src/kalshibot4/``.

API endpoints used (read-only, no elevated scopes):

* ``GET /trade-api/v2/series`` — list all series; filtered client-side to
  ``category == "Climate and Weather"``.
* ``GET /trade-api/v2/events?series_ticker=…&status=settled&limit=200&cursor=…``
* ``GET /trade-api/v2/markets?event_ticker=…&status=settled&limit=200&cursor=…``

Pagination loops until the returned ``cursor`` is empty.

Rate limiting
-------------
Kalshi's read-tier limit is 10 req/sec; we pace at 100 ms between calls and
back off exponentially on HTTP 429 / 5xx.

Credentials (live mode only)
----------------------------
Set these in ``.env.local`` at the repo root:

* ``KALSHI_API_KEY_ID`` — UUID access-key string
* ``KALSHI_PRIVATE_KEY_PATH`` — PEM-encoded RSA private key (relative to repo root)

Kalshi retired password auth; ``KALSHI_EMAIL`` / ``KALSHI_PASSWORD`` are NOT
used by this script.

Offline mode
------------
``--offline`` replays canned JSON fixtures from ``--fixture-dir`` — no network,
no credentials required. This is the path exercised by CI.

Output schema (one row per market)
----------------------------------
================ ====== =================================================
Column           Type   Notes
================ ====== =================================================
ticker           str    Market ticker, e.g. ``KXHIGHNY-26APR17-T84``
event_ticker     str
series_ticker    str
station          str    Resolved ICAO code
target           str    ``high`` | ``low`` | ``avg``
strike           float  Strike temperature in °F
strike_type      str    ``above`` | ``below`` | ``between``
strike_upper     float  Upper bound for ``between`` markets (else NaN)
open_time        ts     UTC, datetime64[ns, UTC]
close_time       ts     UTC
settle_time      ts     UTC (``settlement_ts``)
resolution       str    ``yes`` | ``no``
volume           int64  Total contracts settled (``volume_fp``)
open_interest_peak int64  ``open_interest_fp`` at read time (proxy)
yes_settlement_price float 100 if ``result == yes`` else 0
================ ====== =================================================

Usage
-----
::

    # Live (short test window — does NOT pull the full history)
    python scripts/backtest/backfill_kalshi_historical.py \\
        --start 2024-01-01 --end 2024-01-07 \\
        --stations KNYC,KMDW \\
        --out data/backtest/kalshi_markets

    # Offline (CI)
    python scripts/backtest/backfill_kalshi_historical.py \\
        --start 2024-01-01 --end 2024-01-07 \\
        --stations KNYC,KMDW \\
        --out /tmp/kalshi_markets --offline
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pandas as pd
from loguru import logger

# Allow both ``python -m scripts.backtest.backfill_kalshi_historical`` and
# the direct ``python scripts/backtest/backfill_kalshi_historical.py`` invocation.
if __package__ in (None, ""):
    _HERE = Path(__file__).resolve()
    sys.path.insert(0, str(_HERE.parent.parent.parent))

from scripts.backtest._kalshi_auth import KalshiSigner, signer_from_env

# ---------------------------------------------------------------------------
# Constants + station → series mapping (resolved by probing the /series list
# once at startup; the fallback below is the mapping verified during the Task
# D discovery run against the production API on 2026-04-17).
# ---------------------------------------------------------------------------

DEFAULT_KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
API_PREFIX = "/trade-api/v2"
READ_DELAY_S = 0.1  # 10 req/sec budget
MAX_RETRIES = 5
TIMEOUT_S = 30
PAGE_LIMIT = 200

DEFAULT_STATIONS: list[str] = [
    "KNYC", "KMDW", "KHOU", "KPHX", "KDFW",
    "KDEN", "KATL", "KLAX", "KSFO", "KMIA",
    "KBOS", "KSEA", "KDCA", "KMSP", "KLAS",
]

# Fallback mapping — used if ``stations.yaml`` cannot be read and if the live
# ``/series`` resolution loop fails for a given ICAO. Verified as the series
# with the most settled events per city (see probe notes in the PR body).
STATION_TO_SERIES_FALLBACK: dict[str, str] = {
    "KNYC": "KXHIGHNY",
    "KMDW": "KXHIGHCHI",
    "KHOU": "KXHIGHTHOU",
    "KPHX": "KXHIGHTPHX",
    "KDFW": "KXHIGHTDAL",
    "KDEN": "KXHIGHDEN",
    "KATL": "KXHIGHTATL",
    "KLAX": "KXHIGHLAX",
    "KSFO": "KXHIGHTSFO",
    "KMIA": "KXHIGHMIA",
    "KBOS": "KXHIGHTBOS",
    "KSEA": "KXHIGHTSEA",
    "KDCA": "KXHIGHTDC",
    "KMSP": "KXHIGHTMIN",
    "KLAS": "KXHIGHTLV",
}

# Keyword tokens used when resolving a station to a live Kalshi series via
# the ``city`` field or the series title. Lowercase.
STATION_CITY_TOKENS: dict[str, list[str]] = {
    "KNYC": ["new york", "nyc", "central park"],
    "KMDW": ["chicago"],
    "KHOU": ["houston"],
    "KPHX": ["phoenix"],
    "KDFW": ["dallas", "dfw", "fort worth"],
    "KDEN": ["denver"],
    "KATL": ["atlanta"],
    "KLAX": ["los angeles"],
    "KSFO": ["san francisco"],
    "KMIA": ["miami"],
    "KBOS": ["boston"],
    "KSEA": ["seattle"],
    "KDCA": ["washington", " dc", "d.c."],
    "KMSP": ["minneapolis"],
    "KLAS": ["vegas", "las vegas"],
}

OUTPUT_COLUMNS: list[str] = [
    "ticker",
    "event_ticker",
    "series_ticker",
    "station",
    "target",
    "strike",
    "strike_type",
    "strike_upper",
    "open_time",
    "close_time",
    "settle_time",
    "resolution",
    "volume",
    "open_interest_peak",
    "yes_settlement_price",
]

FIXTURE_DIR = (
    Path(__file__).parent.parent.parent
    / "tests"
    / "backtest"
    / "fixtures"
    / "kalshi_historical"
)


# ---------------------------------------------------------------------------
# HTTP transport
# ---------------------------------------------------------------------------


@dataclass
class KalshiClient:
    """Thin wrapper that signs + paces every request."""

    signer: KalshiSigner
    base_url: str = DEFAULT_KALSHI_BASE
    request_delay_s: float = READ_DELAY_S
    timeout_s: float = TIMEOUT_S
    max_retries: int = MAX_RETRIES
    http_client: Any = None  # lazy httpx.Client; injectable for tests

    def _client(self):
        import httpx

        if self.http_client is None:
            self.http_client = httpx.Client(timeout=self.timeout_s)
        return self.http_client

    def _host(self) -> str:
        # Strip the trailing ``/trade-api/v2`` if present so we can prepend
        # the full signed path ourselves.
        return self.base_url.replace(API_PREFIX, "").rstrip("/")

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Signed GET with exponential backoff on 429 / 5xx.

        ``path`` must include the ``/trade-api/v2`` prefix — we sign it
        verbatim and append the query string afterwards.
        """
        assert path.startswith(API_PREFIX), f"path must include {API_PREFIX} prefix"
        url_path = path
        if params:
            # Drop None values so callers can pass sentinel kwargs cleanly.
            params = {k: v for k, v in params.items() if v is not None and v != ""}
            if params:
                url_path = f"{path}?{urlencode(params)}"

        client = self._client()
        headers = self.signer("GET", path)

        delay = 1.0
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = client.get(f"{self._host()}{url_path}", headers=headers)
            except Exception as exc:  # network error — retry
                last_exc = exc
                logger.warning(
                    "Kalshi GET {} attempt {}/{} raised: {} — backing off {:.1f}s",
                    path, attempt, self.max_retries, exc, delay,
                )
                time.sleep(delay)
                delay *= 2
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                logger.warning(
                    "Kalshi GET {} → HTTP {} (attempt {}/{}) — backing off {:.1f}s",
                    path, resp.status_code, attempt, self.max_retries, delay,
                )
                time.sleep(delay)
                delay *= 2
                # Re-sign because the timestamp in the signature would be
                # close to the replay-protection window.
                headers = self.signer("GET", path)
                continue

            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Kalshi GET {path} failed {resp.status_code}: {resp.text[:300]}"
                )
            payload: dict[str, Any] = resp.json()
            # Courtesy pacing between successful calls.
            if self.request_delay_s > 0:
                time.sleep(self.request_delay_s)
            return payload

        raise RuntimeError(
            f"Kalshi GET {path} exhausted {self.max_retries} retries: {last_exc}"
        )

    def paginate(
        self,
        path: str,
        params: dict[str, Any],
        list_key: str,
    ) -> Iterator[dict[str, Any]]:
        """Yield every item under ``list_key`` across all cursor pages."""
        cursor: str | None = None
        while True:
            page_params = dict(params)
            page_params["limit"] = params.get("limit", PAGE_LIMIT)
            if cursor:
                page_params["cursor"] = cursor
            payload = self.get(path, page_params)
            items = payload.get(list_key) or []
            yield from items
            cursor = payload.get("cursor") or None
            if not cursor:
                break


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_TARGET_KEYWORDS: list[tuple[str, str]] = [
    ("highest temperature", "high"),
    ("high temperature", "high"),
    ("lowest temperature", "low"),
    ("low temperature", "low"),
    ("average temperature", "avg"),
    ("avg temperature", "avg"),
]


def infer_target_from_title(title: str) -> str:
    """Parse ``high`` / ``low`` / ``avg`` out of a series or market title."""
    t = (title or "").lower()
    for needle, tag in _TARGET_KEYWORDS:
        if needle in t:
            return tag
    # Ticker-prefix fallback: ``KXHIGH…`` ⇒ high, ``KXLOW…`` ⇒ low.
    if "high" in t:
        return "high"
    if "low" in t:
        return "low"
    return "unknown"


def _strike_type_from_kalshi(raw: str) -> str:
    """Normalise Kalshi ``strike_type`` values to our schema."""
    if raw in ("greater", "structured_greater"):
        return "above"
    if raw in ("less", "structured_less"):
        return "below"
    if raw == "between":
        return "between"
    return raw or "unknown"


_BETWEEN_RANGE_RE = re.compile(r"(\d+)[\s°]*(?:to|-|–|—)[\s°]*(\d+)")
_TICKER_STRIKE_RE = re.compile(r"-([TBAL])(-?\d+(?:\.\d+)?)$")


def parse_strike(market: dict[str, Any]) -> tuple[float, float | None]:
    """Extract (strike, strike_upper) in °F from a Kalshi market object.

    Prefers the typed ``floor_strike`` / ``cap_strike`` fields when present,
    then falls back to regexing the subtitle, then to the ticker suffix.
    """
    st_type = _strike_type_from_kalshi(market.get("strike_type", ""))
    floor = market.get("floor_strike")
    cap = market.get("cap_strike")

    if st_type == "between":
        if floor is not None and cap is not None:
            return float(floor), float(cap)
        subtitle = market.get("subtitle") or market.get("yes_sub_title") or ""
        m = _BETWEEN_RANGE_RE.search(subtitle)
        if m:
            return float(m.group(1)), float(m.group(2))
    elif st_type == "above":
        # ``floor_strike`` is the lower bound; the market resolves Yes above it.
        if floor is not None:
            return float(floor), None
    elif st_type == "below":
        if cap is not None:
            return float(cap), None

    # Final fallback: the trailing segment of the ticker — ``-T84``, ``-B83.5``.
    ticker = market.get("ticker") or ""
    m = _TICKER_STRIKE_RE.search(ticker)
    if m:
        return float(m.group(2)), None

    return float("nan"), None


def _parse_ts(value: Any) -> pd.Timestamp | None:
    if not value:
        return None
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def market_to_row(
    market: dict[str, Any],
    *,
    station: str,
    series_ticker: str,
    target: str,
) -> dict[str, Any]:
    """Flatten a single Kalshi market payload into one output row."""
    strike, strike_upper = parse_strike(market)
    st_type = _strike_type_from_kalshi(market.get("strike_type", ""))
    result = str(market.get("result") or "").lower()
    if result not in ("yes", "no"):
        result = ""
    vol_raw = market.get("volume_fp") or market.get("volume") or 0
    oi_raw = market.get("open_interest_fp") or market.get("open_interest") or 0
    try:
        volume = int(float(vol_raw))
    except (TypeError, ValueError):
        volume = 0
    try:
        oi_peak: int | None = int(float(oi_raw))
    except (TypeError, ValueError):
        oi_peak = None

    return {
        "ticker": market.get("ticker", ""),
        "event_ticker": market.get("event_ticker", ""),
        "series_ticker": series_ticker,
        "station": station.upper(),
        "target": target,
        "strike": float(strike),
        "strike_type": st_type,
        "strike_upper": (
            float(strike_upper) if strike_upper is not None else float("nan")
        ),
        "open_time": _parse_ts(market.get("open_time")),
        "close_time": _parse_ts(market.get("close_time")),
        "settle_time": _parse_ts(
            market.get("settlement_ts") or market.get("expiration_time")
        ),
        "resolution": result,
        "volume": volume,
        "open_interest_peak": oi_peak,
        "yes_settlement_price": 100.0 if result == "yes" else 0.0,
    }


# ---------------------------------------------------------------------------
# Station → series resolution
# ---------------------------------------------------------------------------


def load_stations_yaml(
    path: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Best-effort read of ``src/kalshibot4/shared/config/stations.yaml``.

    Returns ``{}`` if the file cannot be read. The backfill script falls back
    to :data:`DEFAULT_STATIONS` + :data:`STATION_CITY_TOKENS` in that case.
    """
    if path is None:
        candidate = Path(__file__).parent.parent.parent / "src" / "kalshibot4" / "shared" / "config" / "stations.yaml"
    else:
        candidate = Path(path)
    if not candidate.exists():
        return {}
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(candidate.read_text()) or {}
        return data.get("stations") or {}
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not parse stations.yaml at {}: {}", candidate, exc)
        return {}


def resolve_station_series(
    client: KalshiClient,
    stations: Iterable[str],
    *,
    ticker_families: list[str] | None = None,
) -> dict[str, str]:
    """Resolve each ICAO to a Kalshi series ticker by probing ``/series``.

    Strategy:

    1. Pull the full series list and filter to ``Climate and Weather``.
    2. For each station, prefer a series whose ``ticker`` exactly matches an
       entry in :data:`STATION_TO_SERIES_FALLBACK` **and** which has settled
       events; otherwise pick the candidate whose title contains the city
       tokens and the word ``high``.
    3. Verify with a 1-page ``/events?status=settled`` probe; skip candidates
       with zero settled events.
    """
    logger.info("Resolving station → series from live /series …")
    payload = client.get(f"{API_PREFIX}/series")
    all_series = payload.get("series") or []
    weather = [
        s for s in all_series
        if "weather" in str(s.get("category", "")).lower()
        or "climate" in str(s.get("category", "")).lower()
    ]
    logger.info("  /series returned {} entries ({} climate/weather)",
                len(all_series), len(weather))

    # Optionally restrict to a caller-provided set of series-ticker prefixes.
    if ticker_families:
        fams = [f.upper() for f in ticker_families]
        weather = [s for s in weather if any(str(s.get("ticker", "")).upper().startswith(p) for p in fams)]

    resolved: dict[str, str] = {}
    for st in stations:
        toks = STATION_CITY_TOKENS.get(st, [st[1:].lower()])  # strip 'K' prefix
        preferred = STATION_TO_SERIES_FALLBACK.get(st)
        candidate_pool: list[dict[str, Any]] = []
        if preferred:
            for s in weather:
                if str(s.get("ticker")) == preferred:
                    candidate_pool.append(s)
                    break
        for s in weather:
            title = str(s.get("title", "")).lower()
            if "high" in title and any(t in title for t in toks):
                if s not in candidate_pool:
                    candidate_pool.append(s)

        picked: str | None = None
        for cand in candidate_pool:
            tkr = str(cand.get("ticker", ""))
            try:
                probe = client.get(
                    f"{API_PREFIX}/events",
                    {"series_ticker": tkr, "status": "settled", "limit": 1},
                )
                n = len(probe.get("events") or [])
            except Exception as exc:
                logger.warning("  {} probe of {} failed: {}", st, tkr, exc)
                continue
            if n > 0:
                picked = tkr
                break
        if picked:
            resolved[st] = picked
            logger.info("  {} → {}", st, picked)
        else:
            logger.warning("  {} : no series with settled events found", st)
    return resolved


# ---------------------------------------------------------------------------
# Offline fixture loader
# ---------------------------------------------------------------------------


class OfflineKalshi:
    """Replay canned JSON fixtures so the pipeline can run without network.

    Layout under ``fixture_dir``::

        series.json                      — full /series response
        events_<series_ticker>.json      — /events?series_ticker=… response
        markets_<event_ticker>.json      — /markets?event_ticker=… response
    """

    def __init__(self, fixture_dir: Path) -> None:
        self.fixture_dir = Path(fixture_dir)
        if not self.fixture_dir.exists():
            raise FileNotFoundError(
                f"Offline fixture dir not found: {self.fixture_dir}"
            )

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        if path.endswith("/series"):
            fn = self.fixture_dir / "series.json"
        elif path.endswith("/events"):
            st = params.get("series_ticker", "")
            fn = self.fixture_dir / f"events_{st}.json"
        elif path.endswith("/markets"):
            et = params.get("event_ticker", "")
            fn = self.fixture_dir / f"markets_{et}.json"
        else:
            raise FileNotFoundError(f"No offline fixture for path {path}")
        if not fn.exists():
            # Soft-empty response matches live behaviour for unknown lookups.
            return {"cursor": "", self._list_key(path): []}
        payload: dict[str, Any] = json.loads(fn.read_text())
        return payload

    @staticmethod
    def _list_key(path: str) -> str:
        if path.endswith("/series"):
            return "series"
        if path.endswith("/events"):
            return "events"
        if path.endswith("/markets"):
            return "markets"
        return "items"

    def paginate(
        self, path: str, params: dict[str, Any], list_key: str
    ) -> Iterator[dict[str, Any]]:
        # Fixtures are single-page; no cursor walking required.
        payload = self.get(path, params)
        yield from payload.get(list_key) or []


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------


def rows_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if df.empty:
        # Still enforce dtypes for downstream readers.
        for col in ("open_time", "close_time", "settle_time"):
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
        df["volume"] = df["volume"].astype("int64")
        return df
    for col in ("open_time", "close_time", "settle_time"):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    df["strike"] = df["strike"].astype("float64")
    df["strike_upper"] = df["strike_upper"].astype("float64")
    df["volume"] = df["volume"].astype("int64")
    df["yes_settlement_price"] = df["yes_settlement_price"].astype("float64")
    return df


def write_partitioned(df: pd.DataFrame, out_dir: Path) -> int:
    """Partition by station + ``YYYY-MM`` of ``settle_time``."""
    if df.empty:
        return 0
    tmp = df.copy()
    tmp["_station"] = tmp["station"].astype(str).str.upper()
    # Fall back to close_time for partitioning when settle_time is missing.
    part_ts = tmp["settle_time"].fillna(tmp["close_time"])
    tmp["_ym"] = part_ts.dt.strftime("%Y-%m").fillna("unknown")

    written = 0
    for (station, ym), group in tmp.groupby(["_station", "_ym"]):
        target = out_dir / f"station={station}" / ym / "data.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        out = group[OUTPUT_COLUMNS].reset_index(drop=True)
        out.to_parquet(target, index=False)
        written += 1
    return written


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def _window_filter(
    markets: Iterable[dict[str, Any]],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> Iterator[dict[str, Any]]:
    """Keep only markets whose settlement falls in ``[start, end]`` (UTC).

    The Kalshi ``/events?status=settled`` endpoint does not support date
    filtering, so we filter client-side after pagination.
    """
    for m in markets:
        ts = _parse_ts(m.get("settlement_ts") or m.get("expiration_time"))
        if ts is None:
            # Keep if no timestamp — better to over-include than drop silently.
            yield m
            continue
        if start <= ts <= end:
            yield m


def backfill_kalshi_historical(
    stations: list[str],
    *,
    start: str,
    end: str,
    out_dir: Path,
    offline: bool = False,
    fixture_dir: Path = FIXTURE_DIR,
    ticker_families: list[str] | None = None,
    signer: KalshiSigner | None = None,
    base_url: str = DEFAULT_KALSHI_BASE,
    request_delay_s: float = READ_DELAY_S,
    http_client: Any = None,
    max_events_per_station: int | None = None,
) -> dict[str, Any]:
    """Backfill settled Kalshi weather markets into a partitioned parquet set.

    Returns a summary dict including a ``station_status`` map recording which
    stations resolved to a series and how many markets were ingested.

    Parameters
    ----------
    max_events_per_station:
        Cap on the number of settled events to walk per station. ``None``
        (default) means no cap — iterate every settled event Kalshi returns.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    # 1. Build the fetcher — either live KalshiClient or offline fixture.
    fetcher: Any
    if offline:
        fetcher = OfflineKalshi(Path(fixture_dir))
        logger.info("Running in OFFLINE mode, fixtures from {}", fixture_dir)
    else:
        if signer is None:
            env = _read_env_local()
            repo_root = Path(__file__).parent.parent.parent
            # Populate os.environ only for the keys we need (don't clobber).
            for k in ("KALSHI_API_KEY_ID", "KALSHI_PRIVATE_KEY_PATH"):
                if k not in os.environ and k in env:
                    os.environ[k] = env[k]
            signer = signer_from_env(env=dict(os.environ), repo_root=repo_root)
        fetcher = KalshiClient(
            signer=signer,
            base_url=base_url,
            request_delay_s=request_delay_s,
            http_client=http_client,
        )

    # 2. Resolve station → series.
    if offline:
        # In offline mode we still probe /series but fixture files drive the map.
        resolved = resolve_station_series(fetcher, stations, ticker_families=ticker_families)
        for st in stations:
            if st not in resolved and st in STATION_TO_SERIES_FALLBACK:
                resolved[st] = STATION_TO_SERIES_FALLBACK[st]
    else:
        resolved = resolve_station_series(fetcher, stations, ticker_families=ticker_families)
        for st in stations:
            if st not in resolved and st in STATION_TO_SERIES_FALLBACK:
                logger.warning("  {} falling back to static mapping {}", st, STATION_TO_SERIES_FALLBACK[st])
                resolved[st] = STATION_TO_SERIES_FALLBACK[st]

    # 3. Walk events → markets for each resolved station.
    all_rows: list[dict[str, Any]] = []
    rules_by_station: dict[str, dict[str, Any]] = {}
    status: dict[str, dict[str, Any]] = {}

    for st in stations:
        series_ticker = resolved.get(st)
        if not series_ticker:
            status[st] = {"series_ticker": None, "events": 0, "markets": 0, "error": "no series resolved"}
            continue

        logger.info("Walking {} via series {} …", st, series_ticker)
        target = infer_target_from_title(series_ticker)  # heuristic; refined below
        try:
            n_events = 0
            n_markets = 0
            event_iter = fetcher.paginate(
                f"{API_PREFIX}/events",
                {"series_ticker": series_ticker, "status": "settled", "limit": PAGE_LIMIT},
                "events",
            )
            for ev in event_iter:
                n_events += 1
                if max_events_per_station is not None and n_events > max_events_per_station:
                    break
                et = ev.get("event_ticker")
                if not et:
                    continue
                # Refine target from the event title if possible.
                ev_target = infer_target_from_title(ev.get("title") or "")
                if ev_target != "unknown":
                    target = ev_target
                market_iter = fetcher.paginate(
                    f"{API_PREFIX}/markets",
                    {"event_ticker": et, "status": "settled", "limit": PAGE_LIMIT},
                    "markets",
                )
                for m in _window_filter(market_iter, start_ts, end_ts):
                    row = market_to_row(m, station=st, series_ticker=series_ticker, target=target)
                    all_rows.append(row)
                    n_markets += 1
                    # Capture rules — first market per station wins.
                    if st not in rules_by_station and (m.get("rules_primary") or m.get("rules_secondary")):
                        rules_by_station[st] = {
                            "series_ticker": series_ticker,
                            "target": target,
                            "rules_primary_verbatim": m.get("rules_primary") or "",
                            "rules_secondary_verbatim": m.get("rules_secondary") or "",
                        }
            status[st] = {
                "series_ticker": series_ticker,
                "events": n_events,
                "markets": n_markets,
            }
        except Exception as exc:
            logger.error("{} failed: {}", st, exc)
            status[st] = {
                "series_ticker": series_ticker,
                "events": 0,
                "markets": 0,
                "error": str(exc),
            }

    # 4. Write parquet partitions.
    df = rows_to_dataframe(all_rows)
    files_written = write_partitioned(df, out_dir)

    summary = {
        "stations_requested": len(stations),
        "stations_resolved": len([s for s in status.values() if s.get("series_ticker")]),
        "rows_written": len(df),
        "files_written": files_written,
        "station_status": status,
        "rules_by_station": rules_by_station,
    }
    logger.info(
        "Backfill complete: {} rows across {} stations → {} files",
        len(df),
        summary["stations_resolved"],
        files_written,
    )
    return summary


# ---------------------------------------------------------------------------
# .env.local loader (intentionally minimal — don't pull python-dotenv just
# for this script; mirrors the pattern used by /tmp/kalshi_verify.py).
# ---------------------------------------------------------------------------


def _read_env_local() -> dict[str, str]:
    repo_root = Path(__file__).parent.parent.parent
    env_file = repo_root / ".env.local"
    env: dict[str, str] = {}
    if not env_file.exists():
        return env
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip()
    return env


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill settled Kalshi weather markets into parquet."
    )
    parser.add_argument("--start", default="2023-01-01", help="YYYY-MM-DD (default 2023-01-01)")
    parser.add_argument("--end", default=pd.Timestamp.utcnow().strftime("%Y-%m-%d"))
    parser.add_argument(
        "--stations",
        default=",".join(DEFAULT_STATIONS),
        help=f"Comma-separated ICAO codes (default: {len(DEFAULT_STATIONS)} core)",
    )
    parser.add_argument("--out", required=True, help="Output parquet root directory")
    parser.add_argument("--offline", action="store_true", help="Replay fixtures")
    parser.add_argument(
        "--fixture-dir",
        default=str(FIXTURE_DIR),
        help="Fixture directory for --offline mode",
    )
    parser.add_argument(
        "--ticker-families",
        default="",
        help="Optional comma-separated series-ticker prefix whitelist (e.g. 'KXHIGH')",
    )
    parser.add_argument(
        "--max-events-per-station",
        type=int,
        default=None,
        help="Cap settled events walked per station (default: no cap)",
    )
    args = parser.parse_args(argv)

    stations = [s.strip().upper() for s in args.stations.split(",") if s.strip()]
    families = (
        [f.strip() for f in args.ticker_families.split(",") if f.strip()]
        or None
    )
    summary = backfill_kalshi_historical(
        stations=stations,
        start=args.start,
        end=args.end,
        out_dir=Path(args.out),
        offline=args.offline,
        fixture_dir=Path(args.fixture_dir),
        ticker_families=families,
        max_events_per_station=args.max_events_per_station,
    )
    # Print a condensed summary to stdout for humans / CI logs.
    compact = {k: v for k, v in summary.items() if k != "rules_by_station"}
    print(json.dumps(compact, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
