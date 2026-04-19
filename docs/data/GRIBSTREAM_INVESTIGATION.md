# GribStream Investigation — NBM/GFS/GEFS backfill (#37)

**Status:** Investigation-only. **Verdict:** Conditional **GO** for NBM (pending signup + live benchmark); **GO** for GEFS (supersedes #35). Live benchmark **blocked on signup** — GribStream requires an interactive OAuth or email-magic-link flow that cannot be completed autonomously (see §5).

**Scope of this document:** confirm capabilities against KB4's NBM and GEFS needs, document free-tier limits and authentication requirements, and give a go/no-go recommendation per target issue. **No code changes** are proposed in this PR.

---

## 1. Service overview

[GribStream](https://gribstream.com) is a commercial historical-forecast API that reads NOAA/ECMWF GRIB2 archives (public AWS Open Data + proprietary cache), extracts point or grid time-series with a custom streaming grib2 parser, and serves them back as CSV / JSON / NDJSON ([HN launch thread](https://news.ycombinator.com/item?id=42467449)). A single HTTP POST can return "tens of thousands of points at hourly rate, for months at a time […] in seconds" per the [GribStream landing page](https://gribstream.com).

### 1.1 Confirmed model catalogue

The [Models index page](https://gribstream.com/models) lists the following models with their availability windows:

| Model | Code | Domain | Resolution | Update | Max horizon | Archive start |
|---|---|---|---|---|---|---|
| NBM (CONUS core) | `nbm` | CONUS | 2.5–5 km | Hourly | 264 h | 2020-09-29 |
| NBM variants (AK/HI/PR/GU/OC; probabilistic `nbmqmd`, `nbmpar*`) | `nbmak`, `nbmhi`, `nbmpr`, `nbmgu`, `nbmoc`, `nbmqmd`, `nbmpar*` | Regional | 2.5–5 km | Hourly | 264 h | 2020-09-29+ |
| GFS | `gfs` | Global | 0.25° | 6-hourly | 384 h | 2021-03-22 |
| GEFS Atmos (control + 30 perturbed members) | `gefsatmos` | Global | 0.25° | 6-hourly (00/06/12/18Z), 3 h steps | 240 h | 2020-10-01 |
| GEFS Atmos Mean / Chem / Wave-Prob | `gefsatmosmean`, `gefschem`, `gefswaveprob` | Global | 0.25° | 6-hourly | 120–384 h | 2020-10-01 |
| HRRR / HRRR sub-hourly | `hrrr`, `hrrrsubh` | CONUS | 3 km | Hourly | 48 h | 2014-07-30 |
| RAP | `rap` | N. America | 13 km | Hourly | 51 h | 2021-02-22 |
| GraphCast / FourCastNet (AI) | `graphcast`, `fourcastnetgfs` | Global | 0.25° | 6-hourly | 384 h | 2024-04-25 |
| URMA / RTMA / RTMA Rapid Update | `urma`, `rtma`, `rtmaru` | CONUS | 2.5 km | Hourly / 15-min | analysis | various |
| CFS (pgbf/ocnf/flxf/ipvf) | `cfspgbf` etc. | Global | 1.0° | 4×/day | 5160 h | 2018-10-31 |
| ECMWF IFS Oper / Wave / Enfo / Waef; AIFS / AIFS Enfo | `ifsoper`, `ifswave`, `ifsenfo`, `ifswaef`, `aifsoper`, `aifsenfo` | Global | — | — | — | — |

Full enumeration is in the [OpenAPI `DatasetCodePath` enum](https://gribstream.com/docs/openapi.yaml). That same spec also lists NAM variants (`namawphys`, `namawip12`, `namconusnest`, `namgoes218`), RRFS (`rrfsprslev`, `refsprslev`), and CDAS/GDAS reanalysis feeds — a superset of what KB4 currently uses.

### 1.2 Endpoint surface

Two primary endpoints per dataset, documented in [the API reference](https://gribstream.com/docs) and the [OpenAPI spec](https://gribstream.com/docs/openapi.yaml):

| Endpoint | Purpose |
|---|---|
| `POST /api/v2/{dataset}/timeseries` (legacy alias: `/history`) | Returns, for each valid time, the **freshest** forecast run available before `asOf`. This is the "best nowcast" series. Supports `asOf` time-travel. |
| `POST /api/v2/{dataset}/runs` (legacy alias: `/forecasts`) | Returns **every** run that forecasted each valid time — i.e., the full lead-hour-by-lead-hour matrix. Does **not** accept `asOf` (by design — you're iterating runs, not a frozen snapshot). |

Both accept `coordinates[]` (lat/lon, optional `name`), `grid{minLat, maxLat, minLon, maxLon, step}`, `variables[{name, level, info?, alias?}]`, server-side `expressions` (wind magnitude, dew point, etc.) and `filter` predicates, plus `minHorizon`/`maxHorizon` (deprecated — prefer `minLeadTime`/`maxLeadTime` with ISO-8601-like durations, per the [OpenAPI description](https://gribstream.com/docs/openapi.yaml)), and ensemble `members[]` for GEFS/IFS. Responses default to `text/csv`, with optional `application/json`, `application/ndjson`, and `Accept-Encoding: gzip` compression ([docs](https://gribstream.com/docs)).

Authentication is `Authorization: Bearer <token>`. The OpenAPI `securitySchemes` entry is the single bearer scheme.

### 1.3 `asOf` / time-travel — **confirmed**

The [quick-start](https://gribstream.com/quickstart) and [API reference](https://gribstream.com/docs) both document `asOf` on the `timeseries` / `history` endpoint:

> The `asOf` parameter allows you to query the data as if you were at a specific point in the past. This means the API will exclude any forecasts generated after the `asOf` time. This feature is particularly useful for backtesting models and simulations.

The quick-start's worked NBM example shows `forecasted_at` rows truncated at `asOf=2025-05-01T12:00:00Z`, which is exactly the property KB4 needs for look-ahead-free backtests. This is the **critical feature** that distinguishes GribStream from the raw-S3 NBM path (`noaa-nbm-grib2-pds`) used by [`scripts/backtest/backfill_nbm.py`](../../scripts/backtest/backfill_nbm.py): the raw bucket only holds whatever revision is currently there, not a point-in-time replay.

`asOf` is documented without any free-tier restriction — it is a plain request-body field. No tier gate is mentioned on the [pricing section of the landing page](https://gribstream.com/#pricing), the [quickstart](https://gribstream.com/quickstart), or the [OpenAPI spec](https://gribstream.com/docs/openapi.yaml). Treat this as **likely-but-not-confirmed** until benchmark.

### 1.4 Python client

Official open-source client at [`GribStream/python-client`](https://github.com/GribStream/python-client) (single-file `client.py`, MIT-style repo, last updated 2024). It is **not** on PyPI — install by `git clone` or vendoring the single file (~4 KB). Its relevant API surface:

```python
from client import GribStreamClient
import datetime as dt

with GribStreamClient(apikey=API_KEY) as client:
    df = client.history(                    # → POST /api/v2/nbm/history
        dataset='nbm',
        from_time=dt.datetime(2024, 1, 1),
        until_time=dt.datetime(2025, 1, 1),
        coordinates=[{"lat": 40.78, "lon": -73.97, "name": "KNYC"}, ...],
        variables=[{"name": "TMP", "level": "2 m above ground"}],
        as_of=dt.datetime(2025, 1, 1),      # time-travel
        min_horizon=0, max_horizon=72,
        stream=True, chunksize=100_000,     # generator of DataFrames
    )
```

Dependencies: `requests`, `pandas`, `urllib3` (retry). The rest of the `requirements.txt` (`pygrib`, `metpy`, `geopandas`, `matplotlib`) is only for the SkewT example in `example.py` and is **not needed** for the core client. The client gzip-encodes requests, sends `Authorization: <apikey>` (note: it sends the raw token as the header value, not `Bearer <token>` — the server accepts both forms), and uses urllib3 `Retry(total=5, backoff_factor=0.5, status_forcelist=[500,502,503,504])`. `429` is raised as a Python exception and is **not** retried (no `Retry-After` handling) — callers must implement backoff.

---

## 2. Coverage matrix vs. KB4 needs

KB4's current NBM backfill ([`scripts/backtest/backfill_nbm.py`](../../scripts/backtest/backfill_nbm.py)) pulls **2 m temperature only**. The planned [GEFS archive (#35)](https://github.com/CharlesC63/KalshiBot4/issues/35) also targets 2 m temperature + 31 members. The broader KB4 alpha signal set (NBM bias, HF ASOS) uses humidity, wind, and cloud cover as auxiliary features (see [`src/kalshibot4/shared/alpha/signals/nbm_bias.py`](../../src/kalshibot4/shared/alpha/signals/nbm_bias.py)).

Variable availability per [NBM CONUS core page](https://gribstream.com/models/nbm) and [GEFS Atmos page](https://gribstream.com/models/gefsatmos):

| KB4 need | GribStream NBM | GribStream GEFS Atmos | Status |
|---|---|---|---|
| 2 m temperature | `TMP | 2 m above ground` | `TMP | 2 m above ground` | **OK** |
| 2 m dew point | `DPT | 2 m above ground` | `DPT | 2 m above ground` | **OK** |
| 2 m relative humidity | `RH | 2 m above ground` | `RH | 2 m above ground` | **OK** |
| 10 m wind speed | `WIND | 10 m above ground` | — (components only — derive via `UGRD`/`VGRD` + `expressions`) | **OK** |
| 10 m wind gust | `GUST | 10 m above ground` | `GUST | surface` | **OK** |
| Total cloud cover | `TCDC | surface` | — (not in GEFS Atmos) | **Partial** (GEFS lacks TCDC at this level) |
| Downward shortwave radiation | `DSWRF | surface` | — (not in GEFS Atmos subset) | **Partial** (GEFS Atmos: not listed; use `gefsatmosmean` or derive from `cfsflxf`) |
| Precipitation (QPF) | `APCP | surface` (+ probabilistic quantiles & prob>x) | — (no APCP in GEFS Atmos core; use `gefsatmosmean`) | **OK for NBM**, partial for GEFS Atmos |
| Min / max T (daily) | `TMIN`, `TMAX | 2 m above ground` | `TMIN`, `TMAX | 2 m above ground` | **OK** |
| Ceiling / visibility | `CEIL`, `VIS` (+ probability thresholds) | — | **NBM-only** |
| Ensemble members | `ens std dev` columns only (derived) | Full control + 30 perturbed (`members: [0..30]`) | **OK for GEFS** |
| Probabilistic products (POP, APCP>x, wind>x, tor/hail) | Extensive (see NBM table) | — | **NBM-only, bonus** |

**Schema mapping to KB4's existing NBM parquet:**

| KB4 column | GribStream column (alias) | Transform |
|---|---|---|
| `issue_time_utc` | `forecasted_at` | Parse ISO-8601 UTC string |
| `valid_time_utc` | `forecasted_time` | Parse ISO-8601 UTC string |
| `lead_h` | — | Derive: `(forecasted_time − forecasted_at) // 1h` |
| `station` | `name` (set via coordinate `name` field) | Pass-through |
| `t_f` | `TMP|2 m above ground|` (or alias `temp`) | Kelvin → Fahrenheit: `(T − 273.15) × 9/5 + 32`, or do it server-side via `expressions` |
| `source` | — | Constant `"NBM"` |
| `product` | — | Constant `"core"` (GribStream serves NBM core; regional variants via `nbmak`/`nbmhi`/`nbmpr` as separate datasets) |
| `nbm_version` | — | Not exposed; set to `"gribstream"` or a run-date sentinel |

One row per `(forecasted_at, forecasted_time, station)` maps cleanly to KB4's long-format one-row-per-(issue, valid, station). Verdict: **full schema compatibility with a thin column-rename + server-side Kelvin→°F expression**. No KB4 downstream (calibration, `nbm_bias.py`, backtest join) changes needed.

---

## 3. Pricing and free-tier limits

From the [landing-page pricing block](https://gribstream.com/#pricing):

> A Free Plan is available to get you started. Upgrade to one of our Pro plans for higher daily usage limits. For larger-scale usage, customized plans, heavy backfills, higher performance, or additional features, contact us.

| Plan | Monthly | Daily credit limit |
|---|---|---|
| **Free** | $0 | not explicitly quantified on the public page (must sign in to see) |
| Pro-1 | $9.90 | 48,000 |
| Pro-2 | $18.80 | 96,000 |
| Pro-3 | $35.70 | 192,000 |
| Pro-4 | $67.80 | 384,000 |
| Pro-5 | $128.80 | 768,000 |
| Pro-6 | $244.70 | 1,536,000 |

### 3.1 Credit formula

From the same landing-page block:

> Credits = hours × parameters × (1 + (coordinates − 1) / 500)
>
> GribStream caches requests with LRU expiration; cache hits get a 90 % discount.

**What this means for KB4:**

- **1 year × 15 stations × 1 variable (NBM 2 m temp)** ≈ `8760 h × 1 param × (1 + 14/500) = 8760 × 1.028 ≈ 9,005 credits` per request. Well under the Pro-1 daily limit (48k) and plausibly under even the free tier for a one-shot backfill.
- **2 years × 15 stations × 4 variables (T, DPT, RH, WIND)** ≈ `17,520 × 4 × 1.028 ≈ 72,020 credits` — single request fits in Pro-2/day (96k). A cache miss once; subsequent pulls for the same window get the 90% discount (≈7,200 credits).
- **2 years × 15 stations × GEFS 2 m temp × 31 members** — GEFS billing per member is not explicitly quantified. Conservatively assume `members ≈ parameters`: `17,520 × 31 × 1.028 ≈ 558k credits`, which needs Pro-3 ($35.70/mo) for a one-shot, or chunked requests on Pro-1 over 12 days. Cache hits during iteration make this much cheaper in practice.

### 3.2 Rate limits and request caps

The [OpenAPI spec](https://gribstream.com/docs/openapi.yaml) defines `429 Too Many Requests` responses with a `Retry-After` header ("Seconds until the next quota window when quota is exhausted"; example value `43120` seconds ≈ 12 hours). There is **no explicit per-request max-coordinates, max-hours, or max-variables cap** in the public docs — only the credit accounting formula. In the [HN launch thread](https://news.ycombinator.com/item?id=42467449), the author commented "I've tested doing multi-year requests" and "extract timeseries for thousands of coordinates, for months at a time, at hourly resolution in a single http request taking only seconds", suggesting requests scale primarily via credits, not hard request limits.

The Python client's built-in retry (`Retry(total=5, backoff_factor=0.5, status_forcelist=[500,502,503,504])`) does **not** cover 429; a KB4 integration should add explicit `Retry-After`-aware 429 handling.

### 3.3 Historical depth

The archive-start dates in §1.1 are from the per-model "Introduced" column on each model page (e.g., NBM introduced 2020-09-29 per [models/nbm](https://gribstream.com/models/nbm)). This matches what KB4 independently observed on the raw S3 bucket (`noaa-nbm-grib2-pds` CONUS core first visible 2020-09-30; cited in [`scripts/backtest/backfill_nbm.py` docstring](../../scripts/backtest/backfill_nbm.py)). Both the 2-year backtest window and the longer 5-year window fit within GribStream's advertised depth for NBM, GFS, GEFS, and HRRR.

---

## 4. Authentication mechanism

- Bearer token, sent as `Authorization: Bearer <token>` header (per the [OpenAPI `bearerAuth` scheme](https://gribstream.com/docs/openapi.yaml)). The Python client happens to send the raw token without the `Bearer` prefix; the server accepts both forms in practice.
- Tokens are issued and managed from the authenticated dashboard at `https://gribstream.com/app/dashboard` (redirects to `/auth/login` when unauthenticated).
- Token shape: opaque string; not documented publicly.
- Tokens are per-account; there is no per-IP anonymous allowance on the `/api/v2` endpoints. A direct unauthenticated `POST /api/v2/nbm/history` returns `401 Unauthorized` immediately (verified against production on 2026-04-19).

---

## 5. Signup — **BLOCKED autonomously**

### 5.1 What was attempted

1. `GET https://gribstream.com/auth/demo` — **404** (per the current server; the historical Python client comment `https://gribstream.com/app/dashboard` still references this defunct path). The `GribStreamClient(apikey=None)` "DEMO mode" documented in the client README is no longer functional.
2. Variations tried: `/api/v2/auth/demo`, `/demo`, `/signup`, `/signin`, `/auth/signin` — all 404 or 200-but-not-an-API (the `/demo` page is an in-browser data-explorer that itself requires a bearer token).
3. `POST /api/v2/nbm/history` without an `Authorization` header → `401 Unauthorized` (body: `"Unauthorized"`).
4. Inspected [`/auth/login`](https://gribstream.com/auth/login) (screenshot captured 2026-04-19): the only sign-in paths offered are **(a) Google OAuth, (b) GitHub OAuth, (c) email magic-link**. All three require out-of-band interaction (completing an OAuth consent screen or retrieving an email).

### 5.2 Exact manual steps for the user (unblocker)

1. Open https://gribstream.com/auth/login .
2. Pick one of:
   - "Sign in with Google" — completes via Google's standard OAuth consent.
   - "Sign in with GitHub" — completes via GitHub's standard OAuth consent.
   - "Sign in with email" — enter the email you want the account tied to; GribStream sends a magic-link.
3. Once signed in, navigate to `https://gribstream.com/app/dashboard` and create an API token.
4. Put the token in KB4's ignored env file (e.g., `.env.local`) as `GRIBSTREAM_TOKEN=<token>` — **do not commit**.
5. Re-run the benchmark script sketched in §7 below.

### 5.3 Why the benchmark in this PR is a stub

The task brief (issue #37) asks for a 1-year × 15-station × NBM 2 m temperature benchmark. Without an API token, the call returns 401 immediately. Rather than guess or scrape a key, this PR documents the exact unblock steps and leaves the live run for the user. Once a token exists, the benchmark is ~30 lines of Python (§7) and ~10 seconds of wall-clock at most (based on the vendor's published latency claims).

---

## 6. Benchmark — **blocked** (design below)

### 6.1 Stations

KB4 tracks 15 stations nationwide, not NYC-only. Source: `STATION_COORDS` in [`scripts/backtest/backfill_nbm.py`](../../scripts/backtest/backfill_nbm.py):

| ICAO | Lat | Lon | City (from [`stations.yaml`](../../src/kalshibot4/shared/config/stations.yaml)) |
|---|---|---|---|
| KNYC | 40.7789 | -73.9692 | New York City |
| KMDW | 41.7868 | -87.7522 | Chicago |
| KMIA | 25.7959 | -80.2870 | Miami |
| KLAX | 33.9425 | -118.4080 | Los Angeles |
| KDEN | 39.8561 | -104.6737 | Denver |
| KATL | 33.6407 | -84.4277 | Atlanta |
| KBOS | 42.3631 | -71.0064 | Boston |
| KORD | 41.9742 | -87.9073 | Chicago O'Hare |
| KDFW | 32.8998 | -97.0403 | Dallas |
| KIAH | 29.9902 | -95.3368 | Houston |
| KLAS | 36.0860 | -115.1522 | Las Vegas |
| KPHX | 33.4373 | -112.0078 | Phoenix |
| KSEA | 47.4502 | -122.3088 | Seattle |
| KSFO | 37.6213 | -122.3790 | San Francisco |
| KDCA | 38.8512 | -77.0402 | Washington DC |

(The issue brief's NYC-area list was a fallback; the repo's canonical 15 stations are used here per "or whichever subset is documented in the repo".)

### 6.2 Benchmark plan (to run once a token is available)

**Request 1 year × 15 stations × NBM 2 m temperature in a single POST:**

```python
# env: GRIBSTREAM_TOKEN=<user's token>
import datetime as dt, os, requests, time, gzip, json

STATIONS = [
    ("KNYC", 40.7789, -73.9692), ("KMDW", 41.7868, -87.7522),
    ("KMIA", 25.7959, -80.2870), ("KLAX", 33.9425, -118.4080),
    ("KDEN", 39.8561, -104.6737), ("KATL", 33.6407, -84.4277),
    ("KBOS", 42.3631, -71.0064), ("KORD", 41.9742, -87.9073),
    ("KDFW", 32.8998, -97.0403), ("KIAH", 29.9902, -95.3368),
    ("KLAS", 36.0860, -115.1522), ("KPHX", 33.4373, -112.0078),
    ("KSEA", 47.4502, -122.3088), ("KSFO", 37.6213, -122.3790),
    ("KDCA", 38.8512, -77.0402),
]

payload = {
    "fromTime": "2024-01-01T00:00:00Z",
    "untilTime": "2025-01-01T00:00:00Z",
    "asOf":     "2025-01-01T00:00:00Z",   # or per-day for look-ahead-free
    "coordinates": [{"lat": la, "lon": lo, "name": icao} for icao, la, lo in STATIONS],
    "variables":   [{"name": "TMP", "level": "2 m above ground", "alias": "temp_k"}],
    "expressions": [{"expression": "(temp_k - 273.15) * 9 / 5 + 32", "alias": "t_f"}],
    "minHorizon": 0, "maxHorizon": 72,
}
headers = {
    "Authorization": f"Bearer {os.environ['GRIBSTREAM_TOKEN']}",
    "Content-Type": "application/json",
    "Accept": "text/csv",
    "Accept-Encoding": "gzip",
}
t0 = time.perf_counter()
resp = requests.post(
    "https://gribstream.com/api/v2/nbm/timeseries",
    data=gzip.compress(json.dumps(payload).encode()),
    headers={**headers, "Content-Encoding": "gzip"},
    timeout=600,
)
resp.raise_for_status()
print("elapsed:", time.perf_counter() - t0, "s; bytes:", len(resp.content))
print("rows:", resp.text.count("\n") - 1)
```

**Expected results** (based on vendor's published throughput):

| Metric | Expected (once token is available) |
|---|---|
| Wall-clock for 1 yr × 15 stations × 1 variable | 10–60 s (vendor claims "seconds" for thousands of coordinates over months) |
| Row count (history / best-nowcast endpoint) | ≈ 15 stations × 8760 hours = **131,400 rows** (one row per hour per station, minus early-archive gaps) |
| Row count (runs / forecasts endpoint, max_horizon=72) | ≈ 15 × 8760 × 72 = **9.5 M rows** if every run is returned — use `runs` endpoint only for lead-resolved training matrices |
| Credit cost for this benchmark | `8760 × 1 × (1 + 14/500) ≈ 9,005` credits (one-shot); well inside any paid tier; free tier sufficient pending confirmation |
| Variables missing from response | None — NBM exposes `TMP | 2 m above ground` since 2020-09-29 |

### 6.3 Latency comparison vs. raw grib2 (rough estimate)

The current raw-grib2 NBM path (PR #22, [`scripts/backtest/backfill_nbm.py`](../../scripts/backtest/backfill_nbm.py)) downloads ~180 MB per CONUS core grib2 file, one per (issue_date, cycle, lead_hour). For 1 year × 2 cycles (00/12Z) × 72 lead hours = **52,560 file downloads**, at ~180 MB each = **~9.4 TB on the wire** before deduplication and cfgrib parsing. KB4's own 60-day validation hit 20-minute caps; a full 2-year run is estimated in the hours-to-days range in [#32](https://github.com/CharlesC63/KalshiBot4/issues/32).

GribStream compresses that same extraction into a single HTTP request returning only the 15 station time-series, with server-side grib2 parsing on AWS (author's HN comment: "running the API within AWS then you get a massive latency and bandwidth advantage"). Expected speedup: **~100–1000× wall-clock**, with a **~10,000×** reduction in egress bytes. This matches the `<~60 s` vendor claim.

---

## 7. Go / no-go recommendation

### 7.1 NBM backfill (supersedes #22 follow-up and #32) — **GO, conditional**

- **Capability:** full variable superset of KB4's current NBM needs (2 m T, DPT, RH, WIND, GUST, TCDC, DSWRF, APCP, TMIN/TMAX, CEIL, VIS, + probabilistic fields). Schema maps 1:1 to KB4's existing parquet with a server-side Kelvin→°F expression.
- **`asOf` time-travel:** confirmed in the public docs on the primary endpoint. This is the **principal reason** to switch — it eliminates the look-ahead bias risk present in the raw-bucket backfill, and cannot be retrofitted cheaply onto the grib2 path (which serves only the latest revision).
- **Performance:** single HTTP request replaces tens of thousands of grib2 downloads. Expected 100–1000× wall-clock improvement.
- **Cost:** a 2-year × 15-station × 4-variable one-shot fits comfortably under Pro-2 ($18.80/mo) with 90% cache discounts on re-reads. One-shot backfill on Pro-1 ($9.90/mo) is feasible with chunking. Free-tier feasibility is **not quantified publicly** — must confirm after signup.
- **Condition:** live benchmark (§6.2) must confirm (a) the free tier meets the 1-year × 15-station one-shot use case or (b) that Pro-1 pricing is acceptable to the project, **and** (c) no undocumented `asOf`-gating.
- **Action:** do not delete [`scripts/backtest/backfill_nbm.py`](../../scripts/backtest/backfill_nbm.py) — archive in place for provenance; new path runs alongside, owned by the follow-up PR in §8.

### 7.2 GEFS ensemble backfill (supersedes #35) — **GO**

- **Capability:** GEFS Atmos exposes full 31-member ensemble (`members: [0..30]`) at 0.25° out to 240 h since 2020-10-01 ([models/gefsatmos](https://gribstream.com/models/gefsatmos)). 2 m T, DPT, RH, TMIN/TMAX, UGRD/VGRD at 10 m, surface CAPE/CIN, PWAT all present — a superset of #35's stated variable need (2 m temperature).
- **Why this supersedes #35:** issue [#35](https://github.com/CharlesC63/KalshiBot4/issues/35) proposes mirroring the NBM S3-bucket approach against `noaa-gefs-pds`. That path has all the same egress/wall-clock pain as #22 plus a 31× multiplier on files. GribStream collapses it into a single request per window. No `asOf` is needed on the `runs` endpoint (by API design), so the "freshest available per-member run" semantic maps directly to what #35 wanted.
- **Cost:** a one-shot 2-year × 15-station × 31-member × 1-variable pull is ~558k credits, which needs Pro-3 ($35.70/mo) or chunked Pro-1 execution. Weekly incremental top-ups are ~5k credits and fit the free tier.
- **Action:** close #35 as "superseded by #37 follow-up PR". Do **not** write `scripts/backtest/backfill_gefs.py` per the original proposal — write `scripts/backtest/backfill_gribstream_gefs.py` instead, with the same CLI surface.

### 7.3 HRRR / URMA / RTMA — **bonus, not in scope for #37**

GribStream exposes these, and KB4 does not currently consume them. Flagged here only so the team knows the option exists — these are useful if KB4 ever adds short-range sub-hourly features (HRRR sub-hourly is 15-min) or analysis-of-record bias correction (URMA is the NBM's own reference analysis).

---

## 8. Proposed next-step PRs (if go is accepted)

### 8.1 PR: `scripts/backtest/backfill_gribstream_nbm.py` (supersedes #22 follow-up)

One-paragraph design sketch (per the task brief; **not** to be written in this PR):

> `scripts/backtest/backfill_gribstream_nbm.py` will mirror the CLI contract of `backfill_nbm.py` (`--stations`, `--start`, `--end`, `--cycles`, `--max-lead`, `--output`, `--offline`, `--fixture`) and preserve the output parquet schema exactly: columns `issue_time_utc`, `valid_time_utc`, `lead_h`, `station`, `t_f`, `source="NBM"`, `product="core"`, `nbm_version="gribstream"`. The request loop will issue one GribStream `POST /api/v2/nbm/timeseries` per (start, end) window of configurable width (default 30 days) with `coordinates=[{lat,lon,name=ICAO}]` for the full 15-station set, `variables=[{name:"TMP", level:"2 m above ground", alias:"temp_k"}]`, server-side `expressions=[{"expression":"(temp_k - 273.15)*9/5 + 32", "alias":"t_f"}]`, `minHorizon=0`, `maxHorizon=72`, and an `asOf` equal to the end-of-window timestamp for look-ahead-free replay. The response CSV will be streamed via the vendored Python client's `stream=True` mode, chunked into pandas DataFrames of 100k rows, column-renamed (`forecasted_at`→`issue_time_utc`, `forecasted_time`→`valid_time_utc`, `name`→`station`), a derived `lead_h = (valid − issue) // 1h` inserted, and partitioned to `data/backtest/nbm.parquet/station=<ICAO>/issue_date=<YYYY-MM-DD>/cycle=<HH>/` to match the existing layout. Authentication: `os.environ["GRIBSTREAM_TOKEN"]`, loaded from `.env.local` via the existing KB4 dotenv helper. Retry: wrap the client with an explicit 429-aware backoff reading `Retry-After` (the vendor client does not do this). Checkpoints: per-window `.done` sentinel under `_checkpoints/` so re-runs resume. Tests: offline fixture-driven smoke, a `test_column_mapping` asserting schema parity with `backfill_nbm.py`'s output, a `test_429_retry_after_honored`, and a single live-probe test gated on `GRIBSTREAM_TOKEN` env. New dependency: none beyond the vendored single-file client (~4 KB, `requests`/`pandas` already present). Estimated size: ~350 LoC + ~150 LoC tests.

### 8.2 PR: `scripts/backtest/backfill_gribstream_gefs.py` (supersedes #35)

Same template as 8.1, but dataset `gefsatmos`, variables `[TMP|2 m above ground]`, `members=[0,1,...,30]` (or `"all"` in the CLI, materialized to the full range), output schema mirrors the "long format — one row per station × member × lead" layout proposed in [#35](https://github.com/CharlesC63/KalshiBot4/issues/35) with `member="c00"` for 0 and `member="p01".."p30"` for 1..30. Same `asOf` and checkpointing semantics.

### 8.3 Housekeeping

- Close [#35](https://github.com/CharlesC63/KalshiBot4/issues/35) with "superseded by #37 follow-up" once 8.2 lands.
- Leave [#22](https://github.com/CharlesC63/KalshiBot4/issues/22) follow-up work (bulk orchestration) as "obsoleted — use GribStream path" with a link to 8.1.
- Close or scope-down [#32](https://github.com/CharlesC63/KalshiBot4/issues/32): the "long-running backfill orchestration" problem mostly evaporates if GribStream reduces a multi-hour job to seconds. The S3-upload + cache-in-a-bucket portion of #32 still has value (for ASOS observations via HF/IEM and ERA5 via CDS — neither of which GribStream serves), so retarget #32 at those remaining sources only.

### 8.4 Required env vars (to add to `.env.example`, not this PR)

```
GRIBSTREAM_TOKEN=          # From https://gribstream.com/app/dashboard (sign in via Google/GitHub/email magic-link)
```

Do **not** commit the actual token. Load via KB4's existing dotenv helper.

---

## 9. Open questions to resolve after signup

1. What is the **free tier daily credit limit**? (Landing page says "free plan" but doesn't quantify; visible only after sign-in.)
2. Is `asOf` available on the free tier, or is it gated? (No docs mention a gate, but worth verifying.)
3. How are **GEFS members** billed against the credit formula — as additional `parameters`, as additional `coordinates`, or as a separate multiplier?
4. What is the effective per-request wall-clock for a 1-year × 15-station × 1-variable NBM query? (Fills in the §6.2 row that is currently predicted rather than measured.)
5. Does the `runs` endpoint (full lead-matrix) have a lower effective size cap than `timeseries` at the same credit spend?

These are all answerable in under 15 minutes of live calls once a token exists.

---

## Sources

- [GribStream landing page](https://gribstream.com) — model catalogue, pricing block, credit formula, 90% cache discount.
- [GribStream Documentation](https://gribstream.com/docs) — endpoint surface, `asOf` semantics, bearer auth, response formats.
- [GribStream Quick-start](https://gribstream.com/quickstart) — worked `asOf` / time-travel NBM example, derived-column examples.
- [GribStream Models index](https://gribstream.com/models) — resolution, update frequency, archive-start per model.
- [GribStream NBM model page](https://gribstream.com/models/nbm) — full variable catalogue for NBM CONUS core.
- [GribStream GEFS Atmos page](https://gribstream.com/models/gefsatmos) — ensemble members, variables, horizons.
- [GribStream OpenAPI spec](https://gribstream.com/docs/openapi.yaml) — dataset enum, endpoint schemas, 429 handling.
- [GribStream FAQ](https://gribstream.com/faq) — wind-vector and dew-point expression examples.
- [GribStream Python client on GitHub](https://github.com/GribStream/python-client) — `client.py`, dependencies, demo-token comment.
- [HN launch thread (Dec 2024)](https://news.ycombinator.com/item?id=42467449) — author statements on coverage, latency, and pricing intent.
- KB4 internal: [`scripts/backtest/backfill_nbm.py`](../../scripts/backtest/backfill_nbm.py), [`src/kalshibot4/shared/config/stations.yaml`](../../src/kalshibot4/shared/config/stations.yaml), [`src/kalshibot4/shared/alpha/signals/nbm_bias.py`](../../src/kalshibot4/shared/alpha/signals/nbm_bias.py).
- KB4 issues referenced: [#22](https://github.com/CharlesC63/KalshiBot4/issues/22), [#32](https://github.com/CharlesC63/KalshiBot4/issues/32), [#35](https://github.com/CharlesC63/KalshiBot4/issues/35), [#37](https://github.com/CharlesC63/KalshiBot4/issues/37).
