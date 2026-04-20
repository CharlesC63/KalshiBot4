# Open-Meteo Pro API Catalog for KB4

_Last updated: 2026-04-19 (issue #38)_

## 0. Purpose

KB4 currently consumes only two Open-Meteo endpoints:

- `GET /v1/ensemble` — used by [`src/kalshibot4/shared/ingestion/ensemble.py`](../../src/kalshibot4/shared/ingestion/ensemble.py) (PR #34 — GFS / ECMWF IFS / AIFS, with client-side member reduction).
- `GET /v1/forecast` — used by the HRRR / NBM branches in the same module and by [`scripts/backtest/backfill_ensembles.py`](../../scripts/backtest/backfill_ensembles.py).

We have a **Pro (API Professional)** subscription (key `gD6vnQfpcWz2vLcL`, see infra secrets). This catalog lists every Open-Meteo endpoint that the Pro subscription unlocks, the full variable menu for each, and — most importantly — which of those endpoints / variables are likely useful for KB4 Stage 1/2/3 given its task (daily-high-temperature prediction at NYC-area stations for Kalshi weather markets).

**All claims below are backed by links to the Open-Meteo documentation pages they came from.**

---

## 1. Pro-tier rate limits and authentication

### 1.1 Subscription tier comparison

| Feature | Free / Open-Access | API Standard | **API Professional (ours)** | API Enterprise |
|---|---|---|---|---|
| Commercial use | ❌ | ✅ | ✅ | ✅ |
| Per-minute limit | 600 calls/min | Unlimited | **Unlimited** | Unlimited |
| Per-hour limit | 5,000 calls/hour | Unlimited | **Unlimited** | Unlimited |
| Per-day limit | 10,000 calls/day | Unlimited | **Unlimited** | Unlimited |
| Monthly cap | 300,000 calls/month | 1M calls/month | **5M calls/month** | >50M calls/month |
| Air Quality / Elevation / Flood / Geocoding / Marine | ✅ | ✅ | ✅ | ✅ |
| **Satellite Radiation / Climate / Seasonal / Ensemble / Historical / Historical Forecast / Previous Runs** | ✅ (free fair-use) | ❌ **(not available on Standard!)** | **✅** | ✅ |
| Reserved servers | ❌ | ✅ | ✅ | ✅ |

Source: [Open-Meteo pricing page](https://open-meteo.com/en/pricing).

Implication: the Pro plan (our plan) is strictly required for Ensemble, Historical Weather (ERA5), **Historical Forecast** (archived model runs), Previous Runs, Seasonal, Climate, and Satellite Radiation. Standard does _not_ include these. That makes the Pro subscription essential for KB4.

### 1.2 Call accounting

> "One API call = one HTTP request; multiple calls if >10 weather variables or >2 weeks of data (fractional counts, e.g. 2 weeks + 15 variables = 1.5 calls; 4 weeks = 3.0 calls)."
> — [Open-Meteo pricing page](https://open-meteo.com/en/pricing)

At a 5 M calls/month cap, at 4 stations × 1 call/hour × 24 h × 31 d ≈ 3,000 live-forecast calls/month for KB4 — under 0.1% of the budget. Historical backfills are the main consumer: 1 yr × hourly × 20 variables × 4 stations ≈ ~50 call-equivalents per station (one `/v1/archive` request covers the whole range in a single HTTP call, subject to the "every 2 weeks of data = 1 extra call" rule).

### 1.3 Authentication (query param, not header)

Open-Meteo uses a **query-string `apikey=`** parameter only; there is no documented header-based auth. Pro keys also require a different host prefix.

> "Only required to commercial use to access reserved API resources for customers. The server URL requires the prefix `customer-`. See pricing for more information."
> — [Forecast API docs](https://open-meteo.com/en/docs) (parameter table)

### 1.4 ⚠️ Pro host is **per-API**, not a single `customer-api` super-host

This is the single most important integration gotcha, and it is **not** obvious from the docs. A live probe on 2026-04-19 showed:

| Endpoint | Works on `customer-api.open-meteo.com`? | Correct Pro host |
|---|---|---|
| `/v1/forecast` | ✅ 200 | `customer-api.open-meteo.com` |
| `/v1/ensemble` | ❌ 404 | `customer-ensemble-api.open-meteo.com` |
| `/v1/archive` (ERA5) | ❌ 404 | `customer-archive-api.open-meteo.com` |
| `/v1/forecast` on historical-forecast archive | n/a | `customer-historical-forecast-api.open-meteo.com` |
| `/v1/air-quality` | ❌ 404 | `customer-air-quality-api.open-meteo.com` |
| `/v1/marine` | ❌ 404 | `customer-marine-api.open-meteo.com` |
| `/v1/flood` | ❌ 404 | `customer-flood-api.open-meteo.com` |
| `/v1/climate` | ❌ 404 | `customer-climate-api.open-meteo.com` |
| `/v1/archive` (satellite) | ❌ 404 | `customer-satellite-api.open-meteo.com` |
| `/v1/elevation`, `/v1/search` (geocoding) | ✅ 200 | `customer-api.open-meteo.com` (geocoding also on `geocoding-api.open-meteo.com`) |

In other words, each non-forecast API has its own `customer-<api>-api.open-meteo.com` subdomain. The free-tier mapping mirrors this (e.g. free ensemble is `ensemble-api.open-meteo.com`, see [ensemble API docs](https://open-meteo.com/en/docs/ensemble-api)). Our current ensemble code already uses the free `ensemble-api.open-meteo.com` host; when we add other Pro endpoints we **must** route each one to its matching `customer-<api>-api` host, not a single shared host.

### 1.5 Rate-limit response headers

A probe (`curl -I`) on 2026-04-19 against `customer-api.open-meteo.com/v1/forecast` returned only `Date`, `Content-Type`, `Connection: keep-alive` — **no `X-RateLimit-*` headers**. The [pricing page](https://open-meteo.com/en/pricing) states that on Pro all minutely/hourly/daily limits are "Unlimited" and only the 5M monthly cap applies, with email notifications at 80 / 90 / 100 %. So there is nothing to read programmatically; we should just rely on our own counters and alert on HTTP 429s if they ever appear.

### 1.6 Client-side ensemble member reduction (PR #34 pattern)

Open-Meteo's ensemble endpoint returns one column per member per variable (`temperature_2m_member01`, `temperature_2m_member02`, …). PR #34 introduced a **client-side** reduction: we fetch the full per-member series once and compute daily max/min (the KB4 target) per member in Python, then summarise across members. The same pattern is required wherever Open-Meteo exposes member columns — notably:

- `/v1/ensemble` (31 / 51 members) — [ensemble API](https://open-meteo.com/en/docs/ensemble-api).
- `/v1/flood` with `ensemble=true` (GloFAS, 25–51 members per docs) — [flood API](https://open-meteo.com/en/docs/flood-api).
- Seasonal API (SEAS5 / EC46, 51 / 100 members) — [seasonal forecast API](https://open-meteo.com/en/docs/seasonal-forecast-api).

Any new endpoint that exposes `_memberNN` columns should reuse the reducer in [`scripts/backtest/backfill_ensembles.py::reduce_members_to_daily`](../../scripts/backtest/backfill_ensembles.py) rather than calling server-side aggregators (Open-Meteo does _not_ offer per-member server-side daily aggregates).

---

## 2. Endpoint inventory

Each subsection covers: URL path (free + Pro host), purpose, variable menu, time resolution, history depth, forecast depth, Pro-specific notes. Every section links to the authoritative docs page.

### 2.1 Weather Forecast API — `/v1/forecast`

- **Free host**: `https://api.open-meteo.com/v1/forecast`
- **Pro host**: `https://customer-api.open-meteo.com/v1/forecast` (live-probed OK)
- **Purpose**: deterministic multi-model weather forecast for a point (best-match blending or a specific model via `models=`).
- **Docs**: [Weather Forecast API](https://open-meteo.com/en/docs).

Models available (via `models=` param, default `auto` / best match):

| Model | Provider | Region | Resolution | Forecast length | Update |
|---|---|---|---|---|---|
| ICON / ICON-EU / ICON-D2 | DWD | Global / Europe / Central Europe | 2 – 11 km | 7.5 d | 3 h |
| GFS / HRRR | NOAA | Global / US CONUS | 3 – 25 km | 16 d | 1 h |
| ARPEGE / AROME | Météo-France | Global / France | 1 – 25 km | 4 d | 1 h |
| IFS / AIFS | ECMWF | Global | 9 – 25 km | 15 d | 6 h |
| UKMO Global / UKV | UK Met Office | Global / UK | 2 – 10 km | 7 d | 1 h |
| GEM | MSC (Canada) | Global | 2.5 km | 10 d | 6 h |
| ACCESS-G | BOM (Australia) | Global | 15 km | 10 d | 6 h |
| NBM | NOAA (implicit via auto) | US CONUS | 3 km | 10 d | 1 h |

— [Weather Forecast API "Weather models" table](https://open-meteo.com/en/docs).

Hourly variables (full list): `temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `apparent_temperature`, `pressure_msl`, `surface_pressure`, `cloud_cover`, `cloud_cover_low`, `cloud_cover_mid`, `cloud_cover_high`, `wind_speed_{10,80,120,180}m`, `wind_direction_{10,80,120,180}m`, `wind_gusts_10m`, `shortwave_radiation`, `direct_radiation`, `direct_normal_irradiance`, `diffuse_radiation`, `global_tilted_irradiance`, `vapour_pressure_deficit`, `cape`, `evapotranspiration`, `et0_fao_evapotranspiration`, `precipitation`, `snowfall`, `precipitation_probability`, `rain`, `showers`, `weather_code`, `snow_depth`, `freezing_level_height`, `visibility`, `soil_temperature_{0,6,18,54}cm`, `soil_moisture_{0-1,1-3,3-9,9-27,27-81}cm`, `is_day` — [hourly variable table](https://open-meteo.com/en/docs).

Pressure-level variables (for every level in `{1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30} hPa`): `temperature_NhPa`, `relative_humidity_NhPa`, `dew_point_NhPa`, `cloud_cover_NhPa`, `wind_speed_NhPa`, `wind_direction_NhPa`, `geopotential_height_NhPa` — [pressure-level variable table](https://open-meteo.com/en/docs). **This is where we get `temperature_850hPa` and `temperature_1000hPa` for microclimate free-air proxies.**

15-minutely variables: available only for HRRR, ICON-D2, and AROME. Includes `temperature_2m`, `shortwave_radiation`, `direct_radiation`, `wind_speed_10m`, `precipitation`, etc. — [15-minutely table](https://open-meteo.com/en/docs).

Daily variables include: `temperature_2m_{max,mean,min}`, `apparent_temperature_{max,min}`, `sunrise`, `sunset`, `daylight_duration`, `sunshine_duration`, `precipitation_sum`, `wind_speed_10m_max`, `wind_direction_10m_dominant`, `shortwave_radiation_sum`, `uv_index_max` — [daily variable table](https://open-meteo.com/en/docs).

Time controls:

- `forecast_days`: integer 0–16, default 7 — [parameter table](https://open-meteo.com/en/docs).
- `past_days`: integer 0–92, default 0 — [parameter table](https://open-meteo.com/en/docs).
- Alternative: `start_date` / `end_date` (YYYY-MM-DD). **Mutually exclusive with `past_days`** — verified via live probe (HTTP 400 with that explicit error message).

Pro differences: same API shape, different host prefix, no per-minute/hour/day rate limits (see § 1.1).

---

### 2.2 Ensemble API — `/v1/ensemble` (already used by KB4)

- **Free host**: `https://ensemble-api.open-meteo.com/v1/ensemble` (what our code currently uses).
- **Pro host**: `https://customer-ensemble-api.open-meteo.com/v1/ensemble` (live-probed OK).
- **Docs**: [Ensemble API](https://open-meteo.com/en/docs/ensemble-api).

Ensemble models and member counts (selected via `models=`):

| Model | Members | Forecast length | Resolution |
|---|---|---|---|
| `icon_d2_eps` | 20 | 2 d | 2 km |
| `icon_eu_eps` | 40 | 5 d | 13 km |
| `icon_eps` | 40 | 7.5 d | 26 km |
| `gfs_seamless` (a.k.a. GFS 0.25°) | 31 | 10 d | 25 km |
| `gfs05` (GFS 0.5°) | 31 | 35 d | 50 km |
| `gfs025_graphcast_seamless` / `aigfs` | 31 | 16 d | 25 km |
| `ecmwf_ifs025` | 51 | 15 d | 25 km |
| `ecmwf_aifs025` | 51 | 15 d | 25 km |
| `gem_global` | 21 | 16 d (39 d Mon/Thu) | 25 km |
| `bom_access_global_ensemble` | 18 | 10 d | 40 km |
| `ukmo_global_ensemble_20km` | 18 | 8 d | 20 km |

— [Ensemble API model table](https://open-meteo.com/en/docs/ensemble-api).

Variables: most Forecast-API variables **plus** `pressure_msl`, `surface_pressure`, `cape`, `soil_temperature_0-10/10-40/40-100/100-200cm`, `soil_moisture_*` (note the _ensemble_ soil levels differ from the forecast-API levels — check by variable before assuming symmetry) — [Ensemble hourly variables table](https://open-meteo.com/en/docs/ensemble-api).

Time controls: `forecast_days` 0–35 (default 7); `past_days` integer (no upper bound stated in docs; empirically works to at least 92) — [Ensemble API parameters](https://open-meteo.com/en/docs/ensemble-api).

Per-member schema: response contains `<var>_member01` … `<var>_memberNN`. KB4 already applies the PR-#34 client-side reduction (see [`backfill_ensembles.py`](../../scripts/backtest/backfill_ensembles.py)) — reuse that pattern, do not try to use daily aggregators on ensemble output (they aggregate across time, not across members).

---

### 2.3 Historical Weather API — `/v1/archive` (ERA5 / ERA5-Land / CERRA)

- **Free host**: `https://archive-api.open-meteo.com/v1/archive`.
- **Pro host**: `https://customer-archive-api.open-meteo.com/v1/archive` (live-probed OK).
- **Docs**: [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).

Datasets available (via `models=`):

| Dataset | Region | Resolution | Depth | Latency |
|---|---|---|---|---|
| ERA5 | Global | 0.25° (~25 km) | **1940 → present** | daily, 5-day delay |
| ERA5-Land | Global (land) | 0.1° (~11 km) | 1950 → present | daily, 5-day delay |
| ERA5-Ensemble | Global | 0.5° | 1940 → present | daily, 5-day delay |
| CERRA | Europe | 5 km | 1985 → Jun 2021 | frozen |
| ECMWF IFS 9 km | Global | 9 km | 2017 → present | 6 h, no delay |
| IFS Assimilation Long-Window | Global | 9 km | 2024 → present | daily, 2-day delay |

— [Historical Weather API dataset table](https://open-meteo.com/en/docs/historical-weather-api).

**Answer to the question in the brief**: yes — `/v1/archive` is a ready-made **ERA5 point extraction** service. It accepts `latitude`, `longitude`, `start_date`, `end_date`, and an `hourly=` variable list, and returns the nearest-grid-cell ERA5 series with optional 90 m DEM downscaling. It does **not** require a CDS account, CDO, GRIB parsing, or NetCDF post-processing. This is a materially cleaner pipeline than raw CDS downloads for issue #23 — at the cost of being pre-snapped to Open-Meteo's grid-point selection rules (they pick the nearest "land" or "nearest" cell and apply elevation correction — see the [docs intro](https://open-meteo.com/en/docs/historical-weather-api)). For a small fixed set of NYC stations this is almost certainly the right trade.

**⚠️ Caveat**: `/v1/archive` does **not** expose pressure-level variables (no `temperature_850hPa` / `temperature_1000hPa` in the variable table). For historical pressure-level data, use the Historical Forecast API (§ 2.4) instead.

Hourly variables: `temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `apparent_temperature`, `pressure_msl`, `surface_pressure`, `precipitation`, `rain`, `snowfall`, `cloud_cover_{,low,mid,high}`, `shortwave_radiation`, `direct_radiation`, `direct_normal_irradiance`, `diffuse_radiation`, `global_tilted_irradiance`, `sunshine_duration`, `wind_speed_{10,100}m`, `wind_direction_{10,100}m`, `wind_gusts_10m`, `et0_fao_evapotranspiration`, `weather_code`, `snow_depth`, `vapour_pressure_deficit`, `soil_temperature_{0-7,7-28,28-100,100-255}cm`, `soil_moisture_*` — [Historical hourly variable table](https://open-meteo.com/en/docs/historical-weather-api).

Daily variables (aggregated server-side): `temperature_2m_{max,min}`, `apparent_temperature_{max,min}`, `precipitation_sum`, `shortwave_radiation_sum`, `wind_speed_10m_max`, `wind_direction_10m_dominant` etc. — [Historical daily variable table](https://open-meteo.com/en/docs/historical-weather-api).

No `past_days` for `/v1/archive` — you supply `start_date`/`end_date` directly.

---

### 2.4 Historical Forecast API (**archive of actual model runs, not ERA5**)

- **Host (not discoverable via `customer-api`)**: `https://customer-historical-forecast-api.open-meteo.com/v1/forecast` (live-probed OK; free counterpart is `historical-forecast-api.open-meteo.com`).
- **Docs**: [Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api).
- **Purpose**: "Constructed by continuously assembling weather forecasts, concatenating the first hours of each model update. Initialised with actual measurements … closely mirrors local measurements" — [docs intro](https://open-meteo.com/en/docs/historical-forecast-api). In other words, this is an archive of the **deterministic model analyses** (ICON / GFS / HRRR / IFS / …), not a reanalysis like ERA5.

| Sub-model | Available since (depth) |
|---|---|
| GFS 0.11° | 2021-03-23 |
| GFS Pressure Variables 0.25° (includes 850/1000 hPa) | 2021-03-23 |
| HRRR 3 km | 2018-01-01 |
| ECMWF IFS HRES 9 km | 2017-01-01 |
| ICON / ICON-EU / ICON-D2 | 2022-11-24 |
| ECMWF IFS 0.25° | 2024-02-03 |
| NBM 3 km CONUS | 2024-10-08 |
| Many more — see [model table](https://open-meteo.com/en/docs/historical-forecast-api). |

**Critical result** (live-probed 2026-04-19): this endpoint returns both `temperature_2m` **and** pressure-level variables (`temperature_850hPa`, `temperature_1000hPa`) at NYC for 2024-10-01 in a single call, from the GFS-pressure archive. This is the ONLY Open-Meteo endpoint that exposes historical pressure-level data at hourly resolution.

Hourly variables: same superset as the Forecast API (see [docs](https://open-meteo.com/en/docs/historical-forecast-api) — "API is identical to the Forecast API").

**Trade-off vs. `/v1/archive`**: Historical Forecast gives higher resolution (down to 2–3 km for HRRR / AROME) and includes pressure levels, but only goes back 2–5 years and its apparent accuracy drifts because the underlying models evolved. ERA5 (`/v1/archive`) goes back to 1940 and is time-consistent but at 25 km resolution and without pressure-level exposure. For KB4's **1-year training window** (issue #36) Historical Forecast is the better fit; for multi-year climatology / trend analysis ERA5 is better.

---

### 2.5 Previous Model Runs API — "time-machine" of recent forecasts

- **Host**: uses `/v1/forecast` on `customer-api.open-meteo.com` with `&models=…&temperature_2m_previous_day1` etc. (live-probed OK; returns a 200 with both `_previous_day1` and `_previous_day2` columns).
- **Docs**: [Previous Model Runs API](https://open-meteo.com/en/docs/previous-runs-api).
- **Purpose**: answer "what did yesterday's forecast predict for today?" — past runs of the _same_ model for run-to-run performance comparison and ML residual correction.

History depth: GFS 2m temperature from April 2021; JMA GSM/MSM from 2018; most other models from Jan 2024 — [Previous Runs docs](https://open-meteo.com/en/docs/previous-runs-api).

Variables: `temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `apparent_temperature`, `precipitation`, `rain`, `showers`, `snowfall`, `weather_code`, `pressure_msl`, `surface_pressure`, `cloud_cover`, `wind_speed_10m`, `wind_direction_10m` (each also available with suffix `_previous_day{1..16}`) — [Previous Runs docs](https://open-meteo.com/en/docs/previous-runs-api).

Previous-run depth: up to 16 days of back-runs on global models; 2–5 days on short-range local models — [Previous Runs docs](https://open-meteo.com/en/docs/previous-runs-api).

---

### 2.6 Air Quality API — `/v1/air-quality`

- **Pro host**: `https://customer-air-quality-api.open-meteo.com/v1/air-quality` (live-probed OK).
- **Docs**: [Air Quality API](https://open-meteo.com/en/docs/air-quality-api).
- Variables: `pm10`, `pm2_5`, `ozone`, `nitrogen_dioxide`, `dust`, `aerosol_optical_depth`, `uv_index`, `uv_index_clear_sky`, plus pollen (`alder_pollen`, `birch_pollen`, `grass_pollen`, `mugwort_pollen`, `olive_pollen`, `ragweed_pollen` — Europe-only via CAMS European forecast). Global variables are served by CAMS Global Atmospheric Composition (45 km, 3-hourly). — [Air Quality variable table](https://open-meteo.com/en/docs/air-quality-api).
- Time controls: `forecast_days` 0–7 (default 5); `past_days` 0–92 — [Air Quality parameters](https://open-meteo.com/en/docs/air-quality-api).
- History depth: CAMS European reanalysis from 2013; CAMS global from Aug 2022.

### 2.7 Marine Weather API — `/v1/marine`

- **Pro host**: `https://customer-marine-api.open-meteo.com/v1/marine` (live-probed OK).
- **Docs**: [Marine Weather API](https://open-meteo.com/en/docs/marine-weather-api).
- Variables: `wave_height`, `wind_wave_height`, `swell_wave_height` (+ secondary/tertiary), `wave_direction` / `wave_period` (and wind/swell variants), `ocean_current_velocity`, `ocean_current_direction`, `sea_surface_temperature`, `sea_level_height_msl`, `invert_barometer_height` — [Marine variable table](https://open-meteo.com/en/docs/marine-weather-api).
- Time controls: `forecast_days` 0–8 (default 5); `past_days` 0–92.

### 2.8 Global Flood API — `/v1/flood`

- **Pro host**: `https://customer-flood-api.open-meteo.com/v1/flood` (live-probed OK).
- **Docs**: [Flood API](https://open-meteo.com/en/docs/flood-api).
- Variables: `river_discharge`, `river_discharge_{mean,median,max,min,p25,p75}` (ensemble summaries, forecasts only) — [Flood variable table](https://open-meteo.com/en/docs/flood-api).
- Models: GloFAS v4 / v3 reanalysis (1984 → Jul 2022) + forecast (30 d) + seasonal (7 months).
- `forecast_days` 0–210 (default 92). `ensemble=true` returns per-member series (same PR-#34 pattern applies). — [Flood API parameters](https://open-meteo.com/en/docs/flood-api).

### 2.9 Climate Change API — `/v1/climate`

- **Pro host**: `https://customer-climate-api.open-meteo.com/v1/climate` (live-probed OK).
- **Docs**: [Climate API](https://open-meteo.com/en/docs/climate-api).
- Seven downscaled CMIP6 HighResMIP models (CMCC-CM2-VHR4, FGOALS-f3-H, HiRAM-SIT-HR, MRI-AGCM3-2-S, EC-Earth3P-HR, MPI-ESM1-2-XR, NICAM16-8S), 10 km statistical downscaling — [Climate API model list](https://open-meteo.com/en/docs/climate-api).
- Daily variables: `temperature_2m_{max,min,mean}`, `relative_humidity_2m_{max,min,mean}`, `cloud_cover_mean`, `precipitation_sum`, `rain_sum`, `snowfall_sum`, `wind_speed_10m_{mean,max}`, `pressure_msl_mean`, `shortwave_radiation_sum`, `soil_moisture_0_to_10cm_mean` (only MRI-AGCM3-2-S & EC-Earth3P-HR) — [Climate variable table](https://open-meteo.com/en/docs/climate-api).
- Range: 1950-01-01 → 2050-01-01 — [Climate API docs](https://open-meteo.com/en/docs/climate-api).

### 2.10 Seasonal / Sub-seasonal Forecast API (SEAS5 + EC46)

- **Pro host**: `https://customer-seasonal-api.open-meteo.com/v1/seasonal` (live-probed, 200).
- **Docs**: [Seasonal Forecast API](https://open-meteo.com/en/docs/seasonal-forecast-api).
- Models: ECMWF SEAS5 (51 members, 7 months, monthly updates) + ECMWF EC46 (51/100 members, 46 days, daily at 20:30 Z) — [Seasonal docs](https://open-meteo.com/en/docs/seasonal-forecast-api).
- Variables: 2 m temperature (daily, weekly, monthly means; daily max/min on EC46 only), precipitation, snowfall, cloud cover, pressure, SST, wind, soil temperature/moisture, shortwave radiation, **anomaly / Extreme Forecast Index / Shift-of-Tails** — [Seasonal variable list](https://open-meteo.com/en/docs/seasonal-forecast-api).
- Per-member columns are returned only for the current month; older per-member data is expired — [Seasonal docs](https://open-meteo.com/en/docs/seasonal-forecast-api).

### 2.11 Satellite Radiation API — `/v1/archive`

- **Pro host**: `https://customer-satellite-api.open-meteo.com/v1/archive` (live-probed OK).
- **Docs**: [Satellite Radiation API](https://open-meteo.com/en/docs/satellite-radiation-api).
- Variables: `shortwave_radiation`, `direct_radiation`, `direct_normal_irradiance`, `diffuse_radiation`, `global_tilted_irradiance`, `shortwave_radiation_clear_sky`, `terrestrial_radiation` + `_instant` variants — [Satellite variable table](https://open-meteo.com/en/docs/satellite-radiation-api).
- Archives: EUMETSAT CM SAF SARAH-3 (1983 → present, 5 km, 30 min, 2-day delay) for Europe/Africa/South America; Himawari-9 for Asia/Australia (since 2015). **NASA GOES-East/GOES-West for North America: "not yet available" on Open-Meteo** as of this writing — [Satellite dataset table](https://open-meteo.com/en/docs/satellite-radiation-api). That means for NYC the satellite endpoint currently returns computed clear-sky / terrestrial radiation derived from solar geometry, _not_ satellite-observed cloud-modulated SW down. This is a known gap.

### 2.12 Elevation API — `/v1/elevation`

- **Host**: `https://customer-api.open-meteo.com/v1/elevation` (live-probed OK; 32 m for 40.7128, −74.0060, which is NYC's near-sea-level elevation — sanity-checked).
- **Docs**: [Elevation API](https://open-meteo.com/en/docs/elevation-api).
- Input: `latitude` / `longitude` (up to 100 coords at once, comma-separated). Response: `{"elevation": [38.0, ...]}`.
- Data: Copernicus DEM 2021 GLO-90, 90 m resolution — [Elevation docs](https://open-meteo.com/en/docs/elevation-api).

### 2.13 Geocoding API — `/v1/search`

- **Host**: `https://geocoding-api.open-meteo.com/v1/search` (free host works without apikey; Pro apikey supported for reserved resources).
- **Docs**: [Geocoding API](https://open-meteo.com/en/docs/geocoding-api).
- Input: `name` (location name or postal code, fuzzy ≥3 chars), `count` (≤100), `language`, `countryCode` (ISO-3166 alpha-2), `format=json|protobuf`.
- Response includes `latitude`, `longitude`, `elevation`, `timezone`, `feature_code`, `country_code`, admin hierarchy, `population`, `postcodes`. Also `/v1/get?id=…` for ID → record lookup — [Geocoding docs](https://open-meteo.com/en/docs/geocoding-api).

---

## 3. KB4 relevance assessment

KB4's training target is **daily maximum 2 m temperature** at NYC-area stations (KNYC, KLGA, KJFK, KEWR) for Kalshi high-temperature markets. Features of interest are enumerated in the task brief.

| Endpoint | KB4 use? | Stage | Rationale |
|---|---|---|---|
| `/v1/forecast` | **Already in use** | 1/2/3 | Deterministic HRRR + NBM + best-match. Provides 2 m T, pressure levels (incl. `temperature_850hPa`, `temperature_1000hPa`), cloud cover, radiation, wind — full feature menu for inference. |
| `/v1/ensemble` | **Already in use (PR #34)** | 1/2/3 | Grand ensemble (GFS / IFS / AIFS / AIGFS) for probability distribution over daily max. |
| **`/v1/archive` (ERA5)** | **YES — replaces issue #23 CDS pipeline** | 1 (training) | 1-year (or longer) ERA5 point extraction with elevation correction, no CDS account needed. Exposes 2 m T, dew point, RH, pressure, cloud cover, wind, solar radiation. **Does not expose pressure levels**, so 850/1000 hPa have to come from Historical Forecast instead. |
| **Historical Forecast API** | **YES — primary training source for pressure levels** | 1 (training) | Archived GFS / HRRR / IFS analyses 2021 → present. Hourly pressure-level temperatures (including `temperature_1000hPa`, `temperature_850hPa` from the GFS 0.25° pressure archive) available via live probe. Best source for the 1-year training window. |
| **Previous Model Runs** | **YES — residual-correction feature** | 2/3 | Lets KB4 learn systematic forecast bias by day-offset ("what did yesterday's model say about today?"). Strong signal for the final calibration stage. |
| Air Quality | Marginal | 3 (maybe) | AOD + ozone + pollen could correlate with hazy-hot NYC days, but global CAMS is 45 km / 3-hourly — low resolution. Low priority. |
| Marine | Marginal | 3 (maybe) | **Sea-surface temperature (SST) near NY Harbor is a genuine driver of sea-breeze frontal passage at LGA / JFK on June-August days.** Worth a Stage 3 experiment for LGA + JFK specifically. |
| Flood | No | — | Not relevant to temperature markets. |
| Climate | No | — | 10 km downscaled CMIP6 projections are too coarse in time for daily-market work; useful only for very long-term climatology. |
| Seasonal (SEAS5 / EC46) | Possibly | 3 | 46-day forecasts with anomalies + Extreme Forecast Index could be a macro-regime feature for far-dated Kalshi weekly contracts, but probably not for next-day high-temp markets. |
| Satellite Radiation | **Not yet for NYC** | — | **NASA GOES-East is not integrated in Open-Meteo.** Issue #21 uses direct NOAA GOES ingestion anyway; Open-Meteo won't give us satellite-observed SW down for KNYC. Revisit if Open-Meteo publishes GOES-East. |
| Elevation | YES (reference) | 1 | One-shot station-elevation resolution for `kalshibot4_stations.yaml`-style configs. 90 m DEM is finer than most station records. |
| Geocoding | YES (reference) | 1 | Resolve airport ICAO/station names to lat/lon if ever needed dynamically (probably not — our stations are static). |

---

## 4. Recommended Phase-2 additions (ranked)

### Top 5 (high impact, low engineering cost)

1. **Historical Forecast API — pressure-level training window (`customer-historical-forecast-api.open-meteo.com/v1/forecast`)**
   - Variables: `temperature_2m`, `temperature_850hPa`, `temperature_1000hPa`, `cloud_cover`, `cloud_cover_low`, `shortwave_radiation`, `wind_{speed,direction}_10m`, `dew_point_2m`, `pressure_msl` — pulled at hourly resolution.
   - Use: 1-year training window (issue #36).
   - Rationale: Only Open-Meteo endpoint that exposes `temperature_850hPa` / `temperature_1000hPa` historically — directly supplies the "free-air proxy for microclimate adjustments" feature called out in the brief. Hourly resolution means we can extract the 18–22 Z maximum window cleanly.

2. **`/v1/archive` ERA5 as the ground-truth 2 m temperature backfill (replaces issue #23 raw CDS)**
   - Variables: `temperature_2m`, `dew_point_2m`, `relative_humidity_2m`, `shortwave_radiation`, `cloud_cover_{,low,mid,high}`, `wind_{speed,direction}_{10,100}m`, `pressure_msl`, `surface_pressure`.
   - Use: 1-year training + longer climatology.
   - Rationale: Pre-processed point extractions eliminate the entire GRIB / CDS / CDO pipeline. **Closes or de-scopes most of issue #23.** Limitation: no pressure levels — Historical Forecast covers that gap.

3. **Previous Model Runs — `temperature_2m_previous_day{1,2,3}` as a residual-correction feature**
   - Variables: `temperature_2m_previous_day{1..7}` for GFS, IFS, HRRR.
   - Use: inference-time feature.
   - Rationale: Lets KB4 learn each model's persistence bias at a per-station level. Directly answers "did this model underpredict my target yesterday?" — high-value signal for the final Kalshi bid-tuning layer.

4. **Extended `/v1/forecast` variable pull — add cloud-cover / radiation / dew-point / wind-direction at inference time**
   - Variables: `cloud_cover`, `cloud_cover_low`, `shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `dew_point_2m`, `relative_humidity_2m`, `wind_direction_10m`, `pressure_msl` — all flagged in the brief but not in the current request payload (which fetches only `temperature_2m`).
   - Use: live inference.
   - Rationale: Zero extra HTTP calls — just expand the `hourly=` query string. Unlocks the full feature set in the brief (marine-layer proxy, surface heating driver, large-scale atmospheric regime, heat-index inputs).

5. **Marine API — SST at 40.55 N, 73.9 W for sea-breeze days**
   - Variables: `sea_surface_temperature`, `wave_height`, `wind_wave_direction` at a point just offshore of JFK.
   - Use: Stage-3 feature for the JFK / LGA summer sea-breeze regime specifically.
   - Rationale: KB4's single biggest source of error on June–August days at coastal stations is misclassifying sea-breeze frontal passage timing. SST relative to inland 850 hPa T is a known predictor of whether a sea breeze will set up. Cheap to test.

### Reference-layer additions (one-shot, not per-call)

- **`/v1/elevation`** — populate `station.elevation_dem_m` in the station config for all KB4 stations; compare against NOAA metadata to flag bad station records.
- **`/v1/search`** (Geocoding) — only if we ever need to resolve new station names dynamically. Probably not needed.

### Not recommended for Phase 2

- **Satellite Radiation**: no GOES data for NYC today ([docs](https://open-meteo.com/en/docs/satellite-radiation-api)); revisit when Open-Meteo integrates NASA GOES.
- **Climate / Flood / Air Quality**: low signal for daily-high-temp Kalshi markets.
- **Seasonal**: potentially useful for long-dated weekly contracts only.

---

## 5. Integration notes & gotchas

### 5.1 Host-per-API (see § 1.4)

When we add a new Pro endpoint, route it to the correct `customer-<api>-api.open-meteo.com` host. Pattern:

| Free host | Pro host |
|---|---|
| `api.open-meteo.com/v1/forecast` | `customer-api.open-meteo.com/v1/forecast` |
| `ensemble-api.open-meteo.com/v1/ensemble` | `customer-ensemble-api.open-meteo.com/v1/ensemble` |
| `archive-api.open-meteo.com/v1/archive` | `customer-archive-api.open-meteo.com/v1/archive` |
| `historical-forecast-api.open-meteo.com/v1/forecast` | `customer-historical-forecast-api.open-meteo.com/v1/forecast` |
| `air-quality-api.open-meteo.com/v1/air-quality` | `customer-air-quality-api.open-meteo.com/v1/air-quality` |
| `marine-api.open-meteo.com/v1/marine` | `customer-marine-api.open-meteo.com/v1/marine` |
| `flood-api.open-meteo.com/v1/flood` | `customer-flood-api.open-meteo.com/v1/flood` |
| `climate-api.open-meteo.com/v1/climate` | `customer-climate-api.open-meteo.com/v1/climate` |
| `satellite-api.open-meteo.com/v1/archive` | `customer-satellite-api.open-meteo.com/v1/archive` |
| `seasonal-api.open-meteo.com/v1/seasonal` | `customer-seasonal-api.open-meteo.com/v1/seasonal` |
| `geocoding-api.open-meteo.com/v1/search` | `customer-geocoding-api.open-meteo.com/v1/search` (apikey supported) |

Existing KB4 code uses the **free** hosts for ensemble (`ensemble-api.open-meteo.com`) and forecast (`api.open-meteo.com`) — see [`src/kalshibot4/shared/ingestion/ensemble.py`](../../src/kalshibot4/shared/ingestion/ensemble.py). Swapping to Pro hosts removes the 600/min fair-use ceiling and gives us the reserved-server SLA.

### 5.2 Auth is `apikey=` query param, not a header

There is no documented `Authorization: Bearer` or `X-API-Key` header. Add `&apikey=${OPEN_METEO_API_KEY}` to the query string and that's it. See [Forecast API docs — parameters](https://open-meteo.com/en/docs). Our current code already does this (`ensemble.py` lines 147 / 167 / 187 / 208 / 245).

### 5.3 `past_days` and `start_date`/`end_date` are mutually exclusive

Confirmed by live probe (HTTP 400: `"Parameter 'past_days' is mutually exclusive with 'start_date' and 'end_date'"`). For training backfills use explicit date ranges; for live inference use `past_days=1` or `past_days=2`.

### 5.4 `past_days` limits

- `/v1/forecast`: 0–92 — [Forecast parameter table](https://open-meteo.com/en/docs).
- `/v1/ensemble`: "0–∞" with no documented upper bound, but note that for the **GFS 0.25° ensemble specifically, data is available from approximately October 2023** onward (see the comment in [`scripts/backtest/backfill_ensembles.py`](../../scripts/backtest/backfill_ensembles.py) line ~23).
- `/v1/air-quality`: 0–92 — [Air Quality parameters](https://open-meteo.com/en/docs/air-quality-api).
- `/v1/marine`: 0–92 — [Marine parameters](https://open-meteo.com/en/docs/marine-weather-api).

### 5.5 `models=` defaults

- `/v1/forecast` default: `auto` (best-match blend). For KB4 we should keep pinning specific models (GFS / HRRR / NBM / IFS) to make training reproducible.
- `/v1/ensemble`: no default; **must** specify `models=` — see [Ensemble docs](https://open-meteo.com/en/docs/ensemble-api). Our code already does this (`gfs_seamless`, `ecmwf_ifs025`, `ecmwf_aifs025`).
- Historical Forecast: default is "Best Match"; for reproducibility pin a model — see [Historical Forecast docs](https://open-meteo.com/en/docs/historical-forecast-api).

### 5.6 Per-member response schema and the PR-#34 client-side reducer

The ensemble endpoint returns columns named `<variable>_member01`, `<variable>_member02`, …, `<variable>_memberNN`. There is no server-side per-member daily max; [`scripts/backtest/backfill_ensembles.py::reduce_members_to_daily`](../../scripts/backtest/backfill_ensembles.py) implements the KB4 convention (per-member daily max, then mean / std / quantiles across members). Reuse this wherever we add an endpoint that exposes `_memberNN` columns:

- `/v1/ensemble` (existing).
- `/v1/flood?ensemble=true` (new, if we ever add flood — not recommended above).
- `/v1/seasonal` for the current month (new, if we add seasonal — low priority).

### 5.7 Rate-limit headers

No `X-RateLimit-*` headers are returned by the Pro host (confirmed via `curl -I`). Enforce client-side caps and fail-fast on HTTP 429. Per the [pricing page](https://open-meteo.com/en/pricing), Pro has only a 5 M/month cap with 80 / 90 / 100 % email notifications — no programmatic limit signalling.

### 5.8 Call accounting

Remember: one HTTP request **≠** one API call if it spans >2 weeks of data or >10 variables. A 1-year hourly pull with 15 variables counts as roughly `(365/14) × (15/10) = 39 calls`. Per station. Still trivial vs. the 5 M/month budget, but worth noting before anyone fires off a 20-station / 10-year / 50-variable backfill.

---

## 6. References (all live links)

- [Open-Meteo pricing](https://open-meteo.com/en/pricing)
- [Weather Forecast API](https://open-meteo.com/en/docs)
- [Ensemble API](https://open-meteo.com/en/docs/ensemble-api)
- [Historical Weather API (ERA5)](https://open-meteo.com/en/docs/historical-weather-api)
- [Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api)
- [Previous Model Runs API](https://open-meteo.com/en/docs/previous-runs-api)
- [Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [Marine Weather API](https://open-meteo.com/en/docs/marine-weather-api)
- [Flood API](https://open-meteo.com/en/docs/flood-api)
- [Climate API](https://open-meteo.com/en/docs/climate-api)
- [Seasonal Forecast API](https://open-meteo.com/en/docs/seasonal-forecast-api)
- [Satellite Radiation API](https://open-meteo.com/en/docs/satellite-radiation-api)
- [Elevation API](https://open-meteo.com/en/docs/elevation-api)
- [Geocoding API](https://open-meteo.com/en/docs/geocoding-api)
- [Features overview](https://open-meteo.com/en/features)

KB4 references:

- [`src/kalshibot4/shared/ingestion/ensemble.py`](../../src/kalshibot4/shared/ingestion/ensemble.py) — current ensemble fetch (PR #34).
- [`scripts/backtest/backfill_ensembles.py`](../../scripts/backtest/backfill_ensembles.py) — client-side member reducer.
