# ERA5 reanalysis backfill (issue #12 Task A)

Backtest-only utility that pulls hourly 2-metre temperature from the
Copernicus Climate Data Store (CDS) for the 15 KB4 core stations and
aggregates to daily **high / low / mean** over each station's local
civil day.

- Script: `scripts/backtest/backfill_era5.py`
- Tests:  `tests/backtest/test_backfill_era5.py`
- Fixture: `tests/backtest/fixtures/era5/tiny.nc` (~13 KB, synthetic)

## Output layout

```
{out}/station=<ICAO>/year=<YYYY>/month=<MM>/data.parquet
```

Schema: `date, station, tz, t_high_f, t_low_f, t_avg_f, n_hours, source`.
`n_hours` is 24 on a normal civil day; 23 on spring-forward DST and 25 on
fall-back DST. Values below 24 raise a `loguru` warning.

## CLI

Live mode (reads CDS credentials from `~/.cdsapirc`):

```bash
python scripts/backtest/backfill_era5.py \
  --stations KNYC,KLAX \
  --start 2023-01-01 --end 2024-12-31 \
  --output data/backtest/era5.parquet
```

Offline mode (CI-friendly; no network):

```bash
python scripts/backtest/backfill_era5.py \
  --offline --fixture tests/backtest/fixtures/era5/tiny.nc \
  --stations KNYC \
  --start 2024-01-01 --end 2024-01-02 \
  --output /tmp/era5_out
```

`--stations all` expands to the full 15-ICAO core list.

## Rate limits / retries

- One CDS request per station per year.
- 5 s delay between submissions (`SUBMIT_DELAY_S`).
- Retries on 429 / 5xx / queue failures with exponential backoff
  (10 s, 30 s, 60 s, 120 s, 300 s) up to 5 attempts.

## Checkpointing

A sentinel file `{out}/_checkpoints/{station}_{YYYY}.done` is written on
success. Reruns skip any station-year whose sentinel already exists.

## Secrets

The CDS API key is never logged or echoed. The script never reads
`CDS_API_KEY` directly — `cdsapi.Client()` sources credentials from
`~/.cdsapirc`, which is gitignored along with `.env.local`.
