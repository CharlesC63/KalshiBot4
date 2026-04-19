# GOES-16 marine-layer backfill (KLAX only)

`scripts/backtest/backfill_goes_marine.py` derives a single daily feature —
`burn_off_hour_utc` — for **KLAX only** from the public `noaa-goes16` S3
bucket. The feature is the earliest UTC hour in the 09–15 UTC window at
which fractional cloud cover over the KLAX ROI (± 0.25° around
33.94 N, −118.41 W) drops below 0.3 and stays there for ≥ 2
consecutive hourly samples. If the deck never clears, the row is
right-censored (`censored=True`, `burn_off_hour_utc = max_hour + 1`).

## KLAX-only by design

This backfill is scoped to KLAX deliberately. The marine-stratus
burn-off signal is a Los Angeles basin microclimate feature with no
direct analog at the other KB4 stations (KNYC, KMDW, KMIA, KDEN).
Generalising would require per-station ROIs, different sampling
windows, and a very different burn-off definition — work that is out
of scope for Issue #12 Task C.

## Products

Two ABI-L2 products are supported:

| Product | Variable            | Notes                                                   |
|---------|---------------------|---------------------------------------------------------|
| `ACMC`  | `BCM` (binary mask) | Preferred. Direct cloud mask; no tuning knobs.          |
| `CMIPC` | `CMI` reflectance   | Fallback. Thresholds ch-2 reflectance at 0.35.          |

ACMC is preferred because it is a direct cloud-mask product. If ACMC
coverage is sparse over your date range, re-run with `--product CMIPC`.

## Usage

```bash
# Live (anonymous AWS fetch from noaa-goes16):
python scripts/backtest/backfill_goes_marine.py \
    --start 2023-01-01 --end 2024-12-31 \
    --product ACMC \
    --output data/backtest/goes_klax.parquet

# Offline smoke (uses committed 5x5 NetCDF fixture):
python scripts/backtest/backfill_goes_marine.py --offline \
    --fixture tests/backtest/fixtures/goes/tiny_acmc.nc \
    --output /tmp/goes_klax.parquet
```

## Output layout

```
{out}/station=KLAX/year=<YYYY>/month=<MM>/data.parquet
{out}/_checkpoints/<YYYY-MM-DD>.done
```

Re-runs skip any day whose `_checkpoints/` sentinel exists.

## Credentials

The `noaa-goes16` bucket is public. The script uses `boto3.UNSIGNED`
and must **never** pick up KB4 AWS credentials.
