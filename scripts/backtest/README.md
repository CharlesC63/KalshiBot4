# KB4 Backtest Framework

A walk-forward / cross-validation harness for evaluating KB4 calibration
stages on held-out historical data.

## Data Sources

| Source | URL | Notes |
|--------|-----|-------|
| IEM ASOS archive | https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py | Hourly ASOS observations; 1-minute data available for some stations |
| Open-Meteo Historical Forecast API | https://historical-forecast-api.open-meteo.com/v1/forecast | Hindcast archive of NWP model output; requires `OPEN_METEO_API_KEY` |
| Kalshi orderbook snapshots | S3 prefix `kalshi_orderbooks/` | Internal; requires AWS credentials |

### AIFS / AI-GFS Archive Gap

The Open-Meteo historical-forecast archive **does not include AI-GFS or
AIFS members** for dates prior to late 2023.  Backtest ensemble statistics
for earlier dates are derived from the non-AI model ensemble only.  This
is noted in the code with `# AIFS_GAP` comments.

## Usage

### Stage 1 full backtest (2022–2024, walk-forward, all stations)

```bash
cd /path/to/kb4

# 1. Backfill ASOS observations
python scripts/backtest/backfill_obs.py \
    --stations KNYC,KMDW,KMIA,KLAX,KDEN \
    --start 2022-01-01 --end 2024-12-31 \
    --output data/backtest/obs.parquet

# 2. Backfill ensemble hindcasts
python scripts/backtest/backfill_ensembles.py \
    --stations KNYC,KMDW,KMIA,KLAX,KDEN \
    --start 2022-01-01 --end 2024-12-31 \
    --output data/backtest/ensembles.parquet

# 3. Run Stage 1 backtest
python scripts/backtest/run_backtest.py \
    --stage 1 \
    --fold-strategy walk_forward \
    --start 2022-01-01 --end 2024-12-31 \
    --output-dir data/backtest/results/stage1

# 4. Compute metrics and report
python scripts/backtest/compute_metrics.py \
    --input-dir data/backtest/results/stage1 \
    --output-dir data/backtest/reports/stage1
```

### Offline mode (fixtures only, no network)

```bash
python scripts/backtest/backfill_obs.py \
    --offline \
    --fixture tests/backtest/fixtures/tiny_backtest.parquet \
    --output /tmp/obs.parquet
```

### CI nightly regression check

```bash
python scripts/backtest/ci_check.py \
    --results-dir data/backtest/results/stage1 \
    --frozen-baseline scripts/backtest/baselines/frozen_2023_2024.json
```
Exits non-zero if mean CRPS regresses by more than 1% vs the frozen baseline.

## Output files

| File | Content |
|------|---------|
| `results/{stage}/predictions.parquet` | date, station, target, mu_cal, sigma_cal, obs, crps |
| `reports/{stage}/metrics.json` | CRPS, CRPSS, Brier scores, PIT chi-squared |
| `reports/{stage}/report.html` | Full HTML report with embedded charts |

## Architecture notes

- All network calls support `--offline` / `--fixture` flags so the test
  suite runs without internet.
- IEM requests are rate-limited to 1 request/second per station.
- Results are written as Parquet (columnar) for efficient downstream slicing.
- P&L simulation uses Kelly fractions with configurable slippage haircut
  (default 20%) and does not require live Kalshi connectivity.
