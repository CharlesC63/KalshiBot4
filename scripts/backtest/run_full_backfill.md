# Full 1-Year KB4 Backfill Runbook

> **Scope.** This runbook drives an end-to-end 1-year backfill across the 15 KB4 target
> stations for the Stage-1 backtest dataset (obs + NBM + GEFS + ERA5 + Kalshi
> historical). It supersedes the "long-running orchestration" framing from issue #32:
> with GribStream serving NBM/GEFS and Synoptic serving obs, a full 1yr run now fits
> comfortably in a **single foreground session** on a developer laptop. ERA5 is the
> only phase that can still be multi-hour, and only if the raw-CDS fallback is used.
>
> **Training window is 1 year**, per the Synoptic enterprise cap (tracked in #36) —
> not the 2-year figure in the original #32 issue body.

## 0. Prerequisites

### 0.1 Prereq PRs that must merge first

This runbook references scripts introduced by these open PRs. They must be merged
into `main` before the runbook is fully actionable:

| PR  | Adds                                                                    | Required for phase |
|-----|-------------------------------------------------------------------------|--------------------|
| #39 | Synoptic-primary `backfill_obs.py` with throttled IEM fallback          | Phase A            |
| #43 | Open-Meteo Pro per-API subdomain routing (incl. `customer-archive-api`) | Phase D option D1  |
| #44 | `backfill_gribstream_nbm.py`, `backfill_gribstream_gefs.py`             | Phases B, C        |

### 0.2 Environment variables

Export these in the shell before starting (or put them in a `.env` loaded by your
venv):

```bash
# Grib / NWP
export GRIBSTREAM_API_TOKEN=...          # PR #44 — NBM + GEFS
export OPEN_METEO_API_KEY=...            # PR #43 — ERA5 option D1, ensembles
export CDS_API_KEY=...                   # Phase D option D2 fallback only

# Obs
export SYNOPTIC_TOKEN=...                # PR #39 — primary obs source

# Kalshi historical
export KALSHI_API_KEY_ID=...
export KALSHI_API_PRIVATE_KEY_PATH=...   # PEM file path
export KALSHI_API_BASE=https://api.elections.kalshi.com/trade-api/v2

# S3 upload (optional, Phase F exit)
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_DEFAULT_REGION=us-east-1

# Optional backoff tunables (see Troubleshooting)
export KB4_HTTP_MAX_RETRIES=8
export KB4_HTTP_BACKOFF_BASE_S=2.0
```

### 0.3 Workspace setup

```bash
cd /path/to/kb4
python -m venv .venv && source .venv/bin/activate
pip install -e .

mkdir -p data/backtest/full_1yr/{obs,nbm,gefs,era5,kalshi_historical,consolidated}
```

### 0.4 Default parameters used below

| Parameter | Value                                                         |
|-----------|---------------------------------------------------------------|
| Stations  | `KNYC,KMDW,KHOU,KPHX,KDFW,KDEN,KATL,KLAX,KSFO,KMIA,KBOS,KSEA,KDCA,KMSP,KLAS` (15, per issue #11) |
| Start     | `2024-04-19`                                                  |
| End       | `2025-04-19`                                                  |
| Out root  | `data/backtest/full_1yr/`                                     |

Set once for the session:

```bash
export STATIONS="KNYC,KMDW,KHOU,KPHX,KDFW,KDEN,KATL,KLAX,KSFO,KMIA,KBOS,KSEA,KDCA,KMSP,KLAS"
export START=2024-04-19
export END=2025-04-19
export OUT=data/backtest/full_1yr
```

## 1. Phase-by-phase execution

Estimated wall-clock below assumes a reasonable home/office connection
(~50–200 Mbps) and the GribStream benchmark measured in PR #42
(**1yr × 15 stations × NBM 2m temp = ~96 s, 90,015 rows, 6.9 MB**). Times
for other phases are extrapolated from that benchmark plus the per-source
request shape.

### Phase A — Observations (Synoptic primary, IEM fallback)

Source: Synoptic enterprise API (PR #39). Falls back automatically to IEM ASOS
with throttling on 429 / upstream errors. 1yr of hourly obs for 15 stations is
~132k rows.

```bash
python scripts/backtest/backfill_obs.py \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --output "$OUT/obs.parquet"
```

**Expected wall clock:** ~3–8 min (Synoptic primary path). If fallback to IEM
triggers for any station, add up to ~10 min per fallback station due to the
IEM rate-limit throttle.

### Phase B — NBM via GribStream

Source: GribStream NBM endpoint (PR #44). Live-verified at **~96 s for 1yr ×
15 stations × 2m temp** on the PR #42 benchmark.

```bash
python scripts/backtest/backfill_gribstream_nbm.py \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --output "$OUT/nbm.parquet"
```

**Expected wall clock:** ~2 min. Writes a `.done` sentinel on success.

### Phase C — GEFS via GribStream

Source: GribStream GEFS endpoint (PR #44). Payload is ~31× NBM's because of
the 31 ensemble members — GribStream still streams efficiently, but this is
the heaviest single-source phase.

```bash
python scripts/backtest/backfill_gribstream_gefs.py \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --output "$OUT/gefs.parquet"
```

**Expected wall clock:** ~10–30 min. Extrapolated from the 96 s NBM benchmark
× 31 members, with GribStream's per-request overhead keeping the multiplier
closer to ~15× than a naive 31×. Writes a `.done` sentinel on success.

### Phase D — ERA5 (pick ONE option)

Both options produce the same consolidated schema downstream. **Use D1 unless
you specifically need raw CDS-native fields not surfaced by Open-Meteo's
archive.**

#### Option D1 — **RECOMMENDED** — Open-Meteo `/v1/archive` via Pro subdomain

Per PR #43, the archive API is routed through
`customer-archive-api.open-meteo.com`. This is a point-query per station and
completes in minutes, not hours.

```bash
python scripts/backtest/backfill_era5.py \
    --provider open-meteo-archive \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --output "$OUT/era5.parquet"
```

**Expected wall clock:** ~5–15 min.

#### Option D2 — Fallback — raw CDS

Queue-bound. Useful only when Open-Meteo's archive does not expose a required
variable. Requires `CDS_API_KEY`.

```bash
python scripts/backtest/backfill_era5.py \
    --provider cds \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --output "$OUT/era5.parquet" \
    --download-dir "$OUT/era5/_grib"
```

**Expected wall clock:** 1–8 h depending on the CDS queue at request time.
CDS requests are resumed automatically from on-disk `.grib` chunks; see the
Checkpoint + Resume section below.

### Phase E — Kalshi historical

Source: Kalshi trade API (markets + orderbook snapshots), keyed to the event
tickers that settle per target station.

```bash
python scripts/backtest/backfill_kalshi_historical.py \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --out "$OUT/kalshi_historical/"
```

**Expected wall clock:** ~20–45 min. Kalshi paginates with backoff on 429.

### Phase F — Assembly

Source: PR #28's orchestrator joins everything into a single parquet.

```bash
python scripts/backtest/assemble_backtest_dataset.py \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --output-dir "$OUT/consolidated/" \
    --skip-live-if-cached
```

**Expected wall clock:** ~3–10 min (pure local join + validation).

Output: `data/backtest/full_1yr/consolidated/consolidated_clean.parquet`.

### Phase G — Baseline reseed

Unfreeze `scripts/backtest/baseline_refs/v1_stage1.json` from the
`PROVISIONAL_v0` sentinel introduced in PR #33 by running Stage-1 over the new
consolidated parquet:

```bash
python scripts/backtest/run_backtest.py \
    --stage 1 \
    --data "$OUT/consolidated/consolidated_clean.parquet" \
    --save-baseline scripts/backtest/baseline_refs/v1_stage1.json
```

Review the diff against the provisional baseline and commit if it looks sane.
**Expected wall clock:** ~5 min.

### Total estimated wall clock

| Path                                        | Total       |
|---------------------------------------------|-------------|
| With D1 (Open-Meteo archive) — recommended  | **~45–115 min** |
| With D2 (raw CDS)                           | ~2–10 h     |

## 2. Checkpoint + resume pattern

Every `backfill_*.py` script in this runbook follows the same contract:

- **Output file present + `.done` sentinel next to it** → phase is skipped on
  re-run.
- **Output file present, no `.done`** → phase is partially complete; re-running
  picks up from the last completed station/day chunk by inspecting the parquet
  high-water-mark.
- **No output file** → phase runs from scratch.

CDS (Phase D2) additionally writes per-request `.grib` chunks under
`--download-dir`; these are never re-downloaded if present and intact.

`assemble_backtest_dataset.py` with `--skip-live-if-cached` treats any upstream
parquet that already has a `.done` sentinel as authoritative.

**Resume recipe.** To recover from any interruption (network drop, laptop
sleep, Ctrl-C), simply re-run the phase command as-is. No flags change.

## 3. Upload to S3

After Phase F succeeds, push the consolidated parquet to the shared bucket so
CI + teammates can pull it. Reuse the existing `kalshibot4-orderbooks-569016464204`
bucket per the #32 issue discussion, on a separate prefix:

```bash
RUN_DATE=$(date -u +%Y-%m-%d)
aws s3 cp \
    "$OUT/consolidated/consolidated_clean.parquet" \
    "s3://kalshibot4-orderbooks-569016464204/backtest/full_1yr/${RUN_DATE}/consolidated_clean.parquet"

# Optional — also upload each per-source parquet for reproducibility:
aws s3 sync \
    "$OUT/" \
    "s3://kalshibot4-orderbooks-569016464204/backtest/full_1yr/${RUN_DATE}/" \
    --exclude "*/_grib/*" \
    --exclude "*.done"
```

## 4. Troubleshooting

| Symptom                                                              | Likely cause                                       | Fix                                                                                                  |
|----------------------------------------------------------------------|----------------------------------------------------|------------------------------------------------------------------------------------------------------|
| HTTP 429 bursts during Phase A                                       | Synoptic hit burst cap, or IEM fallback throttled  | Increase `KB4_HTTP_MAX_RETRIES` / `KB4_HTTP_BACKOFF_BASE_S`; re-run (idempotent).                    |
| Phase A falls back to IEM for everything                             | `SYNOPTIC_TOKEN` missing or expired                | Re-issue token, export, re-run.                                                                      |
| Phase D2 stalls for hours in "queued" state                          | CDS queue saturated                                | Switch to Option D1; or let it run — it is safe to leave overnight and resume.                       |
| `open_meteo.forbidden` errors in Phase D1                            | Not routed via `customer-archive-api` (PR #43)     | Verify `OPEN_METEO_API_KEY` is a Pro key and PR #43 is merged; subdomain routing is automatic then.  |
| Phase E 401 / signature errors                                       | Kalshi key id / PEM path wrong                     | Re-check `KALSHI_API_KEY_ID` + `KALSHI_API_PRIVATE_KEY_PATH`; PEM must be PKCS#8.                    |
| Phase E 429 loops                                                    | Kalshi rate limit                                  | Raise `KB4_HTTP_BACKOFF_BASE_S=4.0` and re-run; script resumes.                                      |
| Assembly fails with "missing source"                                 | An upstream `.done` sentinel absent                | Re-run the missing phase; then re-run Phase F.                                                       |
| Missing `GRIBSTREAM_API_TOKEN`                                       | Prereq PR #44 merged but token not exported        | Export it; re-run Phase B/C.                                                                         |

## 5. Nightly / weekly increment

Same scripts, narrower window. Example nightly pattern (run at, say, 08:00 UTC
for the prior civil day):

```bash
YESTERDAY=$(date -u -d "yesterday" +%Y-%m-%d)
TODAY=$(date -u +%Y-%m-%d)

python scripts/backtest/backfill_obs.py                  --stations "$STATIONS" --start "$YESTERDAY" --end "$TODAY" --output "$OUT/obs.parquet"
python scripts/backtest/backfill_gribstream_nbm.py       --stations "$STATIONS" --start "$YESTERDAY" --end "$TODAY" --output "$OUT/nbm.parquet"
python scripts/backtest/backfill_gribstream_gefs.py      --stations "$STATIONS" --start "$YESTERDAY" --end "$TODAY" --output "$OUT/gefs.parquet"
python scripts/backtest/backfill_era5.py  --provider open-meteo-archive  --stations "$STATIONS" --start "$YESTERDAY" --end "$TODAY" --output "$OUT/era5.parquet"
python scripts/backtest/backfill_kalshi_historical.py    --stations "$STATIONS" --start "$YESTERDAY" --end "$TODAY" --out "$OUT/kalshi_historical/"
python scripts/backtest/assemble_backtest_dataset.py     --stations "$STATIONS" --start "$START"     --end "$TODAY" --output-dir "$OUT/consolidated/" --skip-live-if-cached
```

The top-up run appends to existing parquets; `assemble_backtest_dataset.py` is
called with the full training window so the consolidated artifact is always a
rolling 1yr view.

A weekly variant runs the same commands with `YESTERDAY="$(date -u -d '7 days ago' +%Y-%m-%d)"`.

## 6. GitHub Actions variant (sketch, not wired up here)

If we later want option B from the #32 issue — unattended runs via CI — the
workflow would look roughly like this. **This PR does not add the YAML**; we'll
land it separately once the runbook stabilises:

```yaml
# .github/workflows/full_backfill.yml  — SKETCH ONLY
name: Full 1yr backfill
on:
  workflow_dispatch:
    inputs:
      start: { type: string, default: "2024-04-19" }
      end:   { type: string, default: "2025-04-19" }
jobs:
  backfill:
    runs-on: ubuntu-latest
    timeout-minutes: 480   # 8 h — covers worst-case CDS fallback
    env:
      GRIBSTREAM_API_TOKEN: ${{ secrets.GRIBSTREAM_API_TOKEN }}
      SYNOPTIC_TOKEN:       ${{ secrets.SYNOPTIC_TOKEN }}
      OPEN_METEO_API_KEY:   ${{ secrets.OPEN_METEO_API_KEY }}
      CDS_API_KEY:          ${{ secrets.CDS_API_KEY }}
      KALSHI_API_KEY_ID:    ${{ secrets.KALSHI_API_KEY_ID }}
      KALSHI_API_PRIVATE_KEY_PATH: ${{ secrets.KALSHI_API_PRIVATE_KEY_PATH }}
      AWS_ACCESS_KEY_ID:     ${{ secrets.AWS_ACCESS_KEY_ID }}
      AWS_SECRET_ACCESS_KEY: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -e .
      - name: Run phases A–F
        run: bash scripts/backtest/_run_full_backfill.sh "${{ inputs.start }}" "${{ inputs.end }}"
      - name: Upload consolidated parquet to S3
        run: |
          aws s3 cp data/backtest/full_1yr/consolidated/consolidated_clean.parquet \
            s3://kalshibot4-orderbooks-569016464204/backtest/full_1yr/$(date -u +%Y-%m-%d)/consolidated_clean.parquet
```

An 8h timeout accommodates the raw-CDS (D2) worst case; the D1 happy path
completes in well under 2 h.
