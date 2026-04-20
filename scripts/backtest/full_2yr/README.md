# `full_2yr/` — Phase 1 training-reference dataset (2-year window)

This directory anchors the **2-year** backfill for the KB4 Phase 1 calibration
pipeline. It supersedes `full_1yr/` as the primary training reference dataset;
the 1-year artifacts remain on disk for rollback/comparison only and MUST NOT
be deleted until the 2yr run is validated end-to-end.

## Window

| Field    | Value                          |
|----------|--------------------------------|
| Start    | **2024-04-20** (UTC, inclusive) |
| End      | **2026-04-20** (UTC, inclusive) |
| Stations | 15 KB4 core ICAOs (below)       |
| Purpose  | Stage-1…5 EMOS training + backtest reference |

```text
KNYC, KMDW, KHOU, KPHX, KDFW, KDEN, KATL,
KLAX, KSFO, KMIA, KBOS, KSEA, KDCA, KMSP, KLAS
```

## Ground truth

- **Obs (daily max/min):** NOAA Integrated Surface Database (ISD) via the
  unsigned `noaa-isd-pds` S3 bucket, fetched through
  `scripts/backtest/backfill_obs.py --provider isd`. ISD carries unlimited
  history (decades), so the 2yr window is well within its coverage envelope
  and it does NOT require the Synoptic enterprise subscription that capped
  the 1yr window.
- **Provider choice rationale:** ISD replaces Synoptic+IEM ASOS as the
  primary ground truth. Synoptic's 1-year retention was the binding
  constraint behind the old `full_1yr/` window; ISD removes it. See the
  Synoptic-removal PR for the broader migration context.

## Stack (what each subdirectory stores)

| Subdir            | Source                                           | Script                                   |
|-------------------|--------------------------------------------------|------------------------------------------|
| `obs/`            | NOAA ISD via S3 (daily max/min °F)              | `backfill_obs.py --provider isd`         |
| `ensembles/`      | Open-Meteo **Pro historical-forecast** API (3 models: `gfs_seamless`, `ecmwf_ifs025`, `icon_seamless`) | `backfill_ensembles.py --provider historical-forecast` |
| `era5/`           | Open-Meteo **archive** API (ERA5-derived)       | `backfill_era5.py --provider open-meteo-archive` |
| `microclimate/`   | Open-Meteo (per-station micro covariates)       | `backfill_microclimate.py`               |
| `consolidated/`   | Assembly output (merged per-day rows)           | `assemble_backtest_dataset.py` / `assemble_2yr.py` |
| `logs/`           | Per-driver stdout/stderr capture                | (written by the `_run_2yr_*.sh` drivers) |

## How to run

The `scripts/backtest/_run_2yr_*.sh` driver shell scripts wrap each
backfill with the correct stations/window/output paths for this tree.
Run them independently (they share no state beyond their own checkpoints)
or in any order; each is idempotent thanks to the per-source checkpoint
files they already emit.

```bash
# From repo root, with .env.local providing any needed API keys
./scripts/backtest/_run_2yr_obs_isd.sh
./scripts/backtest/_run_2yr_ensembles.sh
./scripts/backtest/_run_2yr_era5.sh
./scripts/backtest/_run_2yr_microclimate.sh

# Then assemble + consolidate into full_2yr/consolidated/
./.venv/bin/python scripts/backtest/assemble_2yr.py
```

> **Note.** These runs make hours of API calls in total. Do NOT kick them
> off from an agent-run PR; they are driver scripts intended for an
> operator to launch manually.

## Relation to `full_1yr/`

- `full_1yr/` is **frozen** — no new writes. Existing champion baselines
  (e.g. `baseline_refs/v0.3_seasonal_emos`) were trained against it.
- `full_2yr/` is **additive** — everything here is produced by scripts
  that did not exist or were re-parameterized for the longer window.
- The `--data-root` flag added to `assemble_backtest_dataset.py` lets a
  single assembler binary target either tree without duplication.
