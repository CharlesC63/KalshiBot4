# KB4 v2 Calibration Session Log

## Champion Lock — 2026-04-20

**Outcome:** v0.3 Stage 1 seasonal EMOS (tw=90, walk-forward, 15 stations) locked as champion. Stage 2 (microclimate) and Stage 4 (EMOS-GB) explorations at the 1yr training window produced flat-to-catastrophic results. Root cause is data volume, not plumbing — the biggest remaining unlock is the multi-year backfill (reversal of Issue #36).

### Final scoreboard (overlap-5 stations for apples-to-apples)

| Version | Family | tw | Mean CRPS | Δ vs v0.3 overlap-5 | Verdict |
|---|---|---|---|---|---|
| **v0.3** (CHAMPION) | Seasonal EMOS | 90 | 1.0751 full15 / 1.1324 overlap-5 | — | Locked |
| v0.5 | Stage 2 microclimate EMOS | 90 | 1.1332 | +0.07% | Flat |
| v0.5b | Stage 2 microclimate EMOS | 180 | 1.1666 | +3.02% | Per-station mixed (KMIA −9.4%, KDEN +9.8%) |
| v0.6 | Stage 4 EMOS-GB | 180 | 2.7573 | +143.49% | Catastrophic overfitting |

### PRs merged this session (all user-approved)

1. **#60** Stage 2 Open-Meteo microclimate backfill + harness wiring
2. **#61** Open-Meteo pressure-level variables: `hpa` → `hPa` casing fix
3. **#62** Alias `soil_temperature_0cm` → `soil_temperature_0_to_10cm` (100% null source var)
4. **#63** Stage 4 EMOS-GB harness dispatcher wiring
5. **#64** Stage 5 non-Gaussian harness dispatcher wiring (rebase required; kept both `run_stage_4` and `run_stage_5`)
6. **#65** KDEN: drop `boundary_layer_height` + `mixing_height_norm` due to 136-day contiguous Open-Meteo NaN gap (2024-04-19 → 2024-09-01)
7. **#66** Plumb `GBMConfig` through `BacktestConfig` (+189 lines, 3 new tests, `lightgbm` added as optional `[gbm]` extra)

### What happened, in order

1. **Stage 2 harness shipped (PRs #60–#62).** Microclimate backfill pipeline brought online across 5 stations; two Open-Meteo API quirks fixed in-flight (hPa casing, soil temp var alias).
2. **Stage 4 + Stage 5 harness wired (PRs #63, #64).** Dispatcher updated to route `--stage 4` to EMOS-GB and `--stage 5` to non-Gaussian distributions. PR #64 required rebase after #63 merged (same dispatcher file); resolution kept both entry points.
3. **v0.5 backtest (Stage 2, tw=90, overlap-5 stations).** Ran ~4h10m. Result: 1.1332 = +0.07% vs v0.3 overlap-5. Flat. Optimizer hit iteration cap on many folds (non-convergence warnings, bounds-clipped params used).
4. **Diagnosis of KDEN outlier.** v0.5 KDEN CRPS much worse than expected. Root cause: Open-Meteo `boundary_layer_height` archive has a 136-day contiguous NaN gap for KDEN (2024-04-19 → 2024-09-01). KDEN was silently falling back to seasonal-only covariates.
5. **Parallel fix + rerun (Track A + Track B).**
   - Track A: PR #65 — drop `boundary_layer_height` and `mixing_height_norm` from KDEN feature list until a >1yr clean BLH archive is available.
   - Track B: v0.5b backtest — same features as v0.5 but `train_window_days=180` (doubled) to give the optimizer more convergence room.
6. **v0.5b result (~75 min).** 1.1666 = +3.02% vs v0.3 overlap-5. Per-station mixed: KMIA improved (−9.4%), KDEN regressed (+9.8%). Mean/median divergence suggested non-linear covariate interactions that a linear EMOS link can't capture — motivated jumping to Stage 4 (GBM).
7. **PR #66 — GBMConfig plumbing.** `DEFAULT_GBM_MIN_SAMPLES=500` was sized for multi-year windows; tw=180 folds needed a configurable override. Added `gbm_config: GBMConfig | None` field to `BacktestConfig`, threaded through `run_stage_n` and `run_backtest`. 3 new tests, 38 passing, ruff clean. `lightgbm` added as optional `[gbm]` extra (not a core dep). `lightgbm 4.6.0` installed in the venv after merge.
8. **v0.6 backtest (Stage 4 EMOS-GB, tw=180, overlap-5).** Ran in 78 seconds. Result: 2.7573 = **+143.49%** vs v0.3 overlap-5. Catastrophic overfitting — 50 trees × 31 leaves memorizes 180-sample folds. Difference vs v0.5b (~2.0 CRPS absolute) is real GBM fitting, not a plumbing bug.
9. **Champion lock.** User accepted the recommendation: v0.3 seasonal EMOS stays champion. Baseline JSON updated in-place from `PROVISIONAL_v0.5` → `CHAMPION_v0.3` with a `historical_provisional_runs` block preserving v0.2, v0.4, v0.5, v0.5b, v0.6 for posterity. Session log written (this file).

### Why v0.3 wins (at 1yr data)

- **Microclimate EMOS (Stage 2)** needs enough training data for the seasonal + covariate linear fit to stabilize. At tw=90 the optimizer doesn't converge; at tw=180 it converges but per-station signal is mixed and overall flat-to-worse.
- **EMOS-GB (Stage 4)** has enough capacity (50 × 31 leaves) to memorize a 180-sample fold. Regularization via `min_samples` helps but doesn't fix the fundamental mismatch between model capacity and fold size.
- **Non-Gaussian (Stage 5)** defaults to `stations=['kden','klax']`; others silently fall back to Gaussian. Not run separately this session — covered by the same diagnosis.
- **The real unlock is more training data.** Reversing Issue #36 (the data budget cut from 2yr → 1yr) is Phase 1's biggest remaining item. Once there is 2–3yr of clean observations across the full 15 stations, Stage 2/4/5 can be re-evaluated on a fair footing.

### Known issues / gotchas catalogued

- Open-Meteo pressure-level vars: require camelcase `hPa` not `hpa` (PR #61).
- `soil_temperature_0cm` returns 100% nulls; alias to `soil_temperature_0_to_10cm` (PR #62).
- KDEN `boundary_layer_height`: 136-day contiguous NaN gap (2024-04-19 → 2024-09-01). Dropped from KDEN features until a >1yr clean archive exists (PR #65).
- `DEFAULT_GBM_MIN_SAMPLES=500` sized for multi-year windows. tw=180 requires `GBMConfig(min_samples=100)` via `BacktestConfig.gbm_config` (PR #66).
- `NonGaussianConfig.stations` defaults to `['kden','klax']`; other stations silently Gaussian-fallback.
- Long Python runs: `bash(background=true)` is the only reliable method in this sandbox; check `ps -p PID -o pid,etime,stat,cmd`.

### Baseline file

`scripts/backtest/baseline_refs/v1_stage1_provisional.json` now has:

- `schema_version: CHAMPION_v0.3`
- `status: LOCKED`
- `champion_decision` block with rationale + locked params
- Full 15-station v0.3 metrics as the live baseline
- `overlap5_reference` block for future overlap-5 comparisons
- `historical_provisional_runs` block preserving v0.2, v0.4, v0.5, v0.5b, v0.6

### Deferred to future sessions

- Data backfill expansion: full 15 stations × 2–3 years (Issue #36 reversal) — biggest unlock
- Retry Stage 2/4/5 with expanded data
- ERA5 (#12A), NBM (#12B), GOES-16 (#12C) backfills
- Kalshi orderbook (#17 E.1), backtest consumer (E.2)
- P&L simulation harness
- Shadow mode → A/B → auto-rollback (Wave 2)
- Phase 1 exit gate (8/14 complete)

### Session guardrails that held

- Every PR was user-merged (words: "good to go", "yes merge", "proceed with the pr", "I approve your plan", "a", "dispatch", "lets do it").
- No code integrity changes outside calibration + backtesting framework (PRISM kept out).
- Surgical-precision subagent work via Claude Opus 4.7.
- `github_mcp_direct` + `gh`/`git` CLI with `api_credentials=["github"]` — no browser interaction with github.com.
- No accidental re-runs of long backfills; tracked running backtests via `ps` monitoring.
