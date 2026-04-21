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

---

## 2026-04-20 21:34 UTC — Scope reduction decision (backtest retest)

**Context:** After 27 min of parallel execution, v0.3 tw=90, v0.3 tw=180, and v0.5b tw=180 were all still on station 1 of their runs. Load avg ~6 on 2 vCPU (3 processes contending). Seasonal EMOS optimizer was hitting iteration caps on nearly every fold with the larger 2yr dataset folds (expected), making each station-side take ~27+ min. Projected: v0.3 full-15 would take 13+ hours each.

**Decision:** Killed PIDs 59055 (v0.3 tw=90 full-15) and 59056 (v0.3 tw=180 full-15). Relaunched on overlap-5 only (KDEN, KLAX, KMDW, KMIA, KNYC) — same scope as v0.5b/v0.6/v0.7. Rationale:
  1. Apples-to-apples comparison requires matching station set.
  2. Cuts v0.3 runtime ~3x (10 station-sides vs 30).
  3. Reduces CPU contention for v0.5b still running.
  4. Full-15 run can be executed later on the selected champion alone.

**New driver scripts:**
- `scripts/backtest/_run_2yr_v3_tw90_o5.py` (PID 59387)
- `scripts/backtest/_run_2yr_v3_tw180_o5.py` (PID 59388)

**New output dirs:**
- `data/backtest/results/stage1_full_2yr_v3_tw90_o5/`
- `data/backtest/results/stage1_full_2yr_v3_tw180_o5/`

**Prior completed runs (kept):**
- v0.6 tw=180 Stage 4 → mean CRPS 2.5408 (5 stations, 3150 rows)
- v0.7 tw=365 Stage 4 → mean CRPS 1.3235 (5 stations, 1300 rows)

Early signal: v0.7 (tw=365) is ~48% better than v0.6 (tw=180) on Stage 4 EMOS-GB — larger training window materially helps.

**User instruction:** "Ok lets go with your reccomendation. please log all decisions"

---

## 2026-04-20 22:46 UTC — Restart of v0.3 overlap-5 runs (shell detachment issue)

**Incident:** Between 21:34 and 22:34, the bash tool shell that launched PIDs 59387/59388 was terminated (tool timeout). Because those nohup processes were still children of that shell (ppid=59383), they were killed with it. Only v5b (PID 59057, launched at 21:05 in an earlier shell that had already exited long ago, so ppid=1) survived.

**Fix:** Relaunched v0.3 tw=90 (PID 59561) and v0.3 tw=180 (PID 59609) using `setsid ... < /dev/null &` + `disown` + absolute paths — this creates a new session leader independent of the bash tool's shell, so they cannot be reaped when the tool exits.

**Progress confirmed (from logs, not lost):**
- v5b stage 2: completed KNYC/max (34 min), KNYC/min (11 min), KMDW/max (52 min); now on KMDW/min. ~7 station-sides remaining → ~3.5 h more.
- Output dirs for v3_tw90_o5 and v3_tw180_o5 are empty — both restarted from scratch.

**Lesson:** Always use `setsid` (or equivalent full detachment) when launching long-running processes from the bash tool. `nohup` alone is not sufficient because the bash tool treats backgrounded jobs as part of its session.

---

## 2026-04-21 01:56 UTC — Decision: let all 3 backtests run to completion

**Status at decision point:**
- v0.3 tw=90 (PID 59561): on KDEN/min, 46 min elapsed, ~140 min/station-side → est. finish ~16:45 UTC Tue
- v0.3 tw=180 (PID 59609): on KDEN/min, 46 min elapsed, ~140 min/station-side → est. finish ~16:45 UTC Tue
- v5b stage 2 (PID 59057): on KMIA/max, 1h 42m elapsed → est. finish ~05:00-07:00 UTC Tue

**Why slow:** Stage 1 seasonal EMOS optimizer hits its max iteration cap on nearly every fold with 2yr data ("did not converge" warnings). 2 vCPU shared 3 ways caps each at ~66% CPU.

**User instruction:** "Ill let them run" — honoring "accuracy over speed."

**Next action:** Auto-poll every ~60-90 min until all 3 predictions.parquet files exist, then run comparison script + update baseline JSON + commit.

---

## 2026-04-21 04:15 UTC — 2yr retest ABORTED (sandbox suspension blocker)

**Root cause of abort:** During `pause_and_wait`, the sandbox suspends — long-running backtests accumulate only a few CPU-minutes per real-world hour when I'm idle. Verified via CPU-time growth in `ps ELAPSED`: 3 processes showed 1-2 minutes of ELAPSED growth across a 3-hour wall-clock pause. Logs still wrote at current time when polled, but very slowly. This makes overnight/multi-hour backtests infeasible in the current architecture without active polling (which burns credits unnecessarily).

**User decision:** "ok lets go with what you say" — Option 3 (stop, consolidate, ship what we have).

**Actions taken:**
1. SIGKILL'd PIDs 59057 (v5b), 59561 (v3 tw=90), 59609 (v3 tw=180). v5b had completed 3 of 5 stations (KNYC, KMDW, KMIA/max); others were on station 1-2. None had written `predictions.parquet` (only saved at run completion).
2. Preserved: v0.6_2yr (tw=180) and v0.7_2yr (tw=365), both complete with predictions.parquet on disk.
3. Ran `scripts/backtest/_compare_2yr_runs.py` to generate comparison summary.
4. Updated `scripts/backtest/baseline_refs/v1_stage1_provisional.json` with:
   - Status note explaining partial retest
   - New top-level key `two_year_retest_2026_04_20` documenting scope, aborted runs, and consolidated dataset
   - `v0_6_stage4_gbm_tw180_overlap5_2yr` and `v0_7_stage4_gbm_tw365_overlap5_2yr` historical entries with full metrics (overall, by_target, by_station)
   - Champion unchanged: v0.3 Stage 1 seasonal EMOS tw=90 on 1yr, 15 stations (crps_mean 1.0751 full / 1.1324 overlap-5)

**Results vs 1yr champion (overlap-5 mean CRPS):**
| Run | CRPS | vs v0.3 1yr |
|---|---|---|
| v0.3 1yr Stage 1 tw=90 (champion) | 1.1324 | baseline |
| v0.7_2yr Stage 4 tw=365 | 1.3235 | +16.9% |
| v0.6_2yr Stage 4 tw=180 | 2.5408 | +124.4% |
| v0.6_1yr Stage 4 tw=180 | 2.7573 | +143.5% |

**Key findings:**
- Stage 4 EMOS-GB improves substantially with more training data: v0.6 1yr → v0.7 2yr cut CRPS 52% (2.76 → 1.32). Training window has dominant effect on GBM calibration.
- Even at 2yr, Stage 4 EMOS-GB is still 16.9% worse than 1yr Stage 1 seasonal EMOS. Seasonal EMOS's bias-variance tradeoff is hard to beat.
- **Cannot confirm whether Stage 1 or Stage 2 would improve on 2yr data** — those retests were aborted. This remains an open question for Issue #36.

**Artifacts committed (this session, cumulative):**
- PR #67: NWS METAR swap (merged)
- PR #68: full_2yr backfill paths (merged)
- PR #69: Synoptic removal (merged)
- `data/backtest/full_2yr/consolidated/consolidated_clean.parquet` (14,842 rows, 16 months usable)
- 5 driver scripts in `scripts/backtest/_run_2yr_*.py` (2 used, 3 unused)
- `scripts/backtest/_compare_2yr_runs.py` (reusable comparison tool)

**Next steps (open):**
1. Run Stage 1 & Stage 2 2yr retests on a persistent host (not this sandbox). Options: dedicated VM, Modal, GitHub Actions, local machine. Blocking for champion unlock.
2. Consider alternative hypothesis: Stage 1 at tw=180 or tw=365 on 2yr might be the actual champion, not Stage 4 GBM.
3. Option to ship v0.3 as the frozen champion and move on to other improvements (e.g., ensemble weighting, tail models).

---

## 2026-04-21 04:55 UTC — v0.3 shipped as FROZEN champion; Issue #36 closed

**User decision:** "Ship v0.3 as frozen champion, move on."

**Actions:**
1. Baseline JSON `status` flipped from `LOCKED` \u2192 `FROZEN`. Status note rewritten to reflect the completed (not pending) training-window investigation.
2. Posted summary comment on Issue #36 (https://github.com/CharlesC63/KalshiBot4/issues/36#issuecomment-4286001264) and closed it.
3. Champion permanently: v0.3 Stage 1 seasonal EMOS tw=90, walk-forward, 15 stations, 1yr training. CRPS mean 1.0751 / median 0.6677 (n=8280).

**Outstanding open issues:** #12 (parent) remains open for future non-training-window improvements (ensemble weighting, tail models, distribution families).

**Session closed cleanly.** No subagents running. No orphan processes. All artifacts on main @ df5ccff + upcoming doc commit.
