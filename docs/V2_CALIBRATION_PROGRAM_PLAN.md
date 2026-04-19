# KB4 v2 Calibration Program — Integrated Issue Plan

**Owner:** Charles
**Status:** Planning as of 2026-04-18
**Scope:** All 12 open issues (#2–#12) on [CharlesC63/KalshiBot4](https://github.com/CharlesC63/KalshiBot4/issues), sequenced into a coherent 6-to-10 week program.
**North star metric:** Brier score at Kalshi strikes (32, 70, 75, 80, 85, 90, 95°F), measured on a frozen 2023–2024 holdout. Every PR in this program is graded against it.

---

## Program objectives

1. **Build the honest measurement system first.** Do not ship a single calibration stage to production until the backtest can distinguish real skill from noise. Metrics correctness and data-pipeline coverage precede calibration work.
2. **Sequence stages so each gates on the previous.** Stage N ships only when it clears its acceptance threshold on held-out data against the Stage N-1 baseline.
3. **Keep production safe.** Shadow-deploy before every cutover. Auto-rollback on CRPS regression. No stage promotes without 2 weeks of shadow telemetry.
4. **Close observability gaps as they are discovered.** Silent fallbacks, pathological bound clips, and cosmetic noise get fixed *before* they mask real regressions in later stages.

---

## Issue inventory — all 12 open items

| # | Title | Type | Phase |
|---|---|---|---|
| [#2](https://github.com/CharlesC63/KalshiBot4/issues/2) | test_secrets.py fails without AWS_DEFAULT_REGION | bug (env) | 0 |
| [#3](https://github.com/CharlesC63/KalshiBot4/issues/3) | RuntimeWarning 'Mean of empty slice' in compute_grand_ensemble_pdf | bug (cosmetic) | 0 |
| [#4](https://github.com/CharlesC63/KalshiBot4/issues/4) | metrics.py uses Gaussian CRPS on non-Gaussian params | enhancement (high) | **1** |
| [#5](https://github.com/CharlesC63/KalshiBot4/issues/5) | Silent fallback from microclimate/regime EMOS to seasonal | enhancement | 2 |
| [#6](https://github.com/CharlesC63/KalshiBot4/issues/6) | GBM min_samples=500 hardcoded | enhancement | 4 |
| [#7](https://github.com/CharlesC63/KalshiBot4/issues/7) | predict_* API inconsistency (tuple vs CalibratedForecast) | documentation | 2 |
| [#8](https://github.com/CharlesC63/KalshiBot4/issues/8) | LightGBM 'X does not have valid feature names' warning | bug (cosmetic) | 0 |
| [#9](https://github.com/CharlesC63/KalshiBot4/issues/9) | Seasonal EMOS silently clips to bounds | enhancement | 1 |
| [#10](https://github.com/CharlesC63/KalshiBot4/issues/10) | test_on_fill date-dependent flake | bug (test) | 0 |
| [#11](https://github.com/CharlesC63/KalshiBot4/issues/11) | Synoptic HF-ASOS as backtest data source | enhancement (high) | **1** |
| [#12](https://github.com/CharlesC63/KalshiBot4/issues/12) | Maximalist data pipeline (ERA5, NBM, GOES, Kalshi historical + feed) | enhancement (high) | **1** |

No single issue is closed yet. The two calibration gates that currently block honest measurement are **#4 (metrics correctness)** and **#11 + #12 (data coverage)**. Everything else fits around those.

---

## Phased plan

The program splits into 6 phases. Phase 0 is pure hygiene. Phases 1–5 map to the 5 calibration stages, with data-pipeline and observability work fronted in Phase 1.

### Phase 0 — Hygiene & CI unblock (Week 0, ~1 day)

**Why first:** CI is currently red on main because of issue #10. That wastes a PR status check slot and trains everyone to ignore the test signal. Clear it before any calibration PR lands.

**Work items:**

- **#10** — `test_on_fill_parses_and_double_writes` date flake. Root cause: S3 partition key derives from `datetime.utcnow()` instead of the fill's `created_time`. One-line fix in `agents/trading/ws_handler.py` *or* pin the wall clock with `freezegun` in the test. **Prefer fixing the source** (ws_handler) since the bug is real — if a fill arrives at 23:59:50 UTC and is written to S3 at 00:00:01, it gets filed under the wrong day in prod. This is a production bug masquerading as a test flake.
- **#2** — `AWS_DEFAULT_REGION` env dependency. Add autouse fixture in `tests/shared/conftest.py` to set it to `us-east-1` when unset. 3-line change.
- **#3** — RuntimeWarning on all-NaN slice in `ensemble.py`. Wrap the `np.nanmean` call with `warnings.catch_warnings()` + `simplefilter("ignore", RuntimeWarning)` scoped to the NaN-safe branch. 5-line change.
- **#8** — LightGBM feature-name warning. Pass `feature_name=[...]` to `lightgbm.Dataset` constructor in `shared/calibration/v2/gbm.py`. 3-line change.

**Acceptance:** CI green on main for 48h without flakes. No open cosmetic warnings in pytest output.

**PR structure:** one hygiene PR bundling all four. Touches production code (ws_handler) — lift the scope lock for this narrow PR only, after user sign-off.

**Estimate:** Half a day of coding + 48h observation window.

---

### Phase 1 — Data pipeline + metrics correctness (Weeks 1–3)

**Why second:** The calibration stages are code-complete on main but cannot be measured honestly yet. Phase 1 makes the measurement system work. No Stage 1 PRs start until Phase 1 lands.

**Work items and ordering:**

#### 1.1 — Fix #4 first (half-day)

`metrics.py` must dispatch CRPS on `params.distribution_family`. Without this, Stage 5 (skewed-logistic / Student-t for KDEN/KLAX) will appear to regress versus Stage 4 because its fitted distribution's analytic CRPS is not what gets computed — the Gaussian closed form using the first two moments is. Fix order: add `crps_non_gaussian(params, obs)` in `shared/calibration/v2/distributions.py`, wire a registry into `metrics.py`, add unit tests covering each family, and re-run the integration test. One PR.

**Acceptance:** `tests/backtest/test_metrics.py::test_crps_matches_distribution_family` passes for gaussian, skewed-logistic, truncated-student-t.

#### 1.2 — #9 (half-day)

Seasonal EMOS bound-clip warning. Post-fit check emitting loguru WARNING when any coefficient is within 1% of its bound. Catches silent miscalibration from misconfigured configs or data bugs. Bundle into the same PR as #4 since both are calibration-library correctness fixes.

#### 1.3 — #11 Synoptic HF-ASOS backfill (Week 1–2, ~4 days)

All three tasks in the issue:
- `backfill_hf_asos.py` with rate-limit-aware batched pulls
- Short-lead (0–3h) CRPS metric in `compute_metrics.py`
- `--settlement-truth {hf_asos, iem_asos, auto}` flag in `simulate_pnl.py`

This unlocks honest Stage 2 acceptance gating for KMDW/KLAX/KDEN whose microclimate phenomena are sub-hourly. Also unlocks Stage 5 evaluation because non-Gaussian tail behavior manifests at sub-hourly resolution.

**Acceptance:** backfill pulls 2021–2025 for all 15 stations; HTML report shows populated short-lead CRPS block; P&L sim default settlement is `auto`.

#### 1.4 — #12 umbrella (Weeks 1–3, parallel-izable)

Five sub-tasks, each an independent PR:

- **Task A — ERA5 reanalysis** (~3 days). Upper-air covariate truth. Start here because it has no credential blocker besides CDS registration.
- **Task B — NBM archive** (~3 days). Operational baseline. Parallel with A.
- **Task D — Kalshi historical** (~2 days). Needs Kalshi API creds. Blocks Task E.
- **Task C — GOES-16 marine layer** (~3 days). KLAX-only scope. Can wait until Stage 2 KLAX.
- **Task E — Kalshi orderbook feed** (~2 days). Blocks on Task D and on auditing whether A2 logs orderbooks to S3 in prod.

**Sequencing inside Phase 1:**

```
Week 1: #4 + #9 (bundled PR) → Task A (ERA5) + Task B (NBM) in parallel → #11 (HF-ASOS)
Week 2: Task D (Kalshi historical) → Task E (Kalshi orderbook)
Week 3: Task C (GOES KLAX) — optional, can slip to Phase 2
```

**Phase 1 exit gate (hard requirement for Phase 2):**

- All of #2, #3, #4, #8, #9, #10, #11 closed
- #12 Tasks A, B, D, E closed (C can remain open if Stage 2 KLAX not yet started)
- Backtest HTML report renders CRPSS, Brier-at-strike, short-lead CRPS, PIT, reliability diagrams, P&L curve — all populated with real data from a minimum 2-year backfill
- CI nightly regression job wired (`scripts/backtest/ci_check.py`) against frozen 2023–2024 holdout
- **Honest v1 baseline numbers recorded** — this is the anchor. Every future stage's skill is measured against these numbers.

**Estimate:** 2.5–3 weeks assuming focused work. Long pole is ERA5 (CDS API is slow) and Kalshi orderbook backfill (rate limits).

---

### Phase 2 — Stage 1 seasonal (Week 3–4)

**Why third:** Stage 1 is the smallest calibration change that still produces a measurable CRPSS improvement, and it makes the `HARDCODED_BIAS_TABLE` in `settlement/intelligence.py` obsolete.

**Work items:**

- **Run backtest** for Stage 1 across all 15 stations, walk-forward fold, 2023–2024 holdout. Expected: +2–4% CRPSS vs v1.
- **#5** — silent fallback observability. Add `fallback_from` breadcrumb to `EMOSParamsV2` + Prometheus counter `kb4_emos_stage_fallback_total{station, target, from, to}`. This becomes load-bearing in Stage 2 but should ship alongside Stage 1 so the first production v2 stage has full telemetry from day one.
- **#7** — API consistency docs. Either add `predict_*_as_forecast()` wrappers or add a module-level example in each predict docstring. Low effort, unblocks future contributors.
- **Shadow deployment wiring** — new PR (this one *does* touch `agents/emos_refit/fit.py`, which was out of scope in the initial v2 PR). Agent 3 dual-writes v1 and v2-seasonal params to Redis on every refit. v2 writes go to new keys `emos_params:v2:{station}:{target}` and new S3 prefix `emos_params_v2/`. Agent 1 reads both and logs a comparison metric but publishes v1 downstream to Agent 2. **User sign-off required** before this PR — it lifts the scope lock.
- **Retire `HARDCODED_BIAS_TABLE`** — once Stage 1 is live on KPHX/KMIA/KDEN, the hardcoded point-shifts are worse than redundant. Same PR as the shadow wiring.
- **Stage 1 promotion** — after 2 weeks of shadow telemetry with no regression, flip A2 to read v2-seasonal params for the 3 historically-biased stations first, then the rest. Auto-rollback via A5 Decay Monitor if rolling-7d CRPS regresses >10%.

**Acceptance gate (hard):**

- Stage 1 CRPSS ≥ +2% vs v1 on held-out 2023–2024 data, all-station aggregate
- No per-station regression > 0.5% CRPS
- Brier-at-strike ≥ Stage 0 on at least 12 of 15 stations × 7 strikes
- PIT chi-squared p-value ≥ 0.05 on all stations (no new miscalibration)

**Estimate:** 1.5 weeks of work + 2 weeks of shadow observation.

---

### Phase 3 — Stage 2 microclimate (Weeks 5–7)

**Why fourth:** Stage 2 is where the per-city research pays off. KDEN/KLAX/KMDW/KMIA/KNYC each get their own feature spec layered onto Stage 1's seasonal baseline.

**Prerequisite:** Phase 2 complete AND #12 Tasks A (ERA5) + C (GOES) closed.

**Work items:**

- **Run Stage 2 backtest city-by-city** with ERA5 upper-air covariates and HF-ASOS truth
- **Promote city-by-city**, not all at once. Order by expected gain × confidence:
  1. KDEN (downslope is the clearest regime-based signal; ERA5 700mb wind is clean)
  2. KMDW (lake-breeze gate well-defined; HF-ASOS critical for onset detection)
  3. KLAX (needs GOES satellite data for best results — if Task C slipped, use ensemble 925hPa proxy as v1)
  4. KMIA (sea-breeze convergence; most complex feature spec)
  5. KNYC (UHI modulation; weakest signal, tightest strike distribution — hardest to show gain)
- Each city promotes on its own PR after its own 2-week shadow window.

**Acceptance gate (per city):**

- Stage 2 CRPSS ≥ +3% vs Stage 1 on held-out 2023–2024, per-station
- Short-lead (0–3h) CRPSS ≥ +5% (where microclimate signals live)
- Brier-at-strike improvement on at least 5 of 7 strikes
- No regression on other 10 non-overlap stations (they fall back to Stage 1)

**Estimate:** 2 weeks of work + 2 weeks × 5 cities of shadow observation (overlapping, not serial — budget 3–4 calendar weeks total).

---

### Phase 4 — Stage 3 regimes (Weeks 7–9)

**Why fifth:** Regime-dependent EMOS is useful only where regimes are atmospherically distinct and roughly balanced. Before writing the fit code, run the offline regime-balance sanity check (recommendation 6 from the calibration plan).

**Prerequisite:** Phase 3 complete for at least KDEN, KLAX, KMDW (the 3 stations with regime structure).

**Work items:**

- **Regime balance sanity check** (~2 days). Script that classifies every day of 2023–2024 per station using `detect_regime` and reports:
  - Regime distribution (must not be degenerate, e.g. 95%/5%)
  - Per-regime residual bias in observed temperature (must differ by ≥0.5°C mean across regimes to justify splitting)
- If balanced and distinct → proceed with Stage 3 fit; else → skip to Stage 4 for the non-qualifying stations.
- **Stage 3 fit** for qualifying (station, regime) pairs
- **Stage 3 backtest** with regime-stratified k-fold (ensures each regime is held out fairly)
- **Regime-aware shadow deployment** — Agent 3 fits per (station, regime) sets separately; Agent 1 classifies incoming forecasts and looks up the right param set

**Acceptance gate (per station):**

- Stage 3 CRPSS ≥ +2% vs Stage 2 on held-out data
- Each regime individually calibrated (PIT uniform per-regime, not just pooled)

**Estimate:** 2 weeks of work + 2 weeks of shadow.

---

### Phase 5 — Stage 4 EMOS-GB (Weeks 9–13)

**Why sixth:** EMOS-GB has the biggest headline CRPS gain but also the biggest infrastructure lift (Fargate migration, feature-name hygiene, min-samples tuning).

**Prerequisite:** Phases 2–4 complete for at least the 5 overlap cities. Minimum 2-year training archive established.

**Work items:**

- **Fargate migration** for Agent 3 (tracked separately; design doc exists at `shared/calibration/v2/fargate_migration.md`). Lambda cannot hold a LightGBM booster trained on 2+ years × 15 stations × full feature set. Must happen before Stage 4 deploys.
- **#6** — `GBMConfig.min_samples` per-station override. Required because KNYC has 25 years of history (can afford deeper trees) while KLAS has only 5 (must use smaller model).
- **Stage 4 fit** per station with proper feature-name-aware LightGBM Datasets
- **Stage 4 backtest** with leave-one-year-out validation (primary defense against overfit; walk-forward only as secondary)
- **Classical fallback validation** — every Stage 4 config must verify its fallback path to Stage 3 works under failure scenarios (LightGBM missing, training OOMs, <500 samples)

**Acceptance gate (per station):**

- Stage 4 CRPSS ≥ +5% vs Stage 3 on held-out 2023–2024
- Simulated Kalshi Sharpe improvement ≥ +0.2 vs Stage 3 (P&L sim with real orderbook — Task E required)
- Fallback path tested and triggers gracefully

**Estimate:** 3–4 weeks of work (including Fargate migration) + 3 weeks of shadow.

---

### Phase 6 — Stage 5 non-Gaussian (Weeks 12–14, overlaps with late Phase 5)

**Why last:** Smallest, most targeted stage. Only KDEN and KLAX where PIT diagnostics show U-shape under Gaussian assumption. Relatively self-contained.

**Prerequisite:** Phase 1 #4 closed (non-Gaussian CRPS correct). Phase 2 KDEN and KLAX complete (baseline to compare against).

**Work items:**

- **PIT diagnostic review** — verify KDEN and KLAX PIT histograms actually show non-Gaussian tails under Stage 4 params. If they don't, Stage 5 has no business shipping.
- **Stage 5 fit** — skewed-logistic or censored truncated Student-t, min-CRPS estimation
- **Stage 5 backtest** with Monte-Carlo CRPS (the correct CRPS for these distributions, now that #4 is fixed)
- **Kalshi strike Brier reevaluation** — because the tail shape differs, Brier at extreme strikes (95°F for KDEN in July, 32°F for KDEN in winter) may improve dramatically even if overall CRPS moves modestly

**Acceptance gate:**

- Stage 5 CRPSS ≥ +1% vs Stage 4 on KDEN and KLAX
- PIT histogram chi-squared p-value improves (i.e., distribution becomes more uniform)
- Brier at extreme strikes (>90th / <10th percentile of seasonal climatology) improves ≥3%

**Estimate:** 1.5 weeks of work + 2 weeks of shadow.

---

## Cross-cutting concerns

### Governance model per PR

Every calibration PR follows this pattern:

1. Backtest run with proposed change
2. HTML report committed under `scripts/backtest/reports/stageN/<date>/`
3. Acceptance gate table in PR description: metric, baseline, new value, delta, gate threshold, pass/fail
4. Shadow deployment (dual-write) before production cutover
5. Promotion PR separate from deployment PR — promotion is a config flag flip, not a code change

### Auto-rollback

Wired through Agent 5 (Decay Monitor). Conditions:

- Rolling 7-day CRPS regresses >10% vs v1 baseline on any station
- Rolling 7-day Brier-at-strike regresses >5% on any (station, strike) pair
- PIT chi-squared p-value < 0.01 for any station (severe miscalibration)

Trigger: flip Redis `emos_active_version` key back to `v1` for the affected stations, page on-call, file a GitHub issue with the evidence.

### Metric dashboards (required before any production promotion)

- CRPS per station, 7/30/90 day rolling
- Brier at each Kalshi strike per station
- PIT histogram per station (rendered daily)
- Stage fallback counter (from #5)
- Param drift per station (coefficient values over time, catches regime shifts)
- Realized P&L vs simulated P&L delta (catches discrepancies between backtest and live)

---

## Summary timeline

| Week | Phase | Deliverable |
|---|---|---|
| 0 | 0 | Hygiene PR: #2, #3, #8, #10. CI green. |
| 1 | 1 | #4 + #9 PR. Start #11 + #12 Tasks A, B. |
| 2 | 1 | #11 ships. #12 Task A (ERA5), B (NBM), D (Kalshi hist). |
| 3 | 1 | #12 Task E (orderbook), optionally C (GOES). Phase 1 exit gate. |
| 3 | 2 | Stage 1 backtest, #5, #7. Shadow wiring PR (user sign-off). |
| 4 | 2 | Stage 1 shadow observation starts. |
| 5 | 2 | Stage 1 promotion (KPHX/KMIA/KDEN first, retire HARDCODED_BIAS_TABLE). |
| 5 | 3 | Stage 2 KDEN backtest + shadow. |
| 6 | 3 | Stage 2 KMDW + KLAX backtest. |
| 7 | 3 | Stage 2 KMIA + KNYC backtest. |
| 7 | 4 | Stage 3 regime balance sanity check. |
| 8 | 4 | Stage 3 fit + backtest. |
| 9 | 4 | Stage 3 shadow. |
| 9 | 5 | Fargate migration starts. #6. |
| 10–11 | 5 | Stage 4 fit + backtest. |
| 12 | 5 | Stage 4 shadow. |
| 12 | 6 | Stage 5 PIT review + fit + backtest. |
| 13 | 5 | Stage 4 promotion. |
| 13 | 6 | Stage 5 shadow. |
| 14 | 6 | Stage 5 promotion. Program complete. |

**Total: 14 calendar weeks for full v2 program.**

Trim candidates if the timeline slips:
- Defer Task C (GOES) and use ensemble proxy at KLAX for Stage 2 v1 — saves 3 days
- Skip Stage 3 regimes for stations that fail the balance sanity check — saves 1–2 weeks
- Skip Stage 5 if Stage 4 PIT diagnostics are already uniform — saves 1.5 weeks

**Critical path (cannot trim):** Phase 0 → #4 → #11 → #12 Tasks A+B+D+E → Stage 1 shadow wiring → Stage 1 promotion. Anything after Stage 1 is gain, not obligation.

---

## Decision log — open questions to answer before Phase 1

1. **Is Agent 2 already logging Kalshi orderbook snapshots to S3?** Determines whether #12 Task E needs an upstream logging PR first or can just read from an existing prefix. **Action:** audit `agents/trading/` for S3 orderbook writes before Week 2.
2. **Who owns the Fargate migration design doc?** It exists but needs a DRI and a target date. Blocks Stage 4 regardless of backtest readiness.
3. **Do we want to retire the `HARDCODED_BIAS_TABLE` in `settlement/intelligence.py` in the same PR that promotes Stage 1, or in a separate cleanup PR?** Technical preference: same PR because the coexistence stacks corrections. User preference: maybe separate for rollback clarity. **Recommend: same PR.**
4. **Minimum shadow observation window.** Plan above says 2 weeks per stage. At 15 stations × daily max/min × ~6 refits/day, that is ~5400 shadow predictions per station per week — statistically sufficient. Shorten to 1 week only if user explicitly requests.
