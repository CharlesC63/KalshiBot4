# Diagnostic: 0.0–0.1 Decile Slice (Gate-b BINDING mode)

**Branch**: `diagnostic/section4-decile-0to0.1` (planned commit; data sourced from `section4-backtest-gate` @ `d922f25`)
**Scope**: read-only diagnostic. **No model changes. No edits to v1 fitter, `emos_edge.py`, `conviction.py`, or v2 seasonal calibration.**
**Date**: 2026-05-06

---

## Executive Summary

The §4.3 BINDING-mode gate fails on calibration (gate b, c, d). The 0.0–0.1 reliability decile is the loudest tell:

| | Model | Empirical | Gap |
|---|---|---|---|
| Mean `p_yes_model` | **0.0162** | hit rate **0.5460** | **35× under-estimate** |
| Cohort size | 620 fills (across 3 folds) | | |

**Root cause (with arithmetic):** μ_cal runs **+2.4°F too cold** on max-temp targets in this slice; σ_cal (median 1.28°F) is **1.83× too narrow** vs the empirical residual std (2.33°F). σ-inflation alone cannot fix this — even at α=200×, mean `p_yes` for the cohort tops out at 0.012 because B-strikes have a built-in bracket-width upper bound. Bias correction (μ ← μ + 2.4°F) lifts mean `p_yes` ~10× to 0.153 — directionally right, not yet enough on its own.

**Conclusion:** the bottom-decile miscalibration is dominated by **forecast bias on max-temp under heat patterns**, not just dispersion error. Any single calibration proposal must include μ-correction, not σ-inflation alone.

---

## Cohort definition

- Source: `data/backtest/results/section4_replay/replay_results.parquet` after §4.1a-v2 recovery (commit `d922f25`)
- Filter: `dropped_reason is null` AND `0 ≤ p_yes_model < 0.1` AND fill_date ∈ any of fold 0/1/2 test windows
- 3 folds (binding mode): test windows 2026-04-05 → 2026-05-03
- Cohort: **n = 620** (fold 0: 262, fold 1: 252, fold 2: 106)
- All 620 are **target=max** (no min-targets land in this decile)

## Per-station summary (all 3 folds combined)

| station | n | obs_mean | μ_cal_mean | bias (obs−μ) °F | σ_cal_med °F | B-strike % | hit rate |
|---|---|---|---|---|---|---|---|
| KMIA | 209 | 83.28 | 80.45 | **+2.83** | 0.28 | 92.3% | 0.534 |
| KNYC | 145 | 64.08 | 63.45 | +0.63 | 1.64 | 98.6% | 0.724 |
| KDEN | 133 | 79.12 | 76.47 | **+2.66** | 1.78 | 90.2% | 0.308 |
| KMDW | 69 | 71.31 | 69.09 | **+2.22** | 1.64 | 97.1% | 0.565 |
| KLAX | 64 | 69.07 | 65.52 | **+3.54** | 1.25 | 87.5% | 0.656 |
| **all** | **620** | — | — | **+2.38** | **1.28** | ~93% | **0.546** |

(KSEA / KSFO have 0 fills in this decile — likely because their stage-1 σ_cal is wider, so very few of their probabilities round to <0.1.)

### Per-fold dispersion (KDEN is fold-1-driven)

- KDEN fold 0: n=18, hit=1.00; fold 1: n=104, hit=0.135; fold 2: n=11, hit=0.818 — single fold (Apr 12–21) drove KDEN's poor hit rate. Likely a single weather pattern (front passage) that all KDEN max strikes missed.
- KMIA: fold 0 hit=0.547, fold 1 hit=0.415, fold 2 hit=0.778 — consistent under-confidence across folds.
- KNYC fold 0 hit=**0.859** drives the fold-0 calibration anomaly.

## Why σ-inflation alone CANNOT fix this

The §4 gate's `p_yes_model` formula uses `norm.cdf` for T-strikes and `Φ((K+0.5-μ)/σ) − Φ((K-0.5-μ)/σ)` for B-strikes. B-strikes are 93% of this decile and have a **built-in upper bound**:

```
p_max_B  ≈  1 / (σ · √(2π))   when |K-μ| is large
```

i.e. as σ→∞, `p_yes_model → 0`. Sweep on n=149 enriched subset:

| α (σ multiplier) | mean p_yes | max p_yes |
|---|---|---|
| 1.0 | 0.0161 | 0.0999 |
| 2.0 | 0.0435 | 0.1497 |
| 5.0 | 0.0526 | 0.3390 |
| 10.0 | 0.0414 | 0.4178 |
| 50.0 | 0.0181 | 0.4834 |
| 200.0 | 0.0121 | 0.4959 |

Mean `p_yes` peaks at α≈5× then **declines**. Empirical hit rate is 0.678 on this subset — unreachable via σ alone.

## μ-bias correction works

Same n=149 subset with μ ← μ + 2.4°F (the empirical residual mean):

| α | mean p_yes | max p_yes |
|---|---|---|
| 1.0 | **0.1533** (≈10× lift) | 0.9257 |
| 1.5 | 0.1344 | 0.7678 |
| 2.0 | 0.1211 | 0.6304 |

The decile starts to populate honestly: mean p_yes lifts ~10× toward the 0.5–0.7 range. Pairing with **moderate** σ-inflation (α≈1.5–2.0) prevents tail blow-out at high p_yes.

## What this is — and isn't

This is a **diagnostic slice**. It does not propose a fix. Findings stand on their own:

- The §4.3 binding gate fail is **not noise** — it is a real, station-resolvable forecast bias.
- The bias direction (μ_cal under-predicts max temps) is consistent across 4/5 stations.
- σ_cal under-dispersion is real but secondary; it's already detected by FIX-EMOS-7 σ-inflation but cannot remedy the bias.
- The §3.5 winner (Stage-2 microclimate) carries this bias forward; Stage-2 was selected on a CRPS-only gate that does not penalize bias on extreme-tail strike strikes.

## Artifacts

- `cohort_enriched.parquet` (149 rows where merge with predictions succeeded)
- `per_station_summary.csv`
- `REPORT.md` (this file)

## What stays out of scope here

- No edits to `emos_edge.py`, `conviction.py`, v1 fitter, `MAX_EDGE_ABS=0.20`, or `mid_prob<0.15`.
- No PRISM.
- No model retraining.

The single calibration proposal (next deliverable) builds on this evidence.
