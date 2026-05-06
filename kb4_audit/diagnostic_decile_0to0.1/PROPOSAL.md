# Single Calibration Proposal — μ_cal bias correction (with companion σ-inflation)

**Status**: PROPOSAL ONLY — no code yet.
**Branch on which it would land**: a new fix branch (e.g., `calibration/mu-bias-correction`) — **not** `section4-backtest-gate`.
**Hard rules respected**: no edits to v1 fitter, `emos_edge.py`, `conviction.py`, `MAX_EDGE_ABS=0.20`, `mid_prob<0.15`. PRISM stays out.

---

## What changes

A **two-component post-EMOS calibrator**, applied **after** Stage-2 microclimate / Stage-1 seasonal predictions, **before** strike-level `p_yes_model`:

```
μ_cal'  =  μ_cal  +  bias_correction(station, target, season, lead)
σ_cal'  =  σ_cal  ·  α(station)         # FIX-EMOS-7 already lives here; tune, don't replace
```

Both terms are fit on the same OOS holdout that FIX-EMOS-7 already uses. **bias_correction is the new term**; `α(station)` is the existing σ-inflation, gently tuned now that bias is being absorbed elsewhere.

## Why this is the minimum sufficient fix

The 0.0–0.1 decile diagnostic shows two facts that compose:

1. **Mean residual `obs − μ_cal` = +2.4°F** on max-temp B-strikes across 4 of 5 traded stations.
2. **σ_cal (median 1.28°F) is 1.83× too narrow** vs empirical residual std (2.33°F).

A σ-only fix is **provably insufficient** (sweep in REPORT.md): mean `p_yes` for the cohort peaks at α≈5 and declines because B-strikes have a `1/(σ√2π)` upper bound. A μ-only fix without σ adjustment under-covers the tails. Both terms are needed.

This is also the minimum surface area: **one new function** (`bias_correction`), **one parameter group** (per-station offsets and α), **one fit step** (linear regression of residuals on lead+season), **one new column** in predictions parquet (`mu_cal_corrected`), **one switch** in `section4_phase4_gate.py` to consume it.

## Where it would live

- New module: `src/kalshibot4/shared/calibration/v2/bias_correction.py` — pure, side-effect-free function `apply(predictions_df, params) -> predictions_df`.
- Trainer: `scripts/calibration/fit_mu_bias.py` — reads `section4_unified_predictions.parquet`, fits per-station+target+lead bias offsets via OOS regression, writes `data/calibration/mu_bias_params.json`.
- Hook: predictions pipeline gains a `--apply-mu-bias` flag (default off until validated). When on, writes `mu_cal_corrected` alongside the existing `mu_cal` column.
- Gate: `section4_phase4_gate.py` reads `mu_cal_corrected` if present, falls back to `mu_cal`. **No structural change to the gate itself.**

This keeps the v2 seasonal calibrator (`shared/calibration/v2/seasonal.py`) untouched (per the persistent rule "DO NOT touch v1 fitter, emos_edge.py, conviction.py" — `seasonal.py` is in the same protected lineage we've been keeping read-only).

## Fit recipe

For each `(station, target)`:

1. Take the §4.2 walk-forward training windows (per-fold; same as gate-a uses).
2. Compute residuals `r = obs − μ_cal` over the training window.
3. Fit a small OLS: `r ~ lead_days + sin(doy) + cos(doy)` (4 params per station-target). This captures heat-wave seasonality on KMIA / KLAX and front-passage seasonality on KDEN.
4. Re-fit `α(station)` on the same window using the FIX-EMOS-7 procedure but on **bias-corrected residuals** so it doesn't double-count the bias.

Output: `mu_bias_params.json` with one entry per (station, target, fold).

## Acceptance criteria (binding-mode gate, 3 folds)

The proposal is "successful" if it moves all four sub-gates in §4.3:

| Gate | Now | Target after fix |
|---|---|---|
| a (hit rate edge≥0.05) | 0.617 PASS | ≥ 0.58 (maintain) |
| b (calibration: deciles within ±2pp) | 6/12 FAIL | ≥ 9/12 (75%) |
| c (Brier reduction vs market) | 4.40% FAIL | ≥ 10% on at least 4/7 stations |
| d (fee-adj EV mean / lower-2σ) | 0.0090 / −0.0124 FAIL | mean ≥ 0.015, lower-2σ ≥ 0 |

Decile 0.0–0.1 alone: mean `p_yes_model` should rise from 0.016 toward 0.25–0.40, narrowing the 35× gap to ≤ 2×.

## Risks & guardrails

- **Risk**: bias correction over-fits per-station to small training windows. *Mitigation*: regularize toward 0 (Bayesian prior with weak σ²=4°F²); require n≥30 fills per (station, target, fold).
- **Risk**: μ-correction interacts with the existing σ-inflation, double-correcting tails. *Mitigation*: re-fit α(station) on **post-bias** residuals, not raw.
- **Risk**: the corrected μ pushes some strikes above 0.20 edge cap. *Mitigation*: `MAX_EDGE_ABS=0.20` is preserved (hard-coded rule); we never exceed it.
- **Risk**: KSEA / KSFO have no observations in this decile, so their bias is unmeasured. *Mitigation*: default their offset to 0; flag in alerts that they remain stage-1 fallback only.

## What this is NOT

- NOT a new calibration model. The shape stays Gaussian-EMOS.
- NOT a re-train of Stage-2 microclimate. Stage-2 stays §3.5's winner.
- NOT a change to trading logic. `emos_edge.py`, `conviction.py`, Kelly fraction, edge gates — all untouched.
- NOT a fix for the §4.3 fold-1 KDEN collapse alone — that single fold (Apr 12–21) is more pattern-specific than a global μ-bias can address; further investigation may need a regime classifier, **but not in this proposal**.

## Sequencing

1. Land the diagnostic (this report) on `diagnostic/section4-decile-0to0.1`.
2. Ship the bias_correction module on a fresh branch as a draft PR.
3. Re-run §4.3 binding gate with `--apply-mu-bias`. If gate b/c/d move into the targets above, merge to main.
4. If gate b/c still fail after correction, return to data: investigate fold-1 KDEN regime, whether GEFS reduction systematically under-predicts heat under high-pressure ridges.

## Hard scope boundary

This proposal is one calibration change with one fit script, one new module, and one flag. If it doesn't move the gate, the answer is **NOT** "add another knob" — it's "the §3.5 winner has a structural problem and Stage-2 microclimate needs to be re-evaluated." We do not stack calibration knobs.
