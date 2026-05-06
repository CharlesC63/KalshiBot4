"""§4.3 Phase 4 gate report — single-fold interim mode.

Produces JSON, HTML, and reliability diagram PNG covering the four §4.3 gates:

  (a) Hit rate ≥58% on edge≥+0.05 trades, ≥3 folds, ≥30 trades each
      (PRECONDITION will FAIL with single-fold interim corpus — documented)
  (b) Calibration ±2% in deciles with ≥20 samples
  (c) Brier ≥15% relative reduction vs naive ensemble (per-station)
  (d) Fee-adjusted EV >0 with ≥2σ confidence

Reads:
  - replay_results.parquet           (5,824 rows; 4,371 kept, 1,453 audit drops)
  - per_fold_metrics.parquet         (1 row, 17 cols)
  - per_fold_summary.json            (single-fold reliability table)
  - section4_unified_predictions.parquet
        (used to source raw ensemble_mean/ensemble_std for gate (c) naive
         baseline; layered with stage4 > stage2 > stage1 like replay_fills)

Writes:
  - phase4_gate_report.json
  - phase4_gate_report.html
  - reliability_diagram.png

Per-task constraints:
  * Reads-only on `simulate_pnl.py`, `replay_fills.py`, `folds.py`,
    `aggregate_replay_by_fold.py`, `metrics.py`, `baselines.py`,
    `section4_concat_predictions.py`. (We import `baselines.raw_ensemble`
    and use scipy.stats.norm directly for the threshold-CDF; we do NOT
    modify those modules.)
  * Decision logic / `MAX_EDGE_ABS` / `mid_prob<0.15` / v1 fitter not touched.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import norm

# We do NOT modify baselines.py / metrics.py; we re-implement the threshold
# CDF locally via scipy.stats.norm (matching baselines.raw_ensemble +
# metrics.brier_score semantics: P(T>threshold) = 1 - Φ(z)).


# ---------------------------------------------------------------------------
# Constants & dataclasses
# ---------------------------------------------------------------------------

EPSILON = 0.01  # matches metrics.py / baselines.py

PRIMARY_TEAL = "#20808D"
SECONDARY_TERRA = "#A84B2F"
ERROR_MAGENTA = "#A12C7B"
TEXT_COLOR = "#28251D"
TEXT_MUTED = "#7A7974"
BORDER = "#D4D1CA"
BACKGROUND = "#F7F6F2"
SURFACE = "#F9F8F5"
WARNING = "#964219"
SUCCESS = "#437A22"


@dataclass
class GateResult:
    name: str
    verdict: str  # PASS | FAIL | MARGINAL | PRECONDITION_FAIL
    headline: str
    payload: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Predictions loader (mirrors replay_fills.load_predictions precedence;
# we ONLY use the loader here for gate (c) naive baseline lookup).
# ---------------------------------------------------------------------------


def _load_predictions_layered(
    primary: Path,
    repo_root: Path,
) -> pd.DataFrame:
    """Layer primary > stage4 > stage2 > stage1 like replay_fills.py.

    Returns a frame with columns
    ``[settlement_date, station, target, ensemble_mean, ensemble_std, __src]``.
    """
    fallback_stage4 = (
        repo_root
        / "data/backtest/results/stage4_full_2yr_v7_tw365_with_2026/predictions.parquet"
    )
    fallback_stage2 = (
        repo_root
        / "data/backtest/results/phase3_20260504_stage2_fixed/stage2_microclimate/predictions.parquet"
    )
    fallback_stage1 = (
        repo_root
        / "data/backtest/results/phase2_20260504/stage1_seasonal/predictions.parquet"
    )

    frames: list[pd.DataFrame] = []
    if primary is not None and Path(primary).exists():
        df_p = pd.read_parquet(primary)
        df_p["__src"] = df_p["source"] if "source" in df_p.columns else "primary"
        df_p["__rank"] = 0
        frames.append(df_p)
    if fallback_stage4.exists():
        df4 = pd.read_parquet(fallback_stage4)
        df4["__src"] = "stage4"
        df4["__rank"] = 1
        frames.append(df4)
    if fallback_stage2.exists():
        df2 = pd.read_parquet(fallback_stage2)
        df2["__src"] = "stage2"
        df2["__rank"] = 2
        frames.append(df2)
    if fallback_stage1.exists():
        df1 = pd.read_parquet(fallback_stage1)
        df1["__src"] = "stage1"
        df1["__rank"] = 3
        frames.append(df1)

    if not frames:
        raise FileNotFoundError(
            "No predictions parquets available (primary + fallbacks all missing)."
        )

    cat = pd.concat(frames, ignore_index=True, sort=False)
    cat["settlement_date"] = pd.to_datetime(cat["date"]).dt.strftime("%Y-%m-%d")
    cat = cat.sort_values(["station", "settlement_date", "target", "__rank"])
    cat = cat.drop_duplicates(
        subset=["station", "settlement_date", "target"], keep="first"
    )
    return cat[
        [
            "settlement_date",
            "station",
            "target",
            "ensemble_mean",
            "ensemble_std",
            "mu_cal",
            "sigma_cal",
            "__src",
        ]
    ].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Probability helpers — match replay_fills semantics for B/T strikes.
# ---------------------------------------------------------------------------


def _prob_above(mu: np.ndarray, sigma: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """P(T > threshold) under N(mu, sigma)."""
    sigma = np.maximum(sigma, EPSILON)
    return 1.0 - norm.cdf(threshold, loc=mu, scale=sigma)


def _prob_between(
    mu: np.ndarray,
    sigma: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """P(lower < T ≤ upper) — both inclusive interpretation matches replay_fills."""
    sigma = np.maximum(sigma, EPSILON)
    return norm.cdf(upper, loc=mu, scale=sigma) - norm.cdf(
        lower, loc=mu, scale=sigma
    )


def _model_p_yes_naive(
    strike: float,
    strike_type: str,
    mu: float,
    sigma: float,
) -> float:
    """Naive p(YES) under raw-ensemble Gaussian.

    Mirrors the YES interpretation used in replay_fills:
      - T strikes (above): YES if T > strike
      - B strikes (between): YES if lower < T ≤ upper. We approximate by a
        symmetric ±0.5°F window around the strike (Kalshi B-strike convention)
        — same as replay_fills._prob_between's call site uses strike±0.5.

    For the gate-(c) Brier comparison we only need a consistent definition
    that matches what `is_winner` is computed against; because settlements
    are joined identically in replay, the only relevant variable is which
    (mu, sigma) we plug in (raw vs calibrated).
    """
    sigma = max(float(sigma), EPSILON)
    if strike_type == "T":
        return float(1.0 - norm.cdf(strike, loc=mu, scale=sigma))
    # B-strike — between (strike-0.5, strike+0.5]
    lower = strike - 0.5
    upper = strike + 0.5
    return float(
        norm.cdf(upper, loc=mu, scale=sigma) - norm.cdf(lower, loc=mu, scale=sigma)
    )


# ---------------------------------------------------------------------------
# Gate (a) — Hit rate at edge ≥ +0.05
# ---------------------------------------------------------------------------


def evaluate_gate_a(
    replay_kept: pd.DataFrame,
    per_fold: pd.DataFrame,
    *,
    threshold: float,
    min_folds: int,
    min_trades_per_fold: int,
    interim_mode: bool,
) -> GateResult:
    """Gate (a): hit rate ≥58% on edge≥+0.05 trades, ≥3 folds, ≥30 trades each."""

    n_folds = len(per_fold)
    qualifying = per_fold[per_fold["n_trades_test"] >= min_trades_per_fold]
    n_qualifying = len(qualifying)

    # Aggregate hit rate at edge ≥ +0.05 across qualifying folds.
    if n_qualifying > 0:
        # Re-derive from replay rows whose fill_ts.date() falls in any
        # qualifying fold's [test_start, test_end] inclusive window.
        replay_kept = replay_kept.copy()
        replay_kept["fill_date"] = pd.to_datetime(
            replay_kept["fill_ts"]
        ).dt.date.astype(str)
        masks = []
        for _, row in qualifying.iterrows():
            ts = str(row["test_start"])
            te = str(row["test_end"])
            masks.append((replay_kept["fill_date"] >= ts) & (replay_kept["fill_date"] <= te))
        union_mask = masks[0]
        for m in masks[1:]:
            union_mask = union_mask | m
        in_test = replay_kept[union_mask].copy()
        in_test = in_test[in_test["is_winner"].notna()]
        edge_mask = in_test["edge"] >= 0.05
        n_at_edge = int(edge_mask.sum())
        n_winners_at_edge = int((edge_mask & (in_test["is_winner"] == True)).sum())  # noqa: E712
        agg_hit_rate = (
            n_winners_at_edge / n_at_edge if n_at_edge > 0 else float("nan")
        )

        # Overall hit rate across qualifying folds (not edge-filtered).
        n_total = len(in_test)
        n_winners_total = int((in_test["is_winner"] == True).sum())  # noqa: E712
        overall_hit = n_winners_total / n_total if n_total > 0 else float("nan")
    else:
        n_at_edge = 0
        n_winners_at_edge = 0
        agg_hit_rate = float("nan")
        n_total = 0
        n_winners_total = 0
        overall_hit = float("nan")

    passes_threshold_if_lifted = (
        not math.isnan(agg_hit_rate) and agg_hit_rate >= threshold
    )
    precondition_met = n_qualifying >= min_folds

    if interim_mode and not precondition_met:
        verdict = "PRECONDITION_FAIL"
        reason = (
            f"n_qualifying_folds={n_qualifying} < required {min_folds}; "
            f"single-fold interim mode active per §4.1a-v2 fallback."
        )
    elif not precondition_met:
        verdict = "FAIL"
        reason = (
            f"Precondition unmet: only {n_qualifying} qualifying folds, "
            f"need ≥{min_folds}."
        )
    elif passes_threshold_if_lifted:
        verdict = "PASS"
        reason = (
            f"hit_rate={agg_hit_rate:.4f} ≥ {threshold:.2f} on "
            f"{n_at_edge} edge≥+0.05 trades across {n_qualifying} folds."
        )
    else:
        verdict = "FAIL"
        reason = (
            f"hit_rate={agg_hit_rate:.4f} < {threshold:.2f} on "
            f"{n_at_edge} edge≥+0.05 trades."
        )

    headline = f"hit_rate@edge≥0.05 = {agg_hit_rate:.4f} (n={n_at_edge})"
    payload: dict[str, Any] = {
        "verdict": verdict,
        "threshold": threshold,
        "value": (None if math.isnan(agg_hit_rate) else round(agg_hit_rate, 6)),
        "n_folds": n_folds,
        "n_qualifying_folds": n_qualifying,
        "min_required_folds": min_folds,
        "min_trades_per_fold": min_trades_per_fold,
        "trades_at_edge_ge_005": n_at_edge,
        "winners_at_edge_ge_005": n_winners_at_edge,
        "overall_trades": n_total,
        "overall_winners": n_winners_total,
        "overall_hit_rate": (None if math.isnan(overall_hit) else round(overall_hit, 6)),
        "passes_threshold_if_lifted": bool(passes_threshold_if_lifted),
        "precondition_met": bool(precondition_met),
        "reason": reason,
        "math": (
            f"{n_winners_total}/{n_total} = "
            f"{(overall_hit if not math.isnan(overall_hit) else float('nan')):.4f} overall hit; "
            f"{n_winners_at_edge}/{n_at_edge} = "
            f"{(agg_hit_rate if not math.isnan(agg_hit_rate) else float('nan')):.4f} at edge≥0.05"
        ),
    }

    return GateResult(
        name="gate_a_hit_rate", verdict=verdict, headline=headline, payload=payload
    )


# ---------------------------------------------------------------------------
# Gate (b) — Calibration ±2% in deciles with ≥20 samples
# ---------------------------------------------------------------------------


def evaluate_gate_b(
    replay_kept: pd.DataFrame,
    per_fold: pd.DataFrame,
    *,
    tolerance: float,
    min_samples: int,
    interim_mode: bool,
    min_folds: int = 3,
    min_trades_per_fold: int = 30,
) -> GateResult:
    """Gate (b): calibration |empirical-predicted| ≤ tolerance per qualifying decile."""

    qualifying = per_fold[per_fold["n_trades_test"] >= min_trades_per_fold]
    n_qualifying = len(qualifying)

    # Restrict to test windows of qualifying folds; fall back to no-restriction
    # only if zero folds qualify (degenerate empty corpus — should not happen).
    df = replay_kept.copy()
    df["fill_date"] = pd.to_datetime(df["fill_ts"]).dt.date.astype(str)
    if n_qualifying > 0:
        masks = []
        for _, row in qualifying.iterrows():
            ts = str(row["test_start"])
            te = str(row["test_end"])
            masks.append((df["fill_date"] >= ts) & (df["fill_date"] <= te))
        union = masks[0]
        for m in masks[1:]:
            union = union | m
        df = df[union]
    df = df[df["is_winner"].notna()].copy()
    df["is_winner_int"] = df["is_winner"].astype(bool).astype(int)

    edges = np.linspace(0.0, 1.0, 11)
    decile_rows: list[dict[str, Any]] = []
    failing: list[dict[str, Any]] = []
    qualifying_decile_count = 0

    for i in range(10):
        lo = edges[i]
        hi = edges[i + 1]
        if i < 9:
            mask = (df["p_yes_model"] >= lo) & (df["p_yes_model"] < hi)
        else:
            mask = (df["p_yes_model"] >= lo) & (df["p_yes_model"] <= hi)
        sub = df[mask]
        n = int(len(sub))
        if n > 0:
            mean_p = float(sub["p_yes_model"].mean())
            emp = float(sub["is_winner_int"].mean())
            gap = abs(emp - mean_p)
        else:
            mean_p = None
            emp = None
            gap = None
        qualifies = n >= min_samples
        meets = qualifies and (gap is not None and gap <= tolerance)
        if qualifies:
            qualifying_decile_count += 1
            if not meets:
                failing.append(
                    {
                        "bin_lower": round(lo, 4),
                        "bin_upper": round(hi, 4),
                        "n": n,
                        "mean_p_yes_model": round(mean_p, 6),
                        "empirical_hit_rate": round(emp, 6),
                        "gap": round(gap, 6),
                    }
                )
        decile_rows.append(
            {
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "n": n,
                "mean_p_yes_model": (None if mean_p is None else round(mean_p, 6)),
                "empirical_hit_rate": (None if emp is None else round(emp, 6)),
                "gap": (None if gap is None else round(gap, 6)),
                "qualifies": bool(qualifies),
                "meets_2pct": bool(meets),
            }
        )

    n_failing = len(failing)
    if qualifying_decile_count == 0:
        verdict = "FAIL"
        reason = "No deciles qualified (n≥20)."
    elif n_failing == 0:
        verdict = "PASS"
        reason = (
            f"All {qualifying_decile_count} qualifying deciles within "
            f"±{tolerance:.0%}."
        )
    elif n_failing == 1 and 0.02 < failing[0]["gap"] <= 0.03:
        verdict = "MARGINAL"
        reason = (
            f"1 qualifying decile gap in (2%, 3%] band: "
            f"gap={failing[0]['gap']:.4f}."
        )
    else:
        verdict = "FAIL"
        reason = (
            f"{n_failing} of {qualifying_decile_count} qualifying deciles "
            f"exceed ±{tolerance:.0%}."
        )

    if interim_mode and n_qualifying < min_folds:
        # Append caveat but DO NOT soften verdict.
        reason += (
            f" [interim caveat] Only {n_qualifying} qualifying fold(s); "
            f"§4.3 spec calls for ≥{min_folds}."
        )

    headline = (
        f"{n_failing} failing decile(s) of {qualifying_decile_count} qualifying"
    )
    payload = {
        "verdict": verdict,
        "tolerance": tolerance,
        "min_samples": min_samples,
        "n_qualifying_folds": n_qualifying,
        "qualifying_decile_count": qualifying_decile_count,
        "failing_decile_count": n_failing,
        "decile_table": decile_rows,
        "failing_deciles": failing,
        "reason": reason,
    }

    return GateResult(
        name="gate_b_calibration", verdict=verdict, headline=headline, payload=payload
    )


# ---------------------------------------------------------------------------
# Gate (c) — Brier ≥15% relative reduction vs naive ensemble (per-station)
# ---------------------------------------------------------------------------


def evaluate_gate_c(
    replay_kept: pd.DataFrame,
    per_fold: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    relative_reduction: float,
    interim_mode: bool,
    min_folds: int = 3,
    min_trades_per_fold: int = 30,
) -> GateResult:
    """Gate (c): per-station relative Brier reduction ≥ relative_reduction."""

    qualifying = per_fold[per_fold["n_trades_test"] >= min_trades_per_fold]
    n_qualifying = len(qualifying)

    df = replay_kept.copy()
    df["fill_date"] = pd.to_datetime(df["fill_ts"]).dt.date.astype(str)
    if n_qualifying > 0:
        masks = []
        for _, row in qualifying.iterrows():
            ts = str(row["test_start"])
            te = str(row["test_end"])
            masks.append((df["fill_date"] >= ts) & (df["fill_date"] <= te))
        union = masks[0]
        for m in masks[1:]:
            union = union | m
        df = df[union]
    df = df[df["is_winner"].notna()].copy()

    # Join naive baseline (raw ensemble_mean / ensemble_std).
    pred_lookup = predictions[
        ["settlement_date", "station", "target", "ensemble_mean", "ensemble_std"]
    ].copy()
    df = df.merge(
        pred_lookup,
        on=["settlement_date", "station", "target"],
        how="left",
    )
    naive_present = df["ensemble_mean"].notna() & df["ensemble_std"].notna()
    df_full = df.copy()
    df = df[naive_present].copy()

    # Compute v4 p(YES) — already in replay as p_yes_model (uses mu_cal/sigma_cal).
    # Compute naive p(YES) under raw ensemble.
    p_naive: list[float] = []
    for _, row in df.iterrows():
        p_naive.append(
            _model_p_yes_naive(
                strike=float(row["strike"]),
                strike_type=str(row["strike_type"]),
                mu=float(row["ensemble_mean"]),
                sigma=float(row["ensemble_std"]),
            )
        )
    df["p_yes_naive"] = p_naive
    df["is_winner_int"] = df["is_winner"].astype(bool).astype(int)

    per_station: list[dict[str, Any]] = []
    pass_count = 0
    fail_count = 0
    overall_v4_brier_terms: list[float] = []
    overall_naive_brier_terms: list[float] = []

    for station, sub in df.groupby("station"):
        n = int(len(sub))
        if n == 0:
            continue
        v4_brier = float(((sub["is_winner_int"] - sub["p_yes_model"]) ** 2).mean())
        naive_brier = float(((sub["is_winner_int"] - sub["p_yes_naive"]) ** 2).mean())
        if naive_brier > 0:
            rel_red = (naive_brier - v4_brier) / naive_brier
        else:
            rel_red = float("nan")
        passes = (
            (not math.isnan(rel_red))
            and rel_red >= relative_reduction
            and naive_brier > 0
        )
        if passes:
            pass_count += 1
        else:
            fail_count += 1
        per_station.append(
            {
                "station": station,
                "n": n,
                "v4_brier": round(v4_brier, 6),
                "naive_brier": round(naive_brier, 6),
                "relative_reduction": (
                    None if math.isnan(rel_red) else round(rel_red, 6)
                ),
                "threshold": relative_reduction,
                "passes": bool(passes),
            }
        )
        overall_v4_brier_terms.extend(
            ((sub["is_winner_int"] - sub["p_yes_model"]) ** 2).tolist()
        )
        overall_naive_brier_terms.extend(
            ((sub["is_winner_int"] - sub["p_yes_naive"]) ** 2).tolist()
        )

    overall_v4 = (
        float(np.mean(overall_v4_brier_terms)) if overall_v4_brier_terms else float("nan")
    )
    overall_naive = (
        float(np.mean(overall_naive_brier_terms))
        if overall_naive_brier_terms
        else float("nan")
    )
    if overall_naive > 0 and not math.isnan(overall_v4):
        overall_rel_red = (overall_naive - overall_v4) / overall_naive
    else:
        overall_rel_red = float("nan")

    if fail_count == 0 and pass_count > 0:
        verdict = "PASS"
        reason = (
            f"All {pass_count} stations met ≥{relative_reduction:.0%} relative "
            f"Brier reduction."
        )
    elif pass_count == 0:
        verdict = "FAIL"
        reason = "No stations met the relative-reduction threshold."
    else:
        verdict = "FAIL"
        reason = (
            f"{fail_count} of {pass_count + fail_count} stations failed the "
            f"≥{relative_reduction:.0%} threshold."
        )

    if interim_mode and n_qualifying < min_folds:
        reason += (
            f" [interim caveat] Computed over {n_qualifying} qualifying "
            f"fold(s); §4.3 spec calls for ≥{min_folds}."
        )

    n_dropped_no_naive = int((~naive_present).sum())
    headline = (
        f"overall rel-reduction = {overall_rel_red:+.4f}; "
        f"{pass_count} pass / {fail_count} fail (per-station)"
    )
    payload = {
        "verdict": verdict,
        "threshold": relative_reduction,
        "n_qualifying_folds": n_qualifying,
        "rows_with_naive_baseline": int(naive_present.sum()),
        "rows_dropped_no_naive_baseline": n_dropped_no_naive,
        "rows_in_test_window": int(len(df_full)),
        "overall_v4_brier": (None if math.isnan(overall_v4) else round(overall_v4, 6)),
        "overall_naive_brier": (
            None if math.isnan(overall_naive) else round(overall_naive, 6)
        ),
        "overall_relative_reduction": (
            None if math.isnan(overall_rel_red) else round(overall_rel_red, 6)
        ),
        "stations_pass": pass_count,
        "stations_fail": fail_count,
        "per_station": per_station,
        "reason": reason,
        "math": (
            "v4 Brier = mean((is_winner − p_yes_model)^2) using mu_cal/sigma_cal; "
            "naive Brier = mean((is_winner − p_yes_naive)^2) where p_yes_naive "
            "uses ensemble_mean/ensemble_std (raw ensemble, no calibration); "
            "relative_reduction = (naive_brier − v4_brier) / naive_brier."
        ),
    }

    return GateResult(
        name="gate_c_brier_reduction", verdict=verdict, headline=headline, payload=payload
    )


# ---------------------------------------------------------------------------
# Gate (d) — Fee-adjusted EV >0 with ≥2σ confidence
# ---------------------------------------------------------------------------


def evaluate_gate_d(
    replay_kept: pd.DataFrame,
    per_fold: pd.DataFrame,
    *,
    sigma: float,
    interim_mode: bool,
    min_folds: int = 3,
    min_trades_per_fold: int = 30,
) -> GateResult:
    """Gate (d): aggregate fee-adjusted EV per contract > 0 with ≥2σ CI bound > 0."""

    qualifying = per_fold[per_fold["n_trades_test"] >= min_trades_per_fold]
    n_qualifying = len(qualifying)

    df = replay_kept.copy()
    df["fill_date"] = pd.to_datetime(df["fill_ts"]).dt.date.astype(str)
    if n_qualifying > 0:
        masks = []
        for _, row in qualifying.iterrows():
            ts = str(row["test_start"])
            te = str(row["test_end"])
            masks.append((df["fill_date"] >= ts) & (df["fill_date"] <= te))
        union = masks[0]
        for m in masks[1:]:
            union = union | m
        df = df[union]
    df = df[df["is_winner"].notna()].copy()

    # Fee-adjusted EV per contract per fill = pnl_net_fees_dollars / count_fp.
    # `count_fp` is contracts on this fill; pnl is already net of fees.
    cf = df["count_fp"].astype(float).to_numpy()
    pnl = df["pnl_net_fees_dollars"].astype(float).to_numpy()
    valid = (cf > 0) & np.isfinite(pnl) & np.isfinite(cf)
    ev = pnl[valid] / cf[valid]

    n = int(ev.size)
    if n == 0:
        mean_ev = float("nan")
        std_ev = float("nan")
        sem = float("nan")
        t_stat = float("nan")
        lower_2 = float("nan")
        lower_95 = float("nan")
        lower_99 = float("nan")
        passes_2sigma = False
        verdict = "FAIL"
        reason = "No valid trades for EV computation."
    else:
        mean_ev = float(np.mean(ev))
        std_ev = float(np.std(ev, ddof=1)) if n > 1 else 0.0
        sem = std_ev / math.sqrt(n) if n > 0 else float("nan")
        t_stat = mean_ev / sem if sem > 0 else float("inf")
        lower_2 = mean_ev - sigma * sem  # 2σ requirement (per spec)
        lower_95 = mean_ev - 1.96 * sem
        lower_99 = mean_ev - 2.576 * sem
        passes_2sigma = (mean_ev > 0) and (lower_2 >= 0)
        if passes_2sigma:
            verdict = "PASS"
            reason = (
                f"mean_ev={mean_ev:.4f} > 0 AND lower CI at {sigma:.1f}σ "
                f"({lower_2:.4f}) ≥ 0."
            )
        elif mean_ev > 0 and lower_95 >= 0:
            # Positive at 1.96σ but not at requested sigma — MARGINAL.
            verdict = "MARGINAL"
            reason = (
                f"mean_ev={mean_ev:.4f} > 0 but lower CI at {sigma:.1f}σ "
                f"({lower_2:.4f}) < 0 (95% CI lower {lower_95:.4f} ≥ 0)."
            )
        else:
            verdict = "FAIL"
            reason = (
                f"mean_ev={mean_ev:.4f}, lower CI at {sigma:.1f}σ "
                f"({lower_2:.4f}) < 0."
            )

    # Two-sided p-value approximation under normal assumption (large-n).
    p_value = (
        float(2 * (1 - norm.cdf(abs(t_stat)))) if math.isfinite(t_stat) else float("nan")
    )

    if interim_mode and n_qualifying < min_folds:
        reason += (
            f" [interim caveat] Computed over {n_qualifying} qualifying "
            f"fold(s); §4.3 spec calls for ≥{min_folds}."
        )

    headline = (
        f"mean EV/contract = ${mean_ev:.4f}, "
        f"lower {sigma:.1f}σ = ${lower_2:.4f} (n={n})"
    )
    payload = {
        "verdict": verdict,
        "n_qualifying_folds": n_qualifying,
        "n_trades": n,
        "mean_ev": (None if math.isnan(mean_ev) else round(mean_ev, 6)),
        "stddev_ev": (None if math.isnan(std_ev) else round(std_ev, 6)),
        "sem": (None if math.isnan(sem) else round(sem, 6)),
        "t_stat": (None if not math.isfinite(t_stat) else round(t_stat, 6)),
        "p_value": (None if math.isnan(p_value) else round(p_value, 6)),
        "lower_ci_2sigma": (None if math.isnan(lower_2) else round(lower_2, 6)),
        "lower_ci_95pct": (None if math.isnan(lower_95) else round(lower_95, 6)),
        "lower_ci_99pct": (None if math.isnan(lower_99) else round(lower_99, 6)),
        "sigma_for_gate": sigma,
        "passes_2sigma": bool(passes_2sigma),
        "reason": reason,
        "math": (
            "EV per contract per fill = pnl_net_fees_dollars / count_fp; "
            "aggregate mean across fills, "
            "SEM = stddev / sqrt(n), "
            f"lower CI at {sigma:.1f}σ = mean − {sigma:.1f}·SEM."
        ),
    }
    return GateResult(
        name="gate_d_fee_adjusted_ev", verdict=verdict, headline=headline, payload=payload
    )


# ---------------------------------------------------------------------------
# Reliability diagram (PNG)
# ---------------------------------------------------------------------------


def render_reliability_diagram(
    decile_table: list[dict[str, Any]],
    p_yes_distribution: np.ndarray,
    output_path: Path,
    *,
    tolerance: float = 0.02,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # Left panel — reliability scatter.
    axL.plot([0, 1], [0, 1], color=BORDER, linestyle="--", linewidth=1.2, zorder=1)
    qual_x: list[float] = []
    qual_y: list[float] = []
    qual_n: list[int] = []
    qual_pass: list[bool] = []
    for row in decile_table:
        if row.get("mean_p_yes_model") is None or row.get("empirical_hit_rate") is None:
            continue
        if not row.get("qualifies"):
            continue
        qual_x.append(row["mean_p_yes_model"])
        qual_y.append(row["empirical_hit_rate"])
        qual_n.append(row["n"])
        qual_pass.append(row["meets_2pct"])

    if qual_x:
        sizes = [max(40, n * 1.4) for n in qual_n]
        colors = [PRIMARY_TEAL if p else ERROR_MAGENTA for p in qual_pass]
        axL.scatter(
            qual_x, qual_y, s=sizes, c=colors, alpha=0.85, edgecolors="white",
            linewidths=1.3, zorder=3,
        )
        for x, y, n in zip(qual_x, qual_y, qual_n):
            axL.annotate(
                f"n={n}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 10),
                fontsize=8,
                ha="center",
                color=TEXT_MUTED,
            )

    # Non-qualifying deciles in muted gray (≥1 sample but <min_samples).
    nq_x: list[float] = []
    nq_y: list[float] = []
    for row in decile_table:
        if row.get("mean_p_yes_model") is None or row.get("empirical_hit_rate") is None:
            continue
        if row.get("qualifies"):
            continue
        if row["n"] >= 1:
            nq_x.append(row["mean_p_yes_model"])
            nq_y.append(row["empirical_hit_rate"])
    if nq_x:
        axL.scatter(nq_x, nq_y, s=40, c=BORDER, alpha=0.6, zorder=2)

    axL.set_xlim(-0.02, 1.02)
    axL.set_ylim(-0.02, 1.02)
    axL.set_xlabel("Mean predicted p(YES)", fontsize=11, color=TEXT_COLOR)
    axL.set_ylabel("Empirical hit rate", fontsize=11, color=TEXT_COLOR)
    axL.set_title(
        f"Reliability — gate (b): ±{tolerance:.0%} target\n"
        f"teal = passing decile, magenta = failing, gray = n<20",
        fontsize=12, color=TEXT_COLOR, loc="left",
    )
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)
    axL.tick_params(colors=TEXT_MUTED)
    axL.grid(True, color=BORDER, alpha=0.5, linewidth=0.5)

    # Right panel — histogram of p_yes_model.
    if p_yes_distribution.size > 0:
        axR.hist(
            p_yes_distribution,
            bins=20,
            range=(0.0, 1.0),
            color=PRIMARY_TEAL,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
    axR.set_xlim(0.0, 1.0)
    axR.set_xlabel("p_yes_model", fontsize=11, color=TEXT_COLOR)
    axR.set_ylabel("Count of trades", fontsize=11, color=TEXT_COLOR)
    axR.set_title(
        f"Distribution of p_yes_model (n={p_yes_distribution.size})",
        fontsize=12, color=TEXT_COLOR, loc="left",
    )
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.tick_params(colors=TEXT_MUTED)
    axR.grid(True, color=BORDER, alpha=0.5, linewidth=0.5, axis="y")

    fig.patch.set_facecolor(BACKGROUND)
    axL.set_facecolor(SURFACE)
    axR.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor=BACKGROUND)
    plt.close(fig)


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------


def _verdict_badge(verdict: str) -> str:
    color_map = {
        "PASS": SUCCESS,
        "FAIL": ERROR_MAGENTA,
        "MARGINAL": WARNING,
        "PRECONDITION_FAIL": WARNING,
    }
    color = color_map.get(verdict, TEXT_MUTED)
    return (
        f'<span style="background:{color};color:white;padding:3px 10px;'
        f'border-radius:3px;font-size:12px;font-weight:600;letter-spacing:0.04em;">'
        f"{verdict}</span>"
    )


def render_html_report(
    *,
    metadata: dict[str, Any],
    gates: dict[str, GateResult],
    overall: dict[str, Any],
    reliability_png: str,
    repro_commands: list[str],
    output_path: Path,
) -> None:
    head = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>§4.3 Phase 4 Gate Report — Single-Fold Interim</title>
  <style>
    body {{
      font-family: -apple-system, "DM Sans", "Inter", system-ui, sans-serif;
      background: {BACKGROUND}; color: {TEXT_COLOR};
      max-width: 1180px; margin: 36px auto; padding: 0 28px; line-height: 1.55;
    }}
    h1 {{ font-size: 28px; margin: 0 0 8px 0; }}
    h2 {{
      font-size: 20px; margin: 36px 0 12px 0; padding-bottom: 6px;
      border-bottom: 1px solid {BORDER};
    }}
    h3 {{ font-size: 15px; margin: 18px 0 8px 0; color: {TEXT_COLOR}; }}
    .meta {{ color: {TEXT_MUTED}; font-size: 13px; margin-bottom: 18px; }}
    .ribbon {{
      background: {WARNING}; color: white; padding: 10px 16px;
      border-radius: 4px; margin: 14px 0 22px 0; font-weight: 600;
    }}
    table {{
      width: 100%; border-collapse: collapse; margin: 12px 0 20px 0;
      font-size: 13px;
    }}
    th, td {{
      padding: 7px 10px; border-bottom: 1px solid {BORDER}; text-align: left;
      vertical-align: top;
    }}
    th {{ background: {SURFACE}; font-weight: 600; color: {TEXT_COLOR}; }}
    td.num {{ font-variant-numeric: tabular-nums; text-align: right; }}
    .math {{
      background: {SURFACE}; border-left: 3px solid {PRIMARY_TEAL};
      padding: 10px 14px; margin: 10px 0; font-family: "JetBrains Mono", monospace;
      font-size: 12px; color: {TEXT_COLOR}; white-space: pre-wrap;
    }}
    code {{ background: {SURFACE}; padding: 1px 5px; border-radius: 3px;
      font-family: "JetBrains Mono", monospace; font-size: 12px; }}
    pre {{
      background: {SURFACE}; padding: 12px 14px; border-radius: 4px;
      overflow-x: auto; font-family: "JetBrains Mono", monospace;
      font-size: 12px; line-height: 1.45;
    }}
    .reason {{ color: {TEXT_MUTED}; font-style: italic; margin: 4px 0 12px 0; }}
    .img-wrap {{ background: {SURFACE}; padding: 14px;
      border-radius: 4px; border: 1px solid {BORDER}; margin: 10px 0; }}
    img {{ max-width: 100%; height: auto; }}
    .ref-list a {{ color: {PRIMARY_TEAL}; text-decoration: none; }}
    .ref-list a:hover {{ text-decoration: underline; }}
    .footer {{ color: {TEXT_MUTED}; font-size: 11px; margin-top: 40px;
      padding-top: 16px; border-top: 1px solid {BORDER}; }}
    .fail-row {{ background: rgba(161, 44, 123, 0.08); }}
  </style>
</head>
<body>"""
    banner = f"""
<h1>§4.3 Phase 4 Gate Report — Single-Fold Interim</h1>
<div class="meta">
  Generated: <code>{metadata['generated_at']}</code> &nbsp;|&nbsp;
  Branch: <code>{metadata['branch']}</code> &nbsp;|&nbsp;
  HEAD: <code>{metadata['head_sha']}</code> &nbsp;|&nbsp;
  Interim mode: <code>{metadata['interim_mode']}</code> &nbsp;|&nbsp;
  Folds: <code>{metadata['n_folds']}</code> &nbsp;|&nbsp;
  Kept fills: <code>{metadata['kept_fills']:,}</code>
  &nbsp;|&nbsp; Dropped: <code>{metadata['dropped_fills']:,}</code>
</div>
<div class="ribbon">
  ⚠ PRECONDITION_FAIL on gate (a): n_folds=1 &lt; required 3.
  Per <a style="color:white" href="#references">§4.1a-v2 fallback</a>, the
  ERA5/NBM gap-fill failed and §4.3 runs single-fold interim.
  All other gate verdicts are real (PASS/FAIL/MARGINAL) on the single fold.
</div>
"""
    # Executive summary table
    exec_rows = []
    for key in ["gate_a_hit_rate", "gate_b_calibration", "gate_c_brier_reduction", "gate_d_fee_adjusted_ev"]:
        g = gates[key]
        precond = g.payload.get("precondition_met", True)
        if "n_qualifying_folds" in g.payload:
            precond = g.payload["n_qualifying_folds"] >= 3
        exec_rows.append(
            f"<tr>"
            f"<td><code>{g.name}</code></td>"
            f"<td>{_verdict_badge(g.verdict)}</td>"
            f"<td>{g.headline}</td>"
            f'<td class="num">{precond}</td>'
            f"</tr>"
        )
    exec_table = (
        "<h2>Executive summary</h2>"
        "<table><thead><tr>"
        "<th>Gate</th><th>Verdict</th><th>Headline</th><th>Precondition met</th>"
        "</tr></thead><tbody>"
        + "".join(exec_rows)
        + "</tbody></table>"
        f"<p><strong>Overall verdict:</strong> {_verdict_badge(overall['verdict'])}"
        f" &nbsp;&nbsp;<em>{overall.get('reason','')}</em></p>"
    )

    # Per-gate sections
    sections = []

    # Gate (a)
    ga = gates["gate_a_hit_rate"].payload
    sections.append(
        f"""
<h2>Gate (a) — Hit rate ≥ {ga['threshold']:.0%} on edge ≥ +0.05 trades</h2>
<p>{_verdict_badge(gates['gate_a_hit_rate'].verdict)} &nbsp; {gates['gate_a_hit_rate'].headline}</p>
<p class="reason">{ga['reason']}</p>
<div class="math">{ga['math']}</div>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>Threshold</td><td class="num">{ga['threshold']:.4f}</td></tr>
<tr><td>n_folds (total)</td><td class="num">{ga['n_folds']}</td></tr>
<tr><td>n_qualifying_folds (≥{ga['min_trades_per_fold']} trades)</td><td class="num">{ga['n_qualifying_folds']}</td></tr>
<tr><td>min_required_folds</td><td class="num">{ga['min_required_folds']}</td></tr>
<tr><td>Trades at edge ≥ +0.05</td><td class="num">{ga['trades_at_edge_ge_005']}</td></tr>
<tr><td>Winners at edge ≥ +0.05</td><td class="num">{ga['winners_at_edge_ge_005']}</td></tr>
<tr><td>Hit rate at edge ≥ +0.05</td><td class="num">{ga['value']}</td></tr>
<tr><td>Overall hit rate (all kept)</td><td class="num">{ga['overall_hit_rate']}</td></tr>
<tr><td>Passes threshold (if precondition lifted)</td><td class="num">{ga['passes_threshold_if_lifted']}</td></tr>
</table>
"""
    )

    # Gate (b)
    gb = gates["gate_b_calibration"].payload
    def _fmt(v):
        return "" if v is None else f"{v:.4f}"
    decile_html = ""
    for d in gb["decile_table"]:
        cls = ' class="fail-row"' if (d["qualifies"] and not d["meets_2pct"]) else ""
        mean_p_str = _fmt(d["mean_p_yes_model"])
        emp_str = _fmt(d["empirical_hit_rate"])
        gap_str = _fmt(d["gap"])
        decile_html += (
            f"<tr{cls}>"
            f"<td class='num'>{d['bin_lower']:.2f}–{d['bin_upper']:.2f}</td>"
            f"<td class='num'>{d['n']}</td>"
            f"<td class='num'>{mean_p_str}</td>"
            f"<td class='num'>{emp_str}</td>"
            f"<td class='num'>{gap_str}</td>"
            f"<td>{d['qualifies']}</td><td>{d['meets_2pct']}</td>"
            f"</tr>"
        )
    sections.append(
        f"""
<h2>Gate (b) — Calibration ±{gb['tolerance']:.0%} in deciles with ≥{gb['min_samples']} samples</h2>
<p>{_verdict_badge(gates['gate_b_calibration'].verdict)} &nbsp; {gates['gate_b_calibration'].headline}</p>
<p class="reason">{gb['reason']}</p>
<div class="math">For each decile of p_yes_model with ≥{gb['min_samples']} samples:
  gap = | empirical_hit_rate − mean_p_yes_model |
  PASS criterion: gap ≤ {gb['tolerance']:.4f} for every qualifying decile.
  MARGINAL: exactly 1 qualifying decile in (2%, 3%] band.</div>
<div class="img-wrap"><img src="{reliability_png}" alt="Reliability diagram"/></div>
<table>
<thead><tr>
<th>Bin</th><th>n</th><th>mean_p_yes</th><th>empirical</th>
<th>gap</th><th>qualifies (n≥{gb['min_samples']})</th><th>meets ±{gb['tolerance']:.0%}</th>
</tr></thead>
<tbody>{decile_html}</tbody>
</table>
"""
    )

    # Gate (c)
    gc = gates["gate_c_brier_reduction"].payload
    station_html = ""
    for s in gc["per_station"]:
        cls = "" if s["passes"] else ' class="fail-row"'
        rr = s["relative_reduction"]
        rr_str = "" if rr is None else f"{rr:+.4f}"
        station_html += (
            f"<tr{cls}>"
            f"<td>{s['station']}</td>"
            f"<td class='num'>{s['n']}</td>"
            f"<td class='num'>{s['v4_brier']:.4f}</td>"
            f"<td class='num'>{s['naive_brier']:.4f}</td>"
            f"<td class='num'>{rr_str}</td>"
            f"<td>{s['passes']}</td>"
            f"</tr>"
        )
    sections.append(
        f"""
<h2>Gate (c) — Brier ≥ {gc['threshold']:.0%} relative reduction vs naive ensemble (per-station)</h2>
<p>{_verdict_badge(gates['gate_c_brier_reduction'].verdict)} &nbsp; {gates['gate_c_brier_reduction'].headline}</p>
<p class="reason">{gc['reason']}</p>
<div class="math">{gc['math']}
naive p(YES) on T-strikes: 1 − Φ((strike − ensemble_mean) / ensemble_std).
naive p(YES) on B-strikes: Φ((strike+0.5 − μ)/σ) − Φ((strike−0.5 − μ)/σ).</div>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>Rows in qualifying-fold test windows</td><td class="num">{gc['rows_in_test_window']}</td></tr>
<tr><td>Rows with naive baseline (ensemble_mean+std)</td><td class="num">{gc['rows_with_naive_baseline']}</td></tr>
<tr><td>Rows dropped (no naive baseline)</td><td class="num">{gc['rows_dropped_no_naive_baseline']}</td></tr>
<tr><td>Overall v4 Brier</td><td class="num">{gc['overall_v4_brier']}</td></tr>
<tr><td>Overall naive Brier</td><td class="num">{gc['overall_naive_brier']}</td></tr>
<tr><td>Overall relative reduction</td><td class="num">{gc['overall_relative_reduction']}</td></tr>
<tr><td>Stations passing</td><td class="num">{gc['stations_pass']}</td></tr>
<tr><td>Stations failing</td><td class="num">{gc['stations_fail']}</td></tr>
</table>

<h3>Per-station Brier reduction</h3>
<table>
<thead><tr>
<th>Station</th><th>n</th><th>v4 Brier</th><th>naive Brier</th>
<th>rel-reduction</th><th>passes ≥{gc['threshold']:.0%}</th>
</tr></thead><tbody>{station_html}</tbody>
</table>
"""
    )

    # Gate (d)
    gd = gates["gate_d_fee_adjusted_ev"].payload
    sections.append(
        f"""
<h2>Gate (d) — Fee-adjusted EV &gt; 0 with ≥ {gd['sigma_for_gate']:.1f}σ confidence</h2>
<p>{_verdict_badge(gates['gate_d_fee_adjusted_ev'].verdict)} &nbsp; {gates['gate_d_fee_adjusted_ev'].headline}</p>
<p class="reason">{gd['reason']}</p>
<div class="math">{gd['math']}</div>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>n trades</td><td class="num">{gd['n_trades']}</td></tr>
<tr><td>mean EV per contract ($)</td><td class="num">{gd['mean_ev']}</td></tr>
<tr><td>stddev EV per contract ($)</td><td class="num">{gd['stddev_ev']}</td></tr>
<tr><td>SEM ($)</td><td class="num">{gd['sem']}</td></tr>
<tr><td>t-statistic</td><td class="num">{gd['t_stat']}</td></tr>
<tr><td>p-value (two-sided)</td><td class="num">{gd['p_value']}</td></tr>
<tr><td>Lower CI at {gd['sigma_for_gate']:.1f}σ ($)</td><td class="num">{gd['lower_ci_2sigma']}</td></tr>
<tr><td>Lower CI at 95% (1.96σ) ($)</td><td class="num">{gd['lower_ci_95pct']}</td></tr>
<tr><td>Lower CI at 99% (2.576σ) ($)</td><td class="num">{gd['lower_ci_99pct']}</td></tr>
<tr><td>Passes 2σ requirement</td><td class="num">{gd['passes_2sigma']}</td></tr>
</table>
"""
    )

    # Reproducibility
    repro_html = "\n".join(repro_commands)
    repro_section = f"""
<h2>Reproducibility</h2>
<p>Full pipeline (assemble → backtest → concat → replay → aggregate → this gate):</p>
<pre>{repro_html}</pre>
"""

    # References
    refs = f"""
<h2 id="references">References</h2>
<ul class="ref-list">
  <li>Spec: <code>kb4_completion_plan_v4.md</code> §4.3 (lines 279–293) — gate thresholds.</li>
  <li>Audit / inventory: <a href="../../../../../kb4_audit/section4_inventory.md">section4_inventory.md</a></li>
  <li>§4.1b replay: <a href="../../../../../kb4_audit/section4_1b_status.md">section4_1b_status.md</a></li>
  <li>§4.2 walk-forward: <a href="../../../../../kb4_audit/section4_2_status.md">section4_2_status.md</a></li>
  <li>§4.1a-v2 fallback (ERA5 / NBM root causes): <a href="../../../../../kb4_audit/section4_1a_v2_FALLBACK.md">section4_1a_v2_FALLBACK.md</a></li>
</ul>
<div class="footer">
  Drop reasons (audit): {json.dumps(metadata.get('drop_reasons', {}))} &middot;
  Naive baseline source: layered <code>primary &gt; stage4 &gt; stage2 &gt; stage1</code> per replay_fills convention.
</div>
"""

    html = (
        head
        + banner
        + exec_table
        + "".join(sections)
        + repro_section
        + refs
        + "</body></html>"
    )
    output_path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# Overall verdict
# ---------------------------------------------------------------------------


def overall_verdict(gates: dict[str, GateResult], interim_mode: bool) -> dict[str, Any]:
    verdicts = {k: g.verdict for k, g in gates.items()}
    if interim_mode and verdicts["gate_a_hit_rate"] == "PRECONDITION_FAIL":
        return {
            "verdict": "INTERIM_PARTIAL",
            "reason": (
                "gate (a) precondition failed (single-fold corpus); "
                "remaining gates evaluated honestly on the single fold."
            ),
            "gate_verdicts": verdicts,
            "blockers": [
                "section4_1a_v2_FALLBACK.md root causes (era5 .cdsapirc, "
                "gribstream nbm --stations split bug)"
            ],
            "next_actions": [
                "fix era5 .cdsapirc bootstrap or pass CDS_API_URL/CDS_API_KEY",
                "fix gribstream nbm --stations CSV split bug",
                "rerun §4.1a-v2 (assemble + run_backtest + concat)",
                "rerun replay_fills + aggregate_replay_by_fold",
                "rerun this gate report (without --interim-mode)",
            ],
        }
    if any(v == "FAIL" for v in verdicts.values()):
        return {
            "verdict": "FAIL",
            "reason": "One or more gates failed.",
            "gate_verdicts": verdicts,
            "blockers": [],
            "next_actions": [],
        }
    if any(v == "MARGINAL" for v in verdicts.values()):
        return {
            "verdict": "MARGINAL",
            "reason": "Marginal verdicts present.",
            "gate_verdicts": verdicts,
            "blockers": [],
            "next_actions": [],
        }
    return {
        "verdict": "PASS",
        "reason": "All gates pass.",
        "gate_verdicts": verdicts,
        "blockers": [],
        "next_actions": [],
    }


# ---------------------------------------------------------------------------
# Reproducibility commands (canonical, copy-pasteable)
# ---------------------------------------------------------------------------


REPRO_TEMPLATE = """\
# 1. Assemble + run_backtest + concat (already produced
#    section4_unified_predictions.parquet; re-run to refresh):
PYTHONPATH=. .venv/bin/python scripts/backtest/assemble_backtest_dataset.py \\
    --start 2024-07-19 --end 2026-04-20 \\
    --stations KDEN,KLAX,KMDW,KMIA,KNYC,KSEA,KSFO

PYTHONPATH=. .venv/bin/python scripts/backtest/run_backtest.py \\
    --config configs/backtest/stage4_full_2yr_v7_tw365_with_2026.yml

PYTHONPATH=. .venv/bin/python scripts/backtest/section4_concat_predictions.py \\
    --output data/backtest/results/section4_unified_predictions.parquet

# 2. Replay 5,824 fills (§4.1b):
PYTHONPATH=. .venv/bin/python scripts/backtest/replay_fills.py \\
    --fills /tmp/kalshi_all_fills.json \\
    --settlements /tmp/kalshi_all_settlements.json \\
    --predictions data/backtest/results/section4_unified_predictions.parquet \\
    --alpha-weights /tmp/working_baseline_20260504.json \\
    --output data/backtest/results/section4_replay/replay_results.parquet \\
    --kelly-fraction 0.30 --min-edge 0.05 --fee-cents-per-contract 1.0

# 3. Aggregate per-fold (§4.2):
PYTHONPATH=. .venv/bin/python scripts/backtest/aggregate_replay_by_fold.py \\
    --replay data/backtest/results/section4_replay/replay_results.parquet \\
    --train-days 30 --test-days 7 --slide-days 7 \\
    --output data/backtest/results/section4_replay/per_fold_metrics.parquet \\
    --summary data/backtest/results/section4_replay/per_fold_summary.json

# 4. Phase-4 gate report (§4.3 — this script):
PYTHONPATH=. .venv/bin/python scripts/backtest/section4_phase4_gate.py \\
    --replay data/backtest/results/section4_replay/replay_results.parquet \\
    --per-fold data/backtest/results/section4_replay/per_fold_metrics.parquet \\
    --per-fold-summary data/backtest/results/section4_replay/per_fold_summary.json \\
    --predictions data/backtest/results/section4_unified_predictions.parquet \\
    --output-json data/backtest/results/section4_replay/phase4_gate_report.json \\
    --output-html data/backtest/results/section4_replay/phase4_gate_report.html \\
    --output-reliability-png data/backtest/results/section4_replay/reliability_diagram.png \\
    --hit-rate-threshold 0.58 \\
    --calibration-tolerance 0.02 \\
    --calibration-min-samples 20 \\
    --brier-relative-reduction 0.15 \\
    --ev-confidence-sigma 2.0 \\
    --interim-mode
"""


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_phase4_gate(
    *,
    replay_path: Path,
    per_fold_path: Path,
    per_fold_summary_path: Path,
    predictions_path: Path,
    output_json: Path,
    output_html: Path,
    output_reliability_png: Path,
    hit_rate_threshold: float,
    calibration_tolerance: float,
    calibration_min_samples: int,
    brier_relative_reduction: float,
    ev_confidence_sigma: float,
    interim_mode: bool,
    repo_root: Path,
) -> dict[str, Any]:
    """Library entry point — returns the JSON report payload."""

    # --- load inputs ---------------------------------------------------------
    replay = pd.read_parquet(replay_path)
    per_fold = pd.read_parquet(per_fold_path)

    drop_reasons_series = replay["dropped_reason"].fillna("__kept__")
    drop_reasons = (
        drop_reasons_series[drop_reasons_series != "__kept__"]
        .value_counts()
        .to_dict()
    )
    kept = replay[replay["dropped_reason"].isna()].copy()
    kept_count = int(len(kept))
    dropped_count = int(len(replay) - kept_count)

    predictions = _load_predictions_layered(predictions_path, repo_root=repo_root)

    # --- gates ---------------------------------------------------------------
    g_a = evaluate_gate_a(
        kept,
        per_fold,
        threshold=hit_rate_threshold,
        min_folds=3,
        min_trades_per_fold=30,
        interim_mode=interim_mode,
    )
    g_b = evaluate_gate_b(
        kept,
        per_fold,
        tolerance=calibration_tolerance,
        min_samples=calibration_min_samples,
        interim_mode=interim_mode,
    )
    g_c = evaluate_gate_c(
        kept,
        per_fold,
        predictions,
        relative_reduction=brier_relative_reduction,
        interim_mode=interim_mode,
    )
    g_d = evaluate_gate_d(
        kept,
        per_fold,
        sigma=ev_confidence_sigma,
        interim_mode=interim_mode,
    )

    gates = {g.name: g for g in [g_a, g_b, g_c, g_d]}
    overall = overall_verdict(gates, interim_mode=interim_mode)

    # --- reliability PNG -----------------------------------------------------
    decile_table = g_b.payload["decile_table"]
    qualifying_for_dist = per_fold[per_fold["n_trades_test"] >= 30]
    if len(qualifying_for_dist) > 0:
        df = kept.copy()
        df["fill_date"] = pd.to_datetime(df["fill_ts"]).dt.date.astype(str)
        masks = []
        for _, row in qualifying_for_dist.iterrows():
            ts = str(row["test_start"])
            te = str(row["test_end"])
            masks.append((df["fill_date"] >= ts) & (df["fill_date"] <= te))
        u = masks[0]
        for m in masks[1:]:
            u = u | m
        p_dist = df[u]["p_yes_model"].dropna().to_numpy()
    else:
        p_dist = kept["p_yes_model"].dropna().to_numpy()

    output_reliability_png.parent.mkdir(parents=True, exist_ok=True)
    render_reliability_diagram(
        decile_table,
        p_dist,
        output_reliability_png,
        tolerance=calibration_tolerance,
    )

    # --- HEAD sha ------------------------------------------------------------
    try:
        head_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True
        ).strip()
    except Exception:
        head_sha = "unknown"
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_root), text=True
        ).strip()
    except Exception:
        branch = "unknown"

    metadata = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "branch": branch,
        "head_sha": head_sha,
        "interim_mode": bool(interim_mode),
        "fallback_reason": (
            "section4_1a_v2_FALLBACK.md (era5 .cdsapirc + nbm --stations split bug)"
            if interim_mode
            else None
        ),
        "n_folds": int(len(per_fold)),
        "kept_fills": kept_count,
        "dropped_fills": dropped_count,
        "drop_reasons": drop_reasons,
        "replay_path": str(replay_path),
        "per_fold_path": str(per_fold_path),
        "predictions_path": str(predictions_path),
        "reliability_png": str(output_reliability_png.name),
    }

    report = {
        "report_metadata": metadata,
        "gates": {k: g.payload for k, g in gates.items()},
        "overall": overall,
        "reproducibility_commands": REPRO_TEMPLATE,
        "citations": [
            "kb4_completion_plan_v4.md §4.3 (lines 279-293)",
            "kb4_audit/section4_inventory.md",
            "kb4_audit/section4_1b_status.md",
            "kb4_audit/section4_2_status.md",
            "kb4_audit/section4_1a_v2_FALLBACK.md",
        ],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, default=str))

    output_html.parent.mkdir(parents=True, exist_ok=True)
    render_html_report(
        metadata=metadata,
        gates=gates,
        overall=overall,
        reliability_png=output_reliability_png.name,
        repro_commands=REPRO_TEMPLATE.splitlines(),
        output_path=output_html,
    )

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--per-fold", type=Path, required=True)
    p.add_argument("--per-fold-summary", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--output-html", type=Path, required=True)
    p.add_argument("--output-reliability-png", type=Path, required=True)
    p.add_argument("--hit-rate-threshold", type=float, default=0.58)
    p.add_argument("--calibration-tolerance", type=float, default=0.02)
    p.add_argument("--calibration-min-samples", type=int, default=20)
    p.add_argument("--brier-relative-reduction", type=float, default=0.15)
    p.add_argument("--ev-confidence-sigma", type=float, default=2.0)
    p.add_argument("--interim-mode", action="store_true")
    p.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Defaults to the kb4 repo root (two parents up from this file).",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    report = run_phase4_gate(
        replay_path=args.replay,
        per_fold_path=args.per_fold,
        per_fold_summary_path=args.per_fold_summary,
        predictions_path=args.predictions,
        output_json=args.output_json,
        output_html=args.output_html,
        output_reliability_png=args.output_reliability_png,
        hit_rate_threshold=args.hit_rate_threshold,
        calibration_tolerance=args.calibration_tolerance,
        calibration_min_samples=args.calibration_min_samples,
        brier_relative_reduction=args.brier_relative_reduction,
        ev_confidence_sigma=args.ev_confidence_sigma,
        interim_mode=args.interim_mode,
        repo_root=args.repo_root,
    )
    overall = report["overall"]
    print(f"[phase4_gate] overall verdict: {overall['verdict']}")
    print(f"[phase4_gate] gate verdicts: {overall['gate_verdicts']}")
    print(f"[phase4_gate] reports written:")
    print(f"  json: {args.output_json}")
    print(f"  html: {args.output_html}")
    print(f"  png:  {args.output_reliability_png}")


if __name__ == "__main__":
    main()
