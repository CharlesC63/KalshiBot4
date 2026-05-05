"""Phase 3 driver: Stage 2 microclimate EMOS backtest gate.

PDF spec (Section 7, Phase 3): Stage 2 microclimate EMOS for KMDW, KDEN, KLAX,
KMIA, KNYC against ERA5 / Open-Meteo upper-air covariates. Gate: Stage 2 must
beat Stage 1 by +3% CRPSS on these 5 cities.

This driver:
- Reuses the Phase 2 walk-forward harness (90-day train, 7-day step).
- Reads the same consolidated 2-year parquet as Phase 2.
- Sets MICROCLIMATE_ROOT to data/backtest/full_2yr/microclimate (5 stations × 25 shards).
- Runs Stage 2 against the 5 microclimate-eligible stations only.
- Compares per-pair CRPS to Phase 2 Stage 1 predictions and emits a gate report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

sys.path.insert(0, "/tmp/kb4_match")
sys.path.insert(0, "/home/user/workspace/kb4/src")

from scripts.backtest.config import BacktestConfig  # noqa: E402
from scripts.backtest.folds import walk_forward  # noqa: E402
from scripts.backtest.metrics import crps_gaussian_batch  # noqa: E402
from scripts.backtest.run_backtest import (  # noqa: E402
    _date_to_ordinal,
    run_stage_2,
)
from scripts.backtest import run_backtest as _rb  # noqa: E402

# Override MICROCLIMATE_ROOT to use the 2yr v2 (hourly-sliced) coverage parquet tree.
_rb.MICROCLIMATE_ROOT = Path("/home/user/workspace/kb4/data/backtest/full_2yr_v2/microclimate")
logger.info("MICROCLIMATE_ROOT set to {}", _rb.MICROCLIMATE_ROOT)

# Phase 3 Stage 2 target stations (PDF Section 7, Phase 3).
PHASE3_STATIONS = ["KMDW", "KDEN", "KLAX", "KMIA", "KNYC"]
TARGETS = ("max", "min")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="/home/user/workspace/kb4/data/backtest/results/phase3_20260504",
        help="Output directory",
    )
    parser.add_argument("--window-days", type=int, default=90)
    parser.add_argument("--step-days", type=int, default=7)
    parser.add_argument(
        "--phase2-dir",
        default="/home/user/workspace/kb4/data/backtest/results/phase2_20260504",
        help="Path to Phase 2 results (for Stage 1 baseline)",
    )
    args = parser.parse_args()

    parquet = Path(
        "/home/user/workspace/kb4/data/backtest/full_2yr/consolidated/consolidated_clean_v2026.parquet"
    )
    if not parquet.exists():
        logger.error("Consolidated parquet not found: {}", parquet)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage2_dir = out_dir / "stage2_microclimate"
    stage2_dir.mkdir(parents=True, exist_ok=True)

    cfg = BacktestConfig(
        start_date="2024-04-20",
        end_date="2026-04-20",
        fold_strategy="walk_forward",
        train_window_days=args.window_days,
        stage=2,
    )
    logger.info("Loading {}", parquet)
    data = pd.read_parquet(parquet)
    data["date"] = pd.to_datetime(data["date"])

    stations = [s for s in PHASE3_STATIONS if s in data["station"].unique()]
    logger.info("Phase 3 stations: {}", stations)

    all_results: list[dict] = []
    for station in stations:
        for target in TARGETS:
            mask = (data["station"] == station) & (data["target"] == target)
            df = (
                data[mask]
                .dropna(subset=["obs"])
                .sort_values("date")
                .reset_index(drop=True)
            )
            if df.empty:
                continue
            dates_ord = _date_to_ordinal(df["date"])
            try:
                folds = walk_forward(
                    dates_ord,
                    window_days=args.window_days,
                    step_days=args.step_days,
                )
            except ValueError as exc:
                logger.warning("stage2 folds failed for {}/{}: {}", station, target, exc)
                continue
            logger.info("stage2 {}/{}: {} folds", station, target, len(folds))
            for fold_i, (train_idx, test_idx) in enumerate(folds):
                try:
                    mus, sigmas, family = run_stage_2(train_idx, test_idx, df)
                except Exception as exc:
                    logger.warning(
                        "stage2 {}/{} fold {} failed: {}",
                        station, target, fold_i, exc,
                    )
                    continue
                obs = df.iloc[test_idx]["obs"].to_numpy()
                crps_vals = crps_gaussian_batch(mus, sigmas, obs)
                for i, idx in enumerate(test_idx):
                    row = df.iloc[idx]
                    all_results.append({
                        "date": row["date"],
                        "station": station,
                        "target": target,
                        "fold_idx": fold_i,
                        "ensemble_mean": float(row["ensemble_mean"]),
                        "ensemble_std": float(row["ensemble_std"]),
                        "mu_cal": float(mus[i]) if i < len(mus) else float("nan"),
                        "sigma_cal": float(sigmas[i]) if i < len(sigmas) else float("nan"),
                        "obs": float(obs[i]) if i < len(obs) else float("nan"),
                        "crps": float(crps_vals[i]) if i < len(crps_vals) else float("nan"),
                        "distribution_family": family,
                    })

    out_df = pd.DataFrame(all_results)
    out_path = stage2_dir / "predictions.parquet"
    out_df.to_parquet(out_path, index=False)
    logger.info("stage2: wrote {} rows to {}", len(out_df), out_path)

    # ---- Gate evaluation: Stage 2 vs Stage 1 (Phase 2) -----------
    s1_path = Path(args.phase2_dir) / "stage1_seasonal" / "predictions.parquet"
    if not s1_path.exists():
        logger.error("Stage 1 baseline not found: {}", s1_path)
        return 3
    s1 = pd.read_parquet(s1_path)
    s1 = s1[s1["station"].isin(stations)].copy()

    # FIX-STAGE2-JOINT-EN: 7-day moving-block bootstrap CI on CRPS skill.
    # Uses paired (S1, S2) CRPS aligned by (station, target, date) so the
    # difference accounts for fold-overlap autocorrelation. Block length
    # 7d follows Politis-Romano 1994 sqrt(N) heuristic for daily series.
    rng = np.random.default_rng(20260504)
    BLOCK = 7
    N_BOOT = 2000

    def _block_bootstrap_skill(
        s1_crps: np.ndarray, s2_crps: np.ndarray
    ) -> tuple[float, float]:
        """Return (lo, hi) 95% block-bootstrap CI on (S1-S2)/S1 percent."""
        n = len(s1_crps)
        if n < BLOCK * 2:
            return (float("nan"), float("nan"))
        n_blocks = n // BLOCK
        boots = np.empty(N_BOOT, dtype=np.float64)
        max_start = n - BLOCK
        for b in range(N_BOOT):
            starts = rng.integers(0, max_start + 1, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + BLOCK) for s in starts])
            s1_mean = float(s1_crps[idx].mean())
            s2_mean = float(s2_crps[idx].mean())
            boots[b] = (s1_mean - s2_mean) / s1_mean * 100 if s1_mean else 0.0
        return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    pair_summary = []
    for station in stations:
        for target in TARGETS:
            s1_pair = s1[(s1.station == station) & (s1.target == target)].copy()
            s2_pair = out_df[(out_df.station == station) & (out_df.target == target)].copy()
            if s1_pair.empty or s2_pair.empty:
                continue
            crps_s1 = float(s1_pair["crps"].mean())
            crps_s2 = float(s2_pair["crps"].mean())
            improvement = (crps_s1 - crps_s2) / crps_s1 if crps_s1 else 0.0
            # Pair on date for bootstrap CI.
            s1_pair["date"] = pd.to_datetime(s1_pair["date"])
            s2_pair["date"] = pd.to_datetime(s2_pair["date"])
            paired = s1_pair[["date", "crps"]].rename(
                columns={"crps": "s1"}
            ).merge(
                s2_pair[["date", "crps"]].rename(columns={"crps": "s2"}),
                on="date",
                how="inner",
            ).sort_values("date")
            ci_lo, ci_hi = _block_bootstrap_skill(
                paired["s1"].to_numpy(), paired["s2"].to_numpy()
            )
            pair_summary.append({
                "station": station,
                "target": target,
                "n_s1": len(s1_pair),
                "n_s2": len(s2_pair),
                "crps_s1": crps_s1,
                "crps_s2": crps_s2,
                "improvement_pct": improvement * 100,
                "ci95_lo_pct": ci_lo,
                "ci95_hi_pct": ci_hi,
                "ci_excludes_zero": bool(ci_lo > 0 if not np.isnan(ci_lo) else False),
            })

    overall_s1 = float(s1["crps"].mean())
    overall_s2 = float(out_df["crps"].mean())
    overall_improvement = (overall_s1 - overall_s2) / overall_s1 if overall_s1 else 0.0
    pairs_above_3pct = sum(1 for p in pair_summary if p["improvement_pct"] >= 3.0)
    pairs_above_3pct_ci = sum(
        1 for p in pair_summary
        if p["improvement_pct"] >= 3.0 and p.get("ci_excludes_zero", False)
    )
    # FIX-STAGE2-JOINT-EN stop rule (council synthesis 2026-05-04):
    # overall ≥+3% AND ≥3 pairs ≥+3% with bootstrap CI excluding zero.
    gate_pass = (overall_improvement >= 0.03) and (pairs_above_3pct_ci >= 3)

    report = {
        "phase": "phase3_stage2_microclimate",
        "stations": stations,
        "overall_crps_s1": overall_s1,
        "overall_crps_s2": overall_s2,
        "overall_improvement_pct": overall_improvement * 100,
        "pairs_above_3pct": pairs_above_3pct,
        "pairs_above_3pct_with_ci_excludes_zero": pairs_above_3pct_ci,
        "total_pairs": len(pair_summary),
        "gate_threshold_pct": 3.0,
        "gate_pass": gate_pass,
        "bootstrap": {"n_iter": N_BOOT, "block_days": BLOCK, "seed": 20260504},
        "feature_schema": "joint_pool_daily_plus_hourly",
        "regularization": {
            "lam_extra_l1": float(__import__("os").environ.get("STAGE2_LAM_EXTRA_L1", "0.05")),
            "lam_extra_l2": float(__import__("os").environ.get("STAGE2_LAM_EXTRA_L2", "0.10")),
        },
        "pair_summary": pair_summary,
    }
    report_path = out_dir / "phase3_gate_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    logger.info("Wrote gate report to {}", report_path)

    # Print summary
    print("\n=== Phase 3 Stage 2 Microclimate Gate ===")
    print(f"Overall S1 CRPS: {overall_s1:.4f}")
    print(f"Overall S2 CRPS: {overall_s2:.4f}")
    print(f"Overall improvement: {overall_improvement*100:+.2f}% (threshold ≥+3%)")
    print(f"Pairs ≥+3%: {pairs_above_3pct}/{len(pair_summary)} (threshold ≥3)")
    print(f"Pairs ≥+3% with CI excluding 0: {pairs_above_3pct_ci}/{len(pair_summary)} (gate)")
    print(f"GATE: {'PASS' if gate_pass else 'FAIL'}")
    print("\nPer-pair (sorted by improvement):")
    for p in sorted(pair_summary, key=lambda x: -x["improvement_pct"]):
        flag = "✓" if p["improvement_pct"] >= 3.0 else "✗"
        ci_str = (
            f"[{p['ci95_lo_pct']:+.2f}, {p['ci95_hi_pct']:+.2f}]"
            if not np.isnan(p["ci95_lo_pct"]) else "[--, --]"
        )
        print(
            f"  {flag} {p['station']:5}/{p['target']:3} "
            f"S1={p['crps_s1']:.4f} S2={p['crps_s2']:.4f} "
            f"Δ={p['improvement_pct']:+.2f}% CI95={ci_str}  (n_s2={p['n_s2']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
