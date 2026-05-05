"""Phase E driver: 4-variant walk-forward comparison + per-pair winner pick.

Variants:
  V1: Stage 1 baseline    (already at phase2_dir/stage1_seasonal/predictions.parquet)
  V2: Stage 2 vanilla     (sigma_fix only — already at phase3_20260504_sigma_fix)
  V3: Stage 2 + C1+C2+C3  (var-features + regime-gate + AIC selection — fresh run)
  V4: Pooled Student-t    (eval-only overlay on V3 — not a separate fit)

Per-pair winner: pick the best variant by mean CRPS, gated on +3% vs Stage 1
with bootstrap CI excluding zero. Pairs that don't beat Stage 1 fall back to V1.

The four variants run as three actual fits (V1 already exists, V2 already exists,
V3 = fresh fit). V4 is a CRPS overlay that re-evaluates V3 mu/sigma using a
Student-t with globally-pooled ν (variance-matched).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

sys.path.insert(0, "/tmp/kb4_match")
sys.path.insert(0, "/tmp/kb4_match/src")
sys.path.insert(0, "/home/user/workspace/kb4/src")

from scripts.backtest.metrics import crps_gaussian_batch  # noqa: E402

PHASE3_STATIONS = ["KMDW", "KDEN", "KLAX", "KMIA", "KNYC"]
TARGETS = ("max", "min")
GATE_PCT = 3.0
BOOTSTRAP_BLOCK = 7
BOOTSTRAP_N = 2000


def _block_bootstrap_skill(s1: np.ndarray, s2: np.ndarray, rng: np.random.Generator
                           ) -> tuple[float, float]:
    """7-day moving-block bootstrap CI on (s1-s2)/s1 percent."""
    n = len(s1)
    if n < BOOTSTRAP_BLOCK * 2:
        return (float("nan"), float("nan"))
    n_blocks = n // BOOTSTRAP_BLOCK
    boots = np.empty(BOOTSTRAP_N, dtype=np.float64)
    max_start = n - BOOTSTRAP_BLOCK
    for b in range(BOOTSTRAP_N):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + BOOTSTRAP_BLOCK) for s in starts])
        s1m = float(s1[idx].mean())
        s2m = float(s2[idx].mean())
        boots[b] = (s1m - s2m) / s1m * 100 if s1m else 0.0
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _load_predictions(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        logger.warning("predictions parquet not found: {}", path)
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _evaluate_skew_t_overlay(v3: pd.DataFrame) -> pd.DataFrame:
    """Phase D: compute Student-t CRPS using globally-pooled ν.

    Pools standardized residuals across all (station, target) pairs, fits ν
    once via MLE (scipy minimize_scalar), then re-scores each (mu, sigma, obs)
    triplet with a variance-matched Student-t CRPS (so the t and Gaussian have
    the same variance, isolating tail-shape effects).
    """
    from kalshibot4.shared.calibration.v2.pooled_skew_t import (
        fit_pooled_nu,
        crps_student_t,
    )

    df = v3.dropna(subset=["mu_cal", "sigma_cal", "obs"]).copy()
    if df.empty:
        return df.assign(crps_t=np.nan)

    # Pool standardized residuals from all V3 predictions (treat as residual stream).
    z = ((df["obs"] - df["mu_cal"]) / df["sigma_cal"]).to_numpy()
    z = z[np.isfinite(z)]
    fit = fit_pooled_nu(z)
    nu = fit.nu
    logger.info("Phase D: pooled ν = {:.3f} from {} residuals", nu, len(z))

    crps_vals = crps_student_t(
        df["mu_cal"].to_numpy(),
        df["sigma_cal"].to_numpy(),
        nu,
        df["obs"].to_numpy(),
    )
    df["crps_t"] = crps_vals
    df["pooled_nu"] = nu
    return df


def _per_pair_summary(
    s1: pd.DataFrame, candidate: pd.DataFrame, crps_col: str = "crps"
) -> list[dict]:
    rng = np.random.default_rng(20260505)
    out = []
    for station in PHASE3_STATIONS:
        for target in TARGETS:
            s1p = s1[(s1.station == station) & (s1.target == target)].copy()
            cp = candidate[
                (candidate.station == station) & (candidate.target == target)
            ].copy()
            if s1p.empty or cp.empty:
                continue
            s1p["date"] = pd.to_datetime(s1p["date"])
            cp["date"] = pd.to_datetime(cp["date"])
            paired = s1p[["date", "crps"]].rename(columns={"crps": "s1"}).merge(
                cp[["date", crps_col]].rename(columns={crps_col: "cand"}),
                on="date",
                how="inner",
            ).sort_values("date")
            if paired.empty:
                continue
            crps_s1 = float(paired["s1"].mean())
            crps_cand = float(paired["cand"].mean())
            improvement = (crps_s1 - crps_cand) / crps_s1 if crps_s1 else 0.0
            ci_lo, ci_hi = _block_bootstrap_skill(
                paired["s1"].to_numpy(), paired["cand"].to_numpy(), rng
            )
            out.append({
                "station": station,
                "target": target,
                "n": len(paired),
                "crps_s1": crps_s1,
                "crps_cand": crps_cand,
                "improvement_pct": improvement * 100,
                "ci95_lo_pct": ci_lo,
                "ci95_hi_pct": ci_hi,
                "ci_excludes_zero": bool(
                    ci_lo > 0 if not np.isnan(ci_lo) else False
                ),
                "beats_gate": bool(
                    improvement * 100 >= GATE_PCT
                    and (ci_lo > 0 if not np.isnan(ci_lo) else False)
                ),
            })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="/home/user/workspace/kb4/data/backtest/results/phase_e_20260505",
    )
    parser.add_argument(
        "--phase2-dir",
        default="/home/user/workspace/kb4/data/backtest/results/phase2_20260504",
    )
    parser.add_argument(
        "--v2-dir",
        default="/home/user/workspace/kb4/data/backtest/results/phase3_20260504_sigma_fix",
        help="V2 Stage 2 vanilla predictions (sigma_fix baseline)",
    )
    parser.add_argument(
        "--v3-dir",
        default="/home/user/workspace/kb4/data/backtest/results/phase_e_20260505_v3",
        help="V3 Stage 2 + C1+C2+C3 predictions (must be produced separately)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load all predictions ----
    s1_path = Path(args.phase2_dir) / "stage1_seasonal" / "predictions.parquet"
    v2_path = Path(args.v2_dir) / "stage2_microclimate" / "predictions.parquet"
    v3_path = Path(args.v3_dir) / "stage2_microclimate" / "predictions.parquet"

    s1 = _load_predictions(s1_path)
    v2 = _load_predictions(v2_path)
    v3 = _load_predictions(v3_path)
    if s1 is None:
        logger.error("Stage 1 baseline missing — abort")
        return 2
    s1 = s1[s1.station.isin(PHASE3_STATIONS)].copy()

    # ---- Phase D overlay on V3 ----
    v4 = None
    if v3 is not None:
        v4 = _evaluate_skew_t_overlay(v3)

    # ---- Per-pair summaries ----
    summary_v2 = _per_pair_summary(s1, v2) if v2 is not None else []
    summary_v3 = _per_pair_summary(s1, v3) if v3 is not None else []
    summary_v4 = _per_pair_summary(s1, v4, crps_col="crps_t") if v4 is not None else []

    # ---- Build winner table ----
    pair_rows = []
    for station in PHASE3_STATIONS:
        for target in TARGETS:
            row = {"station": station, "target": target}
            cands = []
            for vname, vsum in (("V2", summary_v2), ("V3", summary_v3),
                                ("V4", summary_v4)):
                m = next(
                    (p for p in vsum if p["station"] == station
                     and p["target"] == target),
                    None,
                )
                if m is not None:
                    row[f"{vname}_imp_pct"] = m["improvement_pct"]
                    row[f"{vname}_ci_lo"] = m["ci95_lo_pct"]
                    row[f"{vname}_ci_hi"] = m["ci95_hi_pct"]
                    row[f"{vname}_beats_gate"] = m["beats_gate"]
                    cands.append((vname, m))
                else:
                    row[f"{vname}_imp_pct"] = float("nan")
                    row[f"{vname}_beats_gate"] = False

            # Winner: highest improvement_pct among gate-passers; else Stage 1.
            passers = [(n, m) for n, m in cands if m["beats_gate"]]
            if passers:
                best_n, best_m = max(passers, key=lambda nm: nm[1]["improvement_pct"])
                row["winner"] = best_n
                row["winner_imp_pct"] = best_m["improvement_pct"]
            else:
                row["winner"] = "V1"  # fall back to Stage 1
                row["winner_imp_pct"] = 0.0
            pair_rows.append(row)

    winner_df = pd.DataFrame(pair_rows)
    winner_path = out_dir / "phase_e_winners.csv"
    winner_df.to_csv(winner_path, index=False)
    logger.info("Wrote winners to {}", winner_path)

    # ---- Aggregate report ----
    report = {
        "phase": "phase_e_variant_compare",
        "stations": PHASE3_STATIONS,
        "variants_evaluated": {
            "V1_stage1": str(s1_path),
            "V2_stage2_vanilla": str(v2_path) if v2 is not None else "MISSING",
            "V3_stage2_C123": str(v3_path) if v3 is not None else "MISSING",
            "V4_pooled_skew_t": "overlay_on_V3" if v4 is not None else "MISSING",
        },
        "pooled_nu": float(v4["pooled_nu"].iloc[0]) if v4 is not None and len(v4) else None,
        "per_pair": pair_rows,
        "summary_v2": summary_v2,
        "summary_v3": summary_v3,
        "summary_v4": summary_v4,
        "winner_distribution": winner_df["winner"].value_counts().to_dict(),
        "n_pairs_beating_stage1": int((winner_df["winner"] != "V1").sum()),
        "gate_threshold_pct": GATE_PCT,
        "bootstrap": {"n_iter": BOOTSTRAP_N, "block_days": BOOTSTRAP_BLOCK},
    }
    report_path = out_dir / "phase_e_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    logger.info("Wrote phase E report to {}", report_path)

    # ---- Console summary ----
    print("\n=== PHASE E — VARIANT COMPARISON ===")
    print(f"V1 (Stage 1 baseline): {s1_path}")
    print(f"V2 (Stage 2 vanilla):  {v2_path if v2 is not None else 'MISSING'}")
    print(f"V3 (Stage 2 +C1C2C3):  {v3_path if v3 is not None else 'MISSING'}")
    if v4 is not None:
        print(f"V4 (pooled skew-t):    overlay, ν={float(v4['pooled_nu'].iloc[0]):.2f}")
    else:
        print("V4 (pooled skew-t):    MISSING (V3 missing)")

    print("\nPer-pair improvement vs Stage 1 (% better; ✓ = beats gate):")
    for _, r in winner_df.iterrows():
        line = f"  {r['station']:5}/{r['target']:3}  "
        for v in ("V2", "V3", "V4"):
            imp = r.get(f"{v}_imp_pct", float("nan"))
            beats = r.get(f"{v}_beats_gate", False)
            mark = "✓" if beats else " "
            if not isinstance(imp, float) or np.isnan(imp):
                line += f"{v}: --      {mark}  "
            else:
                line += f"{v}: {imp:+6.2f}% {mark}  "
        line += f"→ winner={r['winner']}"
        print(line)

    print("\nWinner distribution:", report["winner_distribution"])
    print(f"Pairs beating Stage 1: {report['n_pairs_beating_stage1']}/10")
    return 0


if __name__ == "__main__":
    sys.exit(main())
