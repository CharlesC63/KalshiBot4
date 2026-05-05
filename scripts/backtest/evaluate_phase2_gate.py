"""Phase 2 Stage 1 gate evaluator.

Reads Stage 0 (climatology) and Stage 1 (seasonal EMOS) predictions, computes
verification metrics per (station, target) and overall, and writes:

- phase2_gate_report.json — machine-readable
- phase2_gate_report.html — human-readable acceptance report

Gates evaluated (per PDF Section 3.1):
1. CRPSS: Stage 1 vs Stage 0 climatology, ≥ +2% overall
2. PIT histogram uniformity: ≥12 of 15 stations with PIT chi-squared p ≥ 0.05
   (or ±3% per decile - we use chi-squared p as the literature-standard test)
3. Calibration: max |observed - forecast| ≤ ±3% per decile (reliability diagram)
4. No station regression: no (station,target) where Stage 1 CRPS > Stage 0 CRPS by >0.5%
5. PIT improvement ≥12/15 stations (PDF gate)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from scripts.backtest.metrics import (
    brier_score,
    crps_gaussian_batch,
    crpss,
    pit_chi_squared,
    pit_values,
    reliability_diagram_data,
)


def _per_pair_metrics(df: pd.DataFrame) -> dict:
    """Compute per-(station,target) metrics from a predictions df."""
    valid = df.dropna(subset=["mu_cal", "sigma_cal", "obs"])
    if valid.empty:
        return {}
    mus = valid["mu_cal"].values
    sigmas = valid["sigma_cal"].values
    obs = valid["obs"].values
    crps_vals = crps_gaussian_batch(mus, sigmas, obs)
    pit = pit_values(mus, sigmas, obs)
    chi2_stat, chi2_p = pit_chi_squared(pit)
    rel = reliability_diagram_data(mus, sigmas, obs, threshold=80.0)

    # Max per-decile reliability deviation
    obs_freq = np.array([o for o in rel["observed_freq"] if not np.isnan(o)])
    fcst_prob = np.array([f for f, o in zip(rel["forecast_prob"], rel["observed_freq"], strict=False) if not np.isnan(o)])
    max_decile_dev = float(np.max(np.abs(obs_freq - fcst_prob))) if len(obs_freq) else float("nan")

    return {
        "n": int(len(valid)),
        "crps_mean": float(np.mean(crps_vals)),
        "crps_array": crps_vals,  # for CRPSS
        "pit": pit,
        "pit_chi2_stat": chi2_stat,
        "pit_chi2_pvalue": chi2_p,
        "max_decile_deviation": max_decile_dev,
        "bias": float(np.mean(mus - obs)),
        "mae": float(np.mean(np.abs(mus - obs))),
        "sharpness": float(np.mean(sigmas)),
        "brier_80F": brier_score(mus, sigmas, obs, thresholds=[80])["80F"],
    }


def _join_pairs(s0_path: Path, s1_path: Path) -> pd.DataFrame:
    """Inner-join Stage 0 and Stage 1 predictions on (date, station, target, fold_idx)."""
    s0 = pd.read_parquet(s0_path).rename(columns={
        "mu_cal": "mu_s0", "sigma_cal": "sigma_s0", "crps": "crps_s0"
    })
    s1 = pd.read_parquet(s1_path).rename(columns={
        "mu_cal": "mu_s1", "sigma_cal": "sigma_s1", "crps": "crps_s1"
    })
    keys = ["date", "station", "target", "fold_idx"]
    j = s0.merge(s1, on=keys, suffixes=("_s0d", "_s1d"))
    # The 'obs' columns will collide; pandas appends _x/_y. Resolve.
    if "obs_x" in j.columns:
        j["obs"] = j["obs_x"]
        j = j.drop(columns=[c for c in j.columns if c.endswith("_x") or c.endswith("_y")])
    return j


def evaluate(
    base_dir: Path,
    output_dir: Path | None = None,
) -> dict:
    """Compute gates and write the report."""
    s0_path = base_dir / "stage0_climatology" / "predictions.parquet"
    s1_path = base_dir / "stage1_seasonal" / "predictions.parquet"
    if not s0_path.exists() or not s1_path.exists():
        raise FileNotFoundError(f"Missing predictions: s0={s0_path.exists()} s1={s1_path.exists()}")

    if output_dir is None:
        output_dir = base_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    s0 = pd.read_parquet(s0_path)
    s1 = pd.read_parquet(s1_path)
    logger.info("Loaded Stage 0 ({} rows) and Stage 1 ({} rows)", len(s0), len(s1))

    pairs = sorted(set(zip(s0["station"], s0["target"], strict=False)))
    logger.info("Evaluating {} (station, target) pairs", len(pairs))

    by_pair: dict[str, dict] = {}
    s0_crps_all: list[np.ndarray] = []
    s1_crps_all: list[np.ndarray] = []
    s0_pit_all: list[np.ndarray] = []
    s1_pit_all: list[np.ndarray] = []

    for station, target in pairs:
        key = f"{station}/{target}"
        s0_pair = s0[(s0["station"] == station) & (s0["target"] == target)]
        s1_pair = s1[(s1["station"] == station) & (s1["target"] == target)]

        # Match on (date, fold_idx) — both stages used identical folds.
        merged = s0_pair.merge(
            s1_pair[["date", "fold_idx", "mu_cal", "sigma_cal", "crps"]],
            on=["date", "fold_idx"], suffixes=("_s0", "_s1")
        )
        if merged.empty:
            logger.warning("{}: no matched rows between s0 and s1", key)
            continue

        # Recompute per-pair metrics from arrays
        s0_metrics = _per_pair_metrics(s0_pair)
        s1_metrics = _per_pair_metrics(s1_pair)
        if not s0_metrics or not s1_metrics:
            continue

        # CRPSS using matched arrays (same length, same dates)
        # Use the joined frame's per-row crps for fairness
        crps_s0 = merged["crps_s0"].dropna().values
        crps_s1 = merged["crps_s1"].dropna().values
        common_n = min(len(crps_s0), len(crps_s1))
        crps_s0 = crps_s0[:common_n]
        crps_s1 = crps_s1[:common_n]
        pair_crpss = float(crpss(crps_s1, crps_s0))

        by_pair[key] = {
            "n": s1_metrics["n"],
            "stage0": {k: v for k, v in s0_metrics.items() if k not in ("crps_array", "pit")},
            "stage1": {k: v for k, v in s1_metrics.items() if k not in ("crps_array", "pit")},
            "crpss": pair_crpss,
            "crps_delta_pct": (s1_metrics["crps_mean"] - s0_metrics["crps_mean"])
                              / s0_metrics["crps_mean"] * 100.0
                              if s0_metrics["crps_mean"] > 0 else None,
        }
        s0_crps_all.append(s0_metrics["crps_array"])
        s1_crps_all.append(s1_metrics["crps_array"])
        s0_pit_all.append(s0_metrics["pit"])
        s1_pit_all.append(s1_metrics["pit"])

    # Overall pooled CRPSS
    s0_crps_pooled = np.concatenate(s0_crps_all)
    s1_crps_pooled = np.concatenate(s1_crps_all)
    overall_crpss = float(crpss(s1_crps_pooled, s0_crps_pooled))

    # Pooled PIT chi-squared
    s0_pit_pooled = np.concatenate(s0_pit_all)
    s1_pit_pooled = np.concatenate(s1_pit_all)
    s0_chi2, s0_chi2_p = pit_chi_squared(s0_pit_pooled)
    s1_chi2, s1_chi2_p = pit_chi_squared(s1_pit_pooled)

    # === GATES ===
    gates = {}

    # G1: Overall CRPSS ≥ 2%
    g1_threshold = 0.02
    gates["G1_crpss_overall"] = {
        "name": "Overall CRPSS ≥ +2%",
        "threshold": g1_threshold,
        "value": overall_crpss,
        "pass": overall_crpss >= g1_threshold,
    }

    # G2: ≥12 of 15 STATIONS (not pairs) have PIT chi-squared p ≥ 0.05
    # Need to aggregate by station (max+min combined per station)
    pit_by_station: dict[str, list[np.ndarray]] = {}
    for station, target in pairs:
        key = f"{station}/{target}"
        if key not in by_pair:
            continue
        # Re-extract pit for this station/target
        s1_pair = s1[(s1["station"] == station) & (s1["target"] == target)]
        valid = s1_pair.dropna(subset=["mu_cal", "sigma_cal", "obs"])
        if valid.empty:
            continue
        pit = pit_values(valid["mu_cal"].values, valid["sigma_cal"].values, valid["obs"].values)
        pit_by_station.setdefault(station, []).append(pit)

    station_pit_pass: dict[str, bool] = {}
    station_pit_pvalues: dict[str, float] = {}
    for station, pit_arrs in pit_by_station.items():
        pooled = np.concatenate(pit_arrs)
        _, p = pit_chi_squared(pooled)
        station_pit_pvalues[station] = p
        station_pit_pass[station] = p >= 0.05
    n_stations = len(station_pit_pass)
    n_pit_pass = sum(station_pit_pass.values())
    gates["G2_pit_uniformity"] = {
        "name": f"≥12 of {n_stations} stations PIT-uniform (chi² p ≥ 0.05)",
        "threshold": 12,
        "value": n_pit_pass,
        "n_stations": n_stations,
        "pass": n_pit_pass >= 12,
        "per_station_pvalues": {s: round(p, 4) for s, p in station_pit_pvalues.items()},
    }

    # G3: ≤±3% reliability deviation per decile (overall)
    overall_rel = reliability_diagram_data(
        s1[(s1["mu_cal"].notna())]["mu_cal"].values,
        s1[(s1["mu_cal"].notna())]["sigma_cal"].values,
        s1[(s1["mu_cal"].notna())]["obs"].values,
        threshold=80.0,
    )
    obs_freq = np.array([o for o in overall_rel["observed_freq"] if not np.isnan(o)])
    fcst_prob = np.array([f for f, o in zip(overall_rel["forecast_prob"], overall_rel["observed_freq"], strict=False) if not np.isnan(o)])
    max_dev = float(np.max(np.abs(obs_freq - fcst_prob))) if len(obs_freq) else float("nan")
    gates["G3_reliability"] = {
        "name": "Max reliability deviation ≤ ±3% per decile (overall, threshold=80°F)",
        "threshold": 0.03,
        "value": max_dev,
        "pass": (max_dev <= 0.03) if not np.isnan(max_dev) else False,
    }

    # G4: No station regression > 0.5% — count pairs where Stage 1 worse than Stage 0 by >0.5%
    regressions = {k: v["crps_delta_pct"] for k, v in by_pair.items()
                   if v["crps_delta_pct"] is not None and v["crps_delta_pct"] > 0.5}
    gates["G4_no_station_regression"] = {
        "name": "No (station,target) regresses Stage 1 CRPS vs Stage 0 by > 0.5%",
        "threshold": 0,
        "value": len(regressions),
        "regressions": regressions,
        "pass": len(regressions) == 0,
    }

    # G5: PIT improvement: ≥12 of 15 stations have Stage 1 chi² < Stage 0 chi²
    pit_by_station_s0: dict[str, list[np.ndarray]] = {}
    for station, target in pairs:
        s0_pair = s0[(s0["station"] == station) & (s0["target"] == target)]
        valid = s0_pair.dropna(subset=["mu_cal", "sigma_cal", "obs"])
        if valid.empty:
            continue
        pit = pit_values(valid["mu_cal"].values, valid["sigma_cal"].values, valid["obs"].values)
        pit_by_station_s0.setdefault(station, []).append(pit)
    station_pit_improved: dict[str, bool] = {}
    s0_chi2_by_station: dict[str, float] = {}
    s1_chi2_by_station: dict[str, float] = {}
    for station in station_pit_pvalues:
        s0_chi, _ = pit_chi_squared(np.concatenate(pit_by_station_s0[station]))
        s1_chi, _ = pit_chi_squared(np.concatenate(pit_by_station[station]))
        s0_chi2_by_station[station] = s0_chi
        s1_chi2_by_station[station] = s1_chi
        station_pit_improved[station] = s1_chi < s0_chi
    n_pit_improved = sum(station_pit_improved.values())
    gates["G5_pit_improvement"] = {
        "name": f"≥12 of {n_stations} stations: Stage 1 PIT chi² < Stage 0 PIT chi²",
        "threshold": 12,
        "value": n_pit_improved,
        "pass": n_pit_improved >= 12,
        "s0_chi2_by_station": {s: round(c, 2) for s, c in s0_chi2_by_station.items()},
        "s1_chi2_by_station": {s: round(c, 2) for s, c in s1_chi2_by_station.items()},
    }

    all_pass = all(g["pass"] for g in gates.values())

    report = {
        "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
        "n_pairs": len(by_pair),
        "n_stations": n_stations,
        "overall": {
            "crpss": overall_crpss,
            "stage0_crps_mean": float(np.mean(s0_crps_pooled)),
            "stage1_crps_mean": float(np.mean(s1_crps_pooled)),
            "stage0_pit_chi2_pvalue": s0_chi2_p,
            "stage1_pit_chi2_pvalue": s1_chi2_p,
        },
        "gates": gates,
        "all_gates_pass": all_pass,
        "by_pair": dict(by_pair),
    }

    out_path = output_dir / "phase2_gate_report.json"
    with out_path.open("w") as f:
        json.dump(report, f, indent=2, default=float)
    logger.info("Wrote {}", out_path)

    # Render human-readable HTML
    _render_html(report, output_dir / "phase2_gate_report.html")
    return report


def _render_html(report: dict, out_path: Path) -> None:
    lines = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>KB4 Phase 2 Stage 1 Gate Report</title>",
        "<style>",
        "body{font-family:-apple-system,Inter,sans-serif;background:#f7f6f2;color:#28251d;max-width:1200px;margin:2em auto;padding:0 1em;}",
        "h1,h2,h3{font-weight:600;margin-top:1.5em;}",
        ".pass{color:#437a22;font-weight:600;}",
        ".fail{color:#a12c7b;font-weight:600;}",
        "table{border-collapse:collapse;margin:1em 0;width:100%;}",
        "th,td{border:1px solid #d4d1ca;padding:6px 10px;text-align:left;font-size:13px;}",
        "th{background:#f0eee8;}",
        ".kpi{display:inline-block;border:1px solid #d4d1ca;background:#f9f8f5;padding:8px 14px;margin:4px 8px 4px 0;border-radius:4px;}",
        ".kpi-label{font-size:11px;color:#7a7974;text-transform:uppercase;letter-spacing:0.5px;}",
        ".kpi-value{font-size:20px;font-weight:700;font-feature-settings:'tnum' 1,'lnum' 1;}",
        "</style></head><body>",
        f"<h1>KB4 Phase 2 — Stage 1 Acceptance Gate</h1>",
        f"<p>Generated: {report['timestamp_utc']}</p>",
    ]
    overall_status = "<span class='pass'>PASS — ALL GATES MET</span>" if report["all_gates_pass"] else "<span class='fail'>FAIL — see gates below</span>"
    lines.append(f"<h2>Overall: {overall_status}</h2>")

    o = report["overall"]
    lines.append("<div>")
    lines.append(f"<div class='kpi'><div class='kpi-label'>Overall CRPSS</div><div class='kpi-value'>{o['crpss']*100:.2f}%</div></div>")
    lines.append(f"<div class='kpi'><div class='kpi-label'>Stage 0 mean CRPS</div><div class='kpi-value'>{o['stage0_crps_mean']:.3f}</div></div>")
    lines.append(f"<div class='kpi'><div class='kpi-label'>Stage 1 mean CRPS</div><div class='kpi-value'>{o['stage1_crps_mean']:.3f}</div></div>")
    lines.append(f"<div class='kpi'><div class='kpi-label'>Pairs evaluated</div><div class='kpi-value'>{report['n_pairs']}</div></div>")
    lines.append("</div>")

    # Gate detail
    lines.append("<h2>Gates</h2><table><tr><th>Gate</th><th>Result</th><th>Value</th><th>Threshold</th></tr>")
    for gid, g in report["gates"].items():
        cls = "pass" if g["pass"] else "fail"
        verdict = "PASS" if g["pass"] else "FAIL"
        lines.append(
            f"<tr><td><b>{gid}</b><br>{g['name']}</td>"
            f"<td><span class='{cls}'>{verdict}</span></td>"
            f"<td>{g.get('value')}</td><td>{g.get('threshold')}</td></tr>"
        )
    lines.append("</table>")

    # Per-pair detail
    lines.append("<h2>Per-(station, target)</h2><table>")
    lines.append("<tr><th>Pair</th><th>n</th><th>S0 CRPS</th><th>S1 CRPS</th><th>CRPSS</th><th>Δ%</th>"
                 "<th>S1 PIT χ² p</th><th>S1 max-decile dev</th><th>S1 bias</th><th>S1 σ</th></tr>")
    for k, v in sorted(report["by_pair"].items()):
        s0c = v["stage0"]["crps_mean"]
        s1c = v["stage1"]["crps_mean"]
        crpss_v = v["crpss"]
        delta = v["crps_delta_pct"]
        delta_cls = "pass" if (delta is None or delta <= 0.5) else "fail"
        lines.append(
            f"<tr><td>{k}</td><td>{v['n']}</td>"
            f"<td>{s0c:.3f}</td><td>{s1c:.3f}</td>"
            f"<td>{crpss_v*100:+.2f}%</td>"
            f"<td class='{delta_cls}'>{delta:+.2f}%</td>"
            f"<td>{v['stage1']['pit_chi2_pvalue']:.3f}</td>"
            f"<td>{v['stage1']['max_decile_deviation']:.3f}</td>"
            f"<td>{v['stage1']['bias']:+.2f}</td>"
            f"<td>{v['stage1']['sharpness']:.2f}</td></tr>"
        )
    lines.append("</table>")

    # Per-station PIT detail
    g2 = report["gates"]["G2_pit_uniformity"]
    lines.append("<h2>Per-station PIT uniformity (Stage 1)</h2><table>")
    lines.append("<tr><th>Station</th><th>chi² p-value</th><th>Pass (≥0.05)</th></tr>")
    for s, p in sorted(g2["per_station_pvalues"].items()):
        passed = p >= 0.05
        lines.append(f"<tr><td>{s}</td><td>{p:.4f}</td>"
                     f"<td class='{'pass' if passed else 'fail'}'>{'YES' if passed else 'NO'}</td></tr>")
    lines.append("</table>")

    lines.append("</body></html>")
    out_path.write_text("\n".join(lines))
    logger.info("Wrote {}", out_path)


def main() -> int:
    base_dir = Path("/home/user/workspace/kb4/data/backtest/results/phase2_20260504")
    if len(sys.argv) > 1:
        base_dir = Path(sys.argv[1])
    if not base_dir.exists():
        logger.error("Base dir not found: {}", base_dir)
        return 2
    report = evaluate(base_dir)
    print(json.dumps({
        "all_gates_pass": report["all_gates_pass"],
        "overall_crpss": report["overall"]["crpss"],
        "gates": {k: g["pass"] for k, g in report["gates"].items()},
    }, indent=2))
    return 0 if report["all_gates_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
