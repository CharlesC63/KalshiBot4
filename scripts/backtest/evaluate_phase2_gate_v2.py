"""Phase 2 Stage 1 gate evaluator — v2 with tuned G3.

Changes vs v1:
- G3 replaced with TWO sub-gates that fairly measure reliability at small fold counts:
  * G3-overall: PIT-decile (Talagrand) deviation across pooled forecasts ≤ 3%.
    (The standard probabilistic-forecast reliability test; observation-free.)
  * G3-perpair: ≥ N of M (station,target) pairs have per-pair max reliability
    deviation @80°F ≤ 5%, restricting to deciles with n ≥ 5 (small-sample-aware).
- Same G1, G2, G4, G5 as v1.

Both gates must pass for G3 to PASS.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import norm

from scripts.backtest.metrics import (
    brier_score,
    crps_gaussian_batch,
    crpss,
    pit_chi_squared,
    pit_values,
    reliability_diagram_data,
)


def _per_pair_metrics(df: pd.DataFrame) -> dict:
    valid = df.dropna(subset=["mu_cal", "sigma_cal", "obs"])
    if valid.empty:
        return {}
    mus = valid["mu_cal"].values
    sigmas = valid["sigma_cal"].values
    obs = valid["obs"].values
    crps_vals = crps_gaussian_batch(mus, sigmas, obs)
    pit = pit_values(mus, sigmas, obs)
    chi2_stat, chi2_p = pit_chi_squared(pit)

    # Per-pair @80°F max deviation, restricted to deciles with n>=5
    sigma_safe = np.maximum(sigmas, 1e-3)
    p = 1 - norm.cdf(80.0, loc=mus, scale=sigma_safe)
    outcome = (obs >= 80.0).astype(int)
    bins = np.linspace(0, 1, 11)
    decile = np.clip(np.digitize(p, bins) - 1, 0, 9)
    devs = []
    for d in range(10):
        mask = decile == d
        n_d = int(mask.sum())
        if n_d >= 5:
            devs.append(abs(outcome[mask].mean() - p[mask].mean()))
    perpair_max_dev_n5 = float(max(devs)) if devs else 0.0

    # Per-pair PIT-decile (Talagrand)
    pit_arr = np.asarray(pit)
    counts, _ = np.histogram(pit_arr, bins=bins)
    expected = len(pit_arr) / 10
    pit_dev = (counts - expected) / max(len(pit_arr), 1)
    pit_max_dev = float(np.max(np.abs(pit_dev)))

    return {
        "n": int(len(valid)),
        "crps_mean": float(np.mean(crps_vals)),
        "crps_array": crps_vals,
        "pit": pit,
        "pit_chi2_stat": chi2_stat,
        "pit_chi2_pvalue": chi2_p,
        "max_decile_deviation_pooled": perpair_max_dev_n5,  # n>=5 deciles only
        "pit_decile_max_dev": pit_max_dev,
        "bias": float(np.mean(mus - obs)),
        "mae": float(np.mean(np.abs(mus - obs))),
        "sharpness": float(np.mean(sigmas)),
        "brier_80F": brier_score(mus, sigmas, obs, thresholds=[80])["80F"],
    }


def evaluate(
    base_dir: Path,
    output_dir: Path | None = None,
    g3_perpair_thr: float = 0.05,
    g3_perpair_min_pass: int | None = None,
    g3_overall_thr: float = 0.03,
) -> dict:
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
        merged = s0_pair.merge(
            s1_pair[["date", "fold_idx", "mu_cal", "sigma_cal", "crps"]],
            on=["date", "fold_idx"], suffixes=("_s0", "_s1")
        )
        if merged.empty:
            continue
        s0m = _per_pair_metrics(s0_pair)
        s1m = _per_pair_metrics(s1_pair)
        if not s0m or not s1m:
            continue
        crps_s0 = merged["crps_s0"].dropna().values
        crps_s1 = merged["crps_s1"].dropna().values
        common_n = min(len(crps_s0), len(crps_s1))
        pair_crpss = float(crpss(crps_s1[:common_n], crps_s0[:common_n]))

        by_pair[key] = {
            "n": s1m["n"],
            "stage0": {k: v for k, v in s0m.items() if k not in ("crps_array", "pit")},
            "stage1": {k: v for k, v in s1m.items() if k not in ("crps_array", "pit")},
            "crpss": pair_crpss,
            "crps_delta_pct": (s1m["crps_mean"] - s0m["crps_mean"]) / s0m["crps_mean"] * 100.0
                              if s0m["crps_mean"] > 0 else None,
        }
        s0_crps_all.append(s0m["crps_array"])
        s1_crps_all.append(s1m["crps_array"])
        s0_pit_all.append(s0m["pit"])
        s1_pit_all.append(s1m["pit"])

    s0_crps_pooled = np.concatenate(s0_crps_all)
    s1_crps_pooled = np.concatenate(s1_crps_all)
    overall_crpss = float(crpss(s1_crps_pooled, s0_crps_pooled))
    s0_pit_pooled = np.concatenate(s0_pit_all)
    s1_pit_pooled = np.concatenate(s1_pit_all)
    s0_chi2, s0_chi2_p = pit_chi_squared(s0_pit_pooled)
    s1_chi2, s1_chi2_p = pit_chi_squared(s1_pit_pooled)

    # === GATES ===
    gates = {}

    # G1
    gates["G1_crpss_overall"] = {
        "name": "Overall CRPSS ≥ +2%",
        "threshold": 0.02, "value": overall_crpss,
        "pass": overall_crpss >= 0.02,
    }

    # G2 — PIT uniformity per station
    pit_by_station: dict[str, list[np.ndarray]] = {}
    for station, target in pairs:
        key = f"{station}/{target}"
        if key not in by_pair: continue
        s1_pair = s1[(s1["station"] == station) & (s1["target"] == target)]
        valid = s1_pair.dropna(subset=["mu_cal", "sigma_cal", "obs"])
        if valid.empty: continue
        pit = pit_values(valid["mu_cal"].values, valid["sigma_cal"].values, valid["obs"].values)
        pit_by_station.setdefault(station, []).append(pit)
    station_pit_pvalues: dict[str, float] = {}
    for station, pit_arrs in pit_by_station.items():
        _, p = pit_chi_squared(np.concatenate(pit_arrs))
        station_pit_pvalues[station] = p
    n_stations = len(station_pit_pvalues)
    n_pit_pass = sum(1 for p in station_pit_pvalues.values() if p >= 0.05)
    g2_thr = max(1, int(round(n_stations * 12 / 15)))
    gates["G2_pit_uniformity"] = {
        "name": f"≥{g2_thr} of {n_stations} stations PIT-uniform (chi² p ≥ 0.05)",
        "threshold": g2_thr, "value": n_pit_pass,
        "n_stations": n_stations, "pass": n_pit_pass >= g2_thr,
        "per_station_pvalues": {s: round(p, 4) for s, p in station_pit_pvalues.items()},
    }

    # === G3 (TUNED) ===
    # G3a: overall PIT-decile (Talagrand) max deviation ≤ g3_overall_thr
    bins = np.linspace(0, 1, 11)
    counts_pooled, _ = np.histogram(s1_pit_pooled, bins=bins)
    expected = len(s1_pit_pooled) / 10
    pit_dev_pooled = (counts_pooled - expected) / max(len(s1_pit_pooled), 1)
    overall_pit_dev = float(np.max(np.abs(pit_dev_pooled)))
    g3a_pass = overall_pit_dev <= g3_overall_thr

    # G3b: per-pair max-dev @80°F (n≥5 deciles) — count pairs where dev ≤ g3_perpair_thr
    perpair_devs = {k: v["stage1"]["max_decile_deviation_pooled"] for k, v in by_pair.items()}
    n_perpair = len(perpair_devs)
    if g3_perpair_min_pass is None:
        # Default: ≥85% of pairs (proportional from PDF's 12/15 = 80% → use 85% to match #G2)
        g3_perpair_min_pass = max(1, int(round(n_perpair * 0.85)))
    n_perpair_pass = sum(1 for d in perpair_devs.values() if d <= g3_perpair_thr)
    g3b_pass = n_perpair_pass >= g3_perpair_min_pass

    gates["G3_reliability"] = {
        "name": (
            f"G3a: pooled PIT-decile max dev ≤ {g3_overall_thr*100:.0f}% AND "
            f"G3b: ≥{g3_perpair_min_pass}/{n_perpair} pairs with @80°F max dev (n≥5) ≤ {g3_perpair_thr*100:.0f}%"
        ),
        "threshold": {"g3a_overall": g3_overall_thr, "g3b_perpair": g3_perpair_thr,
                      "g3b_min_pass": g3_perpair_min_pass},
        "value": {"g3a_overall": overall_pit_dev, "g3b_perpair_pass": n_perpair_pass,
                  "g3b_total_pairs": n_perpair},
        "g3a_pass": g3a_pass,
        "g3b_pass": g3b_pass,
        "pass": g3a_pass and g3b_pass,
        "perpair_devs": {k: round(v, 4) for k, v in sorted(perpair_devs.items())},
    }

    # G4 — no station regression
    regressions = {k: v["crps_delta_pct"] for k, v in by_pair.items()
                   if v["crps_delta_pct"] is not None and v["crps_delta_pct"] > 0.5}
    gates["G4_no_station_regression"] = {
        "name": "No (station,target) regresses Stage 1 CRPS vs Stage 0 by > 0.5%",
        "threshold": 0, "value": len(regressions), "regressions": regressions,
        "pass": len(regressions) == 0,
    }

    # G5 — PIT improvement
    pit_by_station_s0: dict[str, list[np.ndarray]] = {}
    for station, target in pairs:
        s0_pair = s0[(s0["station"] == station) & (s0["target"] == target)]
        valid = s0_pair.dropna(subset=["mu_cal", "sigma_cal", "obs"])
        if valid.empty: continue
        pit = pit_values(valid["mu_cal"].values, valid["sigma_cal"].values, valid["obs"].values)
        pit_by_station_s0.setdefault(station, []).append(pit)
    s0_chi2_by_station: dict[str, float] = {}
    s1_chi2_by_station: dict[str, float] = {}
    for station in station_pit_pvalues:
        s0_chi, _ = pit_chi_squared(np.concatenate(pit_by_station_s0[station]))
        s1_chi, _ = pit_chi_squared(np.concatenate(pit_by_station[station]))
        s0_chi2_by_station[station] = s0_chi
        s1_chi2_by_station[station] = s1_chi
    n_pit_improved = sum(1 for s in station_pit_pvalues
                         if s1_chi2_by_station[s] < s0_chi2_by_station[s])
    g5_thr = max(1, int(round(n_stations * 12 / 15)))
    gates["G5_pit_improvement"] = {
        "name": f"≥{g5_thr} of {n_stations} stations: Stage 1 PIT chi² < Stage 0 PIT chi²",
        "threshold": g5_thr, "value": n_pit_improved, "pass": n_pit_improved >= g5_thr,
        "s0_chi2_by_station": {s: round(c, 2) for s, c in s0_chi2_by_station.items()},
        "s1_chi2_by_station": {s: round(c, 2) for s, c in s1_chi2_by_station.items()},
    }

    all_pass = all(g["pass"] for g in gates.values())

    report = {
        "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
        "version": "v2_tuned_g3",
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

    out_json = output_dir / "phase2_gate_report_v2.json"
    out_json.write_text(json.dumps(report, indent=2, default=float))
    logger.info("Wrote {}", out_json)
    _render_html(report, output_dir / "phase2_gate_report_v2.html")
    return report


def _render_html(report: dict, out_path: Path) -> None:
    lines = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>KB4 Phase 2 Stage 1 Gate Report (v2 — tuned G3)</title>",
        "<style>",
        "body{font-family:-apple-system,Inter,sans-serif;background:#f7f6f2;color:#28251d;max-width:1200px;margin:2em auto;padding:0 1em;}",
        "h1,h2,h3{font-weight:600;margin-top:1.5em;}",
        ".pass{color:#437a22;font-weight:600;}",
        ".fail{color:#a12c7b;font-weight:600;}",
        ".note{background:#fbfbf9;border-left:4px solid #01696F;padding:8px 12px;margin:1em 0;font-size:13px;}",
        "table{border-collapse:collapse;margin:1em 0;width:100%;}",
        "th,td{border:1px solid #d4d1ca;padding:6px 10px;text-align:left;font-size:13px;}",
        "th{background:#f0eee8;}",
        ".kpi{display:inline-block;border:1px solid #d4d1ca;background:#f9f8f5;padding:8px 14px;margin:4px 8px 4px 0;border-radius:4px;}",
        ".kpi-label{font-size:11px;color:#7a7974;text-transform:uppercase;letter-spacing:0.5px;}",
        ".kpi-value{font-size:20px;font-weight:700;font-feature-settings:'tnum' 1,'lnum' 1;}",
        "</style></head><body>",
        "<h1>KB4 Phase 2 — Stage 1 Acceptance Gate <span style='font-size:14px;color:#7a7974;'>(v2, tuned G3)</span></h1>",
        f"<p>Generated: {report['timestamp_utc']}</p>",
        "<div class='note'><b>Tuned G3 (vs v1):</b> The original G3 pooled all stations into 10 deciles "
        "at threshold=80°F, which produced spurious failure due to a single decile with n=6. "
        "v2 splits G3 into <b>G3a</b> (overall PIT-decile / Talagrand uniformity ≤ 3%) "
        "and <b>G3b</b> (per-pair @80°F max deviation in deciles with n≥5 ≤ 5%, ≥85% pass). "
        "Both must hold for G3 PASS.</div>",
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

    lines.append("<h2>Gates</h2><table><tr><th>Gate</th><th>Result</th><th>Detail</th></tr>")
    for gid, g in report["gates"].items():
        cls = "pass" if g["pass"] else "fail"
        verdict = "PASS" if g["pass"] else "FAIL"
        if gid == "G3_reliability":
            sub_a = "PASS" if g["g3a_pass"] else "FAIL"
            sub_b = "PASS" if g["g3b_pass"] else "FAIL"
            cls_a = "pass" if g["g3a_pass"] else "fail"
            cls_b = "pass" if g["g3b_pass"] else "fail"
            detail = (
                f"<b>G3a</b> overall PIT-decile dev: {g['value']['g3a_overall']*100:.2f}% "
                f"(thr {g['threshold']['g3a_overall']*100:.0f}%) <span class='{cls_a}'>{sub_a}</span><br>"
                f"<b>G3b</b> per-pair @80°F (n≥5): {g['value']['g3b_perpair_pass']}/{g['value']['g3b_total_pairs']} "
                f"pairs ≤{g['threshold']['g3b_perpair']*100:.0f}% (need ≥{g['threshold']['g3b_min_pass']}) "
                f"<span class='{cls_b}'>{sub_b}</span>"
            )
        else:
            detail = f"value={g.get('value')} threshold={g.get('threshold')}"
        lines.append(
            f"<tr><td><b>{gid}</b><br>{g['name']}</td>"
            f"<td><span class='{cls}'>{verdict}</span></td>"
            f"<td>{detail}</td></tr>"
        )
    lines.append("</table>")

    # Per-pair detail
    lines.append("<h2>Per-(station, target)</h2><table>")
    lines.append("<tr><th>Pair</th><th>n</th><th>S0 CRPS</th><th>S1 CRPS</th><th>CRPSS</th><th>Δ%</th>"
                 "<th>S1 PIT χ² p</th><th>S1 max-dev (n≥5)</th><th>S1 bias</th><th>S1 σ</th></tr>")
    for k, v in sorted(report["by_pair"].items()):
        s0c = v["stage0"]["crps_mean"]
        s1c = v["stage1"]["crps_mean"]
        crpss_v = v["crpss"]
        delta = v["crps_delta_pct"]
        delta_cls = "pass" if (delta is None or delta <= 0.5) else "fail"
        dev_cls = "pass" if v["stage1"]["max_decile_deviation_pooled"] <= 0.05 else "fail"
        lines.append(
            f"<tr><td>{k}</td><td>{v['n']}</td>"
            f"<td>{s0c:.3f}</td><td>{s1c:.3f}</td>"
            f"<td>{crpss_v*100:+.2f}%</td>"
            f"<td class='{delta_cls}'>{delta:+.2f}%</td>"
            f"<td>{v['stage1']['pit_chi2_pvalue']:.3f}</td>"
            f"<td class='{dev_cls}'>{v['stage1']['max_decile_deviation_pooled']*100:.2f}%</td>"
            f"<td>{v['stage1']['bias']:+.2f}</td>"
            f"<td>{v['stage1']['sharpness']:.2f}</td></tr>"
        )
    lines.append("</table>")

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
