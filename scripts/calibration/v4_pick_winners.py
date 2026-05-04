"""v4 §3 Day 6-8 — choose a winner config per (station, target).

Reads the JSON written by ``v4_tune.py grid`` and picks the lowest
holdout-CRPS converged config for each station-target.  Reports
improvement vs the live FIX-V2-PRIORS defaults so we can decide whether
the §3.4 ≥10% acceptance gate is met.

Outputs:
    kb4_audit/v4_grid_winners.json — machine-readable per-pair winner
    kb4_audit/v4_grid_winners.md   — human-readable table + summary
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# The live defaults, mirroring _FIX_V2_PRIORS_*_DEFAULT in seasonal.py.
DEFAULT_VAR_PRIOR_LABEL = "default"
DEFAULT_LAM_VAR = 0.0   # closest cell in the grid to live default 0.5
DEFAULT_LAM_MU_SEASONAL = 0.0  # closest grid cell to live default 0.001
DEFAULT_DISTRIBUTION = "normal"

ACCEPT_GATE_PCT = 10.0  # v4 §3.4 acceptance: winner must beat default by >=10%
MEDIOCRE_FLOOR_PCT = 0.0


def _is_default_cell(rec: dict[str, Any]) -> bool:
    """Closest match to the live FIX-V2-PRIORS defaults that exists in the grid."""
    return (
        rec.get("var_prior_label") == DEFAULT_VAR_PRIOR_LABEL
        and float(rec.get("lam_var", -1)) == DEFAULT_LAM_VAR
        and float(rec.get("lam_mu_seasonal", -1)) == DEFAULT_LAM_MU_SEASONAL
        and rec.get("distribution_family") == DEFAULT_DISTRIBUTION
    )


def _improvement_pct(winner: float | None, baseline: float | None) -> float | None:
    if winner is None or baseline is None:
        return None
    if baseline <= 0.0:
        return None
    return 100.0 * (baseline - winner) / baseline


def _format_winner_row(w: dict[str, Any]) -> str:
    pair = f"{w['station']}/{w['target']}"
    if w.get("status") == "FAILED_NON_CONVERGENCE":
        return f"| {pair} | _no converged configs_ | — | — | — | — |"
    cfg = w["winner"]
    impr = w.get("improvement_pct")
    impr_str = "—" if impr is None else f"{impr:+.2f}%"
    return (
        f"| {pair} | {cfg['var_prior_label']} / λvar={cfg['lam_var']} / "
        f"λmu={cfg['lam_mu_seasonal']} / {cfg['distribution_family']} "
        f"| {cfg['crps_holdout']:.4f} | {w['default_crps_holdout']:.4f} "
        f"| {impr_str} | {'✅' if (impr is not None and impr >= ACCEPT_GATE_PCT) else ''} |"
    )


def pick_winners(grid_payload: dict[str, Any]) -> dict[str, Any]:
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in grid_payload["records"]:
        by_pair.setdefault((r["station"], r["target"]), []).append(r)

    pairs: list[dict[str, Any]] = []
    for (station, target), rows in sorted(by_pair.items()):
        converged = [r for r in rows if r.get("converged") and r.get("crps_holdout") is not None]
        if not converged:
            pairs.append({
                "station": station,
                "target": target,
                "status": "FAILED_NON_CONVERGENCE",
                "n_total": len(rows),
                "n_converged": 0,
            })
            continue

        winner = min(converged, key=lambda r: r["crps_holdout"])
        defaults = [r for r in rows if _is_default_cell(r)]
        default = defaults[0] if defaults else None
        default_crps = default["crps_holdout"] if default and default.get("crps_holdout") is not None else None
        improvement = _improvement_pct(winner["crps_holdout"], default_crps)

        pairs.append({
            "station": station,
            "target": target,
            "status": "OK",
            "n_total": len(rows),
            "n_converged": len(converged),
            "winner": {
                "var_prior_label": winner["var_prior_label"],
                "var_prior": winner["var_prior"],
                "lam_var": winner["lam_var"],
                "lam_mu_seasonal": winner["lam_mu_seasonal"],
                "distribution_family": winner["distribution_family"],
                "config_hash": winner["config_hash"],
                "crps_holdout": winner["crps_holdout"],
                "crps_train": winner.get("crps_train"),
            },
            "default_crps_holdout": default_crps,
            "improvement_pct": improvement,
        })

    return {
        "schema_version": "v4_pick_winners.1",
        "n_pairs": len(pairs),
        "accept_gate_pct": ACCEPT_GATE_PCT,
        "pairs": pairs,
        "summary": _summarise(pairs),
    }


def _summarise(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [p for p in pairs if p["status"] == "OK"]
    failed = [p for p in pairs if p["status"] == "FAILED_NON_CONVERGENCE"]
    with_impr = [p for p in ok if p.get("improvement_pct") is not None]

    accepted = [p for p in with_impr if p["improvement_pct"] >= ACCEPT_GATE_PCT]
    mediocre = [p for p in with_impr if 0.0 <= p["improvement_pct"] < ACCEPT_GATE_PCT]
    no_lift = [p for p in with_impr if p["improvement_pct"] < 0.0]

    impr_values = [p["improvement_pct"] for p in with_impr]

    family_counts = Counter(p["winner"]["distribution_family"] for p in ok)
    lam_var_counts = Counter(float(p["winner"]["lam_var"]) for p in ok)
    lam_mu_counts = Counter(float(p["winner"]["lam_mu_seasonal"]) for p in ok)
    var_prior_counts = Counter(p["winner"]["var_prior_label"] for p in ok)

    return {
        "n_total": len(pairs),
        "n_ok": len(ok),
        "n_failed": len(failed),
        "n_accepted_gate_10pct": len(accepted),
        "n_mediocre_0_to_10pct": len(mediocre),
        "n_no_lift": len(no_lift),
        "improvement_pct": {
            "median": statistics.median(impr_values) if impr_values else None,
            "max": max(impr_values) if impr_values else None,
            "min": min(impr_values) if impr_values else None,
            "mean": statistics.fmean(impr_values) if impr_values else None,
        },
        "winner_distribution_family": dict(family_counts),
        "winner_lam_var": {str(k): v for k, v in sorted(lam_var_counts.items())},
        "winner_lam_mu_seasonal": {str(k): v for k, v in sorted(lam_mu_counts.items())},
        "winner_var_prior": dict(var_prior_counts),
        "failed_pairs": [f"{p['station']}/{p['target']}" for p in failed],
    }


def render_md(result: dict[str, Any]) -> str:
    s = result["summary"]
    lines: list[str] = []
    lines.append("# v4 §3 Day 6-8 Grid-Search Winners\n")
    lines.append(f"_Acceptance gate: winner must beat default holdout CRPS by ≥{ACCEPT_GATE_PCT:.0f}%._\n")
    lines.append("## Summary\n")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    lines.append(f"| total station-targets | {s['n_total']} |")
    lines.append(f"| OK (winner picked) | {s['n_ok']} |")
    lines.append(f"| FAILED_NON_CONVERGENCE | {s['n_failed']} |")
    lines.append(f"| **accepted ≥10% improvement** | **{s['n_accepted_gate_10pct']}** |")
    lines.append(f"| mediocre 0–10% | {s['n_mediocre_0_to_10pct']} |")
    lines.append(f"| no lift / regression | {s['n_no_lift']} |")
    impr = s["improvement_pct"]
    if impr["median"] is not None:
        lines.append(f"| median improvement | {impr['median']:+.2f}% |")
        lines.append(f"| mean improvement | {impr['mean']:+.2f}% |")
        lines.append(f"| max improvement | {impr['max']:+.2f}% |")
        lines.append(f"| min improvement | {impr['min']:+.2f}% |")
    lines.append("")
    lines.append("### Winner config breakdown\n")
    lines.append("**Distribution family:**")
    for k, v in s["winner_distribution_family"].items():
        lines.append(f"- {k}: {v}")
    lines.append("\n**lam_var:**")
    for k, v in s["winner_lam_var"].items():
        lines.append(f"- {k}: {v}")
    lines.append("\n**lam_mu_seasonal:**")
    for k, v in s["winner_lam_mu_seasonal"].items():
        lines.append(f"- {k}: {v}")
    lines.append("\n**var_prior:**")
    for k, v in s["winner_var_prior"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")

    if s["failed_pairs"]:
        lines.append("### Failed pairs\n")
        for p in s["failed_pairs"]:
            lines.append(f"- {p}")
        lines.append("")

    lines.append("## Per-station-target results\n")
    lines.append("| station/target | winner config (var_prior / λvar / λmu / family) | winner CRPS | default CRPS | improvement | gate |")
    lines.append("|---|---|---|---|---|---|")
    by_station: dict[str, list[dict[str, Any]]] = {}
    for p in result["pairs"]:
        by_station.setdefault(p["station"], []).append(p)
    for station in sorted(by_station):
        for p in sorted(by_station[station], key=lambda r: r["target"]):
            lines.append(_format_winner_row(p))
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="v4_pick_winners")
    parser.add_argument("--grid", required=True, help="Path to grid JSON written by v4_tune.py grid")
    parser.add_argument(
        "--out-json", default="/home/user/workspace/kb4_audit/v4_grid_winners.json",
    )
    parser.add_argument(
        "--out-md", default="/home/user/workspace/kb4_audit/v4_grid_winners.md",
    )
    args = parser.parse_args(argv)

    grid_path = Path(args.grid)
    grid = json.loads(grid_path.read_text())
    result = pick_winners(grid)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, default=str))

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_md(result))

    s = result["summary"]
    print(
        f"v4_pick_winners: pairs={s['n_total']} ok={s['n_ok']} "
        f"failed={s['n_failed']} accepted={s['n_accepted_gate_10pct']} "
        f"mediocre={s['n_mediocre_0_to_10pct']} regressed={s['n_no_lift']}"
    )
    print(f"  json: {out_json}")
    print(f"  md:   {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
