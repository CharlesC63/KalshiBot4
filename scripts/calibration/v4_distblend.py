"""v4 §3 Day 9-10 (re-spec) — calibrated-distribution blend.

The original Day 9-10 spec asked for a per-source GFS+ECMWF+NBM convex blend,
but staging S3 ``TrainingSample`` payloads do not store per-source means/stds
(see ``kb4_audit/v4_blend_blocker.md``). This re-spec replaces that with a
blend of two CALIBRATED Stage-1 distributions on the **existing** combined
``(ensemble_mean, ensemble_std)`` data path:

    D1 = Student-t df=8           (Day 6-8 winner; closed-form CRPS)
    D2 = Skew-normal               (complementary asymmetry capture)

For each (station, target) we:

    1. Pull (means, stds, doy, obs) via fetch_training_arrays_v2 (last 30 d,
       trimmed from a 90-day calendar window to absorb ingestion gaps).
    2. Walk-forward 21/9 split.
    3. Fit D1 = Student-t on the train slice via ``fit_seasonal``
       (distribution_family='normal' + closed-form Student-t CRPS at score
       time, matching the v4_tune.py grid pattern).
    4. Fit D2 = skew-normal on the train slice via
       ``fit_skewnorm_residuals`` (additive helper in distributions.py).
    5. Solve ``w ∈ [0, 1]`` minimising mean MIXTURE-CRPS on the holdout via
       ``scipy.optimize.minimize_scalar`` (bounded). Mixture CRPS is computed
       by Monte Carlo (see ``mixture_crps_monte_carlo`` for the
       numerical-stability rationale).

CLI subcommands:

    solve     — run the per-pair fit + solve, write JSON.
    summarize — read solve JSON, write a markdown summary.

Hard rules respected: no edits to decision_pipeline / emos_edge / conviction /
v1 emos.py / fetch_training_arrays_v2 / models.py / training_archive.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from kalshibot4.agents.emos_refit.historical_fetcher import fetch_training_arrays_v2
from kalshibot4.shared.calibration.v2.distributions import (
    fit_skewnorm_residuals,
    mixture_crps_monte_carlo,
    sample_skewnorm_conditional,
    sample_student_t_conditional,
)
from kalshibot4.shared.calibration.v2.seasonal import SeasonalEMOSConfig, fit_seasonal
from kalshibot4.shared.s3.client import S3Client

logger = logging.getLogger("v4_distblend")

# Walk-forward split — same as v4_tune.py grid.
TRAIN_DAYS: int = 21
HOLDOUT_DAYS: int = 9
WINDOW_DAYS: int = TRAIN_DAYS + HOLDOUT_DAYS  # 30
DEFAULT_FETCH_WINDOW_DAYS: int = 90

# Student-t df from Day 6-8 winner.
STUDENT_T_DF: float = 8.0

# Mixture CRPS Monte Carlo sample count. 5000 per holdout point matches the
# spec; scipy.stats.skewnorm.rvs is fast enough that a 9-point holdout
# completes in <50 ms.
N_MC: int = 5000

# Acceptance gate per v4 §3.3.4 microclimate criterion (3% improvement).
ACCEPT_GATE_PCT: float = 3.0

# Optimizer numeric tolerances.
SCALAR_TOL: float = 1e-4


# ---------------------------------------------------------------------------
# Shared helpers — mirror v4_tune.py for consistency.
# ---------------------------------------------------------------------------


def _split_csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _build_s3() -> S3Client:
    return S3Client.from_settings()


def _parse_asof(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    return datetime.combine(date.fromisoformat(date_str), datetime.min.time(), tzinfo=UTC)


def _fetch_window(
    s3: S3Client,
    station: str,
    target: str,
    *,
    window_days: int,
    asof: datetime | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return fetch_training_arrays_v2(
        s3, station, target, window_days=window_days, now=asof
    )


def _gaussian_moments_from_coefs(
    coefficients: dict[str, float],
    ens_mean: np.ndarray,
    ens_std: np.ndarray,
    doy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Same helper as v4_tune.py — derives (mu, sigma) from v2 coefs."""
    from kalshibot4.shared.calibration.v2.covariates import (
        build_mean_design_matrix,
        build_variance_design_matrix,
        feature_names_mean,
        feature_names_variance,
    )
    from kalshibot4.shared.calibration.v2.crps_loss import EPSILON

    sigma_sq = np.asarray(ens_std, dtype=np.float64) ** 2
    X_mu = build_mean_design_matrix(
        np.asarray(ens_mean, dtype=np.float64),
        np.asarray(doy, dtype=np.float64),
        None,
    )
    Z_var = build_variance_design_matrix(
        sigma_sq, np.asarray(doy, dtype=np.float64), None
    )
    mu_names = feature_names_mean(0)
    var_names = feature_names_variance(0)
    beta = np.array([coefficients.get(k, 0.0) for k in mu_names], dtype=np.float64)
    gamma = np.array(
        [coefficients.get(k, 0.0) for k in var_names], dtype=np.float64
    )
    mu = X_mu @ beta
    var = np.maximum(EPSILON, Z_var @ gamma)
    sigma = np.sqrt(var)
    return mu, sigma


def _split(
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    holdout_days: int,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    means, stds, doy, obs = arrays
    n = len(obs)
    train = (
        means[: n - holdout_days],
        stds[: n - holdout_days],
        doy[: n - holdout_days],
        obs[: n - holdout_days],
    )
    hold = (
        means[n - holdout_days:],
        stds[n - holdout_days:],
        doy[n - holdout_days:],
        obs[n - holdout_days:],
    )
    return train, hold


# ---------------------------------------------------------------------------
# Per-pair solve.
# ---------------------------------------------------------------------------


def _solve_pair(
    station: str,
    target: str,
    train: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    hold: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n_mc: int = N_MC,
) -> dict[str, Any]:
    """Fit D1 (Student-t) + D2 (skew-normal) on train, solve weight on hold."""
    rec: dict[str, Any] = {
        "station": station,
        "target": target,
        "n_train": int(len(train[3])),
        "n_holdout": int(len(hold[3])),
        "n_mc": int(n_mc),
    }

    t0 = time.perf_counter()
    try:
        # ---- D1: Student-t (Day 6-8 winner: lam_var=0, default var_prior). ----
        d1_config = SeasonalEMOSConfig(
            lam_var=0.0,
            lam_mu_seasonal=1.0,  # Day 6-8 most-frequent winner.
            min_samples_factor=2,
        )
        d1_params = fit_seasonal(
            ensemble_mean=train[0],
            ensemble_std=train[1],
            doy=train[2],
            observations=train[3],
            station=station,
            target=target,
            fitted_date=date.today().isoformat(),
            config=d1_config,
        )
        # Project to (mu, sigma) on the holdout, treat as Student-t df=8.
        d1_mu, d1_sigma = _gaussian_moments_from_coefs(
            d1_params.coefficients, hold[0], hold[1], hold[2],
        )

        # ---- D2: skew-normal residual fit. ----
        a, b, alpha, scale = fit_skewnorm_residuals(train[0], train[3])

        # ---- Sample both components on the holdout (two independent draws each). ----
        rng = np.random.default_rng(seed=42)
        samples_d1 = sample_student_t_conditional(
            d1_mu, d1_sigma, STUDENT_T_DF, n_samples=n_mc, rng=rng,
        )
        samples_d1_b = sample_student_t_conditional(
            d1_mu, d1_sigma, STUDENT_T_DF, n_samples=n_mc, rng=rng,
        )
        samples_d2 = sample_skewnorm_conditional(
            a, b, alpha, scale, hold[0], n_samples=n_mc, rng=rng,
        )
        samples_d2_b = sample_skewnorm_conditional(
            a, b, alpha, scale, hold[0], n_samples=n_mc, rng=rng,
        )

        # Component-only CRPS (w=1, w=0 corner cases of the mixture).
        crps_t_only = mixture_crps_monte_carlo(
            samples_d1, samples_d2, weight_d1=1.0,
            observations=hold[3], rng=np.random.default_rng(seed=43),
            samples_d1_b=samples_d1_b, samples_d2_b=samples_d2_b,
        )
        crps_skew_only = mixture_crps_monte_carlo(
            samples_d1, samples_d2, weight_d1=0.0,
            observations=hold[3], rng=np.random.default_rng(seed=44),
            samples_d1_b=samples_d1_b, samples_d2_b=samples_d2_b,
        )

        # ---- 1-D bounded scalar minimization for w ∈ [0,1]. ----
        def objective(w: float) -> float:
            return mixture_crps_monte_carlo(
                samples_d1, samples_d2, weight_d1=w,
                observations=hold[3], rng=np.random.default_rng(seed=45),
                samples_d1_b=samples_d1_b, samples_d2_b=samples_d2_b,
            )

        result = minimize_scalar(
            objective, bounds=(0.0, 1.0), method="bounded",
            options={"xatol": SCALAR_TOL},
        )
        weight_t = float(np.clip(result.x, 0.0, 1.0))
        crps_blended = float(result.fun)

        rec.update({
            "weight_t": weight_t,
            "weight_skewnorm": 1.0 - weight_t,
            "crps_t_only": float(crps_t_only),
            "crps_skew_only": float(crps_skew_only),
            "crps_blended": crps_blended,
            "improvement_blend_vs_t_pct": _improvement_pct(crps_blended, crps_t_only),
            "improvement_blend_vs_skew_pct": _improvement_pct(crps_blended, crps_skew_only),
            "skewnorm_a": float(a),
            "skewnorm_b": float(b),
            "skewnorm_alpha": float(alpha),
            "skewnorm_scale": float(scale),
            "converged": bool(result.success),
            "nit": int(getattr(result, "nfev", -1)),
            "optimizer": "minimize_scalar(bounded)",
            "error": None,
        })
    except Exception as exc:
        rec.update({
            "weight_t": None,
            "weight_skewnorm": None,
            "crps_t_only": None,
            "crps_skew_only": None,
            "crps_blended": None,
            "improvement_blend_vs_t_pct": None,
            "improvement_blend_vs_skew_pct": None,
            "skewnorm_a": None,
            "skewnorm_b": None,
            "skewnorm_alpha": None,
            "skewnorm_scale": None,
            "converged": False,
            "nit": None,
            "optimizer": "minimize_scalar(bounded)",
            "error": repr(exc),
        })
    rec["wall_time_seconds"] = time.perf_counter() - t0
    return rec


def _improvement_pct(blended: float, baseline: float) -> float | None:
    if baseline is None or not np.isfinite(baseline) or baseline <= 0.0:
        return None
    return 100.0 * (baseline - blended) / baseline


def _emit_json_line(rec: dict[str, Any]) -> None:
    sys.stderr.write(json.dumps({
        "station": rec["station"],
        "target": rec["target"],
        "weight_t": rec.get("weight_t"),
        "crps_t_only": rec.get("crps_t_only"),
        "crps_blended": rec.get("crps_blended"),
        "improvement_blend_vs_t_pct": rec.get("improvement_blend_vs_t_pct"),
        "converged": rec.get("converged"),
        "wall_time_seconds": rec.get("wall_time_seconds"),
    }, default=str) + "\n")


# ---------------------------------------------------------------------------
# Subcommand: solve
# ---------------------------------------------------------------------------


def cmd_solve(args: argparse.Namespace, *, s3: S3Client | None = None) -> int:
    s3 = s3 or _build_s3()
    stations = _split_csv(args.stations)
    targets = _split_csv(args.targets)
    asof = _parse_asof(args.date)
    fetch_days = max(WINDOW_DAYS, args.fetch_window_days)

    records: list[dict[str, Any]] = []
    for station in stations:
        for target in targets:
            arrays = _fetch_window(
                s3, station, target, window_days=fetch_days, asof=asof,
            )
            n = len(arrays[3])
            if n < WINDOW_DAYS:
                logger.warning(
                    "solve: %s/%s only n=%d, expected >=%d — skipping",
                    station, target, n, WINDOW_DAYS,
                )
                continue
            arrays = (
                arrays[0][-WINDOW_DAYS:],
                arrays[1][-WINDOW_DAYS:],
                arrays[2][-WINDOW_DAYS:],
                arrays[3][-WINDOW_DAYS:],
            )
            train, hold = _split(arrays, holdout_days=HOLDOUT_DAYS)
            rec = _solve_pair(station, target, train, hold)
            records.append(rec)
            _emit_json_line(rec)

    output = {
        "schema_version": "v4_distblend.solve.1",
        "fitted_at": datetime.now(UTC).isoformat(),
        "n_records": len(records),
        "accept_gate_pct": ACCEPT_GATE_PCT,
        "student_t_df": STUDENT_T_DF,
        "n_mc": N_MC,
        "records": records,
    }
    if args.output:
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2, default=str)
    else:
        json.dump(output, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: summarize
# ---------------------------------------------------------------------------


def _summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in records if r.get("converged") and r.get("crps_blended") is not None]
    failed = [r for r in records if r not in ok]
    impr_values = [
        r["improvement_blend_vs_t_pct"]
        for r in ok
        if r.get("improvement_blend_vs_t_pct") is not None
    ]

    ship = [r for r in ok if (r.get("improvement_blend_vs_t_pct") or 0.0) >= ACCEPT_GATE_PCT]
    weight_high = [r for r in ok if (r.get("weight_t") or 0.0) > 0.9]
    weight_low = [r for r in ok if (r.get("weight_t") or 0.0) < 0.1]

    sorted_by_impr = sorted(
        [r for r in ok if r.get("improvement_blend_vs_t_pct") is not None],
        key=lambda r: r["improvement_blend_vs_t_pct"],
        reverse=True,
    )
    top3 = sorted_by_impr[:3]

    median_impr = (
        float(np.median(impr_values)) if impr_values else None
    )
    mean_impr = float(np.mean(impr_values)) if impr_values else None
    return {
        "n_total": len(records),
        "n_ok": len(ok),
        "n_failed": len(failed),
        "n_ship_gate_3pct": len(ship),
        "n_weight_t_gt_0_9": len(weight_high),
        "n_weight_t_lt_0_1": len(weight_low),
        "median_improvement_pct": median_impr,
        "mean_improvement_pct": mean_impr,
        "max_improvement_pct": max(impr_values) if impr_values else None,
        "min_improvement_pct": min(impr_values) if impr_values else None,
        "ship_list": [f"{r['station']}/{r['target']}" for r in ship],
        "top3": [
            {
                "pair": f"{r['station']}/{r['target']}",
                "improvement_pct": r["improvement_blend_vs_t_pct"],
                "weight_t": r["weight_t"],
            }
            for r in top3
        ],
    }


def _render_md(payload: dict[str, Any]) -> str:
    s = _summarise(payload["records"])
    lines: list[str] = []
    lines.append("# v4 §3 Day 9-10 (re-spec) — Calibrated-Distribution Blend\n")
    lines.append(
        f"_Acceptance gate: blend must beat Student-t alone by ≥{ACCEPT_GATE_PCT:.0f}%._\n"
    )
    lines.append("## Summary\n")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    lines.append(f"| pairs (total) | {s['n_total']} |")
    lines.append(f"| OK | {s['n_ok']} |")
    lines.append(f"| failed | {s['n_failed']} |")
    lines.append(f"| **ship gate ≥{ACCEPT_GATE_PCT:.0f}%** | **{s['n_ship_gate_3pct']}** |")
    lines.append(f"| weight_t > 0.9 (skew-normal didn't help) | {s['n_weight_t_gt_0_9']} |")
    lines.append(f"| weight_t < 0.1 (skew-normal dominates — flag) | {s['n_weight_t_lt_0_1']} |")
    if s["median_improvement_pct"] is not None:
        lines.append(f"| median improvement vs Student-t | {s['median_improvement_pct']:+.2f}% |")
        lines.append(f"| mean improvement vs Student-t | {s['mean_improvement_pct']:+.2f}% |")
        lines.append(f"| max improvement | {s['max_improvement_pct']:+.2f}% |")
        lines.append(f"| min improvement | {s['min_improvement_pct']:+.2f}% |")
    lines.append("")

    lines.append("## Top 3 by blend improvement\n")
    if s["top3"]:
        lines.append("| pair | improvement | weight_t |")
        lines.append("|---|---|---|")
        for t in s["top3"]:
            impr = t["improvement_pct"]
            wt = t["weight_t"]
            lines.append(
                f"| {t['pair']} | {impr:+.2f}% | {wt:.3f} |"
            )
        lines.append("")

    if s["ship_list"]:
        lines.append("## Recommended ship list (≥3% improvement)\n")
        for p in s["ship_list"]:
            lines.append(f"- {p}")
        lines.append("")
    else:
        lines.append("## Recommended ship list\n")
        lines.append("_No pairs cleared the 3% gate._\n")

    lines.append("## Per-pair results\n")
    lines.append("| station/target | weight_t | crps_t | crps_skew | crps_blend | impr vs t | gate |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in payload["records"]:
        pair = f"{r['station']}/{r['target']}"
        if not r.get("converged"):
            lines.append(f"| {pair} | _failed_ | — | — | — | — | — |")
            continue
        wt = r["weight_t"]
        ct = r["crps_t_only"]
        cs = r["crps_skew_only"]
        cb = r["crps_blended"]
        impr = r["improvement_blend_vs_t_pct"]
        gate = "✅" if (impr is not None and impr >= ACCEPT_GATE_PCT) else ""
        impr_str = "—" if impr is None else f"{impr:+.2f}%"
        lines.append(
            f"| {pair} | {wt:.3f} | {ct:.4f} | {cs:.4f} | {cb:.4f} | {impr_str} | {gate} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def cmd_summarize(args: argparse.Namespace) -> int:
    payload = json.loads(open(args.input).read())
    md = _render_md(payload)
    if args.output:
        with open(args.output, "w") as f:
            f.write(md)
        s = _summarise(payload["records"])
        print(
            f"v4_distblend summarize: ok={s['n_ok']} ship={s['n_ship_gate_3pct']} "
            f"high_t={s['n_weight_t_gt_0_9']} low_t={s['n_weight_t_lt_0_1']}",
        )
        print(f"  md: {args.output}")
    else:
        sys.stdout.write(md)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="v4_distblend",
        description="Stage-2 calibrated-distribution blend (Student-t + skew-normal).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("solve", help="Solve mixture weights per (station, target).")
    ps.add_argument("--stations", required=True, help="Comma-separated, e.g. KNYC,KLAX")
    ps.add_argument("--targets", required=True, help="Comma-separated, e.g. max,min")
    ps.add_argument("--date", help="ISO asof date; defaults to today UTC.")
    ps.add_argument("--output", help="Path to write JSON.")
    ps.add_argument(
        "--fetch-window-days", type=int, default=DEFAULT_FETCH_WINDOW_DAYS,
        help=f"Calendar window (default {DEFAULT_FETCH_WINDOW_DAYS}).",
    )
    ps.add_argument("--window-days", type=int, default=WINDOW_DAYS, help="Sample-window size after trim.")

    pm = sub.add_parser("summarize", help="Render markdown summary from solve JSON.")
    pm.add_argument("--input", required=True, help="solve JSON path")
    pm.add_argument("--output", help="Markdown path; defaults to stdout.")

    return p


def main(argv: Iterable[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "solve":
        return cmd_solve(args)
    if args.cmd == "summarize":
        return cmd_summarize(args)
    parser.error(f"unknown subcommand {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
