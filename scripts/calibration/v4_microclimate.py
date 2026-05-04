"""v4 §3 Day 11-12 — Stage-2 microclimate residual GBMs.

Augments the Day 6-8 Student-t Stage-1 mean with a small gradient-boosted
tree trained on Stage-1 residuals.  Targets the five flagged microclimate
stations (KMDW, KLAX, KDEN, KMIA, KNYC).  σ̂ is unchanged — the GBM only
shifts μ̂.

Subcommands:

    fit        — fit Stage-1 (winner config from kb4_audit/v4_grid_winners.json)
                 then fit GBM on residuals.  Walk-forward 21/9 split.  Outputs
                 a pickle of trained GBMs + JSON sidecar of full results.
    summarize  — render a Markdown summary from the JSON sidecar.

Hard rules (PRISM out): no edits to decision_pipeline / emos_edge / conviction /
v1 emos.py / fetch_training_arrays_v2 / models.py / training_archive.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from kalshibot4.agents.emos_refit.historical_fetcher import fetch_training_arrays_v2
from kalshibot4.shared.calibration.v2.distributions import mean_crps_student_t
from kalshibot4.shared.calibration.v2.seasonal import SeasonalEMOSConfig, fit_seasonal
from kalshibot4.shared.s3.client import S3Client

logger = logging.getLogger("v4_microclimate")

# Per-spec walk-forward split (matches Day 6-8 grid search).
TRAIN_DAYS: int = 21
HOLDOUT_DAYS: int = 9
WINDOW_DAYS: int = TRAIN_DAYS + HOLDOUT_DAYS  # 30

# Stage-1 winner config from Day 6-8 (universal across all 30 pairs).
_STUDENT_T_DF: float = 8.0
_DEFAULT_VAR_PRIOR: tuple[float, float, float, float] = (10.0, 1.0, 0.0, 0.0)
_POOLED_LAM_MU: float = 1.0  # most-frequent winner; per findings doc

# v4 §3.3.4 acceptance gate — ship only if Stage-2 beats Stage-1 by >=3%.
SHIP_GATE_PCT: float = 3.0

# GBM hyperparameters — deliberately small for n=21 train.
GBM_HYPERPARAMS: dict[str, Any] = {
    "n_estimators": 50,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "random_state": 0,
}

_FLAGGED_STATIONS: tuple[str, ...] = ("KMDW", "KLAX", "KDEN", "KMIA", "KNYC")


def _load_winner_lam_mu(path: Path | None) -> dict[tuple[str, str], float]:
    """Load lam_mu_seasonal from the Day 6-8 winners JSON, if available."""
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    out: dict[tuple[str, str], float] = {}
    for p in payload.get("pairs", []):
        if p.get("status") != "OK":
            continue
        winner = p.get("winner") or {}
        lam_mu = winner.get("lam_mu_seasonal")
        if lam_mu is None:
            continue
        out[(p["station"], p["target"])] = float(lam_mu)
    return out


# ---------------------------------------------------------------------------
# Stage-1 helpers
# ---------------------------------------------------------------------------


def _gaussian_moments_from_coefs(
    coefficients: dict[str, float],
    ens_mean: np.ndarray,
    ens_std: np.ndarray,
    doy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reuse the v2 design matrix builders to derive (mu, sigma)."""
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
    gamma = np.array([coefficients.get(k, 0.0) for k in var_names], dtype=np.float64)
    mu = X_mu @ beta
    var = np.maximum(EPSILON, Z_var @ gamma)
    sigma = np.sqrt(var)
    return mu, sigma


# ---------------------------------------------------------------------------
# Microclimate features
# ---------------------------------------------------------------------------


_FEATURE_NAMES: tuple[str, ...] = (
    "doy_sin",
    "doy_cos",
    "mean_t",
    "std_t",
    "lag1_residual",
)


def _build_features(
    mu_t: np.ndarray,
    sigma_t: np.ndarray,
    doy: np.ndarray,
    residuals_train: np.ndarray | None,
) -> np.ndarray:
    """Build the (N, 5) feature matrix used by the residual GBM.

    Two regimes:
      * TRAIN: pass own residual series as ``residuals_train`` of length n.
        lag1[0]=0; lag1[i]=residuals_train[i-1] for i>=1.
      * HOLDOUT: pass the TRAIN residual series (shorter than n).  lag1[0] is
        the last training residual; lag1[i>=1] is decayed (no leakage from
        future observations).
    """
    n = len(mu_t)
    rad = 2.0 * np.pi * np.asarray(doy, dtype=np.float64) / 365.25
    doy_sin = np.sin(rad)
    doy_cos = np.cos(rad)

    if residuals_train is None or len(residuals_train) == 0:
        lag1 = np.zeros(n, dtype=np.float64)
    elif len(residuals_train) >= n:
        lag1 = np.empty(n, dtype=np.float64)
        lag1[0] = 0.0
        lag1[1:] = residuals_train[: n - 1]
    else:
        lag1 = np.empty(n, dtype=np.float64)
        lag1[0] = float(residuals_train[-1])
        for i in range(1, n):
            lag1[i] = lag1[i - 1] * 0.5

    return np.column_stack([doy_sin, doy_cos, mu_t, sigma_t, lag1])


# ---------------------------------------------------------------------------
# Per-pair fit
# ---------------------------------------------------------------------------


def _fit_stage1(
    train: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    station: str,
    target: str,
    lam_mu_seasonal: float,
):
    """Fit Stage-1 with the Day 6-8 winner configuration."""
    config = SeasonalEMOSConfig(
        lam_var=0.0,
        lam_mu_seasonal=lam_mu_seasonal,
        var_prior=_DEFAULT_VAR_PRIOR,
        min_samples_factor=2,
    )
    return fit_seasonal(
        ensemble_mean=train[0],
        ensemble_std=train[1],
        doy=train[2],
        observations=train[3],
        station=station,
        target=target,
        fitted_date=date.today().isoformat(),
        config=config,
    )


def _fit_one_pair(
    station: str,
    target: str,
    train: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    hold: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    lam_mu_seasonal: float,
) -> tuple[GradientBoostingRegressor | None, dict[str, Any]]:
    rec: dict[str, Any] = {
        "station": station,
        "target": target,
        "n_train": int(len(train[3])),
        "n_holdout": int(len(hold[3])),
        "lam_mu_seasonal": lam_mu_seasonal,
        "stage1_distribution": "student_t",
        "stage1_df": _STUDENT_T_DF,
        "gbm_hyperparams": dict(GBM_HYPERPARAMS),
        "feature_names": list(_FEATURE_NAMES),
    }
    t0 = time.perf_counter()

    try:
        fitted = _fit_stage1(train, station, target, lam_mu_seasonal)
        coefs = fitted.coefficients
    except Exception as exc:
        rec["error"] = f"stage1_fit_failed: {exc!r}"
        rec["ships"] = False
        rec["train_time_seconds"] = time.perf_counter() - t0
        return None, rec

    mu_train, sigma_train = _gaussian_moments_from_coefs(coefs, train[0], train[1], train[2])
    mu_hold, sigma_hold = _gaussian_moments_from_coefs(coefs, hold[0], hold[1], hold[2])

    residuals_train = train[3].astype(np.float64) - mu_train
    rec["mean_residual_train"] = float(np.mean(residuals_train))

    nu_hold = np.full_like(hold[0], _STUDENT_T_DF, dtype=np.float64)
    crps_stage1 = float(mean_crps_student_t(mu_hold, sigma_hold, nu_hold, hold[3]))
    rec["crps_stage1_only"] = crps_stage1

    X_train = _build_features(mu_train, sigma_train, train[2], residuals_train)
    X_hold = _build_features(mu_hold, sigma_hold, hold[2], residuals_train)

    try:
        gbm = GradientBoostingRegressor(**GBM_HYPERPARAMS)
        gbm.fit(X_train, residuals_train)
    except Exception as exc:
        rec["error"] = f"gbm_fit_failed: {exc!r}"
        rec["crps_stage1_plus_gbm"] = None
        rec["improvement_pct"] = None
        rec["ships"] = False
        rec["train_time_seconds"] = time.perf_counter() - t0
        return None, rec

    rec["feature_importances"] = {
        name: float(imp) for name, imp in zip(_FEATURE_NAMES, gbm.feature_importances_)
    }

    correction = gbm.predict(X_hold)
    mu_hold_v4 = mu_hold + correction
    crps_v4 = float(mean_crps_student_t(mu_hold_v4, sigma_hold, nu_hold, hold[3]))
    rec["crps_stage1_plus_gbm"] = crps_v4

    residuals_hold_v4 = hold[3].astype(np.float64) - mu_hold_v4
    rec["mean_residual_holdout"] = float(np.mean(residuals_hold_v4))
    rec["mean_correction"] = float(np.mean(correction))

    if crps_stage1 > 0.0:
        improvement_pct = 100.0 * (crps_stage1 - crps_v4) / crps_stage1
    else:
        improvement_pct = float("nan")
    rec["improvement_pct"] = improvement_pct
    rec["ships"] = bool(np.isfinite(improvement_pct) and improvement_pct >= SHIP_GATE_PCT)
    rec["train_time_seconds"] = time.perf_counter() - t0
    return gbm, rec


# ---------------------------------------------------------------------------
# Subcommand: fit
# ---------------------------------------------------------------------------


def _build_s3() -> S3Client:
    return S3Client.from_settings()


def _split(
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    holdout_days: int,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    means, stds, doy, obs = arrays
    n = len(obs)
    if n <= holdout_days:
        empty = (np.array([], dtype=np.float64),) * 4
        return empty, (means, stds, doy, obs)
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


def cmd_fit(args: argparse.Namespace, *, s3: S3Client | None = None) -> int:
    s3 = s3 or _build_s3()
    stations = _split_csv(args.stations)
    targets = _split_csv(args.targets)
    winners_path = Path(args.winners) if args.winners else None
    winner_lam_mu = _load_winner_lam_mu(winners_path)
    asof = _parse_asof(args.date)
    fetch_days = max(WINDOW_DAYS, args.fetch_window_days)

    models: dict[tuple[str, str], GradientBoostingRegressor] = {}
    pairs: list[dict[str, Any]] = []

    for station in stations:
        for target in targets:
            arrays = fetch_training_arrays_v2(
                s3, station, target, window_days=fetch_days, now=asof,
            )
            n = len(arrays[3])
            if n < WINDOW_DAYS:
                rec = {
                    "station": station,
                    "target": target,
                    "n_train": 0,
                    "n_holdout": 0,
                    "error": f"insufficient_samples: got n={n}, need >={WINDOW_DAYS}",
                    "ships": False,
                }
                pairs.append(rec)
                _emit_json_line(rec)
                continue
            arrays = (
                arrays[0][-WINDOW_DAYS:],
                arrays[1][-WINDOW_DAYS:],
                arrays[2][-WINDOW_DAYS:],
                arrays[3][-WINDOW_DAYS:],
            )
            train, hold = _split(arrays, holdout_days=HOLDOUT_DAYS)
            lam_mu = winner_lam_mu.get((station, target), _POOLED_LAM_MU)
            gbm, rec = _fit_one_pair(station, target, train, hold, lam_mu)
            pairs.append(rec)
            _emit_json_line(rec)
            if gbm is not None and rec.get("ships"):
                models[(station, target)] = gbm

    summary = _summarise(pairs)
    payload = {
        "schema_version": "v4_microclimate.1",
        "fitted_at": datetime.now(UTC).isoformat(),
        "ship_gate_pct": SHIP_GATE_PCT,
        "feature_names": list(_FEATURE_NAMES),
        "gbm_hyperparams": dict(GBM_HYPERPARAMS),
        "stage1_winner_source": str(winners_path) if winners_path else None,
        "pairs": pairs,
        "summary": summary,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump({
            "models": {f"{s}/{t}": m for (s, t), m in models.items()},
            "feature_names": list(_FEATURE_NAMES),
            "gbm_hyperparams": dict(GBM_HYPERPARAMS),
            "stage1_distribution": "student_t",
            "stage1_df": _STUDENT_T_DF,
            "fitted_at": payload["fitted_at"],
        }, f)

    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2, default=str))

    print(
        f"v4_microclimate fit: pairs={summary['n_total']} "
        f"ships={summary['n_ships']} rejected={summary['n_rejected']} "
        f"errored={summary['n_errored']}"
    )
    print(f"  pkl:  {out_path}")
    print(f"  json: {json_path}")
    return 0


def _summarise(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [p for p in pairs if p.get("crps_stage1_plus_gbm") is not None]
    ships = [p for p in ok if p.get("ships")]
    rejected = [p for p in ok if not p.get("ships")]
    errored = [p for p in pairs if "error" in p]

    impr = [p["improvement_pct"] for p in ok if p.get("improvement_pct") is not None
            and np.isfinite(p["improvement_pct"])]

    fi_sum: dict[str, float] = {name: 0.0 for name in _FEATURE_NAMES}
    for p in ships:
        for k, v in (p.get("feature_importances") or {}).items():
            fi_sum[k] = fi_sum.get(k, 0.0) + float(v)
    n_ships = len(ships)
    fi_mean = (
        {k: v / n_ships for k, v in fi_sum.items()} if n_ships > 0 else {}
    )

    return {
        "n_total": len(pairs),
        "n_ok": len(ok),
        "n_ships": len(ships),
        "n_rejected": len(rejected),
        "n_errored": len(errored),
        "improvement_pct": {
            "mean": float(np.mean(impr)) if impr else None,
            "median": float(np.median(impr)) if impr else None,
            "max": float(np.max(impr)) if impr else None,
            "min": float(np.min(impr)) if impr else None,
        },
        "ships_pairs": [f"{p['station']}/{p['target']}" for p in ships],
        "rejected_pairs": [f"{p['station']}/{p['target']}" for p in rejected],
        "errored_pairs": [f"{p['station']}/{p['target']}" for p in errored],
        "feature_importance_mean_passing": fi_mean,
    }


# ---------------------------------------------------------------------------
# Subcommand: summarize
# ---------------------------------------------------------------------------


def cmd_summarize(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    payload = json.loads(in_path.read_text())
    md = render_md(payload)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md)
    print(f"v4_microclimate summarize: wrote {out_path}")
    return 0


def render_md(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines: list[str] = []
    lines.append("# v4 §3 Day 11-12 Microclimate Residual GBM\n")
    lines.append(f"_Acceptance gate: ≥{SHIP_GATE_PCT:.0f}% holdout-CRPS improvement vs Stage-1 alone._\n")
    lines.append("## Summary\n")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    lines.append(f"| total station-targets | {s['n_total']} |")
    lines.append(f"| **ships (≥3% gate)** | **{s['n_ships']}** |")
    lines.append(f"| rejected (<3%) | {s['n_rejected']} |")
    lines.append(f"| errored | {s['n_errored']} |")
    impr = s.get("improvement_pct") or {}
    if impr.get("median") is not None:
        lines.append(f"| median improvement (all OK) | {impr['median']:+.2f}% |")
        lines.append(f"| mean improvement (all OK) | {impr['mean']:+.2f}% |")
        lines.append(f"| max improvement | {impr['max']:+.2f}% |")
        lines.append(f"| min improvement | {impr['min']:+.2f}% |")
    lines.append("")

    lines.append("## Per-pair results\n")
    lines.append("| station/target | stage-1 CRPS | stage-1+GBM CRPS | improvement | ship? | top feature |")
    lines.append("|---|---|---|---|---|---|")
    for p in payload["pairs"]:
        pair_label = f"{p['station']}/{p['target']}"
        if p.get("crps_stage1_plus_gbm") is None:
            err = p.get("error", "n/a")
            lines.append(f"| {pair_label} | — | — | — | ❌ | _{err}_ |")
            continue
        c1 = p["crps_stage1_only"]
        c2 = p["crps_stage1_plus_gbm"]
        impr = p["improvement_pct"]
        ship = "✅" if p.get("ships") else "❌"
        fi = p.get("feature_importances") or {}
        top = max(fi.items(), key=lambda kv: kv[1])[0] if fi else "—"
        lines.append(
            f"| {pair_label} | {c1:.4f} | {c2:.4f} | {impr:+.2f}% | {ship} | {top} |"
        )
    lines.append("")

    fi_mean = s.get("feature_importance_mean_passing") or {}
    if fi_mean:
        lines.append("## Mean feature importance across passing models\n")
        ordered = sorted(fi_mean.items(), key=lambda kv: kv[1], reverse=True)
        for name, val in ordered:
            lines.append(f"- {name}: {val:.4f}")
        lines.append("")

    if s.get("ships_pairs"):
        lines.append("## Ship list\n")
        for p in s["ships_pairs"]:
            lines.append(f"- {p}")
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI plumbing
# ---------------------------------------------------------------------------


def _emit_json_line(rec: dict[str, Any]) -> None:
    sys.stderr.write(json.dumps({
        "station": rec.get("station"),
        "target": rec.get("target"),
        "n_train": rec.get("n_train"),
        "n_holdout": rec.get("n_holdout"),
        "crps_stage1": rec.get("crps_stage1_only"),
        "crps_stage1_plus_gbm": rec.get("crps_stage1_plus_gbm"),
        "improvement_pct": rec.get("improvement_pct"),
        "ships": rec.get("ships"),
        "train_time_seconds": rec.get("train_time_seconds"),
        "error": rec.get("error"),
    }, default=str) + "\n")


def _split_csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _parse_asof(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    return datetime.combine(date.fromisoformat(date_str), datetime.min.time(), tzinfo=UTC)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="v4_microclimate",
        description="Stage-2 microclimate residual GBMs (v4 §3.3.4).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fit", help="Fit Stage-1 + GBM per (station, target).")
    pf.add_argument(
        "--stations", required=True,
        help=f"Comma-separated; flagged set is {','.join(_FLAGGED_STATIONS)}",
    )
    pf.add_argument("--targets", required=True, help="Comma-separated, e.g. max,min")
    pf.add_argument("--date", help="ISO asof date; defaults to today UTC.")
    pf.add_argument("--output", required=True, help="Path to .pkl output (.json sidecar written next to it).")
    pf.add_argument(
        "--winners",
        default="/home/user/workspace/kb4_audit/v4_grid_winners.json",
        help="Path to Day 6-8 winners JSON (for per-pair lam_mu_seasonal).",
    )
    pf.add_argument(
        "--fetch-window-days", type=int, default=90,
        help=(
            "Calendar window passed to fetch_training_arrays_v2.  Larger than "
            "WINDOW_DAYS so we still get 30 samples when ingestion has gaps."
        ),
    )

    ps = sub.add_parser("summarize", help="Render markdown summary from JSON sidecar.")
    ps.add_argument("--input", required=True, help="Path to .json sidecar.")
    ps.add_argument("--output", required=True, help="Path to .md output.")

    return p


def main(argv: Iterable[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "fit":
        return cmd_fit(args)
    if args.cmd == "summarize":
        return cmd_summarize(args)
    parser.error(f"unknown subcommand {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
