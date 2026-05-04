"""v4 §3 Day 3-5 — single source of truth for EMOS hyperparameter tuning.

Reproduces production CRPS exactly by reusing the live data path
(``fetch_training_arrays_v2``) and the live holdout scorer
(``score_v2_holdout_crps``), so the tuner cannot drift from what the
Lambda actually optimises against.  Fixes the v4 §3.4 #1 invariant
that produced the 2026-05-03 backtest mismatch.

CLI subcommands:

    reproduce  — pull live arrays + prod coefs, recompute holdout CRPS,
                 exit 0 if |delta| < 0.5%, else exit 1.
    grid       — sweep 72 = 3·4·3·2 hyperparameter cells per
                 (station, target), walk-forward 21/9 split, JSON output.
    replay     — load a frozen S3 coef payload and replay against the
                 live arrays for the requested holdout window.

Hard rules (PRISM out): no edits to decision_pipeline / emos_edge /
conviction / MAX_EDGE_ABS / mid_prob / v1 emos.py / fetch_training_arrays_v2.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import sys
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np

from kalshibot4.agents.emos_refit.fit import (
    HOLDOUT_DAYS,
    _coerce_coefficients,
    score_v2_holdout_crps,
)
from kalshibot4.agents.emos_refit.historical_fetcher import fetch_training_arrays_v2
from kalshibot4.shared.calibration.v2.distributions import (
    crps_student_t_closed_form,
    mean_crps_student_t,
)
from kalshibot4.shared.calibration.v2.seasonal import SeasonalEMOSConfig, fit_seasonal
from kalshibot4.shared.s3.client import S3Client

logger = logging.getLogger("v4_tune")

# Walk-forward split for `grid` (per spec). `reproduce` uses Lambda's
# HOLDOUT_DAYS=7 so the comparison to prod is byte-equivalent.
GRID_TRAIN_DAYS: int = 21
GRID_HOLDOUT_DAYS: int = 9
GRID_WINDOW_DAYS: int = GRID_TRAIN_DAYS + GRID_HOLDOUT_DAYS  # 30

REPRO_TOLERANCE: float = 0.005  # 0.5%


# ---------------------------------------------------------------------------
# Grid spec — exactly the 72 cells called for in §3 Day 3-5.
# ---------------------------------------------------------------------------

_DEFAULT_VAR_PRIOR: tuple[float, float, float, float] = (10.0, 1.0, 0.0, 0.0)
_VAR_PRIOR_GRID: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("default", _DEFAULT_VAR_PRIOR),
    ("half", tuple(0.5 * v for v in _DEFAULT_VAR_PRIOR)),  # type: ignore[arg-type]
    ("double", tuple(2.0 * v for v in _DEFAULT_VAR_PRIOR)),  # type: ignore[arg-type]
)
_LAM_VAR_GRID: tuple[float, ...] = (0.0, 0.1, 1.0, 10.0)
_LAM_MU_SEASONAL_GRID: tuple[float, ...] = (0.0, 0.1, 1.0)
_DISTRIBUTION_GRID: tuple[str, ...] = ("normal", "student_t")
_STUDENT_T_DF: float = 8.0


@dataclasses.dataclass(frozen=True)
class GridCell:
    var_prior_label: str
    var_prior: tuple[float, float, float, float]
    lam_var: float
    lam_mu_seasonal: float
    distribution_family: str

    def hash(self) -> str:
        payload = json.dumps(
            {
                "var_prior_label": self.var_prior_label,
                "var_prior": list(self.var_prior),
                "lam_var": self.lam_var,
                "lam_mu_seasonal": self.lam_mu_seasonal,
                "distribution_family": self.distribution_family,
            },
            sort_keys=True,
        )
        return hashlib.sha1(payload.encode()).hexdigest()[:10]


def enumerate_grid() -> list[GridCell]:
    cells: list[GridCell] = []
    for prior_label, prior in _VAR_PRIOR_GRID:
        for lam_var in _LAM_VAR_GRID:
            for lam_mu in _LAM_MU_SEASONAL_GRID:
                for fam in _DISTRIBUTION_GRID:
                    cells.append(
                        GridCell(
                            var_prior_label=prior_label,
                            var_prior=prior,
                            lam_var=lam_var,
                            lam_mu_seasonal=lam_mu,
                            distribution_family=fam,
                        )
                    )
    assert len(cells) == 72, f"grid must have 72 cells, got {len(cells)}"
    return cells


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _build_s3() -> S3Client:
    """Live S3 client, honours .env.local exactly like the Lambda does."""
    return S3Client.from_settings()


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
        empty = (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
        return empty, (means, stds, doy, obs)
    train = (means[: n - holdout_days], stds[: n - holdout_days],
             doy[: n - holdout_days], obs[: n - holdout_days])
    hold = (means[n - holdout_days:], stds[n - holdout_days:],
            doy[n - holdout_days:], obs[n - holdout_days:])
    return train, hold


# ---------------------------------------------------------------------------
# Subcommand: reproduce
# ---------------------------------------------------------------------------


def cmd_reproduce(args: argparse.Namespace, *, s3: S3Client | None = None) -> int:
    """Recompute prod's holdout CRPS using the live data path."""
    s3 = s3 or _build_s3()
    asof = _parse_asof(args.date)

    arrays = _fetch_window(
        s3, args.station, args.target, window_days=30, asof=asof,
    )
    if len(arrays[3]) <= HOLDOUT_DAYS:
        print(
            f"reproduce: insufficient samples for {args.station}/{args.target}: "
            f"got n={len(arrays[3])}, need >{HOLDOUT_DAYS}",
            file=sys.stderr,
        )
        return 2
    _, holdout = _split(arrays, holdout_days=HOLDOUT_DAYS)

    raw = s3.get_emos_params_v2_raw(args.station, args.target)
    if raw is None:
        print(
            f"reproduce: no v2 prod coefs at emos_params_v2/{args.station}/{args.target}.json",
            file=sys.stderr,
        )
        return 2
    coefs = _coerce_coefficients(raw)
    if coefs is None:
        print("reproduce: prod coef payload could not be parsed.", file=sys.stderr)
        return 2

    repro_crps = score_v2_holdout_crps(coefs, holdout[0], holdout[1], holdout[2], holdout[3])
    # Prefer the holdout metric the Lambda emits post FIX-EMOS-3; fall
    # back to `crps_score` (train CRPS) for legacy payloads written
    # before that gate landed. The reproduce contract is "the tuner sees
    # the same number prod sees" — when prod only published train CRPS,
    # we recompute train CRPS too.
    prod_holdout = raw.get("crps_holdout")
    prod_train = raw.get("crps_score")
    if prod_holdout is not None and np.isfinite(float(prod_holdout)):
        prod_crps = float(prod_holdout)
        prod_metric = "crps_holdout"
    elif prod_train is not None and np.isfinite(float(prod_train)):
        # Recompute prod train CRPS via the same scorer on the train slice.
        train_slice = (
            arrays[0][: len(arrays[3]) - HOLDOUT_DAYS],
            arrays[1][: len(arrays[3]) - HOLDOUT_DAYS],
            arrays[2][: len(arrays[3]) - HOLDOUT_DAYS],
            arrays[3][: len(arrays[3]) - HOLDOUT_DAYS],
        )
        repro_crps = score_v2_holdout_crps(
            coefs, train_slice[0], train_slice[1], train_slice[2], train_slice[3],
        )
        prod_crps = float(prod_train)
        prod_metric = "crps_score"
    else:
        print(
            "reproduce: prod payload exposes neither crps_holdout nor crps_score.",
            file=sys.stderr,
        )
        return 1

    delta_pct = _relative_delta_pct(repro_crps, prod_crps)
    print(
        f"repro_crps={repro_crps:.6f} prod_crps={prod_crps:.6f} "
        f"delta_pct={delta_pct:.4f}% prod_metric={prod_metric} "
        f"n_holdout={len(holdout[3])}"
    )

    if abs(delta_pct) >= REPRO_TOLERANCE * 100.0:
        return 1
    return 0


def _relative_delta_pct(repro: float, prod: float) -> float:
    if not np.isfinite(prod) or prod == 0.0:
        return float("inf")
    return 100.0 * (repro - prod) / prod


def _parse_asof(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    return datetime.combine(date.fromisoformat(date_str), datetime.min.time(), tzinfo=UTC)


# ---------------------------------------------------------------------------
# Subcommand: grid
# ---------------------------------------------------------------------------


def cmd_grid(args: argparse.Namespace, *, s3: S3Client | None = None) -> int:
    s3 = s3 or _build_s3()
    stations = _split_csv(args.stations)
    targets = _split_csv(args.targets)
    cells = enumerate_grid()
    asof = _parse_asof(args.date)
    # Calendar window large enough to retrieve >=GRID_WINDOW_DAYS actual
    # samples even when ingestion has gaps (staging routinely shows
    # 24 samples in a 30-day calendar window). After fetch we trim to
    # the most recent GRID_WINDOW_DAYS samples to match the spec's
    # 21/9 split exactly.
    fetch_days = max(GRID_WINDOW_DAYS, args.fetch_window_days)

    records: list[dict[str, Any]] = []
    for station in stations:
        for target in targets:
            arrays = _fetch_window(
                s3, station, target, window_days=fetch_days, asof=asof,
            )
            n = len(arrays[3])
            if n < GRID_WINDOW_DAYS:
                logger.warning(
                    "grid: %s/%s only n=%d, expected >=%d — skipping",
                    station, target, n, GRID_WINDOW_DAYS,
                )
                continue
            # Trim to the most recent GRID_WINDOW_DAYS samples (arrays
            # are already chronological from list_training_samples).
            arrays = (
                arrays[0][-GRID_WINDOW_DAYS:],
                arrays[1][-GRID_WINDOW_DAYS:],
                arrays[2][-GRID_WINDOW_DAYS:],
                arrays[3][-GRID_WINDOW_DAYS:],
            )
            train, hold = _split(arrays, holdout_days=GRID_HOLDOUT_DAYS)
            for cell in cells:
                rec = _run_one_cell(station, target, train, hold, cell)
                records.append(rec)
                _emit_json_line(rec)

    output = _summarise(records)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2, default=str)
    else:
        json.dump(output, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
    return 0


def _run_one_cell(
    station: str,
    target: str,
    train: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    hold: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cell: GridCell,
) -> dict[str, Any]:
    # Tuner must accept the spec's 21-day training window even though
    # prod's MIN_SAMPLES_FACTOR=5 would reject n_train < 50. Drop to 2x
    # n_params for the tuner ONLY — production fit_seasonal callers pass
    # config=None and keep the default factor.
    config = SeasonalEMOSConfig(
        lam_var=cell.lam_var,
        lam_mu_seasonal=cell.lam_mu_seasonal,
        var_prior=cell.var_prior,
        min_samples_factor=2,
    )
    rec: dict[str, Any] = {
        "station": station,
        "target": target,
        "config_hash": cell.hash(),
        "var_prior_label": cell.var_prior_label,
        "var_prior": list(cell.var_prior),
        "lam_var": cell.lam_var,
        "lam_mu_seasonal": cell.lam_mu_seasonal,
        "distribution_family": cell.distribution_family,
        "n_train": int(len(train[3])),
        "n_holdout": int(len(hold[3])),
    }
    t0 = time.perf_counter()
    try:
        fitted = fit_seasonal(
            ensemble_mean=train[0],
            ensemble_std=train[1],
            doy=train[2],
            observations=train[3],
            station=station,
            target=target,
            fitted_date=date.today().isoformat(),
            config=config,
        )
        rec["converged"] = True
        rec["nit"] = None  # fit_seasonal swallows the OptimizeResult.
        rec["crps_train"] = float(fitted.crps_score)

        if cell.distribution_family == "student_t":
            mu, sigma = _gaussian_moments_from_coefs(
                fitted.coefficients, hold[0], hold[1], hold[2],
            )
            nu = np.full_like(hold[0], _STUDENT_T_DF, dtype=np.float64)
            crps_holdout = mean_crps_student_t(mu, sigma, nu, hold[3])
        else:
            crps_holdout = score_v2_holdout_crps(
                fitted.coefficients, hold[0], hold[1], hold[2], hold[3],
            )
        rec["crps_holdout"] = float(crps_holdout)
    except Exception as exc:  # ValueError on insufficient samples, etc.
        rec["converged"] = False
        rec["nit"] = None
        rec["crps_train"] = None
        rec["crps_holdout"] = None
        rec["error"] = repr(exc)
    rec["wall_time_seconds"] = time.perf_counter() - t0
    return rec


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
    X_mu = build_mean_design_matrix(np.asarray(ens_mean, dtype=np.float64),
                                    np.asarray(doy, dtype=np.float64), None)
    Z_var = build_variance_design_matrix(sigma_sq,
                                         np.asarray(doy, dtype=np.float64), None)
    mu_names = feature_names_mean(0)
    var_names = feature_names_variance(0)
    beta = np.array([coefficients.get(k, 0.0) for k in mu_names], dtype=np.float64)
    gamma = np.array([coefficients.get(k, 0.0) for k in var_names], dtype=np.float64)
    mu = X_mu @ beta
    var = np.maximum(EPSILON, Z_var @ gamma)
    sigma = np.sqrt(var)
    return mu, sigma


def _summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick winner per (station, target) and report gap to the default cell."""
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        by_pair.setdefault((r["station"], r["target"]), []).append(r)

    winners: list[dict[str, Any]] = []
    for (station, target), rows in by_pair.items():
        scored = [r for r in rows if r.get("crps_holdout") is not None]
        if not scored:
            continue
        scored.sort(key=lambda r: r["crps_holdout"])
        winner = scored[0]
        default = next(
            (
                r for r in rows
                if r["var_prior_label"] == "default"
                and r["lam_var"] == 0.5
                and r["lam_mu_seasonal"] == 0.001
                and r["distribution_family"] == "normal"
            ),
            None,
        )
        # Fallback: the closest cell to the prod defaults from the spec
        # grid (lam_var=0.0, lam_mu_seasonal=0.0) when the exact prod
        # default isn't in the spec grid.
        if default is None:
            default = next(
                (r for r in rows
                 if r["var_prior_label"] == "default"
                 and r["lam_var"] == 0.0
                 and r["lam_mu_seasonal"] == 0.0
                 and r["distribution_family"] == "normal"),
                None,
            )
        gap_pct: float | None = None
        if default is not None and default.get("crps_holdout") is not None:
            gap_pct = _relative_delta_pct(winner["crps_holdout"], default["crps_holdout"])
        winners.append({
            "station": station,
            "target": target,
            "winner": winner,
            "default_baseline": default,
            "gap_pct_vs_default": gap_pct,
        })

    return {
        "schema_version": "v4_tune.grid.1",
        "fitted_at": datetime.now(UTC).isoformat(),
        "n_records": len(records),
        "n_pairs": len(by_pair),
        "records": records,
        "winners": winners,
    }


def _emit_json_line(rec: dict[str, Any]) -> None:
    """One-line JSON per fit attempt for piping/grep."""
    sys.stderr.write(json.dumps({
        "station": rec["station"],
        "target": rec["target"],
        "config_hash": rec["config_hash"],
        "crps_holdout": rec.get("crps_holdout"),
        "converged": rec.get("converged"),
        "nit": rec.get("nit"),
        "wall_time_seconds": rec.get("wall_time_seconds"),
    }) + "\n")


def _split_csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


# ---------------------------------------------------------------------------
# Subcommand: replay
# ---------------------------------------------------------------------------


_REQUIRED_KEYS: tuple[str, ...] = (
    "schema_version",
    "coefficients",
    "feature_spec",
    "distribution_family",
)


def cmd_replay(args: argparse.Namespace, *, s3: S3Client | None = None) -> int:
    s3 = s3 or _build_s3()
    raw = s3._get_bytes(args.coefs_from)  # noqa: SLF001 — replay must be schema-loose
    if raw is None:
        print(f"replay: no object at {args.coefs_from}", file=sys.stderr)
        return 2
    try:
        payload = json.loads(raw.decode())
    except (ValueError, UnicodeDecodeError) as exc:
        print(f"replay: bad json at {args.coefs_from}: {exc}", file=sys.stderr)
        return 2
    if not _is_v2_schema(payload):
        print(
            f"replay: payload missing v2 keys (need {_REQUIRED_KEYS!r}); rejecting.",
            file=sys.stderr,
        )
        return 2

    station = str(payload.get("station") or args.station or "")
    target = str(payload.get("target") or args.target or "")
    if not station or not target:
        print("replay: station/target absent in payload — pass --station/--target.", file=sys.stderr)
        return 2

    coefs = _coerce_coefficients(payload)
    if coefs is None:
        print("replay: coefficients dict could not be coerced.", file=sys.stderr)
        return 2

    arrays = _fetch_window(s3, station, target, window_days=args.window_days)
    if len(arrays[3]) <= HOLDOUT_DAYS:
        print(
            f"replay: insufficient samples ({len(arrays[3])} <= {HOLDOUT_DAYS})",
            file=sys.stderr,
        )
        return 2
    _, hold = _split(arrays, holdout_days=HOLDOUT_DAYS)

    crps = score_v2_holdout_crps(coefs, hold[0], hold[1], hold[2], hold[3])
    print(json.dumps({
        "station": station,
        "target": target,
        "coefs_from": args.coefs_from,
        "window_days": args.window_days,
        "holdout_n": int(len(hold[3])),
        "crps_holdout": float(crps),
        "prod_crps_holdout": payload.get("crps_holdout"),
    }, indent=2))
    return 0


def _is_v2_schema(payload: dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    for k in _REQUIRED_KEYS:
        if k not in payload:
            return False
    return str(payload.get("schema_version")) == "2"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="v4_tune",
        description="EMOS hyperparameter tuner that reproduces prod CRPS exactly.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("reproduce", help="Recompute prod holdout CRPS via live data path.")
    pr.add_argument("--station", required=True)
    pr.add_argument("--target", required=True, choices=["max", "min"])
    pr.add_argument("--date", help="ISO date (YYYY-MM-DD); defaults to today UTC.")

    pg = sub.add_parser("grid", help="Sweep 72 hyperparameter cells per station/target.")
    pg.add_argument("--stations", required=True, help="Comma-separated, e.g. KNYC,KLAX")
    pg.add_argument("--targets", required=True, help="Comma-separated, e.g. max,min")
    pg.add_argument("--date", help="ISO asof date; defaults to today UTC.")
    pg.add_argument("--output", help="Path to write JSON; defaults to stdout.")
    pg.add_argument(
        "--fetch-window-days", type=int, default=90,
        help=(
            "Calendar window passed to fetch_training_arrays_v2. Larger than "
            "GRID_WINDOW_DAYS so we still get 30 samples when ingestion has "
            "gaps. Trimmed to the most recent 30 samples after fetch. "
            "Default 90."
        ),
    )

    prep = sub.add_parser("replay", help="Replay frozen S3 coefs against current arrays.")
    prep.add_argument("--coefs-from", required=True, help="S3 key, e.g. emos_params_v2/KNYC/max.json")
    prep.add_argument("--window-days", type=int, default=30)
    prep.add_argument("--station", help="Override (only if missing in payload).")
    prep.add_argument("--target", help="Override (only if missing in payload).")

    return p


def main(argv: Iterable[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "reproduce":
        return cmd_reproduce(args)
    if args.cmd == "grid":
        return cmd_grid(args)
    if args.cmd == "replay":
        return cmd_replay(args)
    parser.error(f"unknown subcommand {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
