"""v4 §3.5 Path B — re-spec with statistically-defensible gates at small n.

Differences from ``v4_validate.py`` (§3.5 default gates):

  Gate 1 (CRPS): point-estimate ≥15% improvement → **bootstrap 95% CI lower
                 bound on mean per-day delta > 0** (improvement is significant
                 at α=0.05). Reports median improvement + 95% CI.

  Gate 2 (Hit rate): ≥58% — unchanged.

  Gate 3 (Calibration): per-bin PIT ±2% deviation → **Kolmogorov-Smirnov test
                        p > 0.05** (cannot reject uniformity).

  Gate 4 (Fee-adj EV): unchanged. Not computable on staging (market mids
                       not archived); reported as ``null`` and treated as
                       informational, not blocking.

This is the LAST EMOS calibration validation pass before the calibration
freeze. All Stage-1 / Stage-2 mechanics are imported from ``v4_validate``
unchanged so the only delta is the gate definition.

Hard rules: no edits to decision_pipeline / emos_edge / conviction /
v1 emos.py / fetch_training_arrays_v2 / models.py / training_archive.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from kalshibot4.agents.emos_refit.fit import _coerce_coefficients, score_v2_holdout_crps
from kalshibot4.agents.emos_refit.historical_fetcher import fetch_training_arrays_v2
from kalshibot4.shared.calibration.v2.distributions import (
    crps_student_t_closed_form,
    fit_skewnorm_residuals,
    sample_skewnorm_conditional,
    sample_student_t_conditional,
)
from kalshibot4.shared.s3.client import S3Client

# Reuse plumbing from the §3.5 validator unchanged.
from scripts.calibration.v4_validate import (  # noqa: E402
    DEFAULT_STATIONS,
    DISTBLEND_PAIRS,
    GATE_HIT_RATE,
    GBM_PAIRS,
    N_MC,
    STUDENT_T_DF,
    _apply_distblend,
    _apply_gbm,
    _fit_stage1,
    _gaussian_moments_from_coefs,
    _hit_rate,
    _load_winner_lam_mu,
    _parse_date,
    _split_csv,
    _stage1_only_score,
    _stage2_variant,
)

logger = logging.getLogger("v4_validate_pathb")

SCHEMA_VERSION = "v4_validate_pathb.1"

# Path B gates.
GATE_BOOTSTRAP_CI_LOWER = 0.0  # 95% CI lower must exceed this (% improvement)
GATE_KS_PVALUE = 0.05  # p > 0.05 → cannot reject uniformity → PASS
N_BOOTSTRAP = 1000


# ---------------------------------------------------------------------------
# Per-day CRPS (vector form) — bootstrap needs per-day deltas.
# ---------------------------------------------------------------------------


def _per_day_crps_v4(
    train: tuple[np.ndarray, ...], hold: tuple[np.ndarray, ...],
    stage1_coefs: dict[str, float], variant: str,
) -> np.ndarray:
    """Return per-day CRPS for the v4 stack on the holdout."""
    if variant == "distblend":
        return _per_day_crps_distblend(train, hold, stage1_coefs)
    if variant == "gbm":
        return _per_day_crps_gbm(train, hold, stage1_coefs)
    return _per_day_crps_stage1(hold, stage1_coefs)


def _per_day_crps_stage1(
    hold: tuple[np.ndarray, ...], stage1_coefs: dict[str, float],
) -> np.ndarray:
    mu, sigma = _gaussian_moments_from_coefs(
        stage1_coefs, hold[0], hold[1], hold[2],
    )
    nu = np.full_like(hold[0], STUDENT_T_DF, dtype=np.float64)
    return crps_student_t_closed_form(mu, sigma, nu, hold[3])


def _per_day_crps_gbm(
    train: tuple[np.ndarray, ...], hold: tuple[np.ndarray, ...],
    stage1_coefs: dict[str, float],
) -> np.ndarray:
    from sklearn.ensemble import GradientBoostingRegressor

    from scripts.calibration.v4_microclimate import (
        GBM_HYPERPARAMS,
        _build_features,
    )

    mu_train, sigma_train = _gaussian_moments_from_coefs(
        stage1_coefs, train[0], train[1], train[2],
    )
    mu_hold, sigma_hold = _gaussian_moments_from_coefs(
        stage1_coefs, hold[0], hold[1], hold[2],
    )
    residuals_train = train[3].astype(np.float64) - mu_train
    X_train = _build_features(mu_train, sigma_train, train[2], residuals_train)
    X_hold = _build_features(mu_hold, sigma_hold, hold[2], residuals_train)
    gbm = GradientBoostingRegressor(**GBM_HYPERPARAMS)
    gbm.fit(X_train, residuals_train)
    mu_v4 = mu_hold + gbm.predict(X_hold)
    nu_hold = np.full_like(hold[0], STUDENT_T_DF, dtype=np.float64)
    return crps_student_t_closed_form(mu_v4, sigma_hold, nu_hold, hold[3])


def _per_day_crps_distblend(
    train: tuple[np.ndarray, ...], hold: tuple[np.ndarray, ...],
    stage1_coefs: dict[str, float], rng_seed: int = 42,
) -> np.ndarray:
    """Per-day distblend CRPS via Monte Carlo (no closed form for mixture)."""
    from scipy.optimize import minimize_scalar

    from kalshibot4.shared.calibration.v2.distributions import (
        mixture_crps_monte_carlo,
    )

    d1_mu, d1_sigma = _gaussian_moments_from_coefs(
        stage1_coefs, hold[0], hold[1], hold[2],
    )
    a, b, alpha, scale = fit_skewnorm_residuals(train[0], train[3])

    train_d1_mu, train_d1_sigma = _gaussian_moments_from_coefs(
        stage1_coefs, train[0], train[1], train[2],
    )
    rng_t = np.random.default_rng(seed=rng_seed + 100)
    t_d1 = sample_student_t_conditional(
        train_d1_mu, train_d1_sigma, STUDENT_T_DF, N_MC, rng_t,
    )
    t_d1_b = sample_student_t_conditional(
        train_d1_mu, train_d1_sigma, STUDENT_T_DF, N_MC, rng_t,
    )
    t_d2 = sample_skewnorm_conditional(a, b, alpha, scale, train[0], N_MC, rng_t)
    t_d2_b = sample_skewnorm_conditional(a, b, alpha, scale, train[0], N_MC, rng_t)

    def obj(w: float) -> float:
        return mixture_crps_monte_carlo(
            t_d1, t_d2, weight_d1=w, observations=train[3],
            rng=np.random.default_rng(seed=999),
            samples_d1_b=t_d1_b, samples_d2_b=t_d2_b,
        )

    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded",
                          options={"xatol": 1e-3})
    w = float(np.clip(res.x, 0.0, 1.0))

    rng = np.random.default_rng(seed=rng_seed)
    samples_d1 = sample_student_t_conditional(d1_mu, d1_sigma, STUDENT_T_DF, N_MC, rng)
    samples_d1_b = sample_student_t_conditional(d1_mu, d1_sigma, STUDENT_T_DF, N_MC, rng)
    samples_d2 = sample_skewnorm_conditional(a, b, alpha, scale, hold[0], N_MC, rng)
    samples_d2_b = sample_skewnorm_conditional(a, b, alpha, scale, hold[0], N_MC, rng)

    # Per-day CRPS via the energy-form: |X-y| - 0.5|X-X'|. Reuse
    # mixture_crps_monte_carlo per-element by passing length-1 arrays would be
    # extremely slow; instead compute energy form directly per day.
    out = np.zeros(len(hold[3]), dtype=np.float64)
    for i in range(len(hold[3])):
        y = hold[3][i]
        # Mix samples by drawing a Bernoulli(w) for which component.
        rng_i = np.random.default_rng(seed=rng_seed + 1000 + i)
        mask = rng_i.random(N_MC) < w
        x = np.where(mask, samples_d1[:, i], samples_d2[:, i])
        x_b = np.where(mask, samples_d1_b[:, i], samples_d2_b[:, i])
        term1 = float(np.mean(np.abs(x - y)))
        term2 = 0.5 * float(np.mean(np.abs(x - x_b)))
        out[i] = term1 - term2
    return out


def _per_day_crps_prod(
    hold: tuple[np.ndarray, ...], prod_coefs: dict[str, float],
) -> np.ndarray:
    """Per-day Gaussian CRPS under prod coefs.

    score_v2_holdout_crps returns the mean; we recompute the per-day vector
    using the standard Gaussian closed-form CRPS.
    """
    mu, sigma = _gaussian_moments_from_coefs(
        prod_coefs, hold[0], hold[1], hold[2],
    )
    z = (hold[3] - mu) / np.maximum(sigma, 1e-9)
    pdf = sp_stats.norm.pdf(z)
    cdf = sp_stats.norm.cdf(z)
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))


# ---------------------------------------------------------------------------
# Bootstrap mean CRPS-improvement-pct CI.
# ---------------------------------------------------------------------------


def _bootstrap_improvement_ci(
    crps_v4_per_day: np.ndarray,
    crps_prod_per_day: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = 17,
) -> tuple[float, float, float, float]:
    """Bootstrap mean *percentage* improvement of v4 over prod.

    Per-day improvement_i = 100 * (crps_prod_i - crps_v4_i) / crps_prod_i,
    aggregated by mean. Returns (mean_imp, ci_lower, ci_upper, median_imp).

    A pair PASSES the Path B CRPS gate iff ci_lower > GATE_BOOTSTRAP_CI_LOWER.
    """
    n = len(crps_v4_per_day)
    if n == 0:
        return (float("nan"),) * 4
    crps_v4 = np.asarray(crps_v4_per_day, dtype=np.float64)
    crps_prod = np.asarray(crps_prod_per_day, dtype=np.float64)
    # Per-day percentage improvement; guard against prod=0 (rare).
    safe_prod = np.where(crps_prod > 0, crps_prod, np.nan)
    per_day_imp_pct = 100.0 * (crps_prod - crps_v4) / safe_prod
    finite = np.isfinite(per_day_imp_pct)
    per_day_imp_pct = per_day_imp_pct[finite]
    if len(per_day_imp_pct) == 0:
        return (float("nan"),) * 4

    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    m = len(per_day_imp_pct)
    for b in range(n_boot):
        idx = rng.integers(0, m, size=m)
        means[b] = float(np.mean(per_day_imp_pct[idx]))
    ci_lower = float(np.quantile(means, 0.025))
    ci_upper = float(np.quantile(means, 0.975))
    return (
        float(np.mean(per_day_imp_pct)),
        ci_lower,
        ci_upper,
        float(np.median(per_day_imp_pct)),
    )


# ---------------------------------------------------------------------------
# KS test on PIT.
# ---------------------------------------------------------------------------


def _ks_pit_uniform(pit: np.ndarray) -> tuple[float, float]:
    """Return (KS statistic, two-sided p-value) for PIT vs Uniform(0,1)."""
    pit_clip = np.clip(pit, 1e-9, 1 - 1e-9)
    res = sp_stats.kstest(pit_clip, "uniform")
    return float(res.statistic), float(res.pvalue)


def _pit_v4_under_student_t(
    arrays: tuple[np.ndarray, ...], stage1_coefs: dict[str, float],
    variant: str, train: tuple[np.ndarray, ...] | None,
) -> np.ndarray:
    """PIT under v4 predictive mean shift + Student-t scale.

    Identical proxy to ``v4_validate._pit_v4`` — the calibration gate is
    on uniformity, not on the exact mixture CDF, and the KS test is what
    we're using here (more powerful than per-bin chi-square at small n).
    """
    means, stds, doy, obs = arrays
    mu, sigma = _gaussian_moments_from_coefs(stage1_coefs, means, stds, doy)
    if variant == "gbm" and train is not None:
        from sklearn.ensemble import GradientBoostingRegressor

        from scripts.calibration.v4_microclimate import (
            GBM_HYPERPARAMS,
            _build_features,
        )

        mu_train, sigma_train = _gaussian_moments_from_coefs(
            stage1_coefs, train[0], train[1], train[2],
        )
        residuals_train = train[3].astype(np.float64) - mu_train
        X_train = _build_features(mu_train, sigma_train, train[2], residuals_train)
        X_fill = _build_features(mu, sigma, doy, residuals_train)
        gbm = GradientBoostingRegressor(**GBM_HYPERPARAMS)
        gbm.fit(X_train, residuals_train)
        mu = mu + gbm.predict(X_fill)
    elif variant == "distblend" and train is not None:
        a, b, _, _ = fit_skewnorm_residuals(train[0], train[3])
        mu = 0.5 * mu + 0.5 * (a + b * means)
    z = (obs - mu) / np.maximum(sigma, 1e-6)
    return sp_stats.t.cdf(z, df=STUDENT_T_DF)


# ---------------------------------------------------------------------------
# Per-pair replay.
# ---------------------------------------------------------------------------


def _replay_pair_pathb(
    s3: S3Client,
    station: str,
    target: str,
    holdout_end: date,
    holdout_days: int,
    fill_days: int,
    winner_lam_mu: dict[tuple[str, str], float],
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "station": station,
        "target": target,
        "stage2_variant": _stage2_variant(station, target),
        "holdout_end_date": holdout_end.isoformat(),
        "holdout_days": int(holdout_days),
        "fill_days": int(fill_days),
    }
    t0 = time.perf_counter()

    train_days_target = 21
    fetch_days = holdout_days + train_days_target + 21

    fetch_now = datetime.combine(holdout_end, datetime.min.time(), tzinfo=UTC)
    arrays = fetch_training_arrays_v2(
        s3, station, target, window_days=fetch_days, now=fetch_now,
    )
    means, stds, doy, obs = arrays
    n = len(obs)
    rec["n_total_fetched"] = int(n)
    if n < holdout_days + 10:
        rec["error"] = f"insufficient_data: n={n}"
        rec["wall_time_seconds"] = time.perf_counter() - t0
        return rec

    train_arr = (
        means[: n - holdout_days], stds[: n - holdout_days],
        doy[: n - holdout_days], obs[: n - holdout_days],
    )
    hold_arr = (
        means[n - holdout_days:], stds[n - holdout_days:],
        doy[n - holdout_days:], obs[n - holdout_days:],
    )
    rec["n_train"] = int(len(train_arr[3]))
    rec["n_holdout"] = int(len(hold_arr[3]))

    lam_mu = winner_lam_mu.get((station, target), 1.0)
    rec["stage1_lam_mu_seasonal"] = lam_mu
    try:
        stage1 = _fit_stage1(
            train_arr[0], train_arr[1], train_arr[2], train_arr[3],
            station, target, lam_mu,
        )
    except Exception as exc:
        rec["error"] = f"stage1_fit_failed: {exc!r}"
        rec["wall_time_seconds"] = time.perf_counter() - t0
        return rec
    stage1_coefs = stage1.coefficients

    variant = rec["stage2_variant"]
    try:
        if variant == "distblend":
            crps_v4_mean, mu_v4 = _apply_distblend(
                train_arr, hold_arr, stage1_coefs,
            )
        elif variant == "gbm":
            crps_v4_mean, mu_v4 = _apply_gbm(
                train_arr, hold_arr, stage1_coefs,
            )
        else:
            crps_v4_mean, mu_v4 = _stage1_only_score(hold_arr, stage1_coefs)
    except Exception as exc:
        rec["error"] = f"stage2_failed: {exc!r}"
        rec["wall_time_seconds"] = time.perf_counter() - t0
        return rec
    rec["crps_v4"] = float(crps_v4_mean)

    prod_raw = s3.get_emos_params_v2_raw(station, target)
    if prod_raw is None:
        rec["error"] = "no_prod_coefs"
        rec["wall_time_seconds"] = time.perf_counter() - t0
        return rec
    prod_coefs = _coerce_coefficients(prod_raw)
    if prod_coefs is None:
        rec["error"] = "prod_coefs_unparseable"
        rec["wall_time_seconds"] = time.perf_counter() - t0
        return rec

    crps_prod_mean = score_v2_holdout_crps(
        prod_coefs, hold_arr[0], hold_arr[1], hold_arr[2], hold_arr[3],
    )
    rec["crps_prod"] = float(crps_prod_mean)
    rec["crps_improvement_pct_pointwise"] = (
        100.0 * (crps_prod_mean - crps_v4_mean) / crps_prod_mean
        if np.isfinite(crps_prod_mean) and crps_prod_mean > 0 else None
    )

    # ----- Bootstrap CI on per-day improvement -----
    try:
        per_day_v4 = _per_day_crps_v4(train_arr, hold_arr, stage1_coefs, variant)
        per_day_prod = _per_day_crps_prod(hold_arr, prod_coefs)
        mean_imp, ci_lo, ci_hi, median_imp = _bootstrap_improvement_ci(
            per_day_v4, per_day_prod, n_boot=N_BOOTSTRAP,
        )
        rec["mean_improvement_pct"] = mean_imp
        rec["bootstrap_ci_lower_pct"] = ci_lo
        rec["bootstrap_ci_upper_pct"] = ci_hi
        rec["median_improvement_pct"] = median_imp
    except Exception as exc:
        rec["bootstrap_error"] = repr(exc)
        rec["bootstrap_ci_lower_pct"] = None
        rec["bootstrap_ci_upper_pct"] = None
        rec["mean_improvement_pct"] = None
        rec["median_improvement_pct"] = None

    rec["hit_rate_v4"] = _hit_rate(mu_v4, hold_arr[3])
    mu_prod, _ = _gaussian_moments_from_coefs(
        prod_coefs, hold_arr[0], hold_arr[1], hold_arr[2],
    )
    rec["hit_rate_prod"] = _hit_rate(mu_prod, hold_arr[3])

    # ----- KS test on PIT (fill window) -----
    fetch_fill_days = fill_days + 7
    fill_arrays = fetch_training_arrays_v2(
        s3, station, target, window_days=fetch_fill_days, now=fetch_now,
    )
    fill_n = len(fill_arrays[3])
    if fill_n < 10:
        rec["pit_n"] = int(fill_n)
        rec["ks_statistic"] = None
        rec["ks_pvalue"] = None
    else:
        fill_trim = (
            fill_arrays[0][-fill_days:], fill_arrays[1][-fill_days:],
            fill_arrays[2][-fill_days:], fill_arrays[3][-fill_days:],
        )
        try:
            pit_v4 = _pit_v4_under_student_t(
                fill_trim, stage1_coefs, variant, train_arr,
            )
            ks_stat, ks_p = _ks_pit_uniform(pit_v4)
            rec["pit_n"] = int(len(pit_v4))
            rec["ks_statistic"] = ks_stat
            rec["ks_pvalue"] = ks_p
        except Exception as exc:
            rec["pit_n"] = int(fill_n)
            rec["ks_statistic"] = None
            rec["ks_pvalue"] = None
            rec["pit_error"] = repr(exc)

    # Fee-adj EV gate: still not computable on staging.
    rec["fee_adj_ev"] = None
    rec["fee_adj_sigma"] = None
    rec["ev_status"] = "unavailable_no_market_mids"

    # ----- Path B gate evaluation -----
    gates = {
        "crps_bootstrap_ci_above_zero": (
            rec["bootstrap_ci_lower_pct"] is not None
            and rec["bootstrap_ci_lower_pct"] > GATE_BOOTSTRAP_CI_LOWER
        ),
        "hit_rate_58pct": rec["hit_rate_v4"] >= GATE_HIT_RATE,
        "calibration_ks_pvalue": (
            rec["ks_pvalue"] is not None
            and rec["ks_pvalue"] > GATE_KS_PVALUE
        ),
        "fee_ev_2sigma": None,
    }
    rec["gates"] = gates
    applicable = [v for v in gates.values() if v is not None]
    rec["ship_decision"] = "PASS" if all(applicable) else "FAIL"
    rec["wall_time_seconds"] = time.perf_counter() - t0
    return rec


# ---------------------------------------------------------------------------
# Subcommands.
# ---------------------------------------------------------------------------


def _summarise(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(pairs)
    pass_count = sum(1 for p in pairs if p.get("ship_decision") == "PASS")
    fail_crps = sum(
        1 for p in pairs
        if p.get("gates") and p["gates"].get("crps_bootstrap_ci_above_zero") is False
    )
    fail_hit = sum(
        1 for p in pairs
        if p.get("gates") and p["gates"].get("hit_rate_58pct") is False
    )
    fail_cal = sum(
        1 for p in pairs
        if p.get("gates") and p["gates"].get("calibration_ks_pvalue") is False
    )
    regress = sum(
        1 for p in pairs
        if p.get("median_improvement_pct") is not None
        and p["median_improvement_pct"] < 0
    )
    medians = [
        p["median_improvement_pct"] for p in pairs
        if p.get("median_improvement_pct") is not None
    ]
    median_of_medians = float(np.median(medians)) if medians else None

    if pass_count >= 10:
        verdict = "PASS"
    elif pass_count >= 4:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    return {
        "total_pairs": total,
        "all_gates_pass": pass_count,
        "fail_crps_bootstrap": fail_crps,
        "fail_hit_rate": fail_hit,
        "fail_calibration_ks": fail_cal,
        "fail_ev": None,
        "regressions_vs_prod": regress,
        "median_of_medians_improvement_pct": median_of_medians,
        "verdict": verdict,
    }


def cmd_replay(args: argparse.Namespace, *, s3: S3Client | None = None) -> int:
    s3 = s3 or S3Client.from_settings()
    stations = _split_csv(args.stations) if args.stations else list(DEFAULT_STATIONS)
    targets = _split_csv(args.targets)
    holdout_end = _parse_date(args.holdout_end_date)
    holdout_days = int(args.holdout_days)
    fill_days = int(args.fill_replay_days)

    winners_path = Path(args.winners_path)
    winner_lam_mu = _load_winner_lam_mu(winners_path)

    pairs: list[dict[str, Any]] = []
    for station in stations:
        for target in targets:
            rec = _replay_pair_pathb(
                s3, station, target,
                holdout_end=holdout_end,
                holdout_days=holdout_days,
                fill_days=fill_days,
                winner_lam_mu=winner_lam_mu,
            )
            pairs.append(rec)
            print(json.dumps({
                "station": station, "target": target,
                "variant": rec.get("stage2_variant"),
                "ci_lo": rec.get("bootstrap_ci_lower_pct"),
                "ci_hi": rec.get("bootstrap_ci_upper_pct"),
                "median_imp": rec.get("median_improvement_pct"),
                "hit_v4": rec.get("hit_rate_v4"),
                "ks_p": rec.get("ks_pvalue"),
                "ship": rec.get("ship_decision"),
                "err": rec.get("error"),
            }), flush=True)

    summary = _summarise(pairs)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "validated_at": datetime.now(UTC).isoformat(),
        "holdout_window_days": holdout_days,
        "fill_window_days": fill_days,
        "holdout_end_date": holdout_end.isoformat(),
        "n_bootstrap": N_BOOTSTRAP,
        "gate_thresholds": {
            "crps_bootstrap_ci_lower_min_pct": GATE_BOOTSTRAP_CI_LOWER,
            "hit_rate_min": GATE_HIT_RATE,
            "calibration_ks_pvalue_min": GATE_KS_PVALUE,
        },
        "pairs": pairs,
        "summary": summary,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(f"v4_validate_pathb replay: pairs={len(pairs)} pass={summary['all_gates_pass']} "
          f"verdict={summary['verdict']} output={args.output}", file=sys.stderr)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.input).read_text())
    md = _render_md(payload)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(md)
    print(f"v4_validate_pathb report: {args.output}", file=sys.stderr)
    return 0


def _render_md(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines: list[str] = []
    lines.append("# v4 §3.5 Path B — Re-spec Validation Replay")
    lines.append("")
    lines.append(f"- **Validated at:** {payload['validated_at']}")
    lines.append(f"- **Holdout end:** {payload['holdout_end_date']}")
    lines.append(f"- **Holdout window:** {payload['holdout_window_days']} days "
                 "(disjoint from §3.5 Day 13-14 holdout)")
    lines.append(f"- **Fill window:** {payload['fill_window_days']} days")
    lines.append(f"- **Bootstrap resamples:** {payload['n_bootstrap']}")
    lines.append("")
    lines.append("## Path B gates")
    lines.append("")
    lines.append("1. **CRPS:** bootstrap 95% CI lower bound on mean per-day "
                 "improvement-pct > 0 (significant at α=0.05)")
    lines.append("2. **Hit rate:** ≥ 58% on holdout (unchanged from §3.5)")
    lines.append("3. **Calibration:** KS test p-value > 0.05 (cannot reject "
                 "uniformity)")
    lines.append("4. **Fee-adj EV:** unchanged — not computable, informational")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Total pairs: **{s['total_pairs']}**")
    lines.append(f"- All-gates pass: **{s['all_gates_pass']}/{s['total_pairs']}**")
    lines.append(f"- Fail CRPS bootstrap CI: **{s['fail_crps_bootstrap']}**")
    lines.append(f"- Fail hit-rate-58%: **{s['fail_hit_rate']}**")
    lines.append(f"- Fail KS calibration: **{s['fail_calibration_ks']}**")
    lines.append(f"- Regressions vs prod (median imp < 0): "
                 f"**{s['regressions_vs_prod']}**")
    lines.append(f"- Median-of-medians improvement: "
                 f"**{s['median_of_medians_improvement_pct']}**")
    lines.append(f"- **Verdict: {s['verdict']}**")
    lines.append("")
    lines.append("## Per-pair")
    lines.append("")
    lines.append("| pair | variant | CI low% | CI high% | median imp% | "
                 "hit_v4 | KS p | ship |")
    lines.append("|---|---|---:|---:|---:|---:|---:|:---:|")
    for p in payload["pairs"]:
        def fmt(x: Any, prec: int = 2) -> str:
            if x is None:
                return "—"
            if isinstance(x, float):
                return f"{x:.{prec}f}"
            return str(x)
        lines.append(
            f"| {p['station']}/{p['target']} | "
            f"{p.get('stage2_variant', '—')} | "
            f"{fmt(p.get('bootstrap_ci_lower_pct'))} | "
            f"{fmt(p.get('bootstrap_ci_upper_pct'))} | "
            f"{fmt(p.get('median_improvement_pct'))} | "
            f"{fmt(p.get('hit_rate_v4'))} | "
            f"{fmt(p.get('ks_pvalue'), 3)} | "
            f"{p.get('ship_decision', '—')} |"
        )
    lines.append("")
    lines.append("## Recommendation")
    lines.append("")
    if s["verdict"] == "PASS":
        lines.append(f"**SHIP** — {s['all_gates_pass']}/30 pairs cleared all "
                     "applicable gates. Path B confirms v4 is statistically "
                     "significant on this holdout.")
    elif s["verdict"] == "PARTIAL":
        lines.append(f"**PARTIAL-SHIP** — {s['all_gates_pass']}/30 pairs "
                     "cleared all applicable gates. Candidate for selective "
                     "ship of the passing pairs only; freeze the rest.")
    else:
        lines.append(f"**FREEZE** — {s['all_gates_pass']}/30 pairs cleared. "
                     "Path B confirms freeze decision. Pivot.")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI plumbing.
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="v4_validate_pathb")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rep = sub.add_parser("replay")
    p_rep.add_argument("--stations", default=",".join(DEFAULT_STATIONS))
    p_rep.add_argument("--targets", default="max,min")
    p_rep.add_argument("--holdout-end-date", required=True)
    p_rep.add_argument("--holdout-days", type=int, default=14)
    p_rep.add_argument("--fill-replay-days", type=int, default=30)
    p_rep.add_argument(
        "--winners-path",
        default="/home/user/workspace/kb4_audit/v4_grid_winners.json",
    )
    p_rep.add_argument("--output", required=True)

    p_rpt = sub.add_parser("report")
    p_rpt.add_argument("--input", required=True)
    p_rpt.add_argument("--output", required=True)

    return parser


def main(argv: Iterable[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "replay":
        return cmd_replay(args)
    if args.cmd == "report":
        return cmd_report(args)
    parser.error("unknown subcommand")
    return 2


if __name__ == "__main__":
    sys.exit(main())
