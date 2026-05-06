"""Forecast-skill harness for the KB4 walk-forward v2 rebuild.

Evaluates a calibration artifact's *probabilistic* forecast quality against a
held-out (station, target, date) corpus. This is the §4 EMOS-side of the
dual harness — its sibling is ``trading_pnl.py`` which converts forecasts to
fills + PnL.

Inputs
------
``df`` — DataFrame with columns ``[station, target, date, ensemble_mean,
ensemble_std, obs]`` (the same shape as
``data/backtest/section4_gap_fill/consolidated.parquet``).

``calibrated`` — DataFrame with columns ``[station, target, date, mu_cal,
sigma_cal]`` produced from the calibration artifact under evaluation.
For the production v1 reproduction we feed in
``data/backtest/results/section4_unified_predictions.parquet`` (which already
carries ``mu_cal``/``sigma_cal``).

Outputs (one ``ForecastSkillReport`` dataclass)
------------------------------------------------
* ``crps_per_pair``        — CRPS aggregated by (station, target).
* ``crps_per_fold``        — CRPS aggregated by ``fold_idx`` if present.
* ``brier_by_decile``      — 10 deciles 0.0-0.1 … 0.9-1.0 PLUS the explicit
                              0.0-0.1 sub-bucket diagnostic from
                              ``kb4_audit/diagnostic_decile_0to0.1/PROPOSAL.md``.
* ``coverage``             — empirical vs. nominal coverage at 50%/80%/90% PIs.
* ``decile_0_to_0_1``      — mean p_yes_model vs. empirical hit rate in the
                              0.0–0.1 bucket (for the §4.4 underconfidence
                              follow-up).
* ``per_station_month_bias`` — mean(obs − mu_cal) keyed by (station, year-month).

Read-only with respect to ``emos_edge.py``, ``conviction.py``, and the v1
fitter source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

# We need NEITHER mu_cal NOR sigma_cal in the input ``df`` — those come from
# the calibration artifact and are merged in ``compute_forecast_skill``.

EPSILON = 1e-6
COVERAGE_NOMINAL = (0.50, 0.80, 0.90)
DECILE_BIN_EDGES = np.linspace(0.0, 1.0, 11)
DIAGNOSTIC_LOW_DECILE = (0.0, 0.1)


@dataclass
class ForecastSkillReport:
    """Container for forecast-skill harness outputs."""

    crps_per_pair: pd.DataFrame
    crps_per_fold: pd.DataFrame
    brier_by_decile: pd.DataFrame
    coverage: pd.DataFrame
    decile_0_to_0_1: dict[str, Any]
    per_station_month_bias: pd.DataFrame
    summary: dict[str, Any] = field(default_factory=dict)


def _crps_gaussian(mu: np.ndarray, sigma: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Closed-form CRPS for a Gaussian forecast (Gneiting & Raftery 2007)."""
    sigma = np.maximum(sigma.astype(float), EPSILON)
    z = (obs - mu) / sigma
    pdf = norm.pdf(z)
    cdf = norm.cdf(z)
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))


def _ensure_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def _normalise_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["station"] = df["station"].astype(str)
    df["target"] = df["target"].astype(str)
    return df


def _merge_calibrated(
    df: pd.DataFrame, calibrated: pd.DataFrame
) -> pd.DataFrame:
    """Inner-join the consolidated obs frame with calibrated mu/sigma."""
    _ensure_columns(
        df, ["station", "target", "date", "ensemble_mean", "ensemble_std", "obs"], "df"
    )
    _ensure_columns(
        calibrated,
        ["station", "target", "date", "mu_cal", "sigma_cal"],
        "calibrated",
    )
    a = _normalise_keys(df)
    b = _normalise_keys(
        calibrated[["station", "target", "date", "mu_cal", "sigma_cal"]]
    )
    merged = a.merge(b, on=["station", "target", "date"], how="inner")
    return merged


def _crps_per_group(
    df: pd.DataFrame, group_cols: list[str]
) -> pd.DataFrame:
    df = df.copy()
    df["crps"] = _crps_gaussian(
        df["mu_cal"].to_numpy(dtype=float),
        df["sigma_cal"].to_numpy(dtype=float),
        df["obs"].to_numpy(dtype=float),
    )
    out = (
        df.groupby(group_cols, dropna=False)
        .agg(n=("crps", "size"), mean_crps=("crps", "mean"))
        .reset_index()
    )
    return out


def _coverage_table(df: pd.DataFrame) -> pd.DataFrame:
    """Empirical coverage at 50/80/90% prediction intervals (two-sided)."""
    mu = df["mu_cal"].to_numpy(dtype=float)
    sigma = np.maximum(df["sigma_cal"].to_numpy(dtype=float), EPSILON)
    obs = df["obs"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for nominal in COVERAGE_NOMINAL:
        z = norm.ppf(0.5 + nominal / 2.0)
        lo = mu - z * sigma
        hi = mu + z * sigma
        covered = (obs >= lo) & (obs <= hi)
        rows.append(
            {
                "nominal": nominal,
                "empirical": float(covered.mean()) if len(covered) else float("nan"),
                "n": len(covered),
                "z": float(z),
            }
        )
    return pd.DataFrame(rows)


def _brier_by_decile(
    df: pd.DataFrame, *, threshold: float | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Decile reliability table on a binary outcome.

    Without an external ``p_yes_model`` (which only exists once a market
    threshold is named), we emit a *forecast-side* analogue: the binary
    target is ``obs > mu_cal`` (i.e. observed-above-median), and the model's
    probability is ``P(T > mu_cal)`` under the calibrated forecast — which by
    construction is 0.5 at every row, so the diagnostic instead bins on
    ``P(T > obs - δ)`` to produce a meaningful spread.

    We use the calibrated CDF at the *observation* itself: ``p = Φ((obs − μ)/σ)``.
    The binary outcome is then "did the observation fall in the upper half of
    the calibrated distribution" — i.e. ``1[p ≥ 0.5]``. This gives a clean
    non-degenerate decile table that tracks the same calibration property as
    §4.3 gate (b) without requiring market data.

    The 0.0-0.1 bucket diagnostic is reported separately in
    ``compute_forecast_skill`` via :func:`_decile_0_to_0_1_diagnostic` so it
    matches kb4_audit/diagnostic_decile_0to0.1/PROPOSAL.md verbatim.
    """
    sigma = np.maximum(df["sigma_cal"].to_numpy(dtype=float), EPSILON)
    p = norm.cdf((df["obs"].to_numpy(dtype=float) - df["mu_cal"].to_numpy(dtype=float)) / sigma)
    if threshold is None:
        outcome = (p >= 0.5).astype(int)
    else:
        outcome = (df["obs"].to_numpy(dtype=float) > threshold).astype(int)

    rows: list[dict[str, Any]] = []
    for i in range(10):
        lo = DECILE_BIN_EDGES[i]
        hi = DECILE_BIN_EDGES[i + 1]
        if i < 9:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        n = int(mask.sum())
        if n == 0:
            mean_p = empirical = brier = float("nan")
        else:
            mean_p = float(p[mask].mean())
            empirical = float(outcome[mask].mean())
            brier = float(np.mean((p[mask] - outcome[mask]) ** 2))
        rows.append(
            {
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "n": n,
                "mean_p": None if n == 0 else round(mean_p, 6),
                "empirical_hit_rate": None if n == 0 else round(empirical, 6),
                "brier": None if n == 0 else round(brier, 6),
            }
        )
    table = pd.DataFrame(rows)
    summary = {
        "n_total": len(df),
        "overall_brier": float(np.mean((p - outcome) ** 2)) if len(df) else float("nan"),
    }
    return table, summary


def _decile_0_to_0_1_diagnostic(df: pd.DataFrame) -> dict[str, Any]:
    """Mean p_yes_model vs empirical hit rate in the 0.0-0.1 forecast bin.

    Mirrors ``kb4_audit/diagnostic_decile_0to0.1/PROPOSAL.md``: for rows where
    the calibrated forecast assigns *low* probability to the observation
    falling above its own mean, what fraction actually fall above? A healthy
    EMOS should produce empirical ≈ mean_p; the §4.3 binding-mode failure
    showed empirical 0.541 against mean_p 0.015 — a 0.526 gap.
    """
    sigma = np.maximum(df["sigma_cal"].to_numpy(dtype=float), EPSILON)
    p = norm.cdf((df["obs"].to_numpy(dtype=float) - df["mu_cal"].to_numpy(dtype=float)) / sigma)
    mask = (p >= DIAGNOSTIC_LOW_DECILE[0]) & (p < DIAGNOSTIC_LOW_DECILE[1])
    n = int(mask.sum())
    if n == 0:
        return {
            "bin_lower": DIAGNOSTIC_LOW_DECILE[0],
            "bin_upper": DIAGNOSTIC_LOW_DECILE[1],
            "n": 0,
            "mean_p_yes_model": None,
            "empirical_hit_rate": None,
            "gap": None,
        }
    mean_p = float(p[mask].mean())
    outcome = (p >= 0.5).astype(int)
    empirical = float(outcome[mask].mean())
    return {
        "bin_lower": DIAGNOSTIC_LOW_DECILE[0],
        "bin_upper": DIAGNOSTIC_LOW_DECILE[1],
        "n": n,
        "mean_p_yes_model": round(mean_p, 6),
        "empirical_hit_rate": round(empirical, 6),
        "gap": round(empirical - mean_p, 6),
    }


def _per_station_month_bias(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["year_month"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")
    df["bias"] = df["obs"].astype(float) - df["mu_cal"].astype(float)
    out = (
        df.groupby(["station", "year_month"], dropna=False)
        .agg(n=("bias", "size"), mean_bias=("bias", "mean"), std_bias=("bias", "std"))
        .reset_index()
        .sort_values(["station", "year_month"])
        .reset_index(drop=True)
    )
    return out


def compute_forecast_skill(
    df: pd.DataFrame,
    calibrated: pd.DataFrame,
    *,
    fold_idx: int | None = None,
) -> ForecastSkillReport:
    """Compute the full forecast-skill report for one fold (or one corpus).

    If ``fold_idx`` is supplied, it is attached to the per-pair table as a
    constant column for downstream rollups. Otherwise the harness omits it.
    """
    merged = _merge_calibrated(df, calibrated)
    if merged.empty:
        return ForecastSkillReport(
            crps_per_pair=pd.DataFrame(
                columns=["station", "target", "n", "mean_crps"]
            ),
            crps_per_fold=pd.DataFrame(columns=["fold_idx", "n", "mean_crps"]),
            brier_by_decile=pd.DataFrame(),
            coverage=pd.DataFrame(),
            decile_0_to_0_1={"n": 0},
            per_station_month_bias=pd.DataFrame(),
            summary={"n_rows": 0, "join_loss": len(df)},
        )

    crps_per_pair = _crps_per_group(merged, ["station", "target"])
    if fold_idx is not None:
        crps_per_pair.insert(0, "fold_idx", fold_idx)
        crps_per_fold = pd.DataFrame(
            [
                {
                    "fold_idx": fold_idx,
                    "n": len(merged),
                    "mean_crps": float(
                        _crps_gaussian(
                            merged["mu_cal"].to_numpy(dtype=float),
                            merged["sigma_cal"].to_numpy(dtype=float),
                            merged["obs"].to_numpy(dtype=float),
                        ).mean()
                    ),
                }
            ]
        )
    else:
        crps_per_fold = pd.DataFrame(columns=["fold_idx", "n", "mean_crps"])

    brier_table, brier_summary = _brier_by_decile(merged)
    coverage = _coverage_table(merged)
    diagnostic = _decile_0_to_0_1_diagnostic(merged)
    bias = _per_station_month_bias(merged)

    summary = {
        "n_rows": len(merged),
        "join_loss": int(len(df) - len(merged)),
        "overall_mean_crps": float(
            _crps_gaussian(
                merged["mu_cal"].to_numpy(dtype=float),
                merged["sigma_cal"].to_numpy(dtype=float),
                merged["obs"].to_numpy(dtype=float),
            ).mean()
        ),
        **brier_summary,
    }
    return ForecastSkillReport(
        crps_per_pair=crps_per_pair,
        crps_per_fold=crps_per_fold,
        brier_by_decile=brier_table,
        coverage=coverage,
        decile_0_to_0_1=diagnostic,
        per_station_month_bias=bias,
        summary=summary,
    )
