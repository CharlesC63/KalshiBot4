"""EMOS v1.5 walk-forward runner (Stage 5).

For each fold defined in ``folds.yaml`` this runner:

1. Optionally fits v1.5 on the train window (delegates to
   ``scripts.backtest.v1_5.fit_emos_v1_5`` via subprocess so we never
   touch its source). Skip with ``--skip-fit`` to evaluate pre-built
   artifacts under ``--v1-5-models-root``.
2. Loads the v1 artifact set (default: ``data/emos_params_v2/``,
   override with ``--v1-models-root``). v1 source files are NEVER
   modified; we only READ the JSONs they previously wrote.
3. Generates calibrated predictions on the test window using the SHARED
   runtime predictor (``kalshibot4.shared.calibration.v2.seasonal.predict_seasonal``)
   for both coefficient sets. The runtime code path is identical for v1
   and v1.5 — only the JSON artifact path differs. This is the property
   Stage 4's ``validate_v1_5_against_v1.py`` already proved (PASS 30/30).
4. Computes per-fold forecast-skill metrics (CRPS, Brier-by-decile,
   prediction-interval coverage, the 0.0-0.1 decile diagnostic) and
   writes them to
   ``models/emos_v1_5/walkforward_results/<fold_id>/<variant>/metrics.json``
   plus an aggregate ``summary.csv``.

DO NOT TOUCH (read-only):
  * ``scripts/backtest/section4_gap_emos_fit.py`` (v1 fitter)
  * ``src/kalshibot4/shared/calibration/emos.py`` (runtime predictor)
  * ``src/kalshibot4/shared/alpha/signals/emos_edge.py`` (signal)
  * ``src/kalshibot4/shared/risk/conviction.py`` (risk)

DO NOT modify trading bot decision logic. NO MERGE.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm  # type: ignore[import-not-found]

# ---------------------------------------------------------------------------
# Constants — match the runtime predictor's epsilon so coverage / CRPS
# numbers are computed on the SAME numeric basis as production.
# ---------------------------------------------------------------------------

EPSILON = 1e-6  # variance/sigma floor for downstream metrics
COVERAGE_NOMINAL: tuple[float, ...] = (0.50, 0.80, 0.95)
DECILE_BIN_EDGES: np.ndarray = np.linspace(0.0, 1.0, 11)
DIAGNOSTIC_LOW_DECILE: tuple[float, float] = (0.0, 0.1)

#: Brier thresholds (°F) — match the runtime ``score()`` defaults.
BRIER_THRESHOLDS_F: tuple[int, ...] = (32, 70, 75, 80, 85, 90, 95)

#: Lead-time buckets (days). The 5-yr ingestion is single-lead (D+1) by
#: default but the runner accepts a ``lead_days`` column if present so
#: future multi-lead corpora drop in cleanly.
LEAD_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("d1", 1, 1),
    ("d2_3", 2, 3),
    ("d4_7", 4, 7),
    ("d8_14", 8, 14),
)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _make_logger(log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("emos_v1_5_walkforward")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    id: str
    regime_label: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    expected_data_source: str
    notes: str = ""
    optional: bool = False


_REQUIRED_FOLD_KEYS = {
    "id", "regime_label",
    "train_start", "train_end", "test_start", "test_end",
}


def load_folds(path: str | Path) -> list[Fold]:
    """Parse ``folds.yaml`` → list[Fold].

    Raises:
        FileNotFoundError: path does not exist.
        ValueError: schema mismatch (missing required key, bad date order,
            no folds, train/test overlap).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"folds spec not found: {p}")
    raw = yaml.safe_load(p.read_text())
    if not isinstance(raw, dict) or "folds" not in raw:
        raise ValueError(f"{p}: top-level must be a mapping with 'folds:'")
    folds_raw = raw["folds"]
    if not isinstance(folds_raw, list) or not folds_raw:
        raise ValueError(f"{p}: 'folds' must be a non-empty list")

    default_src = raw.get(
        "default_data_source",
        "s3://kalshibot4-staging/training_samples/_5yr_ingestion",
    )

    out: list[Fold] = []
    seen: set[str] = set()
    for i, item in enumerate(folds_raw):
        if not isinstance(item, dict):
            raise ValueError(f"{p}: fold #{i} is not a mapping")
        missing = _REQUIRED_FOLD_KEYS - set(item)
        if missing:
            raise ValueError(
                f"{p}: fold #{i} missing keys: {sorted(missing)}"
            )
        # Validate date order.
        try:
            ts_train_s = pd.Timestamp(item["train_start"])
            ts_train_e = pd.Timestamp(item["train_end"])
            ts_test_s = pd.Timestamp(item["test_start"])
            ts_test_e = pd.Timestamp(item["test_end"])
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"{p}: fold {item.get('id', i)} bad date format: {exc}"
            ) from exc
        if ts_train_s >= ts_train_e:
            raise ValueError(
                f"{p}: fold {item['id']} train_start >= train_end"
            )
        if ts_test_s >= ts_test_e:
            raise ValueError(
                f"{p}: fold {item['id']} test_start >= test_end"
            )
        if ts_test_s <= ts_train_e:
            # Strictly causal: test must start AFTER train ends.
            raise ValueError(
                f"{p}: fold {item['id']} test_start ({ts_test_s.date()}) "
                f"must be after train_end ({ts_train_e.date()})"
            )
        if item["id"] in seen:
            raise ValueError(f"{p}: duplicate fold id {item['id']!r}")
        seen.add(item["id"])
        out.append(
            Fold(
                id=str(item["id"]),
                regime_label=str(item["regime_label"]),
                train_start=str(item["train_start"]),
                train_end=str(item["train_end"]),
                test_start=str(item["test_start"]),
                test_end=str(item["test_end"]),
                expected_data_source=str(
                    item.get("expected_data_source", default_src)
                ),
                notes=str(item.get("notes", "")).strip(),
                optional=bool(item.get("optional", False)),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def crps_gaussian(
    mu: np.ndarray, sigma: np.ndarray, obs: np.ndarray
) -> np.ndarray:
    """Closed-form Gaussian CRPS (Gneiting & Raftery 2007).

    CRPS(N(mu, sigma^2), y) = sigma * (z*(2*Phi(z)-1) + 2*phi(z) - 1/sqrt(pi))
    with z = (y - mu) / sigma.
    """
    sigma = np.maximum(np.asarray(sigma, dtype=float), EPSILON)
    mu = np.asarray(mu, dtype=float)
    obs = np.asarray(obs, dtype=float)
    z = (obs - mu) / sigma
    return sigma * (
        z * (2.0 * norm.cdf(z) - 1.0)
        + 2.0 * norm.pdf(z)
        - 1.0 / np.sqrt(np.pi)
    )


def coverage_table(
    mu: np.ndarray, sigma: np.ndarray, obs: np.ndarray,
    nominals: Iterable[float] = COVERAGE_NOMINAL,
) -> pd.DataFrame:
    """Empirical two-sided coverage at each nominal PI."""
    mu = np.asarray(mu, dtype=float)
    sigma = np.maximum(np.asarray(sigma, dtype=float), EPSILON)
    obs = np.asarray(obs, dtype=float)
    rows: list[dict[str, Any]] = []
    n = int(len(obs))
    for nominal in nominals:
        z = float(norm.ppf(0.5 + nominal / 2.0))
        lo = mu - z * sigma
        hi = mu + z * sigma
        emp = float(((obs >= lo) & (obs <= hi)).mean()) if n else float("nan")
        rows.append({
            "nominal": float(nominal),
            "empirical": emp,
            "coverage_error": emp - float(nominal) if n else float("nan"),
            "n": n,
            "z": z,
        })
    return pd.DataFrame(rows)


def brier_by_decile(
    p: np.ndarray, outcome: np.ndarray
) -> pd.DataFrame:
    """10-decile reliability table for binary forecasts.

    Args:
        p: predicted probabilities in [0, 1], shape (N,).
        outcome: realised binary outcomes ∈ {0, 1}, shape (N,).

    Returns frame with columns
    ``[bin_lower, bin_upper, n, mean_p, empirical_hit_rate, brier]``.
    """
    p = np.asarray(p, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    rows: list[dict[str, Any]] = []
    for i in range(10):
        lo = float(DECILE_BIN_EDGES[i])
        hi = float(DECILE_BIN_EDGES[i + 1])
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
        rows.append({
            "bin_lower": round(lo, 4),
            "bin_upper": round(hi, 4),
            "n": n,
            "mean_p": mean_p,
            "empirical_hit_rate": empirical,
            "brier": brier,
        })
    return pd.DataFrame(rows)


def brier_decile_rms(decile_df: pd.DataFrame) -> float:
    """RMS deviation between decile midpoint and empirical hit rate.

    Smaller is better. Computed on populated bins only.
    """
    sub = decile_df.dropna(subset=["mean_p", "empirical_hit_rate"])
    if sub.empty:
        return float("nan")
    diff = sub["mean_p"].to_numpy() - sub["empirical_hit_rate"].to_numpy()
    return float(np.sqrt(np.mean(diff ** 2)))


def decile_0_to_0_1_diagnostic(
    p: np.ndarray, outcome: np.ndarray,
) -> dict[str, Any]:
    """Cold-bias-under-heat diagnostic per kb4_audit/diagnostic_decile_0to0.1.

    Reports population, mean predicted probability, empirical hit rate, and
    delta (empirical − predicted) for the 0.0-0.1 bucket. v1's signature
    failure (commit 7f64a35) is empirical >> predicted in this bucket: the
    model says ~5% chance of a heat breach but reality is ~15-20%.
    """
    p = np.asarray(p, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    lo, hi = DIAGNOSTIC_LOW_DECILE
    mask = (p >= lo) & (p < hi)
    n = int(mask.sum())
    if n == 0:
        return {
            "bin": [lo, hi],
            "n": 0,
            "mean_p": None,
            "empirical_hit_rate": None,
            "delta_empirical_minus_predicted": None,
        }
    mean_p = float(p[mask].mean())
    empirical = float(outcome[mask].mean())
    return {
        "bin": [lo, hi],
        "n": n,
        "mean_p": mean_p,
        "empirical_hit_rate": empirical,
        "delta_empirical_minus_predicted": empirical - mean_p,
    }


# ---------------------------------------------------------------------------
# Predict — uses the SHARED runtime predictor.
# ---------------------------------------------------------------------------


def _load_emos_v2_artifact(path: Path) -> "Any":
    """Read an EMOSParamsV2 JSON. v1 and v1.5 both write this schema."""
    from kalshibot4.shared.models import EMOSParamsV2  # local import
    raw = json.loads(Path(path).read_text())
    # Only keep fields the dataclass accepts.
    fields = set(EMOSParamsV2.__dataclass_fields__.keys())
    kept = {k: v for k, v in raw.items() if k in fields}
    return EMOSParamsV2(**kept)


def _load_artifact_set(
    root: Path, stations: Iterable[str], targets: Iterable[str],
) -> dict[tuple[str, str], Any]:
    """Discover ``{root}/<station>/<target>.json`` artifacts.

    Falls back to flat ``{root}/<station>_<target>.json`` (the v1.5 layout
    written by ``fit_emos_v1_5.write_artifacts``).
    """
    out: dict[tuple[str, str], Any] = {}
    for station in stations:
        for target in targets:
            candidates = [
                root / station / f"{target}.json",
                root / f"{station}_{target}.json",
            ]
            for c in candidates:
                if c.exists():
                    out[(station, target)] = _load_emos_v2_artifact(c)
                    break
    return out


def predict_test_window(
    test_df: pd.DataFrame,
    artifacts: dict[tuple[str, str], Any],
    *,
    log: logging.Logger | None = None,
) -> pd.DataFrame:
    """Apply each (station, target) artifact to its rows in ``test_df``.

    Uses :func:`kalshibot4.shared.calibration.v2.seasonal.predict_seasonal`
    — the SHARED runtime predictor. Both v1 and v1.5 artifacts are
    EMOSParamsV2 with the seasonal feature_spec, so this code path is
    identical for both variants.

    Returns the input frame plus columns ``mu_cal``, ``sigma_cal`` and
    ``doy``. Rows whose (station, target) lacks an artifact are dropped
    with a warning.
    """
    log = log or logging.getLogger("emos_v1_5_walkforward")
    from kalshibot4.shared.calibration.v2.seasonal import predict_seasonal

    if test_df.empty:
        return test_df.assign(mu_cal=[], sigma_cal=[], doy=[])

    out = test_df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["doy"] = out["date"].dt.dayofyear.astype(int)

    mu_cal = np.full(len(out), np.nan)
    sigma_cal = np.full(len(out), np.nan)
    missing: set[tuple[str, str]] = set()

    for (station, target), grp in out.groupby(
        ["station", "target"], dropna=False, sort=False
    ):
        params = artifacts.get((station, target))
        if params is None:
            missing.add((station, target))
            continue
        idx = grp.index.to_numpy()
        for i in idx:
            mu_i, sig_i = predict_seasonal(
                ensemble_mean=float(out.at[i, "ensemble_mean"]),
                ensemble_std=float(out.at[i, "ensemble_std"]),
                doy=int(out.at[i, "doy"]),
                params=params,
            )
            mu_cal[out.index.get_loc(i)] = mu_i
            sigma_cal[out.index.get_loc(i)] = sig_i

    if missing:
        log.warning(
            "predict_test_window: %d (station,target) pairs lacked an "
            "artifact: %s", len(missing), sorted(missing),
        )

    out["mu_cal"] = mu_cal
    out["sigma_cal"] = sigma_cal
    out = out.dropna(subset=["mu_cal", "sigma_cal"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Per-fold metrics aggregation
# ---------------------------------------------------------------------------


def _lead_bucket(lead_days: int) -> str:
    for label, lo, hi in LEAD_BUCKETS:
        if lo <= lead_days <= hi:
            return label
    return "other"


def compute_fold_metrics(
    pred_df: pd.DataFrame,
    *,
    fold: Fold,
    variant: str,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Compute the §4-style forecast-skill panel for one fold-variant.

    Args:
        pred_df: output of :func:`predict_test_window` (must carry
            ``mu_cal``, ``sigma_cal``, ``obs``, ``date``, ``station``,
            ``target``; optional ``lead_days``).
        fold: Fold metadata (for provenance in the JSON).
        variant: "v1" | "v1_5" — used to tag the output.

    Returns a dict suitable for ``json.dumps``.
    """
    log = log or logging.getLogger("emos_v1_5_walkforward")
    if pred_df.empty:
        return {
            "fold_id": fold.id,
            "variant": variant,
            "n": 0,
            "warning": "empty prediction frame",
        }

    mu = pred_df["mu_cal"].to_numpy(dtype=float)
    sigma = np.maximum(pred_df["sigma_cal"].to_numpy(dtype=float), EPSILON)
    obs = pred_df["obs"].to_numpy(dtype=float)

    # ---------- CRPS ----------
    crps_arr = crps_gaussian(mu, sigma, obs)
    pred_df = pred_df.copy()
    pred_df["crps"] = crps_arr

    # Lead-time bucket (default "d1" if no lead column).
    if "lead_days" in pred_df.columns:
        pred_df["lead_bucket"] = pred_df["lead_days"].astype(int).map(_lead_bucket)
    else:
        pred_df["lead_bucket"] = "d1"

    crps_per_station_lead_day = (
        pred_df.groupby(["station", "lead_bucket", "date"], dropna=False)
        .agg(n=("crps", "size"), mean_crps=("crps", "mean"))
        .reset_index()
    )

    # ---------- Brier-by-decile (binary outcome: heat over threshold) ----------
    # We use the dominant heat threshold per row's target — for "max" use
    # the regime threshold (default 90°F, configurable via env), for "min"
    # use 75°F. This emulates the trade-filter's breach-probability surface.
    threshold_max = 90.0
    threshold_min = 75.0

    is_max = pred_df["target"].astype(str).to_numpy() == "max"
    thresholds = np.where(is_max, threshold_max, threshold_min)
    p_breach = 1.0 - norm.cdf(thresholds, loc=mu, scale=sigma)
    outcome_breach = (obs >= thresholds).astype(float)
    decile_df = brier_by_decile(p_breach, outcome_breach)
    decile_rms = brier_decile_rms(decile_df)
    diag_low = decile_0_to_0_1_diagnostic(p_breach, outcome_breach)

    # ---------- Coverage ----------
    cov = coverage_table(mu, sigma, obs)

    # ---------- Per-pair CRPS ----------
    crps_per_pair = (
        pred_df.groupby(["station", "target"], dropna=False)
        .agg(n=("crps", "size"), mean_crps=("crps", "mean"))
        .reset_index()
    )

    out: dict[str, Any] = {
        "fold_id": fold.id,
        "fold_regime": fold.regime_label,
        "variant": variant,
        "train_start": fold.train_start,
        "train_end": fold.train_end,
        "test_start": fold.test_start,
        "test_end": fold.test_end,
        "n": int(len(pred_df)),
        "crps_mean": float(np.mean(crps_arr)),
        "crps_per_pair": crps_per_pair.to_dict(orient="records"),
        "crps_per_station_lead_day_summary": {
            "n_groups": int(len(crps_per_station_lead_day)),
            "mean_of_group_means": float(
                crps_per_station_lead_day["mean_crps"].mean()
            ) if len(crps_per_station_lead_day) else float("nan"),
        },
        "brier_by_decile": decile_df.to_dict(orient="records"),
        "brier_by_decile_rms": decile_rms,
        "decile_0_to_0_1": diag_low,
        "coverage": cov.to_dict(orient="records"),
        "thresholds": {"max_F": threshold_max, "min_F": threshold_min},
    }
    return out


def _flatten_summary_row(metrics: dict[str, Any]) -> dict[str, Any]:
    """One row per (fold, variant) for the aggregate summary.csv."""
    cov = {row["nominal"]: row for row in metrics.get("coverage", [])}
    diag = metrics.get("decile_0_to_0_1") or {}
    return {
        "fold_id": metrics.get("fold_id"),
        "fold_regime": metrics.get("fold_regime"),
        "variant": metrics.get("variant"),
        "n": metrics.get("n", 0),
        "crps_mean": metrics.get("crps_mean"),
        "brier_decile_rms": metrics.get("brier_by_decile_rms"),
        "decile_0_to_0_1_n": diag.get("n"),
        "decile_0_to_0_1_mean_p": diag.get("mean_p"),
        "decile_0_to_0_1_empirical": diag.get("empirical_hit_rate"),
        "decile_0_to_0_1_delta": diag.get("delta_empirical_minus_predicted"),
        "coverage_50_empirical": cov.get(0.50, {}).get("empirical"),
        "coverage_50_error": cov.get(0.50, {}).get("coverage_error"),
        "coverage_80_empirical": cov.get(0.80, {}).get("empirical"),
        "coverage_80_error": cov.get(0.80, {}).get("coverage_error"),
        "coverage_95_empirical": cov.get(0.95, {}).get("empirical"),
        "coverage_95_error": cov.get(0.95, {}).get("coverage_error"),
    }


# ---------------------------------------------------------------------------
# Test-window data loader (parquet OR consolidated.parquet OR S3)
# ---------------------------------------------------------------------------


def load_test_window(
    fold: Fold,
    *,
    local_data_root: Path | None,
    log: logging.Logger | None = None,
) -> pd.DataFrame:
    """Load (station, target, date, ensemble_mean, ensemble_std, obs).

    Resolution order:
      1. ``{local_data_root}/consolidated.parquet`` (preferred) filtered
         to the test window — used by the smoke / end-to-end tests AND
         by humans who pre-built a parquet from the S3 ingestion.
      2. ``{local_data_root}/<fold.id>/test.parquet`` — per-fold files
         if a caller pre-split the data.
      3. S3 via ``fit_emos_v1_5.load_s3_5yr_ingestion`` filtered to
         the test window.
    """
    log = log or logging.getLogger("emos_v1_5_walkforward")
    cols = ["station", "target", "date", "ensemble_mean", "ensemble_std", "obs"]

    if local_data_root is not None:
        local_data_root = Path(local_data_root)
        cand_consolidated = local_data_root / "consolidated.parquet"
        cand_per_fold = local_data_root / fold.id / "test.parquet"
        for cand in (cand_per_fold, cand_consolidated):
            if cand.exists():
                df = pd.read_parquet(cand)
                missing = [c for c in cols if c not in df.columns]
                if missing:
                    raise ValueError(
                        f"{cand} missing columns: {missing}"
                    )
                df = df[cols].copy()
                df["date"] = pd.to_datetime(df["date"])
                mask = (
                    (df["date"] >= pd.Timestamp(fold.test_start))
                    & (df["date"] <= pd.Timestamp(fold.test_end))
                )
                out = df.loc[mask].reset_index(drop=True)
                log.info(
                    "load_test_window[%s] from %s rows=%d",
                    fold.id, cand, len(out),
                )
                return out

    # S3 fallback — only attempted if local data was not given.
    log.info(
        "load_test_window[%s] falling back to S3 (%s)",
        fold.id, fold.expected_data_source,
    )
    from scripts.backtest.v1_5.fit_emos_v1_5 import (  # type: ignore
        DEFAULT_S3_BUCKET,
        DEFAULT_S3_PREFIX,
        STATIONS,
        load_s3_5yr_ingestion,
    )
    # Parse s3://bucket/prefix back out — fall back to defaults if parsing
    # fails (the stage-4 fitter has its own knobs for this).
    src = fold.expected_data_source.removeprefix("s3://").rstrip("/")
    parts = src.split("/", 1)
    bucket = parts[0] if parts and parts[0] else DEFAULT_S3_BUCKET
    prefix = parts[1] if len(parts) == 2 else DEFAULT_S3_PREFIX
    df = load_s3_5yr_ingestion(
        bucket=bucket,
        prefix=prefix,
        stations=STATIONS,
        start=fold.test_start,
        end=fold.test_end,
        logger=log,
    )
    return df


# ---------------------------------------------------------------------------
# Fit invocation (subprocess into the v1.5 fitter — never touch its source)
# ---------------------------------------------------------------------------


def fit_v1_5_for_fold(
    fold: Fold,
    *,
    output_root: Path,
    local_data_root: Path | None,
    log: logging.Logger | None = None,
) -> Path:
    """Invoke ``scripts.backtest.v1_5.fit_emos_v1_5`` for this fold.

    Writes artifacts under ``{output_root}/<fold.id>/v1_5/``. Returns the
    artifact directory.

    Source mode resolution:
      * local: prefer ``{local_data_root}/consolidated.parquet``
        (--source-mode=local_consolidated).
      * else: --source-mode=s3_5yr_ingestion against the fold's
        ``expected_data_source``.
    """
    log = log or logging.getLogger("emos_v1_5_walkforward")
    fold_dir = output_root / fold.id / "v1_5"
    fold_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "scripts.backtest.v1_5.fit_emos_v1_5",
        "--start", fold.train_start,
        "--end", fold.train_end,
        "--output-dir", str(fold_dir),
        "--fitted-date", fold.train_end,
    ]
    if local_data_root is not None:
        cand = Path(local_data_root) / "consolidated.parquet"
        if cand.exists():
            cmd += ["--source-mode", "local_consolidated", "--local-path", str(cand)]
        else:
            cmd += ["--source-mode", "s3_5yr_ingestion"]
    else:
        cmd += ["--source-mode", "s3_5yr_ingestion"]

    log.info("fit_v1_5[%s] running: %s", fold.id, " ".join(cmd))
    rc = subprocess.run(cmd, cwd=str(REPO_ROOT)).returncode
    if rc != 0:
        raise RuntimeError(
            f"fit_emos_v1_5 returned rc={rc} for fold {fold.id}; "
            "see fit.log under the fold output dir."
        )
    return fold_dir


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    folds_path: Path
    output_dir: Path
    v1_models_root: Path
    v1_5_models_root: Path
    local_data_root: Path | None
    skip_fit: bool
    skip_v1: bool
    skip_v1_5: bool
    only_fold: str | None


def run(config: RunConfig) -> dict[str, Any]:
    log_path = config.output_dir / "run.log"
    log = _make_logger(log_path)
    log.info("walkforward: start; config=%s", asdict(config))

    folds = load_folds(config.folds_path)
    if config.only_fold is not None:
        folds = [f for f in folds if f.id == config.only_fold]
        if not folds:
            raise ValueError(f"--only-fold {config.only_fold!r} not in spec")
    log.info("walkforward: %d folds", len(folds))

    from scripts.backtest.v1_5.fit_emos_v1_5 import STATIONS, TARGETS  # type: ignore

    all_summary_rows: list[dict[str, Any]] = []

    # Load v1 artifact set ONCE — v1 weights are static across folds (we
    # do not refit v1; per the constraint we only READ its output).
    v1_artifacts: dict[tuple[str, str], Any] = {}
    if not config.skip_v1:
        v1_artifacts = _load_artifact_set(
            config.v1_models_root, STATIONS, TARGETS,
        )
        log.info(
            "walkforward: loaded v1 artifacts: %d/%d pairs from %s",
            len(v1_artifacts), len(STATIONS) * len(TARGETS),
            config.v1_models_root,
        )

    for fold in folds:
        fold_out = config.output_dir / fold.id
        fold_out.mkdir(parents=True, exist_ok=True)

        # ---------- Test data ----------
        try:
            test_df = load_test_window(
                fold,
                local_data_root=config.local_data_root,
                log=log,
            )
        except Exception as exc:  # noqa: BLE001
            log.error("fold %s: failed to load test window: %s", fold.id, exc)
            continue
        if test_df.empty:
            log.warning(
                "fold %s: empty test window — skipping (data not yet ingested?)",
                fold.id,
            )
            (fold_out / "EMPTY.json").write_text(
                json.dumps({
                    "fold_id": fold.id,
                    "warning": "empty test window",
                    "test_start": fold.test_start,
                    "test_end": fold.test_end,
                }, indent=2) + "\n"
            )
            continue

        # ---------- v1.5 ----------
        if not config.skip_v1_5:
            if config.skip_fit:
                v1_5_root = config.v1_5_models_root
                log.info(
                    "fold %s: --skip-fit; using v1.5 artifacts at %s",
                    fold.id, v1_5_root,
                )
            else:
                v1_5_root = fit_v1_5_for_fold(
                    fold,
                    output_root=config.output_dir,
                    local_data_root=config.local_data_root,
                    log=log,
                )
            v1_5_artifacts = _load_artifact_set(
                v1_5_root, STATIONS, TARGETS,
            )
            log.info(
                "fold %s: loaded v1.5 artifacts: %d/%d",
                fold.id, len(v1_5_artifacts), len(STATIONS) * len(TARGETS),
            )
            pred_v1_5 = predict_test_window(test_df, v1_5_artifacts, log=log)
            metrics_v1_5 = compute_fold_metrics(
                pred_v1_5, fold=fold, variant="v1_5", log=log,
            )
            (fold_out / "v1_5").mkdir(parents=True, exist_ok=True)
            (fold_out / "v1_5" / "metrics.json").write_text(
                json.dumps(metrics_v1_5, indent=2, default=str) + "\n"
            )
            all_summary_rows.append(_flatten_summary_row(metrics_v1_5))

        # ---------- v1 (read-only artifacts) ----------
        if not config.skip_v1:
            pred_v1 = predict_test_window(test_df, v1_artifacts, log=log)
            metrics_v1 = compute_fold_metrics(
                pred_v1, fold=fold, variant="v1", log=log,
            )
            (fold_out / "v1").mkdir(parents=True, exist_ok=True)
            (fold_out / "v1" / "metrics.json").write_text(
                json.dumps(metrics_v1, indent=2, default=str) + "\n"
            )
            all_summary_rows.append(_flatten_summary_row(metrics_v1))

    # ---------- Summary ----------
    summary_path = config.output_dir / "summary.csv"
    if all_summary_rows:
        pd.DataFrame(all_summary_rows).to_csv(summary_path, index=False)
        log.info("walkforward: wrote summary %s", summary_path)
    else:
        log.warning("walkforward: no summary rows produced")

    return {
        "n_folds": len(folds),
        "n_summary_rows": len(all_summary_rows),
        "summary_csv": str(summary_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_walkforward",
        description=(
            "Run the EMOS v1 vs v1.5 walk-forward forecast-skill harness."
        ),
    )
    p.add_argument(
        "--folds",
        default=str(Path(__file__).parent / "folds.yaml"),
        type=Path,
        help="path to folds.yaml",
    )
    p.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "models/emos_v1_5/walkforward_results"),
        type=Path,
        help="root directory for per-fold metrics + summary.csv",
    )
    p.add_argument(
        "--v1-models-root",
        default=str(REPO_ROOT / "data/emos_params_v2"),
        type=Path,
        help="root for v1 EMOSParamsV2 artifacts (READ-ONLY)",
    )
    p.add_argument(
        "--v1-5-models-root",
        default=str(REPO_ROOT / "models/emos_v1_5"),
        type=Path,
        help="root for v1.5 artifacts (used when --skip-fit)",
    )
    p.add_argument(
        "--local-data-root",
        default=None,
        type=Path,
        help=(
            "directory containing consolidated.parquet (or per-fold "
            "<fold_id>/test.parquet). If omitted the runner falls back "
            "to S3 via fit_emos_v1_5.load_s3_5yr_ingestion."
        ),
    )
    p.add_argument(
        "--skip-fit", action="store_true",
        help="do not refit v1.5 per fold; reuse --v1-5-models-root for all",
    )
    p.add_argument(
        "--skip-v1", action="store_true",
        help="skip the v1 baseline pass (e.g. for v1.5-only smoke runs)",
    )
    p.add_argument(
        "--skip-v1-5", action="store_true",
        help="skip the v1.5 pass (e.g. to refresh v1 metrics only)",
    )
    p.add_argument(
        "--only-fold", default=None,
        help="run a single fold by id (smoke / debug)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = RunConfig(
        folds_path=Path(args.folds),
        output_dir=Path(args.output_dir).resolve(),
        v1_models_root=Path(args.v1_models_root).resolve(),
        v1_5_models_root=Path(args.v1_5_models_root).resolve(),
        local_data_root=(
            Path(args.local_data_root).resolve()
            if args.local_data_root is not None else None
        ),
        skip_fit=bool(args.skip_fit),
        skip_v1=bool(args.skip_v1),
        skip_v1_5=bool(args.skip_v1_5),
        only_fold=args.only_fold,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    summary = run(config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
