"""Phase E.5 — populator job for the tail-cal caches.

Daily cron on the ingestion EC2 (``/etc/cron.d/kb4-tail-cal-refresh``)
runs this and:

1. Refreshes the classical residual-stats JSON
   (``settings.TAIL_CAL_RESIDUAL_STATS_PATH``) — k_st, n, computed_utc per
   ``<STATION>/<target>`` key.
2. (Phase E.5 follow-up) Fits :class:`IsotonicTailModel` per
   (station, target) on the same window, pickles via joblib, and uploads
   to ``s3://<bucket>/coefs/isotonic_tail/<station>/<target>/latest.pkl``.

Both steps degrade gracefully: if the training-sample window is too short
the populator logs and skips that station/target instead of writing a
half-cooked artifact. No state is shared across (station, target) pairs.

Usage::

    python -m scripts.populate_tail_cal_residual_stats \\
        --window-days 30 --station KNYC KSEA --target tmax tmin

Default behaviour is to discover the universe from
``data/static/stations.json`` and run all (station, target) pairs.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from loguru import logger
from scipy.stats import norm

from kalshibot4.shared.calibration.isotonic_tail import (
    fit_isotonic_tail,
    model_to_bytes,
)
from kalshibot4.shared.calibration.isotonic_tail import (
    s3_key as isotonic_s3_key,
)
from kalshibot4.shared.config import settings
from kalshibot4.shared.s3.client import S3Client

DEFAULT_WINDOW_DAYS = 30
DEFAULT_STATIONS = ("KNYC", "KSEA", "KORD", "KDEN", "KMIA", "KAUS")
DEFAULT_TARGETS = ("max", "min")  # KB4 TrainingSample target schema


def _load_residuals(
    s3: S3Client, station: str, target: str, window_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pull the last ``window_days`` of forecast/observed residual pairs.

    Reads :class:`TrainingSample` records via
    :meth:`S3Client.list_training_samples` and converts each into a pair
    of standardized residuals. ``z_pred`` is the predicted z (always 0
    in the EMOS world — the forecast IS the prediction). ``z_obs`` is
    ``(obs - μ) / σ`` and is what we use to detect under-dispersion.

    Returning two arrays of identical content for ``z_pred`` and
    ``z_obs`` is intentional: the isotonic estimator below maps |z_pred|
    → |z_obs|, and at fit time we present each sample as a forecast at
    its own observed magnitude. Calibrated forecasts will land on
    ``y = x``; under-dispersed ones produce ``y > x`` in the tail.
    """
    today = datetime.now(UTC).date()
    since = (today - timedelta(days=window_days)).isoformat()
    until = today.isoformat()
    samples = s3.list_training_samples(station, target, since, until)

    z_obs: list[float] = []
    for sample in samples:
        sigma = float(sample.ensemble_std)
        if sigma <= 0 or sample.observation is None:
            continue
        z_obs.append((float(sample.observation) - float(sample.ensemble_mean)) / sigma)
    z_obs_arr = np.asarray(z_obs)
    if z_obs_arr.size == 0:
        return z_obs_arr, z_obs_arr

    # Quantile-match observed |z| against the unit-Gaussian ranks. Sort
    # observed and pair with ``norm.ppf`` at the same plotting position;
    # an isotonic fit on these pairs is equivalent to a smoothed QQ plot
    # mapping forecast |z| → expected observed |z|.
    abs_obs_sorted = np.sort(np.abs(z_obs_arr))
    n = abs_obs_sorted.size
    pp = (np.arange(1, n + 1) - 0.5) / n  # plotting position
    # Half-normal quantile = norm.ppf((1+p)/2). This is the |z| value a
    # unit Gaussian would put at this rank — our forecast prediction.
    z_pred_sorted = norm.ppf(0.5 + pp / 2)
    return z_pred_sorted, abs_obs_sorted


def _classical_k_st(z_obs: np.ndarray) -> float:
    """Compute the classical scalar k_st = std(z_obs) (≥ 1).

    Under perfect calibration, z_obs ~ N(0, 1) and std(z_obs) = 1. Any
    excess directly measures EMOS under-dispersion: a value of 1.4 says
    the realized residuals are 40 % wider than the forecast σ predicts.
    """
    if z_obs.size <= 1:
        return 1.0
    return max(1.0, float(np.std(z_obs)))


def populate_one(
    s3: S3Client,
    station: str,
    target: str,
    window_days: int,
    *,
    fit_isotonic: bool,
) -> dict:
    """Populate caches for a single (station, target). Returns audit dict."""
    z_pred, z_obs = _load_residuals(s3, station, target, window_days)
    n = int(z_pred.size)
    fit_utc = datetime.now(UTC).isoformat()
    out: dict = {
        "station": station, "target": target, "n": n,
        "computed_utc": fit_utc, "k_st": 1.0, "isotonic_uploaded": False,
    }
    if n == 0:
        logger.warning("populate: no samples for {}/{}; skipping", station, target)
        return out
    # Need raw z (not sorted absolute) for the std-based scalar; recompute
    # cheaply from the sorted |z_obs| since std is invariant to sign.
    out["k_st"] = _classical_k_st(np.concatenate([z_obs, -z_obs]))
    if not fit_isotonic:
        return out
    model = fit_isotonic_tail(z_pred, z_obs, fit_utc=fit_utc)
    if model is None:
        logger.warning("populate: isotonic fit refused for {}/{}", station, target)
        return out
    blob = model_to_bytes(model)
    key = isotonic_s3_key(station, target)
    try:
        s3._put_bytes(key, blob, "application/octet-stream")
    except Exception as exc:
        logger.error("populate: S3 upload failed for {}/{}: {}", station, target, exc)
        return out
    out["isotonic_uploaded"] = True
    out["isotonic_training_n"] = model.training_n
    out["isotonic_rmse"] = model.rmse
    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="populate_tail_cal_residual_stats")
    ap.add_argument("--window-days", type=int, default=DEFAULT_WINDOW_DAYS)
    ap.add_argument("--station", nargs="+", default=list(DEFAULT_STATIONS))
    ap.add_argument("--target", nargs="+", default=list(DEFAULT_TARGETS))
    ap.add_argument(
        "--no-isotonic", action="store_true",
        help="Skip the isotonic fit + upload (classical scalar only).",
    )
    ap.add_argument(
        "--out-path", default=settings.TAIL_CAL_RESIDUAL_STATS_PATH,
        help="Destination JSON for the classical residual-stats cache.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    s3 = S3Client.from_settings()
    classical_payload: dict[str, dict] = {}
    audit: list[dict] = []
    for station in args.station:
        for target in args.target:
            row = populate_one(
                s3, station, target, args.window_days,
                fit_isotonic=not args.no_isotonic,
            )
            audit.append(row)
            classical_payload[f"{station.upper()}/{target.lower()}"] = {
                "k_st": row["k_st"], "n": row["n"], "computed_utc": row["computed_utc"],
            }

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(classical_payload, indent=2))
    logger.info("populate: wrote classical cache to {}", out_path)
    logger.info(
        "populate: audit summary — {} pairs ({} isotonic uploads)",
        len(audit),
        sum(1 for a in audit if a["isotonic_uploaded"]),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
