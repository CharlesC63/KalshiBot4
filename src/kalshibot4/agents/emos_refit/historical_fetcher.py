"""Pull the last N days of (ensemble_mean, ensemble_std, observation) triplets
from S3 into numpy arrays that `fit()` / `fit_seasonal()` can consume directly.

Agent 1 writes TrainingSamples at ingestion time and updates them
post-close once the NWS CLI report is in; Agent 3 reads the window here.

Track A d1-filter: `training_archive.archive_cycle` now writes only
``valid_date == tomorrow_utc()`` rows (a d1 lead), so every sample returned
here represents a ~24h-lead forecast — matching the ``_refit_live_fast.py``
training methodology and the live-bot's decision-gate lead.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np

from kalshibot4.shared.s3.client import S3Client


def _date_to_doy(iso: str) -> int:
    """ISO date string → day-of-year (1..366)."""
    return date.fromisoformat(iso).timetuple().tm_yday


def fetch_training_arrays(
    s3: S3Client,
    station: str,
    target: str,
    window_days: int = 30,
    now: datetime | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(means, stds, obs)` for the last `window_days` days.

    Samples without an observation are filtered out by `list_training_samples`.
    If nothing is found, returns three empty arrays so `fit()` hits the
    MIN_TRAINING_SAMPLES short-circuit.

    Args:
        s3: typed S3 client.
        station: ICAO station code (e.g. "KNYC").
        target: "max" or "min".
        window_days: training window in days (default 30, matches KB3).
        now: override for `datetime.now(UTC)` — used in tests.
    """
    reference = now or datetime.now(UTC)
    until_date = reference.date().isoformat()
    since_date = (reference.date() - timedelta(days=window_days - 1)).isoformat()

    samples = s3.list_training_samples(station, target, since_date, until_date)
    if not samples:
        empty = np.array([], dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    means = np.array([s.ensemble_mean for s in samples], dtype=np.float64)
    stds = np.array([s.ensemble_std for s in samples], dtype=np.float64)
    obs = np.array(
        [float(s.observation if s.observation is not None else 0.0) for s in samples],
        dtype=np.float64,
    )
    return means, stds, obs


def fetch_training_arrays_v2(
    s3: S3Client,
    station: str,
    target: str,
    window_days: int = 30,
    now: datetime | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(means, stds, doy, obs)` for the last `window_days` days.

    Same as :func:`fetch_training_arrays` but additionally returns the
    day-of-year array that seasonal NGR needs. Keeps the v1 helper intact
    so existing call sites (and tests) don't change.
    """
    reference = now or datetime.now(UTC)
    until_date = reference.date().isoformat()
    since_date = (reference.date() - timedelta(days=window_days - 1)).isoformat()

    samples = s3.list_training_samples(station, target, since_date, until_date)
    if not samples:
        empty = np.array([], dtype=np.float64)
        return empty, empty.copy(), empty.copy(), empty.copy()

    means = np.array([s.ensemble_mean for s in samples], dtype=np.float64)
    stds = np.array([s.ensemble_std for s in samples], dtype=np.float64)
    doy = np.array([_date_to_doy(s.valid_date) for s in samples], dtype=np.float64)
    obs = np.array(
        [float(s.observation if s.observation is not None else 0.0) for s in samples],
        dtype=np.float64,
    )
    return means, stds, doy, obs
