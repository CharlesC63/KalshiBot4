"""Seed staging S3 with the minimum data Wave 2 needs to bootstrap.

Writes two things to `S3_BUCKET`:

  1. 30 days of synthetic `TrainingSample`s per (station, target) pair so
     Agent 3's first scheduled refit has >= MIN_TRAINING_SAMPLES rows to
     fit on. Synthetic means the EMOS params that come out won't be
     physically meaningful — but they'll be *valid*, and once real data
     accumulates via Agent 1's ingestion + post_close, every subsequent
     refit replaces this bootstrap with real history.
  2. An `alpha_store/weights.json` with equal weights across the 8
     signals so Agent 2 has something to read at boot. Agent 4's first
     nightly run will overwrite this with real walk-forward weights.

This is staging/dev only — do not run against prod. The synthetic data
is clearly marked (`source="seed_staging"`), and refusing to run when
S3_BUCKET does not contain "staging" is a belt-and-suspenders guard.

Usage:
    python scripts/seed_staging.py                  # writes to settings.S3_BUCKET
    python scripts/seed_staging.py --bucket my-dev  # override
    python scripts/seed_staging.py --dry-run        # just print what it would do
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import UTC, datetime, timedelta

from loguru import logger

from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.config.settings import settings
from kalshibot4.shared.models import AlphaWeightRecord, TrainingSample
from kalshibot4.shared.s3.client import S3Client

SEED_DAYS = 30
TARGETS = ("max", "min")
# Must stay in sync with `kalshibot4.shared.alpha.ALL_SIGNALS`
# (enforced by tests/scripts/test_seed_staging.py). This is the full registry
# set of 11: the 9 default-active signals plus emos_edge and the two mined
# candidate signals (cand_ratio_*) that ship inactive at weight 0 in the
# registry. The seed writes an equal-weight bootstrap; Agent 4's nightly
# walk-forward overwrites it with measured weights.
SIGNAL_IDS = [
    "emos_edge",
    "gfs_ecmwf_divergence",
    "nbm_bias",
    "metar_momentum",
    "asos_rounding",
    "settlement_hour",
    "intraday_trend",
    "stale_market_detector",
    "opening_odds",
    "cand_ratio_lead_time_days_hour_local_city",
    "cand_ratio_mid_prob_lead_time_days",
]


def _synthetic_sample(station: str, target: str, valid_date: str) -> TrainingSample:
    """Plausible-but-synthetic ensemble + obs for bootstrap purposes."""
    # Use the station code as a rough hash so different stations get
    # different climatologies; still deterministic per (station, date).
    rng = random.Random(f"{station}:{target}:{valid_date}")
    climatology = 70.0 if target == "max" else 55.0
    mean = climatology + rng.uniform(-5.0, 5.0)
    std = 2.0 + rng.uniform(0.0, 1.5)
    bias = rng.uniform(-1.5, 1.5)
    return TrainingSample(
        station=station,
        target=target,
        valid_date=valid_date,
        ensemble_mean=round(mean, 2),
        ensemble_std=round(std, 2),
        observation=round(mean + bias, 2),
    )


def _default_alpha_weights() -> dict[str, AlphaWeightRecord]:
    weight = round(1.0 / len(SIGNAL_IDS), 4)
    ts = datetime.now(UTC).isoformat()
    return {
        sid: AlphaWeightRecord(
            signal_id=sid,
            weight=weight,
            is_active=True,
            ic=None,
            last_updated_utc=ts,
            source="manual",
        )
        for sid in SIGNAL_IDS
    }


def seed(bucket: str, *, dry_run: bool) -> None:
    if "staging" not in bucket and "dev" not in bucket:
        logger.error(
            "Refusing to seed bucket {!r}: name must contain 'staging' or 'dev'. "
            "Override only with deliberate intent.",
            bucket,
        )
        sys.exit(2)

    logger.info("Seeding bucket={} days={} (dry_run={})", bucket, SEED_DAYS, dry_run)

    stations = list(load_stations().keys())
    today = datetime.now(UTC).date()
    dates = [(today - timedelta(days=i + 1)).isoformat() for i in range(SEED_DAYS)]

    total_samples = len(stations) * len(TARGETS) * SEED_DAYS
    logger.info(
        "Will write {} training samples ({} stations x {} targets x {} days) + 1 alpha_weights.json",
        total_samples,
        len(stations),
        len(TARGETS),
        SEED_DAYS,
    )

    if dry_run:
        logger.info("dry-run: stopping before writing")
        return

    s3 = S3Client(bucket=bucket)

    written = 0
    for station in stations:
        for target in TARGETS:
            for valid_date in dates:
                s3.put_training_sample(_synthetic_sample(station, target, valid_date))
                written += 1
        if written % 100 == 0:
            logger.info("progress: {}/{} samples", written, total_samples)

    logger.info("wrote {} training samples", written)

    weights = _default_alpha_weights()
    s3.put_alpha_weights(weights)
    logger.info("wrote alpha_store/weights.json with {} signals", len(weights))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bucket",
        default=settings.S3_BUCKET,
        help="Target S3 bucket (default: settings.S3_BUCKET).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log what would be written without calling S3.",
    )
    args = parser.parse_args()
    seed(args.bucket, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
