"""Smoke tests for the staging seed script.

We don't test the S3 writes (the script uses the same `S3Client` that's
already covered by client tests). Instead, guard the things that are
easy to break and silent-in-prod: signal-id list drift, synthetic
sample schema, and the safety bucket check.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# scripts/ is not a package; add the repo root so the seed module imports.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kalshibot4.shared.alpha import ALL_SIGNALS  # noqa: E402
from scripts import seed_staging  # noqa: E402


def test_seed_signal_ids_match_registry() -> None:
    """If a signal is added to `ALL_SIGNALS`, the seed script must know
    about it — otherwise staging agents start with a stale weight set."""
    registry_ids = {s.signal_id for s in ALL_SIGNALS}
    seed_ids = set(seed_staging.SIGNAL_IDS)
    assert seed_ids == registry_ids, (
        f"seed script signal list diverged from the registry: "
        f"missing={registry_ids - seed_ids}, extra={seed_ids - registry_ids}"
    )


def test_default_alpha_weights_sum_to_one() -> None:
    weights = seed_staging._default_alpha_weights()
    assert len(weights) == 11
    total = sum(w.weight for w in weights.values())
    assert total == pytest.approx(1.0, abs=1e-3)
    for rec in weights.values():
        assert rec.is_active is True
        assert rec.source == "manual"


def test_synthetic_sample_is_deterministic() -> None:
    """Same (station, target, date) must always produce the same sample —
    otherwise re-running the seed script produces different training data
    than the first run, masking bugs on resumption."""
    a = seed_staging._synthetic_sample("KNYC", "max", "2026-03-15")
    b = seed_staging._synthetic_sample("KNYC", "max", "2026-03-15")
    assert a.ensemble_mean == b.ensemble_mean
    assert a.ensemble_std == b.ensemble_std
    assert a.observation == b.observation


def test_synthetic_sample_has_all_fields() -> None:
    s = seed_staging._synthetic_sample("KNYC", "max", "2026-03-15")
    assert s.station == "KNYC"
    assert s.target == "max"
    assert s.valid_date == "2026-03-15"
    assert s.observation is not None
    assert s.ensemble_std > 0


def test_seed_refuses_prod_bucket(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        seed_staging.seed("kb4-prod", dry_run=True)
    assert exc.value.code == 2
