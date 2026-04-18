"""Unit tests for `decay_monitor.weight_adjuster`.

Covers all four branches:
* no-change (state=healthy, already at baseline, same IC)
* decay (scale down 50%)
* critical (zero + deactivate)
* healthy-ratchet (25% back toward baseline, capped)
"""

from __future__ import annotations

from kalshibot4.agents.decay_monitor.weight_adjuster import (
    DECAY_SCALE,
    HEALTHY_RATCHET_FRACTION,
    adjust_weight,
)
from kalshibot4.shared.models import AlphaWeightRecord


def _record(weight: float, *, ic: float | None = 0.1, is_active: bool = True) -> AlphaWeightRecord:
    return AlphaWeightRecord(
        signal_id="sig_a",
        weight=weight,
        is_active=is_active,
        ic=ic,
        last_updated_utc="2026-04-18T00:00:00+00:00",
        source="miner",
    )


def test_adjust_weight_no_change_returns_none():
    rec = _record(weight=0.25, ic=0.1)
    # Same live IC, at baseline, healthy — nothing to do.
    out = adjust_weight(
        current=rec,
        live_ic=0.1,
        state="healthy",
        miner_baseline_weight=0.25,
    )
    assert out is None


def test_adjust_weight_decayed_scales_by_half():
    rec = _record(weight=0.40, ic=0.1)
    out = adjust_weight(
        current=rec,
        live_ic=0.02,
        state="decayed",
        miner_baseline_weight=0.40,
    )
    assert out is not None
    assert out.weight == 0.40 * DECAY_SCALE
    assert out.is_active is True
    assert out.source == "decay_monitor"
    assert out.ic == 0.02
    assert out.last_updated_utc != rec.last_updated_utc


def test_adjust_weight_decayed_again_compounds():
    # After one decay, we should compound on the new (already-scaled) weight.
    rec = _record(weight=0.20, ic=0.02)
    out = adjust_weight(
        current=rec,
        live_ic=0.01,
        state="decayed",
        miner_baseline_weight=0.40,
    )
    assert out is not None
    assert out.weight == 0.20 * DECAY_SCALE


def test_adjust_weight_critical_zeroes_and_deactivates():
    rec = _record(weight=0.30, ic=0.1)
    out = adjust_weight(
        current=rec,
        live_ic=-0.5,
        state="critical",
        miner_baseline_weight=0.30,
    )
    assert out is not None
    assert out.weight == 0.0
    assert out.is_active is False
    assert out.source == "decay_monitor"
    assert out.ic == -0.5


def test_adjust_weight_healthy_ratchets_up_by_25pct_of_baseline():
    # We previously scaled 0.40 → 0.20; IC has recovered. Ratchet 25% of
    # baseline (0.10) back up → 0.30.
    rec = _record(weight=0.20, ic=0.08)
    baseline = 0.40
    out = adjust_weight(
        current=rec,
        live_ic=0.09,
        state="healthy",
        miner_baseline_weight=baseline,
    )
    assert out is not None
    assert out.weight == 0.20 + HEALTHY_RATCHET_FRACTION * baseline
    assert out.weight <= baseline
    assert out.is_active is True
    assert out.source == "decay_monitor"


def test_adjust_weight_healthy_ratchet_caps_at_baseline():
    # Already within one ratchet step of baseline — cap at baseline.
    rec = _record(weight=0.35, ic=0.09)
    baseline = 0.40
    out = adjust_weight(
        current=rec,
        live_ic=0.10,
        state="healthy",
        miner_baseline_weight=baseline,
    )
    assert out is not None
    assert out.weight == baseline


def test_adjust_weight_healthy_at_baseline_but_new_ic_still_updates():
    # Weight is already at baseline; IC changed though, so we still persist.
    rec = _record(weight=0.40, ic=0.08)
    out = adjust_weight(
        current=rec,
        live_ic=0.12,
        state="healthy",
        miner_baseline_weight=0.40,
    )
    assert out is not None
    assert out.weight == 0.40
    assert out.ic == 0.12
    assert out.source == "decay_monitor"


def test_adjust_weight_healthy_leaves_deactivated_signals_alone():
    # Critical previously zeroed it. Healthy IC later should NOT re-arm.
    rec = _record(weight=0.0, ic=0.1, is_active=False)
    out = adjust_weight(
        current=rec,
        live_ic=0.1,
        state="healthy",
        miner_baseline_weight=0.40,
    )
    # Weight unchanged (0→0), active unchanged (False), ic unchanged → None.
    assert out is None


def test_adjust_weight_healthy_without_baseline_is_noop():
    rec = _record(weight=0.20, ic=0.1)
    out = adjust_weight(
        current=rec,
        live_ic=0.1,
        state="healthy",
        miner_baseline_weight=0.0,
    )
    # Can't ratchet without a baseline; IC also unchanged → None.
    assert out is None
