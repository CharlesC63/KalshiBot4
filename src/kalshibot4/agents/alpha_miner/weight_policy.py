"""Non-destructive weight-update policy for Agent 4.

The original ``walk_forward.update_weights`` overwrote every signal in
its input ``ics`` dict unconditionally. That meant signals whose IC
came back as 0.0 (either from <10 trades or from the self-sealing
``len(set(contributions)) == 1`` branch in ``compute_signal_ic``) were
wiped to ``weight=0, is_active=False`` every single night — deleting
both factory-activated probation signals and freshly-applied Track I/J
signals.

This module implements the policy the miner *should* apply:

    PRESERVE unless we have evidence to change.

Specifically, for each candidate signal the policy classifies the IC
result as one of:

    - ``MEASURED``       — we got a real IC signal; update the record.
    - ``INSUFFICIENT``   — <10 trades OR constant contributions;
                           preserve the existing record unchanged.
    - ``MISSING``        — the signal wasn't in ``ics`` at all;
                           preserve the existing record unchanged.

Probation signals (per the plan file) cap their new weight to
``0.5 * |computed IC|`` and never get promoted off probation by the
miner. Promotion is a separate pipeline (``scripts/factory/promote_probation.py``).

Health-check-style deactivation (persistent sign flip / magnitude drop
across multiple days) is handled by ``scripts/factory/health_check.py``,
not here. The miner's only deactivation responsibility is: if a signal's
measured IC is negative AND it's not on probation, flip is_active=False
for that night — but preserve the record with the measured IC so
health_check can track consecutive bad days.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum

from loguru import logger

from kalshibot4.agents.alpha_miner.plan_loader import PlanRecord
from kalshibot4.shared.models import AlphaWeightRecord

# R4 (2026-05-04): Activation allowlist. Only signals listed here may be
# flipped to is_active=True by the alpha_miner — even when the measured
# IC is positive. This makes the operator (env var / config) the
# activation gate, not the miner. Prevents the recurrence pattern where
# a previously-disabled negative-IC signal (e.g. gfs_ecmwf_divergence,
# nbm_bias) gets re-enabled overnight after one positive-IC training
# window. To activate a new signal, append its id to ACTIVE_ALPHA_SIGNALS
# in /etc/kb4/kb4.env and bounce the miner.
#
# Default of "emos_edge,opening_odds,metar_momentum" matches the May 4,
# 2026 working baseline (snapshot s3://kalshibot4-staging/alpha_store/
# working_baseline_20260504.json, git tag working-baseline-20260504).
_DEFAULT_ACTIVE_ALPHA_SIGNALS = "emos_edge,opening_odds,metar_momentum"


def _load_active_alpha_signals() -> frozenset[str]:
    """Read the allowlist from ACTIVE_ALPHA_SIGNALS env var (comma-sep).

    Read at import time AND on each call site that uses
    ``is_signal_allowlisted`` so changes to the env var (via systemd
    EnvironmentFile reload + miner bounce) take effect on the next
    nightly run without a code change.
    """
    raw = os.getenv("ACTIVE_ALPHA_SIGNALS", _DEFAULT_ACTIVE_ALPHA_SIGNALS)
    return frozenset(s.strip() for s in raw.split(",") if s.strip())


def is_signal_allowlisted(signal_id: str) -> bool:
    """True if ``signal_id`` is in the operator-controlled allowlist."""
    return signal_id in _load_active_alpha_signals()


# If the miner's IC comes back as exactly 0.0, we treat that as
# "not measurable this window" and preserve, because our compute_signal_ic
# returns 0.0 for both <MIN_TRADES_FOR_IC and constant-contribution cases.
# A real measured IC is almost never exactly 0.0 on a continuous Spearman.
INSUFFICIENT_IC_SENTINEL = 0.0


class ICStatus(str, Enum):  # noqa: UP042 - intentional str+Enum mix; behavior must match prior pickled records
    MEASURED = "measured"
    INSUFFICIENT = "insufficient"
    MISSING = "missing"


@dataclass
class PolicyDecision:
    signal_id: str
    status: ICStatus
    old_record: AlphaWeightRecord | None
    new_record: AlphaWeightRecord
    reason: str
    probation_capped: bool = False


def classify_ic(signal_id: str, ics: dict[str, float]) -> tuple[ICStatus, float]:
    """Classify the miner's IC output for one signal."""
    if signal_id not in ics:
        return ICStatus.MISSING, 0.0
    ic = ics[signal_id]
    # Our compute_signal_ic uses exactly 0.0 as its "not enough data" sentinel
    # (see walk_forward.py lines 75-84). Any non-zero value is a real
    # Spearman measurement.
    if ic == INSUFFICIENT_IC_SENTINEL:
        return ICStatus.INSUFFICIENT, 0.0
    return ICStatus.MEASURED, ic


def decide(
    signal_id: str,
    ics: dict[str, float],
    current: dict[str, AlphaWeightRecord],
    plan: dict[str, PlanRecord],
    *,
    now_iso: str | None = None,
    denom: float | None = None,
) -> PolicyDecision:
    """Decide the new record for one signal, preserving by default.

    ``denom`` — the normalization denominator (sum of positive measured
    ICs across MEASURED signals only). If None, no normalization is
    applied and the weight will equal |IC| (useful for tests).
    """
    now_iso = now_iso or datetime.now(UTC).isoformat()
    old = current.get(signal_id)
    plan_rec = plan.get(signal_id)

    status, ic = classify_ic(signal_id, ics)

    # --- INSUFFICIENT or MISSING: preserve the existing record. ---
    if status in (ICStatus.INSUFFICIENT, ICStatus.MISSING):
        if old is not None:
            return PolicyDecision(
                signal_id=signal_id,
                status=status,
                old_record=old,
                new_record=AlphaWeightRecord(
                    signal_id=old.signal_id,
                    weight=old.weight,
                    is_active=old.is_active,
                    ic=old.ic,
                    last_updated_utc=old.last_updated_utc,
                    source=old.source,
                ),
                reason=f"{status.value}: preserved existing record",
            )
        # No existing record AND no measurement. Fall back to the plan if
        # present so probation signals still get an initial record.
        if plan_rec is not None:
            return PolicyDecision(
                signal_id=signal_id,
                status=status,
                old_record=None,
                new_record=AlphaWeightRecord(
                    signal_id=signal_id,
                    weight=plan_rec.weight,
                    is_active=plan_rec.is_active,
                    ic=plan_rec.ic,
                    last_updated_utc=now_iso,
                    source="miner_plan_hydrate",
                ),
                reason=f"{status.value}: hydrated from plan",
            )
        # Truly new signal with no data and no plan entry — emit an
        # inactive stub so callers have a record to iterate, but don't
        # activate it.
        return PolicyDecision(
            signal_id=signal_id,
            status=status,
            old_record=None,
            new_record=AlphaWeightRecord(
                signal_id=signal_id,
                weight=0.0,
                is_active=False,
                ic=0.0,
                last_updated_utc=now_iso,
                source="miner",
            ),
            reason=f"{status.value}: no existing record, no plan entry",
        )

    # --- MEASURED: compute the new record. ---
    pos = max(0.0, ic)
    if denom is not None and denom > 0:
        new_weight = pos / denom
    else:
        new_weight = pos

    # R4 (2026-05-04): allowlist gate. A measured-positive IC alone is
    # not sufficient to activate a signal — the signal must also appear
    # in ACTIVE_ALPHA_SIGNALS. This blocks the miner from re-enabling
    # signals that were intentionally deactivated by the operator (the
    # gfs_ecmwf_divergence / nbm_bias recurrence we saw on 2026-05-04).
    in_allowlist = is_signal_allowlisted(signal_id)
    is_active = ic > 0 and in_allowlist
    if ic > 0 and not in_allowlist:
        logger.info(
            "R4 allowlist: signal {} measured positive IC={:+.4f} but is "
            "not in ACTIVE_ALPHA_SIGNALS; keeping is_active=False.",
            signal_id, ic,
        )

    probation_capped = False
    if plan_rec is not None and plan_rec.probation and is_active:
        cap = 0.5 * abs(ic)
        if new_weight > cap:
            probation_capped = True
            logger.info(
                f"Signal {signal_id} on probation: capped weight from "
                f"{new_weight:.4f} to {cap:.4f}"
            )
            new_weight = cap

    return PolicyDecision(
        signal_id=signal_id,
        status=ICStatus.MEASURED,
        old_record=old,
        new_record=AlphaWeightRecord(
            signal_id=signal_id,
            weight=new_weight,
            is_active=is_active,
            ic=ic,
            last_updated_utc=now_iso,
            source="miner",
        ),
        reason=f"measured IC={ic:+.4f}, weight={new_weight:.4f}",
        probation_capped=probation_capped,
    )


def update_weights_safe(
    current: dict[str, AlphaWeightRecord],
    ics: dict[str, float],
    plan: dict[str, PlanRecord] | None = None,
    *,
    now_iso: str | None = None,
) -> tuple[dict[str, AlphaWeightRecord], list[PolicyDecision]]:
    """Non-destructive update: preserve signals without fresh measurements.

    Returns (new_weights_dict, per_signal_decisions). The decisions list
    is useful for the dry-run printer and for tests that want to assert
    preservation.
    """
    now_iso = now_iso or datetime.now(UTC).isoformat()
    plan = plan or {}

    # Normalization denom uses only MEASURED positive ICs. INSUFFICIENT
    # signals don't contribute to the denom because we're preserving
    # their old weight verbatim.
    measured_positive = 0.0
    for _sid, ic in ics.items():
        if ic != INSUFFICIENT_IC_SENTINEL and ic > 0:
            measured_positive += ic
    denom = measured_positive if measured_positive > 0 else None

    # Universe is the union of: current Redis-loaded weights, keys in ics,
    # and keys in the plan. This ensures plan-only signals (freshly
    # activated, never yet in Redis) get an initial record.
    universe: set[str] = set(current.keys()) | set(ics.keys()) | set(plan.keys())

    decisions: list[PolicyDecision] = []
    out: dict[str, AlphaWeightRecord] = {}
    for sid in sorted(universe):
        dec = decide(sid, ics, current, plan, now_iso=now_iso, denom=denom)
        decisions.append(dec)
        out[sid] = dec.new_record

    return out, decisions
