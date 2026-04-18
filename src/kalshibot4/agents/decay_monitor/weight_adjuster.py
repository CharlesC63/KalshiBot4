"""Weight-adjustment policy for the Decay Monitor.

Given a signal's current live weight record plus its freshly-computed live
IC and state (from `ic_computer`), decide the new weight. The policy is:

* ``"decayed"``  — scale the current weight down by 50%.
* ``"critical"`` — set weight to 0 and deactivate the signal.
* ``"healthy"``  — ratchet the weight back up by 25% of the miner-set
  baseline weight per cycle, but never above that baseline.

Returns ``None`` when the proposed new record is effectively identical to
the current record so callers can skip the Redis write + metric push.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from loguru import logger

from kalshibot4.shared.models import AlphaWeightRecord

from .ic_computer import DecayState

# How aggressively we recover toward the miner's baseline weight per cycle
# when the signal has re-entered the "healthy" band.
HEALTHY_RATCHET_FRACTION = 0.25

# How aggressively we cut on "decayed".
DECAY_SCALE = 0.5

# Two records are considered "no change" if weight and is_active match
# and |delta weight| < this. Avoids flapping from float noise.
WEIGHT_EPSILON = 1e-6


def _now_utc_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def adjust_weight(
    current: AlphaWeightRecord,
    live_ic: float,
    state: DecayState,
    miner_baseline_weight: float,
) -> AlphaWeightRecord | None:
    """Return an updated `AlphaWeightRecord` or None if nothing changed.

    The returned record is stamped with ``source="decay_monitor"`` and a
    fresh ``last_updated_utc``; ``ic`` is updated to the latest live IC.
    """
    new_weight = current.weight
    new_active = current.is_active

    if state == "critical":
        new_weight = 0.0
        new_active = False
    elif state == "decayed":
        new_weight = current.weight * DECAY_SCALE
    elif state == "healthy":
        if not current.is_active:
            # Signal was disabled previously — leave it alone; re-enabling
            # after a "critical" kill is a manual / Agent-4 decision.
            pass
        elif miner_baseline_weight <= 0.0:
            # No baseline to ratchet toward.
            pass
        elif current.weight < miner_baseline_weight - WEIGHT_EPSILON:
            ratchet = HEALTHY_RATCHET_FRACTION * miner_baseline_weight
            new_weight = min(miner_baseline_weight, current.weight + ratchet)

    # Detect "no change": weight basically equal, is_active unchanged, and
    # the stored IC is also essentially the same.
    weight_same = abs(new_weight - current.weight) < WEIGHT_EPSILON
    active_same = new_active == current.is_active
    ic_same = current.ic is not None and abs((current.ic or 0.0) - live_ic) < WEIGHT_EPSILON

    if weight_same and active_same and ic_same:
        return None

    updated = replace(
        current,
        weight=new_weight,
        is_active=new_active,
        ic=live_ic,
        source="decay_monitor",
        last_updated_utc=_now_utc_iso(),
    )

    logger.info(
        "Adjusted {} weight {:.4f}→{:.4f} (state={}, live_ic={:.4f}, active={})",
        current.signal_id,
        current.weight,
        updated.weight,
        state,
        live_ic,
        updated.is_active,
    )
    return updated
