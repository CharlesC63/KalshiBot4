"""Walk-forward IC scoring + weight update math for Agent 4.

Adapted from KB3 `src/alpha/miner.py` to KB4's pure-function style. KB3's
`AlphaMiner.walk_forward_validate` fit an OLS regression per fold and
scored the predictions; KB4 simplifies that because we already record the
realized `signal_contributions[signal_id]` at trade time on every fill.
That contribution *is* the signal's out-of-sample prediction — there is
no need to refit. We just rank-correlate the logged contribution against
the realized win/loss outcome (Spearman IC).

Pure functions, no I/O, no mutation of shared state. `main.py` is the
only module that touches Redis/S3.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

from loguru import logger
from scipy.stats import spearmanr  # type: ignore[import-not-found]

from kalshibot4.shared.models import AlphaWeightRecord, TradeRecord

# Phase C4 feature flag: when set, `compute_all_ics` returns the
# 50/50 blend of PnL-weighted and ML-predicted IC instead of the flat
# Spearman. Off by default — operators promote per-environment after
# inspecting the side-by-side comparison in the alpha miner report.
USE_ML_BLENDED_IC = os.environ.get("KB4_USE_ML_BLENDED_IC", "0") == "1"

# Minimum sample size before we trust an IC estimate. KB3 used 30 across a
# full fold; here we score against logged contributions directly so the
# floor is lower — but we still refuse to score on <10 trades.
MIN_TRADES_FOR_IC = 10


def _outcome_to_score(outcome: str) -> float | None:
    """Map a `TradeRecord.settlement_outcome` to a signed outcome scalar.

    Returns:
        +1.0 for win, -1.0 for loss, 0.0 for push. None for pending (skip).
    """
    if outcome == "win":
        return 1.0
    if outcome == "loss":
        return -1.0
    if outcome == "push":
        return 0.0
    return None  # pending — not yet scoreable


def compute_signal_ic(signal_id: str, trades: list[TradeRecord]) -> float:
    """Spearman rank correlation between `signal_contributions[signal_id]`
    and the realized outcome (+1 win / -1 loss / 0 push; pending skipped).

    Returns 0.0 if fewer than `MIN_TRADES_FOR_IC` trades have both a
    recorded contribution for this signal and a non-pending outcome.

    WARNING — self-sealing feedback loop (see registry.compute_combined_edge):
    `trade.signal_contributions[sid]` is `edges[sid] * weights[sid] / sum|w|`
    AT DECISION TIME. For any signal with `|ic| < 0.03` (the measurement
    floor), its weight is 0 → its stored contribution is always 0 → the
    `len(set(contributions)) == 1` branch below returns IC=0.0 forever.
    So IC-floored signals cannot auto-promote via this pipeline; manual
    Redis writes to `alpha_weights:<sid>` are currently the only way to
    lift a signal off the floor. Fixing this requires persisting the RAW
    per-signal edges (unweighted) on TradeRecord, or running a shadow IC
    computation off those raw edges. Deferred — see KB4_Q1_AUDIT.md.
    """
    contributions: list[float] = []
    outcomes: list[float] = []

    for trade in trades:
        if signal_id not in trade.signal_contributions:
            continue
        score = _outcome_to_score(trade.settlement_outcome)
        if score is None:
            continue
        contributions.append(float(trade.signal_contributions[signal_id]))
        outcomes.append(score)

    if len(contributions) < MIN_TRADES_FOR_IC:
        logger.debug(
            f"Signal {signal_id}: only {len(contributions)} valid trades "
            f"(< {MIN_TRADES_FOR_IC}), returning IC=0.0"
        )
        return 0.0

    # scipy.stats.spearmanr returns NaN when either side is constant.
    if len(set(contributions)) == 1 or len(set(outcomes)) == 1:
        return 0.0

    result = spearmanr(contributions, outcomes)
    rho = float(result.correlation if hasattr(result, "correlation") else result[0])
    if rho != rho:  # NaN check without importing math
        return 0.0
    return rho


def compute_all_ics(
    trades: list[TradeRecord],
    signal_ids: list[str],
) -> dict[str, float]:
    """Compute IC for every signal id against the same trade pool.

    When ``KB4_USE_ML_BLENDED_IC=1``, returns the blended (PnL-weighted +
    ML-predicted) IC from :mod:`pnl_weighted_ic` so the trading bot
    decision logic stays untouched but consumes a richer scalar.
    Otherwise returns the classical Spearman IC.
    """
    if USE_ML_BLENDED_IC:
        # Imported lazily to avoid sklearn import on the classical path.
        from kalshibot4.agents.alpha_miner.pnl_weighted_ic import (
            compute_all_ics_blended,
        )
        results = compute_all_ics_blended(trades, signal_ids)
        for sid, r in results.items():
            logger.info(
                f"  IC[{sid}] classical={r.classical_ic:+.4f} "
                f"pnl={r.pnl_weighted_ic:+.4f} "
                f"ml={f'{r.ml_predicted_ic:+.4f}' if r.ml_predicted_ic is not None else 'n/a'} "
                f"blended={r.blended_ic:+.4f} (n_train={r.n_training_days})"
            )
        return {sid: r.blended_ic for sid, r in results.items()}
    return {sid: compute_signal_ic(sid, trades) for sid in signal_ids}


def update_weights(
    current_weights: dict[str, AlphaWeightRecord],
    ics: dict[str, float],
) -> dict[str, AlphaWeightRecord]:
    """Recompute normalized weights from IC scores.

    Rule: new weight = max(0, ic) / sum(max(0, ic) across signals).
    `is_active=False` whenever the signal's IC is <= 0 (we don't want
    Agent 2 acting on a signal that didn't predict last window's outcomes).

    `signal_id` is preserved. `last_updated_utc` is stamped now.
    `source` is set to "miner".

    If every IC is <= 0 we emit zero-weighted, inactive records — Agent 2's
    `compute_combined_edge` will then fall back to `CombinedEdge(dominant="none")`
    which short-circuits trade placement. This is the desired fail-safe.

    Signals present in `ics` but not in `current_weights` get a fresh
    `AlphaWeightRecord`. Signals in `current_weights` but not in `ics` are
    left untouched.
    """
    now_iso = datetime.now(UTC).isoformat()

    positive_ics = {sid: max(0.0, ic) for sid, ic in ics.items()}
    denom = sum(positive_ics.values())

    out: dict[str, AlphaWeightRecord] = {
        sid: AlphaWeightRecord(
            signal_id=rec.signal_id,
            weight=rec.weight,
            is_active=rec.is_active,
            ic=rec.ic,
            last_updated_utc=rec.last_updated_utc,
            source=rec.source,
        )
        for sid, rec in current_weights.items()
    }

    for sid, ic in ics.items():
        pos = positive_ics[sid]
        new_weight = (pos / denom) if denom > 0 else 0.0
        out[sid] = AlphaWeightRecord(
            signal_id=sid,
            weight=new_weight,
            is_active=ic > 0,
            ic=ic,
            last_updated_utc=now_iso,
            source="miner",
        )

    return out
