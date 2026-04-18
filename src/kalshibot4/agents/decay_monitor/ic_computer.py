"""Rolling Information Coefficient (IC) computation for the Decay Monitor.

The Decay Monitor scores a signal's *live* performance by correlating the
signal's per-trade contribution (from `TradeRecord.signal_contributions`)
against the trade outcome, where outcome is +1 for a win, -1 for a loss,
and pending/push trades are skipped.

We use Spearman rank correlation (rather than Pearson) because the signal
contribution magnitudes may be on different scales across signals and
across time, and outcomes are bounded {-1, +1}. Rank correlation is robust
to monotone transformations.

Thresholds are tunable via `settings` (see `compare_to_baseline`).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from loguru import logger
from scipy.stats import spearmanr  # type: ignore[import-not-found]

from kalshibot4.shared.models import TradeRecord

# Minimum number of settled (non-pending) trades that have the signal
# contribution recorded before we trust an IC estimate.
MIN_TRADES_FOR_IC = 10

# Default decay threshold: if live IC falls below this fraction of the
# baseline IC (produced by Agent 4's nightly walk-forward), we scale the
# weight down. 0.5 means "live IC is less than half of the baseline".
DECAY_RATIO_THRESHOLD = 0.5

# Critical decay = signal has *inverted* (IC < 0) with non-trivial
# magnitude. A modestly negative IC is within noise; we only treat it as
# critical if the magnitude crosses this floor.
CRITICAL_IC_CEILING = 0.0
CRITICAL_IC_MAGNITUDE = 0.3


DecayState = Literal["healthy", "decayed", "critical"]


def _outcome_score(trade: TradeRecord) -> float | None:
    """Map a settled trade to +1 (win) / -1 (loss). Skip pending/push."""
    if trade.settlement_outcome == "win":
        return 1.0
    if trade.settlement_outcome == "loss":
        return -1.0
    # "pending" and "push" are excluded from IC scoring.
    return None


def compute_live_ic(signal_id: str, trades: list[TradeRecord]) -> float | None:
    """Spearman IC between `signal_contributions[signal_id]` and outcome.

    Returns ``None`` when we have fewer than ``MIN_TRADES_FOR_IC`` settled
    trades that recorded a contribution for this signal, or when either
    side is constant (degenerate correlation).
    """
    predictions: list[float] = []
    outcomes: list[float] = []
    for trade in trades:
        contribution = trade.signal_contributions.get(signal_id)
        if contribution is None:
            continue
        score = _outcome_score(trade)
        if score is None:
            continue
        predictions.append(float(contribution))
        outcomes.append(score)

    if len(predictions) < MIN_TRADES_FOR_IC:
        logger.debug(
            "Signal {} has only {} valid trades (<{}); skipping IC",
            signal_id,
            len(predictions),
            MIN_TRADES_FOR_IC,
        )
        return None

    preds_arr = np.asarray(predictions, dtype=float)
    out_arr = np.asarray(outcomes, dtype=float)

    # Degenerate: all predictions identical, or all outcomes identical.
    if float(np.std(preds_arr)) < 1e-12 or float(np.std(out_arr)) < 1e-12:
        logger.debug("Signal {} has zero-variance preds or outcomes; IC=0", signal_id)
        return 0.0

    result = spearmanr(preds_arr, out_arr)
    # scipy returns a `SignificanceResult` (attr `.statistic`) on recent
    # versions and a named tuple on older ones — support both.
    ic = getattr(result, "statistic", None)
    if ic is None:
        ic = result[0]  # type: ignore[index]
    ic_f = float(ic)
    if np.isnan(ic_f):
        return 0.0
    return ic_f


def compare_to_baseline(
    live_ic: float,
    baseline_ic: float | None,
    *,
    decay_ratio: float = DECAY_RATIO_THRESHOLD,
    critical_ceiling: float = CRITICAL_IC_CEILING,
    critical_magnitude: float = CRITICAL_IC_MAGNITUDE,
) -> DecayState:
    """Classify a live IC against the miner's baseline IC.

    States:
    * ``"critical"`` — live IC has inverted (``< critical_ceiling``, default
      0.0) with magnitude above ``critical_magnitude`` (default 0.3). The
      signal is actively misleading; kill it and page Slack.
    * ``"decayed"`` — live IC is below ``decay_ratio * baseline_ic``
      (default 0.5x). Signal is still positive but materially weaker than
      when Agent 4 last scored it; scale weight down.
    * ``"healthy"`` — everything else, including cases where ``baseline_ic``
      is unknown or non-positive (we have nothing to compare against, so
      we don't force a scale-down).
    """
    # Critical takes priority — a strongly inverted signal is always bad.
    if live_ic < critical_ceiling and abs(live_ic) > critical_magnitude:
        return "critical"

    if baseline_ic is None or baseline_ic <= 0.0:
        # No positive baseline to compare against. A negative live IC that
        # didn't trip the critical gate above is "noise-level bad" — treat
        # as healthy to avoid flapping.
        return "healthy"

    if live_ic < decay_ratio * baseline_ic:
        return "decayed"

    return "healthy"
