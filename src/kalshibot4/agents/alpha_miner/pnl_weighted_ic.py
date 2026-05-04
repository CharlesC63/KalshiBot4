"""ML-augmented IC scoring for the alpha miner (Phase C4 self-healing).

Two-step replacement for the flat Spearman IC computed by
``walk_forward.compute_signal_ic``:

1. **PnL-weighted IC** — Spearman rank correlation between
   `signal_contributions[signal_id]` and the trade's *realized PnL*
   (cents) instead of the {-1,0,+1} outcome. A win on a 5-cent edge
   carries the same weight as a win on a 30-cent edge in the classical
   formula; weighting by realized PnL preserves the magnitude signal.

2. **ML next-day IC predictor** — sklearn ``GradientBoostingRegressor``
   trained on a per-signal sliding window. For each historical day d we
   build features ``[ic_d-1, ic_d-2, ic_d-3, mean_pnl_d-1..d-7,
   std_pnl_d-1..d-7, n_trades_d-1]`` and target ``ic_d``. At inference we
   predict the next day's IC from today's features.

The miner consumes a 50/50 blend of (1) and (2); both fall back to the
classical Spearman when ``MIN_TRADES_FOR_IC`` is not met or the ML
training set is too short.

This module never persists models — they are cheap to refit nightly and
the alpha miner is the only consumer. We persist the most recent
predicted-IC vector to S3 alongside the alpha report so downstream
auditing can compare predicted vs realized.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass

from loguru import logger
from scipy.stats import spearmanr  # type: ignore[import-not-found]

from kalshibot4.agents.alpha_miner.walk_forward import (
    MIN_TRADES_FOR_IC,
    _outcome_to_score,
    compute_signal_ic,
)
from kalshibot4.shared.models import TradeRecord

# Feature window for the ML predictor. Per-signal training set is
# (n_distinct_days - LAGS - PNL_LAG) rows; we need at least
# MIN_ML_TRAINING_ROWS rows to fit, otherwise we fall back.
LAGS = int(os.environ.get("KB4_PNL_IC_LAGS", "3"))
PNL_LAG_DAYS = int(os.environ.get("KB4_PNL_IC_PNL_LAG_DAYS", "7"))
MIN_ML_TRAINING_ROWS = int(os.environ.get("KB4_PNL_IC_MIN_TRAINING_ROWS", "10"))
ML_BLEND_WEIGHT = float(os.environ.get("KB4_PNL_IC_ML_BLEND_WEIGHT", "0.5"))
ML_N_ESTIMATORS = int(os.environ.get("KB4_PNL_IC_ML_N_ESTIMATORS", "100"))
ML_MAX_DEPTH = int(os.environ.get("KB4_PNL_IC_ML_MAX_DEPTH", "3"))


@dataclass
class BlendedICResult:
    """Per-signal blended IC with components surfaced for the report."""

    signal_id: str
    classical_ic: float
    pnl_weighted_ic: float
    ml_predicted_ic: float | None
    blended_ic: float
    n_trades: int
    n_training_days: int


# ---------------------------------------------------------------------- #
# (1) PnL-weighted IC                                                    #
# ---------------------------------------------------------------------- #


def compute_pnl_weighted_ic(signal_id: str, trades: list[TradeRecord]) -> float:
    """Spearman rho between signal contribution and realized PnL.

    Trades whose `realized_pnl_cents` is None (still open) are skipped.
    Returns 0.0 when fewer than `MIN_TRADES_FOR_IC` valid samples exist
    or either side is constant.
    """
    contribs: list[float] = []
    pnls: list[float] = []

    for trade in trades:
        if signal_id not in trade.signal_contributions:
            continue
        if trade.realized_pnl_cents is None:
            continue
        contribs.append(float(trade.signal_contributions[signal_id]))
        pnls.append(float(trade.realized_pnl_cents))

    if len(contribs) < MIN_TRADES_FOR_IC:
        return 0.0
    if len(set(contribs)) == 1 or len(set(pnls)) == 1:
        return 0.0

    result = spearmanr(contribs, pnls)
    rho = float(result.correlation if hasattr(result, "correlation") else result[0])
    if rho != rho:  # NaN
        return 0.0
    return rho


# ---------------------------------------------------------------------- #
# (2) ML next-day IC predictor                                           #
# ---------------------------------------------------------------------- #


def _bucket_trades_by_day(trades: list[TradeRecord]) -> dict[str, list[TradeRecord]]:
    """Group trades by `filled_at_utc[:10]` (YYYY-MM-DD)."""
    out: dict[str, list[TradeRecord]] = defaultdict(list)
    for t in trades:
        if not t.filled_at_utc:
            continue
        out[t.filled_at_utc[:10]].append(t)
    return out


def _daily_ic(signal_id: str, day_trades: list[TradeRecord]) -> float | None:
    """Classical Spearman IC for one day's trades. None if too few."""
    contribs: list[float] = []
    outcomes: list[float] = []
    for trade in day_trades:
        if signal_id not in trade.signal_contributions:
            continue
        score = _outcome_to_score(trade.settlement_outcome)
        if score is None:
            continue
        contribs.append(float(trade.signal_contributions[signal_id]))
        outcomes.append(score)
    # Daily floors are lower than the cross-window MIN — a single day
    # rarely has 10+ trades per signal. Fall back to None and let the
    # caller skip the row.
    if len(contribs) < 3 or len(set(contribs)) == 1 or len(set(outcomes)) == 1:
        return None
    result = spearmanr(contribs, outcomes)
    rho = float(result.correlation if hasattr(result, "correlation") else result[0])
    if rho != rho:
        return None
    return rho


def _daily_pnl_stats(day_trades: list[TradeRecord]) -> tuple[float, float, int]:
    """Return (mean_pnl, std_pnl, n_trades) for trades with realized PnL."""
    pnls = [float(t.realized_pnl_cents) for t in day_trades if t.realized_pnl_cents is not None]
    if not pnls:
        return 0.0, 0.0, 0
    n = len(pnls)
    mean = sum(pnls) / n
    var = sum((p - mean) ** 2 for p in pnls) / n if n > 1 else 0.0
    return mean, var ** 0.5, n


def _build_feature_rows(
    signal_id: str,
    trades_by_day: dict[str, list[TradeRecord]],
) -> tuple[list[list[float]], list[float], list[float]]:
    """Build (X, y, today_features) for one signal.

    `today_features` is the feature row the predictor will score after
    fitting. Returns ([], [], []) when no day has a daily-IC.
    """
    days = sorted(trades_by_day.keys())
    daily_ics: dict[str, float | None] = {
        d: _daily_ic(signal_id, trades_by_day[d]) for d in days
    }
    daily_stats: dict[str, tuple[float, float, int]] = {
        d: _daily_pnl_stats(trades_by_day[d]) for d in days
    }

    def _feature_vec(d_idx: int) -> list[float] | None:
        if d_idx < LAGS:
            return None
        ic_lags = []
        for lag in range(1, LAGS + 1):
            prev_day = days[d_idx - lag]
            ic = daily_ics.get(prev_day)
            if ic is None:
                return None
            ic_lags.append(ic)
        # PnL trailing aggregation over PNL_LAG_DAYS days.
        window_start = max(0, d_idx - PNL_LAG_DAYS)
        means: list[float] = []
        stds: list[float] = []
        ns: list[int] = []
        for k in range(window_start, d_idx):
            mean, std, n = daily_stats[days[k]]
            means.append(mean)
            stds.append(std)
            ns.append(n)
        agg_mean = sum(means) / max(len(means), 1)
        agg_std = sum(stds) / max(len(stds), 1)
        last_n = ns[-1] if ns else 0
        return [*ic_lags, agg_mean, agg_std, float(last_n)]

    X: list[list[float]] = []
    y: list[float] = []
    for i, day in enumerate(days):
        target = daily_ics.get(day)
        if target is None:
            continue
        feats = _feature_vec(i)
        if feats is None:
            continue
        X.append(feats)
        y.append(target)

    today_features: list[float] = []
    if days:
        candidate = _feature_vec(len(days))  # one past the last seen day
        if candidate is not None:
            today_features = candidate

    return X, y, today_features


def predict_next_day_ic_ml(
    signal_id: str,
    trades: list[TradeRecord],
) -> tuple[float | None, int]:
    """Fit a GBR on per-day IC history and predict the next-day IC.

    Returns (predicted_ic, n_training_rows). predicted_ic is None when
    sklearn is unavailable, the training set is < MIN_ML_TRAINING_ROWS,
    or the today-feature vector cannot be built.
    """
    try:
        from sklearn.ensemble import GradientBoostingRegressor
    except ImportError:  # pragma: no cover
        logger.warning("sklearn unavailable; skipping ML-IC prediction")
        return None, 0

    trades_by_day = _bucket_trades_by_day(trades)
    if len(trades_by_day) < MIN_ML_TRAINING_ROWS:
        return None, 0

    X, y, today_features = _build_feature_rows(signal_id, trades_by_day)
    if len(X) < MIN_ML_TRAINING_ROWS or not today_features:
        return None, len(X)

    try:
        model = GradientBoostingRegressor(
            n_estimators=ML_N_ESTIMATORS,
            max_depth=ML_MAX_DEPTH,
            random_state=0,
        )
        model.fit(X, y)
        predicted = float(model.predict([today_features])[0])
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"GBR fit/predict failed for {signal_id}: {exc}")
        return None, len(X)

    # Clamp into Spearman's natural [-1, 1] range.
    predicted = max(-1.0, min(1.0, predicted))
    return predicted, len(X)


# ---------------------------------------------------------------------- #
# (3) Blended IC                                                         #
# ---------------------------------------------------------------------- #


def compute_blended_ic(signal_id: str, trades: list[TradeRecord]) -> BlendedICResult:
    """Compute classical + PnL-weighted + ML-predicted IC and blend them.

    Blend rule:
      - When ML is available: ``ML_BLEND_WEIGHT * ml + (1 - w) * pnl``
      - When ML is unavailable but PnL has data: PnL-weighted IC
      - Otherwise: classical Spearman IC (the safe-fallback floor)
    """
    classical = compute_signal_ic(signal_id, trades)
    pnl_ic = compute_pnl_weighted_ic(signal_id, trades)
    ml_ic, n_train = predict_next_day_ic_ml(signal_id, trades)

    n_with_contrib = sum(1 for t in trades if signal_id in t.signal_contributions)

    if ml_ic is not None and pnl_ic != 0.0:
        blended = ML_BLEND_WEIGHT * ml_ic + (1.0 - ML_BLEND_WEIGHT) * pnl_ic
    elif pnl_ic != 0.0:
        blended = pnl_ic
    else:
        blended = classical

    return BlendedICResult(
        signal_id=signal_id,
        classical_ic=classical,
        pnl_weighted_ic=pnl_ic,
        ml_predicted_ic=ml_ic,
        blended_ic=blended,
        n_trades=n_with_contrib,
        n_training_days=n_train,
    )


def compute_all_ics_blended(
    trades: list[TradeRecord],
    signal_ids: list[str],
) -> dict[str, BlendedICResult]:
    """Drop-in replacement for `compute_all_ics` with full breakdown.

    Returns the full BlendedICResult per signal so the report generator
    can show classical / PnL / ML / blended side-by-side.
    """
    return {sid: compute_blended_ic(sid, trades) for sid in signal_ids}
