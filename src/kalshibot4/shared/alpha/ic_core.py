"""Reusable walk-forward IC helpers shared between the one-shot
``scripts/backtest/compute_alpha_ic.py`` run-book and the alpha-factory
``scripts/factory/evaluate_candidates.py`` batch evaluator.

This module owns the pure math so the two callers produce identical
numbers by construction.  The existing IC harness keeps its
``settlement_hour`` shim, per-signal feasibility table, and CSV/JSON
emission — it just delegates the statistics layer here.

Public surface (do NOT change without a careful review; both the
existing script and the factory evaluator depend on these names):

* :func:`safe_spearman`         — NaN/constant-safe Spearman rho + p-value
* :func:`walkforward_ic_folds`  — overlapping rolling folds of Spearman IC
* :func:`walkforward_summary`   — aggregate mean / std / t / p / n_folds
* :func:`realised_pnl_per_row`  — the realistic-execution P&L model
* :func:`compute_signal_stats`  — end-to-end "values → all IC stats" path
* constants (``FEE_RATE`` / ``SLIPPAGE_CENTS`` / ``FILL_RATE`` /
  ``RNG_SEED`` / ``WALK_FORWARD_WINDOW_DAYS`` / ``WALK_FORWARD_STEP_DAYS``
  / ``FIRE_THRESHOLD``) so every caller shares one source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats  # type: ignore[import-not-found]

# ---------------------------------------------------------------------------
# Shared execution assumptions (must mirror the realistic-execution report).
# ---------------------------------------------------------------------------

FEE_RATE = 0.07            # Kalshi taker fee on profit
SLIPPAGE_CENTS = 2.0       # absorbed by the taker on entry
FILL_RATE = 0.70           # only 70% of attempted entries fill
RNG_SEED = 20260421
WALK_FORWARD_WINDOW_DAYS = 30  # rolling fold width
WALK_FORWARD_STEP_DAYS = 7     # step by 1 week → overlapping folds
FIRE_THRESHOLD = 0.03          # |signal| >= FIRE_THRESHOLD ⇒ bot trades


# ---------------------------------------------------------------------------
# Spearman helper.
# ---------------------------------------------------------------------------


def safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """NaN-safe Spearman that returns (0, 1) when the inputs are degenerate.

    A correlation is undefined when either side has <10 finite observations,
    or when either side is constant. This helper collapses all of those
    cases to ``(0.0, 1.0)`` so downstream aggregators never have to inspect
    the result shape.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 10:
        return 0.0, 1.0
    xv = x[mask]
    yv = y[mask]
    if len(np.unique(xv)) == 1 or len(np.unique(yv)) == 1:
        return 0.0, 1.0
    r = stats.spearmanr(xv, yv)
    rho = float(r.correlation if hasattr(r, "correlation") else r[0])
    p = float(r.pvalue if hasattr(r, "pvalue") else r[1])
    if np.isnan(rho):
        return 0.0, 1.0
    return rho, p


# ---------------------------------------------------------------------------
# Walk-forward fold generator.
# ---------------------------------------------------------------------------


def walkforward_ic_folds(
    sig: np.ndarray,
    pnl: np.ndarray,
    settle_date: np.ndarray,
    window_days: int = WALK_FORWARD_WINDOW_DAYS,
    step_days: int = WALK_FORWARD_STEP_DAYS,
) -> tuple[list[float], list[float]]:
    """Return (fold_ics, fold_pnls) for overlapping rolling-date folds.

    ``settle_date`` must be array-like of date-like values (anything
    :func:`pd.to_datetime` accepts). Folds are emitted in chronological
    order. Each fold's IC is computed independently on its own Spearman
    ranks; folds overlap by construction (step < window). Fold P&L is
    the sum of ``pnl`` within that fold for diagnostics (e.g. "positive
    PnL in K/N folds" in the survival gate).

    Returns ``([0.0], [nansum(pnl)])`` if fewer than ``window_days``
    unique dates are present — a single whole-sample fallback so the
    caller doesn't have to special-case tiny inputs.
    """
    sig = np.asarray(sig, dtype=np.float64)
    pnl = np.asarray(pnl, dtype=np.float64)
    dates = pd.to_datetime(settle_date).date  # type: ignore[attr-defined]
    # ``dates`` is an ndarray of datetime.date when the input is a Series;
    # for a plain ndarray we need an equivalent cast.
    dates_arr = np.array(list(dates)) if not isinstance(dates, np.ndarray) else dates
    unique_dates = sorted(set(dates_arr.tolist()))
    if len(unique_dates) < window_days:
        rho, _ = safe_spearman(sig, pnl)
        return [rho], [float(np.nansum(pnl))]

    ics: list[float] = []
    pnls: list[float] = []
    for start_idx in range(0, len(unique_dates) - window_days + 1, step_days):
        fold_set = set(unique_dates[start_idx : start_idx + window_days])
        mask = np.array([d in fold_set for d in dates_arr])
        if mask.sum() < 20:
            continue
        rho, _ = safe_spearman(sig[mask], pnl[mask])
        ics.append(rho)
        pnls.append(float(np.nansum(pnl[mask])))
    if not ics:
        return [0.0], [0.0]
    return ics, pnls


@dataclass
class WalkForwardResult:
    fold_ics: list[float] = field(default_factory=list)
    fold_pnls: list[float] = field(default_factory=list)
    mean_ic: float = 0.0
    std_ic: float = 0.0
    t_stat: float = 0.0
    p_value: float = 1.0
    n_folds: int = 0
    n_positive_pnl_folds: int = 0


def walkforward_summary(
    sig: np.ndarray,
    pnl: np.ndarray,
    settle_date: np.ndarray,
    window_days: int = WALK_FORWARD_WINDOW_DAYS,
    step_days: int = WALK_FORWARD_STEP_DAYS,
) -> WalkForwardResult:
    """Aggregate walk-forward IC stats in one pass."""
    ics, pnls = walkforward_ic_folds(
        sig, pnl, settle_date, window_days=window_days, step_days=step_days
    )
    arr = np.asarray(ics, dtype=np.float64)
    res = WalkForwardResult(fold_ics=list(arr), fold_pnls=list(pnls))
    res.n_folds = len(arr)
    res.mean_ic = float(np.mean(arr))
    res.std_ic = float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)
    if res.std_ic > 0 and len(arr) > 1:
        t = res.mean_ic / (res.std_ic / np.sqrt(len(arr)))
        res.t_stat = float(t)
        res.p_value = float(2 * (1 - stats.t.cdf(abs(t), df=len(arr) - 1)))
    res.n_positive_pnl_folds = int(sum(1 for p in pnls if p > 0))
    return res


# ---------------------------------------------------------------------------
# Per-row realised P&L (realistic execution).
# ---------------------------------------------------------------------------


def realised_pnl_per_row(
    df: pd.DataFrame,
    signal_values: np.ndarray,
    *,
    seed_offset: int = 0,
    fire_threshold: float = FIRE_THRESHOLD,
) -> np.ndarray:
    """Per-decision P&L if the bot traded sign(signal) at |signal| >= fire_threshold.

    Kalshi binary economics, per $1 stake:
      * buy YES: win -> +(1 - entry); loss -> -entry
      * buy NO : win -> +entry;       loss -> -(1 - entry)
      * +2c slippage against us on entry
      * 7% taker fee on profit (winners only)
      * 70% fill rate; non-fills return 0

    ``df`` must expose ``mid_prob`` and ``settled_yes``. Signals with value
    below the fire threshold (including NaN/0) produce 0 PnL, mirroring the
    production bot: "no opinion, no trade".
    """
    rng = np.random.default_rng(RNG_SEED + seed_offset)
    fills = rng.random(len(df)) < FILL_RATE
    prices = df["mid_prob"].to_numpy(dtype=np.float64)
    settled_yes = df["settled_yes"].to_numpy().astype(bool)
    slip = SLIPPAGE_CENTS / 100.0
    pnl = np.zeros(len(df), dtype=np.float64)
    values = np.asarray(signal_values, dtype=np.float64)
    fires = np.abs(values) >= fire_threshold
    # NaN values never fire.
    fires = fires & ~np.isnan(values)
    for i in range(len(df)):
        if not fires[i] or not fills[i]:
            continue
        if values[i] > 0:
            entry = min(0.99, prices[i] + slip)
            gross = (1.0 - entry) if settled_yes[i] else -entry
        else:
            entry = max(0.01, prices[i] - slip)
            gross = entry if not settled_yes[i] else -(1.0 - entry)
        pnl[i] = gross * (1.0 - FEE_RATE) if gross > 0 else gross
    return pnl


# ---------------------------------------------------------------------------
# End-to-end "values → all IC statistics" helper.
# ---------------------------------------------------------------------------


@dataclass
class SignalStats:
    """Same field set the existing ``SignalIC`` dataclass emits, minus the
    feasibility fields (which are a responsibility of the outer run-book,
    not this pure-math helper).
    """
    total_rows: int = 0
    nonzero_rows: int = 0
    coverage: float = 0.0
    overall_ic: float = 0.0
    overall_p: float = 1.0
    outcome_ic: float = 0.0
    outcome_p: float = 1.0
    walkforward_mean_ic: float = 0.0
    walkforward_std_ic: float = 0.0
    walkforward_t_stat: float = 0.0
    walkforward_p: float = 1.0
    n_folds: int = 0
    n_positive_pnl_folds: int = 0
    total_pnl: float = 0.0
    win_rate: float = 0.0
    status: str = "ok"
    note: str = ""

    def to_row(self) -> dict[str, Any]:
        return self.__dict__.copy()


def compute_signal_stats(
    df: pd.DataFrame,
    values: np.ndarray,
    *,
    seed_offset: int = 0,
    window_days: int = WALK_FORWARD_WINDOW_DAYS,
    step_days: int = WALK_FORWARD_STEP_DAYS,
    fire_threshold: float = FIRE_THRESHOLD,
) -> SignalStats:
    """Compute all IC + PnL statistics for one signal's ``values`` array.

    ``values`` aligns 1-to-1 with ``df`` rows. ``NaN`` / zero values mean
    "signal declined to opine" and are excluded from the Spearman slice
    the way the existing harness does it.

    ``df`` must expose ``mid_prob``, ``settled_yes``, ``settle_date``
    (the live parquet columns). Returns a ``SignalStats`` whose fields
    mirror ``SignalIC.to_row()`` for drop-in compatibility.
    """
    values = np.asarray(values, dtype=np.float64)
    rec = SignalStats()
    rec.total_rows = len(df)

    # Coverage: count rows where signal produced a finite, non-zero opinion.
    nonzero_mask = (np.abs(values) > 1e-9) & ~np.isnan(values)
    rec.nonzero_rows = int(nonzero_mask.sum())
    rec.coverage = rec.nonzero_rows / max(1, rec.total_rows)

    # Degenerate: signal never opined.
    if rec.nonzero_rows < 10:
        rec.status = "degenerate"
        rec.note = f"only {rec.nonzero_rows} non-zero signal values"
        return rec

    # Degenerate: signal emits a single value whenever it fires.
    finite_active = values[nonzero_mask]
    if len(np.unique(finite_active)) == 1:
        rec.status = "degenerate"
        rec.note = "constant signal value when firing"
        # still return partial stats so caller can see coverage etc
        return rec

    # Native-direction P&L.
    sig_pnl = realised_pnl_per_row(
        df, values, seed_offset=seed_offset, fire_threshold=fire_threshold
    )

    # Primary IC: Spearman(|signal|, P&L) over rows where signal fired.
    abs_sig_series = np.where(nonzero_mask, np.abs(values), np.nan)
    pnl_series = np.where(nonzero_mask, sig_pnl, np.nan)
    rho, p = safe_spearman(abs_sig_series, pnl_series)
    rec.overall_ic = rho
    rec.overall_p = p

    # Secondary IC: Spearman(|signal|, outcome {+1,-1}).
    outcomes_arr = np.where(sig_pnl > 0, 1.0, np.where(sig_pnl < 0, -1.0, np.nan))
    out_rho, out_p = safe_spearman(abs_sig_series, outcomes_arr)
    rec.outcome_ic = out_rho
    rec.outcome_p = out_p

    # Walk-forward.
    wf_df = pd.DataFrame(
        {
            "_sig": abs_sig_series,
            "_pnl": pnl_series,
            "settle_date": df["settle_date"].values,
        }
    ).dropna(subset=["_sig", "_pnl"])
    wf = walkforward_summary(
        wf_df["_sig"].to_numpy(),
        wf_df["_pnl"].to_numpy(),
        wf_df["settle_date"].to_numpy(),
        window_days=window_days,
        step_days=step_days,
    )
    rec.walkforward_mean_ic = wf.mean_ic
    rec.walkforward_std_ic = wf.std_ic
    rec.walkforward_t_stat = wf.t_stat
    rec.walkforward_p = wf.p_value
    rec.n_folds = wf.n_folds
    rec.n_positive_pnl_folds = wf.n_positive_pnl_folds

    # PnL / win-rate.
    fires = (np.abs(values) >= fire_threshold) & ~np.isnan(values)
    rec.total_pnl = float(sig_pnl.sum())
    fired_rows = sig_pnl[fires]
    if len(fired_rows) > 0:
        rec.win_rate = float((fired_rows > 0).mean())

    return rec
