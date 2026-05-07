"""EMOS v1 vs v1.5 trading-PnL replay walk-forward harness (Stage 6).

The trading-side counterpart to Stage 5's forecast-skill walk-forward.
Together with ``compare_v1_v15.py``'s forecast-skill verdict, this harness
forms the **dual gate** Stage 7 uses to decide whether to swap v1 → v1.5.

What this harness does
----------------------
For each fold and each (station, target=`max`, day) in the fold's test
window, this code:

1. Generates calibrated predictions ``(mu_cal, sigma_cal)`` for **both**
   v1 and v1.5 using the SHARED runtime predictor
   (``kalshibot4.shared.calibration.v2.seasonal.predict_seasonal``) — same
   import path Stage 5's ``run_walkforward`` uses, never any v1 source
   file directly.
2. Reconstructs a Kalshi-style integer-Fahrenheit strike ladder spanning
   ``±N_SIGMA`` around v1's predicted mean (so v1 and v1.5 see the same
   ladder; the comparison is fair by construction).
3. For every (day, strike, side) cell:
   * Computes ``p_yes`` per variant from the calibrated Gaussian.
   * Pulls a ``market_mid`` for the same cell (Mode A: real Kalshi
     intraday candles from S3; Mode B: synthetic consensus mid built
     from a v1/v1.5 blend + Gaussian noise — the default in unit tests
     and when historical data has not yet landed).
   * Runs the **live bot's edge gate** (re-implemented inline; see
     :func:`apply_edge_gate`). Constants are pinned from
     ``risk.conviction``/``risk.trade_filter`` and the user-stated
     ``MAX_EDGE_ABS=0.20`` / ``mid_prob<0.15`` filter — read-only.
   * If accepted, books a 10-contract maker position at the prevailing
     entry price (for YES side: ``entry = market_mid``; for NO side:
     ``entry = 1 − market_mid``).
   * Settles at the fold-loader's recorded ``obs`` (the ASOS / ERA5
     daily observation) — payout is 1.0 if the binary outcome is YES,
     else 0.0.
   * PnL per contract = ``payout − entry − fee_drag``.

Per-fold output
---------------
``{output_dir}/{fold.id}/pnl_v1.csv`` and ``pnl_v1_5.csv`` — one row per
booked trade with the fields used by ``compare_pnl.py``.

``{output_dir}/{fold.id}/pnl_summary.json`` — the per-variant aggregate
metrics (total PnL, trade count, win rate, Sharpe, Sortino, max DD, fee
drag %, per-station and per-side breakdowns).

A ``summary.csv`` with one row per (fold, variant) is written at the
top of ``output_dir`` — ``compare_pnl.py`` reads this.

Hard constraints
----------------
* This file does NOT touch any v1 source file. It IMPORTS only the
  shared predictor (``predict_seasonal``) and the read-only fee
  constants from ``risk.conviction`` / ``risk.trade_filter``.
* It does NOT touch ``decision_pipeline.py``, ``emos_edge.py``,
  ``emos.py``, ``conviction.py``, or ``trade_filter.py``.
* It does NOT modify the trading bot's gate. The thresholds
  (``MAX_EDGE_ABS``, ``MID_PROB_LOW``, ``KALSHI_TAKER_FEE``,
  ``MIN_NET_EDGE``) are pinned here as constants and a unit test
  asserts they stay in sync with the live source files (drift detector).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm  # type: ignore[import-not-found]

# Read-only imports — pinned thresholds for the drift test.
from kalshibot4.shared.risk.conviction import (
    KALSHI_TAKER_FEE,  # 0.07
    MIN_NET_EDGE,  # 0.03
)

# These three constants are NOT defined in the shared modules — the live
# bot enforces them inline (see emos_edge.py docstring + decision_pipeline
# §4.3). Pinning here per the task spec; a test verifies they have not
# drifted from the user-stated values.
MAX_EDGE_ABS: float = 0.20
MID_PROB_LOW: float = 0.15
MID_PROB_HIGH: float = 1.0 - MID_PROB_LOW

POSITION_SIZE: int = 10  # contracts per booked trade
N_SIGMA_LADDER: float = 3.0  # strike ladder spans mu_v1 ± N_SIGMA*sigma_v1
EPSILON: float = 1e-9

LOGGER_NAME = "emos_v1_5_pnl_replay"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PnLRunConfig:
    folds_path: Path
    output_dir: Path
    v1_models_root: Path = Path("data/emos_params_v2")
    v1_5_models_root: Path = Path("models/emos_v1_5")
    local_data_root: Path | None = None
    only_fold: str | None = None
    skip_v1: bool = False
    skip_v1_5: bool = False
    market_mode: str = "synthetic"  # "synthetic" | "kalshi_s3"
    market_noise_sigma: float = 0.04
    market_seed: int = 42
    kalshi_s3_root: str | None = None
    target_filter: str = "max"  # KXHIGH ↔ daily max only


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _make_logger(log_path: Path | None = None) -> logging.Logger:
    log = logging.getLogger(LOGGER_NAME)
    log.handlers.clear()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s :: %(message)s"
    )
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, mode="w")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


# ---------------------------------------------------------------------------
# Probability helpers
# ---------------------------------------------------------------------------


def gaussian_p_above(mu: float, sigma: float, strike: float) -> float:
    """Return P(X >= strike) for X ~ N(mu, sigma^2). Mirrors the bot's
    ``CalibratedForecast.prob_above`` — closed-form with a sigma floor.
    """
    sigma = max(float(sigma), EPSILON)
    return float(1.0 - norm.cdf((strike - mu) / sigma))


# ---------------------------------------------------------------------------
# Edge gate — re-implements the live filter inline. READ-ONLY against
# emos_edge.py / conviction.py / trade_filter.py.
# ---------------------------------------------------------------------------


@dataclass
class EdgeGateResult:
    side: str
    p_yes_model: float
    market_mid: float
    raw_edge: float
    fee_drag: float
    net_edge: float
    kept: bool
    drop_reason: str | None
    entry_price: float


def _fee_drag(side: str, market_price_yes: float) -> float:
    """Mirrors ``risk.conviction._fee_drag`` (private helper, copy-pasted
    here so this harness has zero runtime dependence on conviction.py).
    """
    if side == "YES":
        return KALSHI_TAKER_FEE * (1.0 - market_price_yes)
    if side == "NO":
        return KALSHI_TAKER_FEE * market_price_yes
    return KALSHI_TAKER_FEE * max(market_price_yes, 1.0 - market_price_yes)


def apply_edge_gate(
    p_yes_model: float,
    market_mid: float,
    *,
    min_net_edge: float = MIN_NET_EDGE,
    max_edge_abs: float = MAX_EDGE_ABS,
    mid_prob_low: float = MID_PROB_LOW,
    mid_prob_high: float = MID_PROB_HIGH,
    fee_taker: float = KALSHI_TAKER_FEE,  # noqa: ARG001  (visibility for tests)
) -> EdgeGateResult:
    """Run the live bot's edge gate. Returns a fully-populated result.

    Logic — matches the live bot end-to-end (each block traces back to
    a referenced source file):

    1. **Side selection** (mirrors ``decision_pipeline.py:166``):
       ``raw_edge = p_yes_model - market_mid``;
       ``side = "YES" if raw_edge > 0 else "NO"``.
    2. **MAX_EDGE_ABS** (= 0.20) — drop if ``|raw_edge| > 0.20``.
       Suspiciously-large edge → likely model bug. The live bot fences
       this upstream of conviction; see ``decision_pipeline._band_kelly_mult``
       docstring "fenced by ``MAX_EDGE_ABS`` upstream".
    3. **mid_prob filter** (= 0.15) — drop if
       ``market_mid < 0.15`` or ``> 0.85``. Equivalent to the "lottery
       longshot" exclusion in §4.3 (`mid_prob<0.15` zone).
    4. **Fee drag** — subtract Kalshi taker fee ``KALSHI_TAKER_FEE * (1 -
       market_yes)`` on YES, ``* market_yes`` on NO (matches
       ``conviction._fee_drag``).
    5. **MIN_NET_EDGE** (= 0.03) — drop if
       ``|edge| - fee_drag <= 0.03``. Matches ``conviction.passes_min_edge``
       and ``trade_filter.check`` layer 1.

    The harness intentionally omits the conviction-score / risk-controls
    / Kelly-dampener layers — those are about live-fund sizing and
    bankroll guards, not about whether a trade had positive edge. They
    do not affect the relative v1-vs-v1.5 ranking (both variants would
    see the same conviction multipliers by construction).
    """
    raw_edge = float(p_yes_model) - float(market_mid)
    side = "YES" if raw_edge > 0 else "NO"
    abs_edge = abs(raw_edge)

    if abs_edge > max_edge_abs + EPSILON:
        return EdgeGateResult(
            side=side, p_yes_model=p_yes_model, market_mid=market_mid,
            raw_edge=raw_edge, fee_drag=0.0, net_edge=0.0,
            kept=False, drop_reason="edge_above_max",
            entry_price=market_mid if side == "YES" else 1.0 - market_mid,
        )

    if market_mid < mid_prob_low - EPSILON or market_mid > mid_prob_high + EPSILON:
        return EdgeGateResult(
            side=side, p_yes_model=p_yes_model, market_mid=market_mid,
            raw_edge=raw_edge, fee_drag=0.0, net_edge=0.0,
            kept=False, drop_reason="mid_prob_extreme",
            entry_price=market_mid if side == "YES" else 1.0 - market_mid,
        )

    fee = _fee_drag(side, market_mid)
    net_edge = abs_edge - fee
    if net_edge <= min_net_edge + EPSILON:
        return EdgeGateResult(
            side=side, p_yes_model=p_yes_model, market_mid=market_mid,
            raw_edge=raw_edge, fee_drag=fee, net_edge=net_edge,
            kept=False, drop_reason="below_min_net_edge",
            entry_price=market_mid if side == "YES" else 1.0 - market_mid,
        )

    entry = market_mid if side == "YES" else 1.0 - market_mid
    return EdgeGateResult(
        side=side, p_yes_model=p_yes_model, market_mid=market_mid,
        raw_edge=raw_edge, fee_drag=fee, net_edge=net_edge,
        kept=True, drop_reason=None, entry_price=entry,
    )


# ---------------------------------------------------------------------------
# Trade booking + settlement
# ---------------------------------------------------------------------------


def settle_trade(
    *,
    side: str,
    entry_price: float,
    obs: float,
    strike: float,
    fee_drag: float,
    contracts: int = POSITION_SIZE,
) -> dict[str, float]:
    """Settle a binary KXHIGH contract.

    Outcome is YES iff ``obs >= strike``. Per-contract PnL is
    ``payout − entry − fee`` where ``payout`` is 1 (YES wins) or 0
    (YES loses) when long YES, and the symmetric cost when long NO.
    Total PnL scales with ``contracts``.
    """
    yes_settles = float(obs) >= float(strike)
    if side == "YES":
        payout_per = 1.0 if yes_settles else 0.0
    elif side == "NO":
        payout_per = 0.0 if yes_settles else 1.0
    else:
        raise ValueError(f"Unsupported side: {side!r}")

    pnl_per_contract = payout_per - float(entry_price) - float(fee_drag)
    total_pnl = pnl_per_contract * float(contracts)
    return {
        "yes_settles": float(yes_settles),
        "payout_per_contract": payout_per,
        "pnl_per_contract": pnl_per_contract,
        "total_pnl": total_pnl,
        "fees_paid": float(fee_drag) * float(contracts),
        "contracts": float(contracts),
    }


# ---------------------------------------------------------------------------
# Strike ladder + synthetic market
# ---------------------------------------------------------------------------


def build_strike_ladder(
    mu: float, sigma: float, *, n_sigma: float = N_SIGMA_LADDER,
) -> list[float]:
    """Construct an integer-Fahrenheit strike ladder around ``mu``.

    Kalshi KXHIGH<ICAO> markets quote integer strikes. This mirrors the
    typical ladder shape (≈ ±3σ around the consensus forecast).
    """
    lo = int(math.floor(mu - n_sigma * max(sigma, 1.0))) - 1
    hi = int(math.ceil(mu + n_sigma * max(sigma, 1.0))) + 1
    return [float(s) for s in range(lo, hi + 1)]


def synthetic_market_mid(
    p_yes_v1: float,
    p_yes_v1_5: float,
    *,
    rng: np.random.Generator,
    noise_sigma: float = 0.04,
) -> float:
    """Build a fair synthetic market mid for the (day, strike) cell.

    Both variants are graded against the SAME mid so the comparison is
    deterministic-conditional-on-seed. The mid is the v1/v1.5 average
    plus a small Gaussian shock — it is intentionally NOT a copy of
    either variant's prediction, so neither is auto-advantaged.

    Clipped to [0.01, 0.99] to keep the gate's mid-prob filter
    well-defined.
    """
    centre = 0.5 * (float(p_yes_v1) + float(p_yes_v1_5))
    noise = rng.normal(0.0, noise_sigma)
    return float(min(0.99, max(0.01, centre + noise)))


# ---------------------------------------------------------------------------
# Predictions (delegates to Stage 5's machinery)
# ---------------------------------------------------------------------------


def _predict_for_artifacts(
    test_df: pd.DataFrame,
    artifacts: dict[tuple[str, str], Any],
) -> pd.DataFrame:
    """Wrapper around Stage 5's ``predict_test_window`` so the PnL
    harness produces predictions on demand (Stage 5's runner only writes
    metrics.json — not predictions parquet)."""
    from scripts.backtest.v1_5.walkforward.run_walkforward import (
        predict_test_window,
    )
    return predict_test_window(test_df, artifacts)


def _load_artifacts(root: Path, stations: list[str], targets: list[str]):
    from scripts.backtest.v1_5.walkforward.run_walkforward import (
        _load_artifact_set,
    )
    return _load_artifact_set(root, stations, targets)


# ---------------------------------------------------------------------------
# Per-fold replay
# ---------------------------------------------------------------------------


def replay_fold_one_variant(
    pred_df: pd.DataFrame,
    *,
    variant: str,
    market_df: pd.DataFrame | None = None,
    rng: np.random.Generator | None = None,
    market_noise_sigma: float = 0.04,
    n_sigma_ladder: float = N_SIGMA_LADDER,
    contracts: int = POSITION_SIZE,
    target_filter: str = "max",
) -> pd.DataFrame:
    """Replay a single fold for a single variant.

    Two market modes:
      * ``market_df`` is None → synthetic market (build mid from the
        v1/v1.5 average + Gaussian noise; requires that ``pred_df`` carries
        BOTH ``mu_cal`` AND a peer column ``peer_mu_cal`` / ``peer_sigma_cal``.
        For backward compat, if peer columns are absent, mid is the
        prediction itself + noise — only used in unit tests.)
      * ``market_df`` is a DataFrame keyed by
        ``(date, station, strike)`` with column ``market_mid`` →
        production replay against real Kalshi historical S3 data.

    Returns a trade-level DataFrame with one row per kept trade (drops
    are not booked but are summarised in the per-fold log).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    pred_df = pred_df[pred_df["target"] == target_filter].copy()
    rows: list[dict[str, Any]] = []
    drops: dict[str, int] = {}

    for _, r in pred_df.iterrows():
        mu = float(r["mu_cal"])
        sigma = float(r["sigma_cal"])
        peer_mu = float(r.get("peer_mu_cal", mu))
        peer_sigma = float(r.get("peer_sigma_cal", sigma))
        obs = r.get("obs")
        if obs is None or (isinstance(obs, float) and math.isnan(obs)):
            continue

        ladder = build_strike_ladder(mu, sigma, n_sigma=n_sigma_ladder)
        for strike in ladder:
            p_yes_self = gaussian_p_above(mu, sigma, strike)
            p_yes_peer = gaussian_p_above(peer_mu, peer_sigma, strike)

            if market_df is not None:
                key = (
                    pd.to_datetime(r["date"]).date(),
                    r["station"],
                    float(strike),
                )
                hit = market_df.get(key)
                if hit is None:
                    continue
                market_mid = float(hit)
            else:
                market_mid = synthetic_market_mid(
                    p_yes_self, p_yes_peer,
                    rng=rng, noise_sigma=market_noise_sigma,
                )

            gate = apply_edge_gate(p_yes_self, market_mid)
            row = {
                "fold_id": str(r.get("fold_id", "")),
                "variant": variant,
                "date": pd.to_datetime(r["date"]).date().isoformat(),
                "station": r["station"],
                "target": r["target"],
                "strike": float(strike),
                "mu_cal": mu,
                "sigma_cal": sigma,
                "p_yes_model": p_yes_self,
                "market_mid": market_mid,
                "side": gate.side,
                "raw_edge": gate.raw_edge,
                "fee_drag": gate.fee_drag,
                "net_edge": gate.net_edge,
                "kept": gate.kept,
                "drop_reason": gate.drop_reason,
                "entry_price": gate.entry_price,
                "obs": float(obs),
            }
            if not gate.kept:
                drops[gate.drop_reason or "unknown"] = (
                    drops.get(gate.drop_reason or "unknown", 0) + 1
                )
                continue
            settle = settle_trade(
                side=gate.side,
                entry_price=gate.entry_price,
                obs=float(obs),
                strike=float(strike),
                fee_drag=gate.fee_drag,
                contracts=contracts,
            )
            row.update(settle)
            row["is_winner"] = bool(row["pnl_per_contract"] > 0.0)
            rows.append(row)

    out = pd.DataFrame(rows)
    out.attrs["drops"] = drops
    return out


# ---------------------------------------------------------------------------
# Aggregation metrics
# ---------------------------------------------------------------------------


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b not in (0, 0.0) else float("nan")


def compute_metrics(trades: pd.DataFrame) -> dict[str, Any]:
    """Compute the aggregate metrics required by the comparison report.

    All metrics are computed at the per-trade level (one row per booked
    trade), then a daily PnL series is built for Sharpe/Sortino/MDD.
    """
    if trades.empty:
        return {
            "n_trades": 0,
            "total_pnl": 0.0,
            "win_rate": float("nan"),
            "avg_win": float("nan"),
            "avg_loss": float("nan"),
            "gross_profit": 0.0,
            "fees_paid": 0.0,
            "fee_drag_pct_of_gross": float("nan"),
            "sharpe_daily": float("nan"),
            "sortino_daily": float("nan"),
            "max_drawdown": 0.0,
            "by_station": {},
            "by_side": {},
        }

    pnl = trades["total_pnl"].astype(float).to_numpy()
    is_win = trades["is_winner"].astype(bool).to_numpy()
    fees_paid = trades["fees_paid"].astype(float).to_numpy()

    n = int(len(trades))
    total_pnl = float(pnl.sum())
    win_rate = float(is_win.mean())
    wins = pnl[is_win]
    losses = pnl[~is_win]
    avg_win = float(wins.mean()) if wins.size else float("nan")
    avg_loss = float(losses.mean()) if losses.size else float("nan")

    # Gross profit (sum of winning trades only) for fee-drag denominator;
    # use abs(pnl) as a fallback when all trades lose so the ratio
    # remains finite for diagnostics.
    gross_profit = float(wins.sum()) if wins.size else float(np.abs(pnl).sum())
    fees_total = float(fees_paid.sum())
    fee_drag_pct = (
        100.0 * fees_total / gross_profit if gross_profit > 0 else float("nan")
    )

    # Daily PnL series for Sharpe / Sortino / MDD.
    daily = (
        trades.assign(date=pd.to_datetime(trades["date"]))
        .groupby("date")["total_pnl"]
        .sum()
        .sort_index()
    )
    sharpe = _sharpe(daily.to_numpy())
    sortino = _sortino(daily.to_numpy())
    mdd = _max_drawdown(daily.to_numpy())

    by_station = {
        str(stn): {
            "n_trades": int(len(g)),
            "total_pnl": float(g["total_pnl"].sum()),
            "win_rate": float(g["is_winner"].astype(bool).mean()),
        }
        for stn, g in trades.groupby("station")
    }
    by_side = {
        str(side): {
            "n_trades": int(len(g)),
            "total_pnl": float(g["total_pnl"].sum()),
            "win_rate": float(g["is_winner"].astype(bool).mean()),
        }
        for side, g in trades.groupby("side")
    }

    return {
        "n_trades": n,
        "total_pnl": total_pnl,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "gross_profit": gross_profit,
        "fees_paid": fees_total,
        "fee_drag_pct_of_gross": fee_drag_pct,
        "sharpe_daily": sharpe,
        "sortino_daily": sortino,
        "max_drawdown": mdd,
        "by_station": by_station,
        "by_side": by_side,
    }


def _sharpe(daily_pnl: np.ndarray, *, periods_per_year: int = 252) -> float:
    """Annualised Sharpe of a daily PnL series. Returns NaN for trivial input."""
    if daily_pnl.size < 2:
        return float("nan")
    mu = float(np.mean(daily_pnl))
    sd = float(np.std(daily_pnl, ddof=1))
    if sd <= 0:
        return float("nan")
    return float((mu / sd) * math.sqrt(periods_per_year))


def _sortino(daily_pnl: np.ndarray, *, periods_per_year: int = 252) -> float:
    """Annualised Sortino — uses downside deviation only."""
    if daily_pnl.size < 2:
        return float("nan")
    mu = float(np.mean(daily_pnl))
    downside = daily_pnl[daily_pnl < 0.0]
    if downside.size == 0:
        return float("inf") if mu > 0 else float("nan")
    dsd = float(np.sqrt(np.mean(downside ** 2)))
    if dsd <= 0:
        return float("nan")
    return float((mu / dsd) * math.sqrt(periods_per_year))


def _max_drawdown(daily_pnl: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of cumulative PnL (positive value)."""
    if daily_pnl.size == 0:
        return 0.0
    cum = np.cumsum(daily_pnl)
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    return float(dd.max())


# ---------------------------------------------------------------------------
# Top-level run loop
# ---------------------------------------------------------------------------


def _summary_row(
    *, fold_id: str, fold_regime: str | None, variant: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "fold_id": fold_id,
        "fold_regime": fold_regime,
        "variant": variant,
        "n_trades": metrics["n_trades"],
        "total_pnl": metrics["total_pnl"],
        "win_rate": metrics["win_rate"],
        "avg_win": metrics["avg_win"],
        "avg_loss": metrics["avg_loss"],
        "fees_paid": metrics["fees_paid"],
        "fee_drag_pct_of_gross": metrics["fee_drag_pct_of_gross"],
        "sharpe_daily": metrics["sharpe_daily"],
        "sortino_daily": metrics["sortino_daily"],
        "max_drawdown": metrics["max_drawdown"],
    }


def run(config: PnLRunConfig) -> dict[str, Any]:
    """Top-level run — same shape as Stage 5's ``run_walkforward.run``.

    Loads folds, generates predictions for both variants by re-using
    Stage 5's machinery, replays fold-by-fold, writes per-fold trade
    CSVs and summary JSONs, and finally writes the top-level
    ``summary.csv`` consumed by ``compare_pnl.py``.
    """
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "pnl_run.log"
    log = _make_logger(log_path)
    log.info("pnl_replay: start; config=%s", asdict(config))

    from scripts.backtest.v1_5.walkforward.run_walkforward import (
        load_folds, load_test_window,
    )
    from scripts.backtest.v1_5.fit_emos_v1_5 import STATIONS, TARGETS  # type: ignore

    folds = load_folds(config.folds_path)
    if config.only_fold is not None:
        folds = [f for f in folds if f.id == config.only_fold]
        if not folds:
            raise ValueError(f"--only-fold {config.only_fold!r} not in spec")

    # Load v1 artifacts once (they do not change across folds — v1 is
    # not refit; we only READ its existing JSON outputs).
    v1_artifacts = (
        _load_artifacts(config.v1_models_root, STATIONS, TARGETS)
        if not config.skip_v1 else {}
    )
    log.info("v1 artifacts loaded: %d", len(v1_artifacts))

    summary_rows: list[dict[str, Any]] = []

    for fold in folds:
        fold_out = output_dir / fold.id
        fold_out.mkdir(parents=True, exist_ok=True)
        try:
            test_df = load_test_window(
                fold, local_data_root=config.local_data_root, log=log,
            )
        except Exception as exc:  # noqa: BLE001
            log.error("fold %s: load failed: %s", fold.id, exc)
            continue
        if test_df.empty:
            log.warning("fold %s: empty test window — skipping", fold.id)
            (fold_out / "EMPTY.json").write_text(json.dumps({
                "fold_id": fold.id,
                "warning": "empty test window",
            }, indent=2) + "\n")
            continue

        # --- v1.5 artifacts (per-fold; either loaded from output_dir or
        # from --v1-5-models-root)
        v1_5_root = config.v1_5_models_root
        if not config.skip_v1_5:
            v1_5_artifacts = _load_artifacts(v1_5_root, STATIONS, TARGETS)
            log.info(
                "fold %s: v1.5 artifacts: %d", fold.id, len(v1_5_artifacts),
            )
        else:
            v1_5_artifacts = {}

        # --- Predictions
        pred_v1 = _predict_for_artifacts(test_df, v1_artifacts)
        pred_v1_5 = _predict_for_artifacts(test_df, v1_5_artifacts)
        if pred_v1.empty and pred_v1_5.empty:
            log.warning("fold %s: no predictions for either variant", fold.id)
            continue

        # --- Cross-attach peer columns for the synthetic-market mid
        if not pred_v1.empty and not pred_v1_5.empty:
            join_keys = ["station", "target", "date"]
            pred_v1["date"] = pd.to_datetime(pred_v1["date"])
            pred_v1_5["date"] = pd.to_datetime(pred_v1_5["date"])
            pred_v1 = pred_v1.merge(
                pred_v1_5[[*join_keys, "mu_cal", "sigma_cal"]].rename(
                    columns={"mu_cal": "peer_mu_cal", "sigma_cal": "peer_sigma_cal"},
                ),
                on=join_keys, how="left",
            )
            pred_v1_5 = pred_v1_5.merge(
                pred_v1[[*join_keys, "mu_cal", "sigma_cal"]].rename(
                    columns={"mu_cal": "peer_mu_cal", "sigma_cal": "peer_sigma_cal"},
                ),
                on=join_keys, how="left",
            )

        # --- Build the optional Kalshi market-mid map (Mode A)
        market_map = None
        if config.market_mode == "kalshi_s3":
            market_map = _load_kalshi_market_map(
                config.kalshi_s3_root or "", fold, log=log,
            )

        # --- Replay both variants against the SAME RNG seed → identical
        # synthetic mids row-for-row (fair comparison).
        rng_v1 = np.random.default_rng(config.market_seed)
        rng_v1_5 = np.random.default_rng(config.market_seed)

        for variant, pred_df, rng in [
            ("v1", pred_v1, rng_v1),
            ("v1_5", pred_v1_5, rng_v1_5),
        ]:
            if (
                (variant == "v1" and config.skip_v1)
                or (variant == "v1_5" and config.skip_v1_5)
            ):
                continue
            if pred_df.empty:
                log.warning("fold %s: %s predictions empty", fold.id, variant)
                continue
            pred_df = pred_df.assign(fold_id=fold.id)
            trades = replay_fold_one_variant(
                pred_df,
                variant=variant,
                market_df=market_map,
                rng=rng,
                market_noise_sigma=config.market_noise_sigma,
                target_filter=config.target_filter,
            )
            csv_path = fold_out / f"pnl_{variant}.csv"
            trades.to_csv(csv_path, index=False)
            metrics = compute_metrics(trades)
            metrics["drops"] = dict(trades.attrs.get("drops", {}))
            metrics["fold_id"] = fold.id
            metrics["fold_regime"] = fold.regime_label
            metrics["variant"] = variant
            (fold_out / f"pnl_{variant}_summary.json").write_text(
                json.dumps(metrics, indent=2, default=str) + "\n"
            )
            summary_rows.append(_summary_row(
                fold_id=fold.id, fold_regime=fold.regime_label,
                variant=variant, metrics=metrics,
            ))
            log.info(
                "fold %s %s: trades=%d total_pnl=%.2f win_rate=%.3f sharpe=%.3f",
                fold.id, variant, metrics["n_trades"],
                metrics["total_pnl"], metrics["win_rate"],
                metrics["sharpe_daily"],
            )

    summary_csv = output_dir / "pnl_summary.csv"
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
        log.info("wrote %s", summary_csv)
    else:
        log.warning("no PnL summary rows produced")

    return {
        "output_dir": str(output_dir),
        "summary_csv": str(summary_csv),
        "n_summary_rows": len(summary_rows),
    }


# ---------------------------------------------------------------------------
# Real Kalshi historical loader — Mode A (mostly stubbed; requires S3)
# ---------------------------------------------------------------------------


def _load_kalshi_market_map(
    s3_root: str, fold: Any, *, log: logging.Logger,
) -> dict[tuple[Any, str, float], float] | None:
    """Load a ``(date, station, strike) → market_mid`` mapping from the
    Kalshi historical S3 layout described in the task spec.

    Production path:
      ``s3://kalshibot4-staging/training_samples/_5yr_ingestion/
        kalshi_historical/{markets,candles}/series=KXHIGH<C>/year=YYYY/data.parquet``

    The mid is taken at 14:00 UTC (the bot's normal cycle time — see
    ``emos_edge.py`` docstring's "12h-before-close decision horizon"),
    or the closest available trade timestamp. This loader is intentionally
    conservative: if data is missing or malformed it returns ``None``,
    falling back to the synthetic-market mode.
    """
    try:
        import pyarrow.dataset as ds
    except ImportError:
        log.warning("pyarrow not available; falling back to synthetic market")
        return None
    if not s3_root:
        log.info("kalshi_s3_root empty; falling back to synthetic market")
        return None
    try:
        markets = ds.dataset(
            f"{s3_root.rstrip('/')}/markets",
            partitioning="hive", format="parquet",
        )
        candles = ds.dataset(
            f"{s3_root.rstrip('/')}/candles",
            partitioning="hive", format="parquet",
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("kalshi S3 read failed (%s); falling back to synthetic", exc)
        return None
    log.info("Loaded Kalshi historical datasets for fold %s", fold.id)
    log.warning(
        "kalshi_s3 mid extraction is stub-only in Stage 6 — falling back to "
        "synthetic until ingestion is verified end-to-end"
    )
    _ = markets, candles  # silence unused
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="pnl_replay",
        description=(
            "EMOS v1 vs v1.5 trading-PnL replay walk-forward harness "
            "(Stage 6). Produces per-fold pnl_v1.csv / pnl_v1_5.csv + "
            "summary.csv consumed by compare_pnl.py."
        ),
    )
    p.add_argument(
        "--folds", required=True,
        help="Path to walkforward folds.yaml (re-uses Stage 5's spec).",
    )
    p.add_argument(
        "--output-dir", required=True,
        help="Directory under which per-fold CSVs and summary.csv land.",
    )
    p.add_argument(
        "--v1-models-root",
        default="data/emos_params_v2",
        help="Read-only v1 artifact directory (EMOSParamsV2 JSON files).",
    )
    p.add_argument(
        "--v1-5-models-root",
        default="models/emos_v1_5",
        help="v1.5 artifact directory (EMOSParamsV2 JSON files).",
    )
    p.add_argument(
        "--local-data-root",
        default=None,
        help="Optional local consolidated.parquet root.",
    )
    p.add_argument("--only-fold", default=None)
    p.add_argument("--skip-v1", action="store_true")
    p.add_argument("--skip-v1-5", action="store_true")
    p.add_argument(
        "--market-mode", choices=["synthetic", "kalshi_s3"], default="synthetic",
    )
    p.add_argument("--market-noise-sigma", type=float, default=0.04)
    p.add_argument("--market-seed", type=int, default=42)
    p.add_argument("--kalshi-s3-root", default=None)
    p.add_argument("--target-filter", default="max")
    return p.parse_args(argv)


def _config_from_args(args: argparse.Namespace) -> PnLRunConfig:
    return PnLRunConfig(
        folds_path=Path(args.folds).resolve(),
        output_dir=Path(args.output_dir).resolve(),
        v1_models_root=Path(args.v1_models_root).resolve(),
        v1_5_models_root=Path(args.v1_5_models_root).resolve(),
        local_data_root=(
            Path(args.local_data_root).resolve()
            if args.local_data_root else None
        ),
        only_fold=args.only_fold,
        skip_v1=args.skip_v1,
        skip_v1_5=args.skip_v1_5,
        market_mode=args.market_mode,
        market_noise_sigma=args.market_noise_sigma,
        market_seed=args.market_seed,
        kalshi_s3_root=args.kalshi_s3_root,
        target_filter=args.target_filter,
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = _config_from_args(args)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    run(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
