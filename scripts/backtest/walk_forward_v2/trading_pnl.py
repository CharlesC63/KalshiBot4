"""Trading-PnL harness for the KB4 walk-forward v2 rebuild.

Replays the live bot's edge gate against a synthetic-orderbook of Kalshi fills,
producing per-fold fee-adjusted EV (mean + LCB-2σ), realized PnL, drawdown,
and trade count. Read-only against ``emos_edge.py`` / ``conviction.py`` /
``MAX_EDGE_ABS=0.20`` / ``mid_prob<0.15`` / ``MIN_EDGE_PCT=0.03`` — those
constants are pinned here so a unit test can verify they stay in sync with
the live config.

Two operating modes
-------------------
1. **Production replay** (Stage 3+). When a real Kalshi fills/settlements
   pair is on disk (defaults: ``/tmp/kalshi_all_fills.json``,
   ``/tmp/kalshi_all_settlements.json``), the harness shells out to the
   already-validated ``scripts.backtest.replay_fills`` driver and reads its
   output parquet. This guarantees the §4.3 binding-mode numbers are
   reproduced exactly (gate (a) hit rate, gate (d) EV LCB-2σ).

2. **Stub fixture** (Stage 1a unit tests). When given a list of synthetic
   fill dicts (or an empty list), the harness runs the same edge-gate +
   settlement logic in-process. This lets the test suite exercise the
   gate without needing the production fills JSON.

The two modes share their gate logic via :func:`apply_edge_gate`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Constants pinned to match the live bot. Tested for drift in
# tests/backtest/test_walk_forward_v2/test_constants.py.
# ---------------------------------------------------------------------------

MAX_EDGE_ABS: float = 0.20  # see src/kalshibot4/shared/alpha/signals/emos_edge.py
MIN_EDGE_PCT: float = 0.03  # see src/kalshibot4/shared/config/settings.py
MID_PROB_LOW: float = 0.15  # see §4.3 spec: mid_prob<0.15 filter
MID_PROB_HIGH: float = 1.0 - MID_PROB_LOW
EPSILON: float = 1e-6

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FILLS = Path("/tmp/kalshi_all_fills.json")
DEFAULT_SETTLEMENTS = Path("/tmp/kalshi_all_settlements.json")
DEFAULT_ALPHA_WEIGHTS = Path("/tmp/working_baseline_20260504.json")


@dataclass
class TradingPnLReport:
    """Container for trading-PnL harness outputs (one fold or one corpus)."""

    n_trades: int
    realized_pnl: float
    mean_ev: float
    sem_ev: float
    lcb_2sigma_ev: float
    max_drawdown: float
    per_fold: pd.DataFrame
    replay_path: Path | None = None
    summary: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Edge-gate logic (Mode 2 — stub fixture)
# ---------------------------------------------------------------------------


def gaussian_p_above(mu: float, sigma: float, strike: float) -> float:
    sigma = max(float(sigma), EPSILON)
    return float(1.0 - norm.cdf((strike - mu) / sigma))


def gaussian_p_between(
    mu: float, sigma: float, strike: float, halfwidth: float = 0.5
) -> float:
    sigma = max(float(sigma), EPSILON)
    lo = (strike - halfwidth - mu) / sigma
    hi = (strike + halfwidth - mu) / sigma
    return float(norm.cdf(hi) - norm.cdf(lo))


def apply_edge_gate(
    p_yes_model: float,
    p_market: float,
    *,
    side: str = "YES",
    min_edge_pct: float = MIN_EDGE_PCT,
    max_edge_abs: float = MAX_EDGE_ABS,
    mid_prob_low: float = MID_PROB_LOW,
    mid_prob_high: float = MID_PROB_HIGH,
) -> tuple[bool, float, str | None]:
    """Run the live bot's edge gate. Returns (kept, edge, drop_reason).

    Logic (matches the live bot, re-implemented locally so this harness has
    zero runtime coupling to ``emos_edge.py``):

    * ``edge`` = ``p_yes_model − p_market`` for YES, ``(1 − p_yes_model) − p_market``
      for NO.
    * Drop if ``|edge| < MIN_EDGE_PCT`` (insufficient edge).
    * Drop if ``|edge| > MAX_EDGE_ABS`` (suspiciously large — likely model bug).
    * Drop if ``mid_prob_low ≤ p_yes_model ≤ mid_prob_high`` is *false* —
      i.e. the §4.3 ``mid_prob<0.15`` filter rejects forecasts in the model's
      tails (where calibration is least trustworthy). Wait — the spec
      reads ``mid_prob<0.15`` as a REJECT threshold meaning "drop trades
      where mid_prob is below 0.15", so the actual filter is
      ``mid_prob_low ≤ p_yes_model ≤ mid_prob_high``. Both endpoints are
      treated as REJECT zones (under-confident).
    """
    if side == "YES":
        edge = p_yes_model - p_market
    elif side == "NO":
        edge = (1.0 - p_yes_model) - p_market
    else:
        raise ValueError(f"Unsupported side {side!r}")

    if abs(edge) < min_edge_pct:
        return False, float(edge), "edge_below_min"
    if abs(edge) > max_edge_abs:
        return False, float(edge), "edge_above_max"
    if not (mid_prob_low <= p_yes_model <= mid_prob_high):
        return False, float(edge), "mid_prob_extreme"
    return True, float(edge), None


# ---------------------------------------------------------------------------
# Stub fixture replay (Mode 2 — used for unit tests)
# ---------------------------------------------------------------------------


def stub_replay(
    fills: list[dict[str, Any]],
    *,
    fee_cents_per_contract: float = 1.0,
) -> pd.DataFrame:
    """Replay a list of synthetic fills under the edge gate.

    Each ``fill`` dict needs:
      ``date``, ``station``, ``target``, ``strike``, ``strike_type``,
      ``mu_cal``, ``sigma_cal``, ``p_market``, ``side``, ``count_fp``,
      ``settlement`` (1.0 if YES, 0.0 if NO, None if not yet settled).

    Returns a DataFrame with one row per fill (kept or dropped) suitable for
    aggregation in the same shape as ``replay_fills.py``.
    """
    rows: list[dict[str, Any]] = []
    for f in fills:
        strike_type = str(f.get("strike_type", "above"))
        if strike_type == "above":
            p_yes = gaussian_p_above(
                float(f["mu_cal"]), float(f["sigma_cal"]), float(f["strike"])
            )
        else:
            p_yes = gaussian_p_between(
                float(f["mu_cal"]), float(f["sigma_cal"]), float(f["strike"])
            )
        kept, edge, drop_reason = apply_edge_gate(
            p_yes_model=p_yes,
            p_market=float(f["p_market"]),
            side=str(f.get("side", "YES")),
        )
        count_fp = float(f.get("count_fp", 1.0))
        settlement = f.get("settlement")
        is_winner: bool | None
        pnl_net_fees = 0.0
        if not kept or settlement is None:
            is_winner = None if settlement is None else bool(settlement >= 0.5)
        else:
            payout_yes = 1.0 if settlement >= 0.5 else 0.0
            if str(f.get("side", "YES")) == "YES":
                pnl_per_contract = payout_yes - float(f.get("p_market", 0.0))
            else:
                pnl_per_contract = (1.0 - payout_yes) - float(f.get("p_market", 0.0))
            fee = fee_cents_per_contract / 100.0
            pnl_net_fees = (pnl_per_contract - fee) * count_fp
            is_winner = pnl_per_contract > 0
        rows.append(
            {
                "date": f["date"],
                "station": f["station"],
                "target": f["target"],
                "strike": float(f["strike"]),
                "strike_type": strike_type,
                "side": f.get("side", "YES"),
                "p_yes_model": p_yes,
                "p_market": float(f["p_market"]),
                "edge": edge,
                "count_fp": count_fp,
                "kept": kept,
                "drop_reason": drop_reason,
                "pnl_net_fees_dollars": pnl_net_fees,
                "is_winner": is_winner,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Production replay (Mode 1 — wraps replay_fills.py)
# ---------------------------------------------------------------------------


def run_production_replay(
    *,
    predictions_path: Path,
    fills_path: Path = DEFAULT_FILLS,
    settlements_path: Path = DEFAULT_SETTLEMENTS,
    alpha_weights_path: Path = DEFAULT_ALPHA_WEIGHTS,
    output_dir: Path,
    kelly_fraction: float = 0.30,
    min_edge: float = 0.05,
    fee_cents_per_contract: float = 1.0,
) -> Path:
    """Shell out to ``scripts.backtest.replay_fills`` to produce the parquet.

    We re-use the validated production driver verbatim — that's the point of
    Stage 1a's "harness reproduces §4.3 numbers within ±0.01" requirement.
    The harness adds no new fill-replay logic in this mode.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "replay_results.parquet"
    summary_path = output_dir / "replay_summary.json"
    cmd = [
        sys.executable,
        "-m",
        "scripts.backtest.replay_fills",
        "--fills",
        str(fills_path),
        "--settlements",
        str(settlements_path),
        "--predictions",
        str(predictions_path),
        "--alpha-weights",
        str(alpha_weights_path),
        "--output",
        str(output_path),
        "--summary-output",
        str(summary_path),
        "--kelly-fraction",
        str(kelly_fraction),
        "--min-edge",
        str(min_edge),
        "--fee-cents-per-contract",
        str(fee_cents_per_contract),
    ]
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    return output_path


# ---------------------------------------------------------------------------
# Aggregation (shared by both modes)
# ---------------------------------------------------------------------------


def aggregate_pnl(
    replay: pd.DataFrame,
    *,
    fold_col: str | None = None,
) -> TradingPnLReport:
    """Compute per-fold and overall PnL stats from a replay DataFrame.

    ``replay`` must have at least: ``count_fp``, ``pnl_net_fees_dollars``,
    ``is_winner``. If ``fold_col`` is supplied, it is used to compute the
    per-fold table.
    """
    df = replay.copy()
    df = df[df["is_winner"].notna()].copy()
    cf = df["count_fp"].astype(float).to_numpy()
    pnl = df["pnl_net_fees_dollars"].astype(float).to_numpy()
    valid = (cf > 0) & np.isfinite(pnl) & np.isfinite(cf)
    ev = pnl[valid] / cf[valid]
    n = int(ev.size)
    realized = float(pnl[valid].sum()) if n else 0.0
    mean_ev = float(np.mean(ev)) if n else float("nan")
    std_ev = float(np.std(ev, ddof=1)) if n > 1 else 0.0
    sem = std_ev / math.sqrt(n) if n > 0 else float("nan")
    lcb = mean_ev - 2.0 * sem if n > 0 else float("nan")
    cum = np.cumsum(pnl[valid])
    max_dd = float((np.maximum.accumulate(cum) - cum).max()) if n else 0.0

    per_fold = pd.DataFrame()
    if fold_col is not None and fold_col in df.columns:
        rows: list[dict[str, Any]] = []
        for fold, sub in df.groupby(fold_col):
            cf_f = sub["count_fp"].astype(float).to_numpy()
            pnl_f = sub["pnl_net_fees_dollars"].astype(float).to_numpy()
            v_f = (cf_f > 0) & np.isfinite(pnl_f) & np.isfinite(cf_f)
            ev_f = pnl_f[v_f] / cf_f[v_f]
            nf = int(ev_f.size)
            mef = float(np.mean(ev_f)) if nf else float("nan")
            sdf = float(np.std(ev_f, ddof=1)) if nf > 1 else 0.0
            sem_f = sdf / math.sqrt(nf) if nf else float("nan")
            rows.append(
                {
                    "fold": fold,
                    "n": nf,
                    "realized_pnl": float(pnl_f[v_f].sum()) if nf else 0.0,
                    "mean_ev": mef,
                    "sem": sem_f,
                    "lcb_2sigma": (mef - 2.0 * sem_f) if nf else float("nan"),
                }
            )
        per_fold = pd.DataFrame(rows)

    return TradingPnLReport(
        n_trades=n,
        realized_pnl=realized,
        mean_ev=mean_ev,
        sem_ev=sem,
        lcb_2sigma_ev=lcb,
        max_drawdown=max_dd,
        per_fold=per_fold,
        summary={"std_ev": std_ev},
    )


# ---------------------------------------------------------------------------
# Top-level entry
# ---------------------------------------------------------------------------


def compute_trading_pnl(
    *,
    predictions_path: Path | None = None,
    stub_fills: list[dict[str, Any]] | None = None,
    fills_path: Path = DEFAULT_FILLS,
    settlements_path: Path = DEFAULT_SETTLEMENTS,
    alpha_weights_path: Path = DEFAULT_ALPHA_WEIGHTS,
    output_dir: Path | None = None,
    fold_col: str | None = None,
) -> TradingPnLReport:
    """Top-level entry — auto-selects production vs stub mode.

    Selection rules:

    * If ``stub_fills`` is provided, use the stub path. (Tests do this.)
    * Else if ``predictions_path`` and the production fills/settlements files
      all exist, shell out to the production replay driver.
    * Else raise — the caller must pick a mode explicitly.
    """
    if stub_fills is not None:
        replay_df = stub_replay(stub_fills)
        report = aggregate_pnl(replay_df, fold_col=fold_col)
        return report

    if predictions_path is None:
        raise ValueError(
            "compute_trading_pnl: must supply either stub_fills or predictions_path"
        )

    for label, path in [
        ("predictions", predictions_path),
        ("fills", fills_path),
        ("settlements", settlements_path),
        ("alpha_weights", alpha_weights_path),
    ]:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"compute_trading_pnl ({label}): {path} not found — "
                f"either provide a stub_fills fixture or run Stage 3 to land "
                f"the Kalshi historical markets parquet."
            )

    out_dir = output_dir or REPO_ROOT / "data/backtest/results/walk_forward_v2_replay"
    parquet_path = run_production_replay(
        predictions_path=Path(predictions_path),
        fills_path=Path(fills_path),
        settlements_path=Path(settlements_path),
        alpha_weights_path=Path(alpha_weights_path),
        output_dir=out_dir,
    )
    replay_df = pd.read_parquet(parquet_path)
    report = aggregate_pnl(replay_df, fold_col=fold_col)
    report.replay_path = parquet_path
    summary_path = out_dir / "replay_summary.json"
    if summary_path.exists():
        with open(summary_path) as fh:
            report.summary["replay_summary"] = json.load(fh)
    return report
