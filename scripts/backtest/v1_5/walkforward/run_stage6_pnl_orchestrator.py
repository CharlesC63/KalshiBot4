"""Stage 6 orchestrator — refit v1.5 per-fold (no data leak), reuse v1
artifacts (read-only), apply Stage 6 scaffold's edge gate + replay + metrics,
then add Kelly-0.30 bankroll trajectory layer.

This script intentionally does NOT modify any in-repo scaffold file. It
imports the helpers it needs and runs locally.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

# Repo path + imports
REPO = Path("/home/user/workspace/kb4")
sys.path.insert(0, str(REPO))

from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal, predict_seasonal
from kalshibot4.shared.models import EMOSParamsV2

from scripts.backtest.v1_5.walkforward.run_walkforward import (
    load_folds,
    _load_emos_v2_artifact,
)
from scripts.backtest.v1_5.walkforward.pnl_replay import (
    apply_edge_gate,
    build_strike_ladder,
    settle_trade,
    gaussian_p_above,
    synthetic_market_mid,
    compute_metrics,
    KALSHI_TAKER_FEE,
    MIN_NET_EDGE,
    MAX_EDGE_ABS,
    MID_PROB_LOW,
    MID_PROB_HIGH,
    N_SIGMA_LADDER,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# In-scope 6 stations (KPHL is new — no v1 ref)
STATIONS_IN_SCOPE = ["KNYC", "KMDW", "KMIA", "KDEN", "KLAX", "KPHL"]
V1_STATIONS = ["KNYC", "KMDW", "KMIA", "KDEN", "KLAX"]  # KPHL excluded for v1
TARGETS = ["max", "min"]

CONSOLIDATED_PARQUET = Path(
    "/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5_consolidated.parquet"
)
V1_PARAMS_ROOT = Path(
    "/home/user/workspace/kb4/data/backtest/results/stage1_live_source_d1_refit/params_to_ship"
)
FOLDS_YAML = REPO / "scripts/backtest/v1_5/walkforward/folds.yaml"
OUT_ROOT = Path("/home/user/workspace/kb4_5yr_ingestion/artifacts/stage6_pnl")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# Trading rules (per task spec)
KELLY_FRACTION = 0.30
STARTING_BANKROLL = 1000.0
TARGET_FILTER = "max"  # KXHIGH ↔ daily max
MARKET_SEED = 42
MARKET_NOISE_SIGMA = 0.04

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger("stage6")


# ---------------------------------------------------------------------------
# Per-fold fit
# ---------------------------------------------------------------------------


def load_consolidated_window(df_full: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    df = df_full.copy()
    df["date"] = pd.to_datetime(df["date"])
    mask = (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
    out = df.loc[mask].dropna(subset=["ensemble_mean", "ensemble_std", "obs"]).reset_index(drop=True)
    return out


def fit_v1_5_per_fold(train_df: pd.DataFrame, fitted_date: str) -> dict[tuple[str, str], EMOSParamsV2]:
    """Fit v1.5 EMOS for each in-scope (station, target). Uses shared
    fit_seasonal — same code path as Stage 4."""
    out: dict[tuple[str, str], EMOSParamsV2] = {}
    for station in STATIONS_IN_SCOPE:
        for target in TARGETS:
            grp = train_df[(train_df["station"] == station) & (train_df["target"] == target)].copy()
            if len(grp) < 30:
                LOG.warning("skip %s/%s: only %d samples", station, target, len(grp))
                continue
            grp["date"] = pd.to_datetime(grp["date"])
            doy = grp["date"].dt.dayofyear.to_numpy().astype(int)
            try:
                params = fit_seasonal(
                    ensemble_mean=grp["ensemble_mean"].to_numpy(dtype=float),
                    ensemble_std=grp["ensemble_std"].to_numpy(dtype=float),
                    doy=doy,
                    observations=grp["obs"].to_numpy(dtype=float),
                    station=station,
                    target=target,
                    fitted_date=fitted_date,
                )
                out[(station, target)] = params
            except Exception as exc:
                LOG.exception("fit failed for %s/%s: %s", station, target, exc)
    return out


def load_v1_artifacts() -> dict[tuple[str, str], EMOSParamsV2]:
    out: dict[tuple[str, str], EMOSParamsV2] = {}
    for station in V1_STATIONS:
        for target in TARGETS:
            path = V1_PARAMS_ROOT / f"{station}_{target}.json"
            if path.exists():
                out[(station, target)] = _load_emos_v2_artifact(path)
    return out


# ---------------------------------------------------------------------------
# Prediction helper
# ---------------------------------------------------------------------------


def predict_window(test_df: pd.DataFrame, artifacts: dict[tuple[str, str], EMOSParamsV2]) -> pd.DataFrame:
    if test_df.empty:
        return test_df.assign(mu_cal=[], sigma_cal=[], doy=[])
    out = test_df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["doy"] = out["date"].dt.dayofyear.astype(int)
    mu_cal = np.full(len(out), np.nan)
    sigma_cal = np.full(len(out), np.nan)
    for i, row in out.iterrows():
        params = artifacts.get((row["station"], row["target"]))
        if params is None:
            continue
        mu_i, sig_i = predict_seasonal(
            ensemble_mean=float(row["ensemble_mean"]),
            ensemble_std=float(row["ensemble_std"]),
            doy=int(row["doy"]),
            params=params,
        )
        mu_cal[i] = mu_i
        sigma_cal[i] = sig_i
    out["mu_cal"] = mu_cal
    out["sigma_cal"] = sigma_cal
    out = out.dropna(subset=["mu_cal", "sigma_cal"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Replay one fold for one variant
# ---------------------------------------------------------------------------


def replay_one_variant(
    pred_df: pd.DataFrame,
    peer_df: pd.DataFrame | None,
    *,
    variant: str,
    fold_id: str,
    rng_seed: int,
    starting_bankroll: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (trades_df, equity_df, metrics_with_kelly).

    The function applies the scaffold's gate exactly, books a Kelly-fraction
    sized bet against current bankroll, and walks the bankroll forward.
    """
    rng = np.random.default_rng(rng_seed)
    pred_df = pred_df[pred_df["target"] == TARGET_FILTER].copy()
    if peer_df is not None:
        peer_df = peer_df[peer_df["target"] == TARGET_FILTER].copy()
        peer_df["date"] = pd.to_datetime(peer_df["date"])
        peer_key = peer_df.set_index(["station", "target", "date"])[["mu_cal", "sigma_cal"]]
    else:
        peer_key = None

    pred_df["date"] = pd.to_datetime(pred_df["date"])
    # Sort by date so bankroll trajectory is causal
    pred_df = pred_df.sort_values(["date", "station"]).reset_index(drop=True)

    rows: list[dict] = []
    drops: dict[str, int] = {}

    for _, r in pred_df.iterrows():
        mu = float(r["mu_cal"])
        sigma = float(r["sigma_cal"])
        obs = r.get("obs")
        if obs is None or (isinstance(obs, float) and math.isnan(obs)):
            continue
        # Peer (for synthetic mid)
        if peer_key is not None:
            try:
                peer = peer_key.loc[(r["station"], r["target"], r["date"])]
                peer_mu = float(peer["mu_cal"])
                peer_sigma = float(peer["sigma_cal"])
            except KeyError:
                peer_mu, peer_sigma = mu, sigma
        else:
            peer_mu, peer_sigma = mu, sigma

        ladder = build_strike_ladder(mu, sigma, n_sigma=N_SIGMA_LADDER)
        for strike in ladder:
            p_yes_self = gaussian_p_above(mu, sigma, strike)
            p_yes_peer = gaussian_p_above(peer_mu, peer_sigma, strike)
            market_mid = synthetic_market_mid(
                p_yes_self, p_yes_peer, rng=rng, noise_sigma=MARKET_NOISE_SIGMA,
            )
            gate = apply_edge_gate(p_yes_self, market_mid)
            if not gate.kept:
                drops[gate.drop_reason or "unknown"] = drops.get(gate.drop_reason or "unknown", 0) + 1
                continue
            rows.append({
                "fold_id": fold_id,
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
                "entry_price": gate.entry_price,
                "obs": float(obs),
            })

    trades = pd.DataFrame(rows)
    if trades.empty:
        equity = pd.DataFrame([{"date": None, "bankroll": starting_bankroll, "n_trades_to_date": 0}])
        return trades, equity, {
            "n_trades": 0, "total_pnl": 0.0, "final_bankroll": starting_bankroll,
            "max_drawdown_dollars": 0.0, "max_drawdown_pct": 0.0, "sharpe_daily": float("nan"),
            "win_rate": float("nan"), "drops": drops,
        }

    # Kelly sizing: stake fraction = KELLY_FRACTION * f_kelly_full
    # For a binary contract: f* = (p*b - q)/b where b = (1 - entry)/entry odds
    # We use Kelly fraction of full Kelly capped at 1.0, sized in contracts.
    # IMPORTANT: We size against a FIXED $1000 nominal bankroll (no compounding
    # within fold). With thousands of ladder trades per fold, compounding
    # blows up exponentially because the synthetic market mid is built FROM
    # the model — guaranteeing positive edge across the ladder. Live bot
    # trades a single market per day, not a ladder, so live compounding is
    # bounded. For an apples-to-apples backtest verdict between v1 and v1.5,
    # fixed-nominal sizing is the standard.
    bankroll = starting_bankroll
    equity_rows: list[dict] = [{"date": None, "bankroll": bankroll, "n_trades_to_date": 0}]
    trades_with_pnl: list[dict] = []
    # Process trades in date order (already sorted in rows generation, but ensure)
    trades_sorted = trades.sort_values("date").reset_index(drop=True)
    NOTIONAL = starting_bankroll  # fixed sizing notional
    for _, t in trades_sorted.iterrows():
        p = float(t["p_yes_model"]) if t["side"] == "YES" else 1.0 - float(t["p_yes_model"])
        q = 1.0 - p
        entry = max(float(t["entry_price"]), 1e-3)  # floor to avoid runaway contract counts
        # Odds: contract pays 1.0, costs entry → net win = (1 - entry)/entry per $ at risk
        b = (1.0 - entry) / entry
        f_full = (p * b - q) / max(b, 1e-9)
        f_full = max(0.0, min(1.0, f_full))  # no shorting; cap at full bankroll
        f_kelly = KELLY_FRACTION * f_full
        stake_dollars = NOTIONAL * f_kelly
        # Each contract costs `entry`; choose integer contracts ≥ 0
        contracts = int(stake_dollars / entry) if entry > 0 else 0
        if contracts <= 0:
            # Record skipped trade with zero pnl (sub-Kelly skip)
            row = dict(t)
            row.update({
                "contracts": 0, "stake_dollars": stake_dollars, "f_kelly": f_kelly,
                "pnl_per_contract": 0.0, "total_pnl": 0.0,
                "fees_paid": 0.0, "is_winner": False, "yes_settles": float(t["obs"]) >= float(t["strike"]),
                "bankroll_after": bankroll,
            })
            trades_with_pnl.append(row)
            equity_rows.append({"date": t["date"], "bankroll": bankroll, "n_trades_to_date": len(trades_with_pnl)})
            continue
        settle = settle_trade(
            side=t["side"], entry_price=entry, obs=float(t["obs"]),
            strike=float(t["strike"]), fee_drag=float(t["fee_drag"]),
            contracts=contracts,
        )
        bankroll += settle["total_pnl"]
        row = dict(t)
        row.update(settle)
        row.update({
            "contracts": contracts,
            "stake_dollars": stake_dollars,
            "f_kelly": f_kelly,
            "is_winner": bool(settle["pnl_per_contract"] > 0.0),
            "bankroll_after": bankroll,
        })
        trades_with_pnl.append(row)
        equity_rows.append({"date": t["date"], "bankroll": bankroll, "n_trades_to_date": len(trades_with_pnl)})

    trades_out = pd.DataFrame(trades_with_pnl)
    equity = pd.DataFrame(equity_rows)

    # Metrics
    pnl_series = trades_out["total_pnl"].astype(float).to_numpy()
    final_bk = float(equity["bankroll"].iloc[-1])
    cum = np.cumsum(pnl_series)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    dd = peak - cum
    mdd = float(dd.max()) if dd.size else 0.0
    # bankroll-relative drawdown
    bk_series = equity["bankroll"].to_numpy()
    bk_peak = np.maximum.accumulate(bk_series)
    bk_dd = (bk_peak - bk_series) / np.where(bk_peak > 0, bk_peak, 1.0)
    mdd_pct = float(bk_dd.max()) if bk_dd.size else 0.0

    # Daily PnL for Sharpe
    if not trades_out.empty:
        daily = (
            trades_out.assign(date=pd.to_datetime(trades_out["date"]))
            .groupby("date")["total_pnl"].sum().sort_index()
        ).to_numpy()
        if daily.size >= 2:
            mu_ = float(np.mean(daily))
            sd = float(np.std(daily, ddof=1))
            sharpe = float((mu_ / sd) * math.sqrt(252)) if sd > 0 else float("nan")
        else:
            sharpe = float("nan")
        wins = (trades_out["is_winner"] & (trades_out["contracts"] > 0)).astype(bool).to_numpy()
        booked_mask = (trades_out["contracts"] > 0).to_numpy()
        win_rate = float(wins[booked_mask].mean()) if booked_mask.any() else float("nan")
        n_booked = int(booked_mask.sum())
        avg_pnl_per_trade = float(pnl_series[booked_mask].mean()) if booked_mask.any() else float("nan")
        fees_total = float(trades_out["fees_paid"].astype(float).sum())
    else:
        sharpe = float("nan"); win_rate = float("nan")
        n_booked = 0; avg_pnl_per_trade = float("nan"); fees_total = 0.0

    metrics = {
        "n_gated_trades": int(len(trades_out)),
        "n_booked_trades": n_booked,
        "n_sub_kelly_skipped": int(len(trades_out)) - n_booked,
        "total_pnl": float(pnl_series.sum()),
        "final_bankroll": final_bk,
        "win_rate": win_rate,
        "avg_pnl_per_trade": avg_pnl_per_trade,
        "fees_paid": fees_total,
        "max_drawdown_dollars": mdd,
        "max_drawdown_pct_of_bk_peak": mdd_pct,
        "sharpe_daily": sharpe,
        "drops": drops,
    }
    return trades_out, equity, metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    LOG.info("loading consolidated parquet")
    df_full = pd.read_parquet(CONSOLIDATED_PARQUET)
    LOG.info("rows=%d stations=%s", len(df_full), sorted(df_full["station"].unique()))

    LOG.info("loading folds")
    folds = load_folds(FOLDS_YAML)
    LOG.info("folds=%d", len(folds))

    LOG.info("loading v1 artifacts")
    v1_artifacts = load_v1_artifacts()
    LOG.info("v1 pairs loaded: %d", len(v1_artifacts))

    all_trades_v1 = []
    all_trades_v15 = []
    all_equity_v1 = []
    all_equity_v15 = []
    fold_summary = []

    for fold in folds:
        LOG.info("=== fold %s (%s) ===", fold.id, fold.regime_label)
        LOG.info("  train=%s..%s  test=%s..%s",
                 fold.train_start, fold.train_end, fold.test_start, fold.test_end)
        # Train window: refit v1.5
        train_df = load_consolidated_window(df_full, fold.train_start, fold.train_end)
        LOG.info("  train rows=%d", len(train_df))
        if train_df.empty:
            LOG.warning("  empty train — skipping fold")
            continue
        v15_artifacts = fit_v1_5_per_fold(train_df, fitted_date=fold.train_end)
        LOG.info("  v1.5 fits: %d/%d pairs", len(v15_artifacts), len(STATIONS_IN_SCOPE) * len(TARGETS))

        # Test window
        test_df = load_consolidated_window(df_full, fold.test_start, fold.test_end)
        LOG.info("  test rows=%d", len(test_df))
        if test_df.empty:
            LOG.warning("  empty test — skipping fold")
            continue

        # Predictions
        pred_v1 = predict_window(test_df, v1_artifacts)
        pred_v15 = predict_window(test_df, v15_artifacts)
        LOG.info("  pred rows: v1=%d v1.5=%d", len(pred_v1), len(pred_v15))

        # Replay both — use same RNG seed for fair synthetic mid
        trades_v1, eq_v1, m_v1 = replay_one_variant(
            pred_v1, peer_df=pred_v15, variant="v1",
            fold_id=fold.id, rng_seed=MARKET_SEED,
            starting_bankroll=STARTING_BANKROLL,
        )
        trades_v15, eq_v15, m_v15 = replay_one_variant(
            pred_v15, peer_df=pred_v1, variant="v1_5",
            fold_id=fold.id, rng_seed=MARKET_SEED,
            starting_bankroll=STARTING_BANKROLL,
        )

        if not trades_v1.empty:
            trades_v1["fold_id"] = fold.id
            all_trades_v1.append(trades_v1)
        if not trades_v15.empty:
            trades_v15["fold_id"] = fold.id
            all_trades_v15.append(trades_v15)
        eq_v1["fold_id"] = fold.id; eq_v1["variant"] = "v1"
        eq_v15["fold_id"] = fold.id; eq_v15["variant"] = "v1_5"
        all_equity_v1.append(eq_v1)
        all_equity_v15.append(eq_v15)

        fold_summary.append({
            "fold_id": fold.id, "regime": fold.regime_label,
            "train_window": f"{fold.train_start}..{fold.train_end}",
            "test_window": f"{fold.test_start}..{fold.test_end}",
            **{f"v1_{k}": v for k, v in m_v1.items() if k != "drops"},
            **{f"v1_5_{k}": v for k, v in m_v15.items() if k != "drops"},
            "v1_drops": m_v1["drops"],
            "v1_5_drops": m_v15["drops"],
        })
        LOG.info("  v1   booked=%d pnl=%.2f final_bk=%.2f mdd_pct=%.3f sharpe=%.3f",
                 m_v1["n_booked_trades"], m_v1["total_pnl"], m_v1["final_bankroll"],
                 m_v1["max_drawdown_pct_of_bk_peak"], m_v1["sharpe_daily"])
        LOG.info("  v1.5 booked=%d pnl=%.2f final_bk=%.2f mdd_pct=%.3f sharpe=%.3f",
                 m_v15["n_booked_trades"], m_v15["total_pnl"], m_v15["final_bankroll"],
                 m_v15["max_drawdown_pct_of_bk_peak"], m_v15["sharpe_daily"])

    # ----- Write artifacts -----
    trades_v1_df = pd.concat(all_trades_v1, ignore_index=True) if all_trades_v1 else pd.DataFrame()
    trades_v15_df = pd.concat(all_trades_v15, ignore_index=True) if all_trades_v15 else pd.DataFrame()
    eq_v1_df = pd.concat(all_equity_v1, ignore_index=True) if all_equity_v1 else pd.DataFrame()
    eq_v15_df = pd.concat(all_equity_v15, ignore_index=True) if all_equity_v15 else pd.DataFrame()

    (OUT_ROOT / "v1").mkdir(exist_ok=True, parents=True)
    (OUT_ROOT / "v1_5").mkdir(exist_ok=True, parents=True)

    trades_v1_df.to_parquet(OUT_ROOT / "v1" / "trades.parquet", index=False)
    trades_v15_df.to_parquet(OUT_ROOT / "v1_5" / "trades.parquet", index=False)
    eq_v1_df.to_parquet(OUT_ROOT / "v1" / "equity.parquet", index=False)
    eq_v15_df.to_parquet(OUT_ROOT / "v1_5" / "equity.parquet", index=False)
    pd.DataFrame(fold_summary).to_csv(OUT_ROOT / "fold_summary.csv", index=False)
    (OUT_ROOT / "fold_summary.json").write_text(json.dumps(fold_summary, indent=2, default=str))

    LOG.info("Wrote trades + equity + fold_summary to %s", OUT_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
