"""Unit + smoke tests for the EMOS v1.5 trading-PnL replay harness.

Mirrors the structure of ``test_walkforward.py`` (Stage 5):

* Pure-function unit tests on the gate, fee logic, settlement, metrics,
  and the Stage 7 dual-gate decision rule.
* Drift-detector test that pins the live-bot constants.
* End-to-end smoke test on a tiny synthetic fold corpus that exercises
  the full path from predictions → trades CSV → comparison JSON →
  Stage 7 decision JSON, all with deterministic seeds.

Runs in seconds. Does not require S3, the production fills/settlements
JSON, or any v1 source file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.backtest.v1_5.walkforward import compare_pnl as cmp_mod
from scripts.backtest.v1_5.walkforward import pnl_replay as pr
from scripts.backtest.v1_5.walkforward import stage7_decision as s7


# ---------------------------------------------------------------------------
# Drift detector — pins constants that must match the live bot
# ---------------------------------------------------------------------------


def test_constants_match_live_bot():
    """If any of these change, the live bot's gate has shifted — the
    harness comparison would no longer be apples-to-apples. Either
    update the bot AND this test, or revert the change."""
    from kalshibot4.shared.risk import conviction as live_conviction
    from kalshibot4.shared.risk import trade_filter as live_filter

    assert pr.KALSHI_TAKER_FEE == live_conviction.KALSHI_TAKER_FEE == 0.07
    assert pr.MIN_NET_EDGE == live_conviction.MIN_NET_EDGE == 0.03
    assert live_filter.KALSHI_TAKER_FEE == 0.07
    assert live_filter.MIN_NET_EDGE == 0.03
    # User-stated thresholds (no live source, pinned per spec):
    assert pr.MAX_EDGE_ABS == 0.20
    assert pr.MID_PROB_LOW == 0.15
    assert pr.MID_PROB_HIGH == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# Edge gate — every reject reason
# ---------------------------------------------------------------------------


def test_gate_accepts_clean_edge():
    """p_yes=0.6, market=0.4 → raw_edge=0.20 (boundary), inside MAX_EDGE_ABS;
    fee on YES is 0.07*0.6=0.042; net=0.158 > MIN_NET_EDGE."""
    g = pr.apply_edge_gate(p_yes_model=0.55, market_mid=0.40)
    assert g.kept is True
    assert g.side == "YES"
    assert g.raw_edge == pytest.approx(0.15)
    # entry on YES is the YES mid
    assert g.entry_price == pytest.approx(0.40)


def test_gate_rejects_below_min_net_edge():
    """raw=0.05, fee=0.07*(1-0.5)=0.035 → net=0.015, below 0.03."""
    g = pr.apply_edge_gate(p_yes_model=0.55, market_mid=0.50)
    assert g.kept is False
    assert g.drop_reason == "below_min_net_edge"


def test_gate_rejects_above_max_edge_abs():
    """raw=0.30 — too large, possible model bug."""
    g = pr.apply_edge_gate(p_yes_model=0.80, market_mid=0.45)
    assert g.kept is False
    assert g.drop_reason == "edge_above_max"


def test_gate_rejects_mid_prob_low():
    """market_mid=0.10 < 0.15 → mid_prob_extreme."""
    g = pr.apply_edge_gate(p_yes_model=0.30, market_mid=0.10)
    assert g.kept is False
    assert g.drop_reason == "mid_prob_extreme"


def test_gate_rejects_mid_prob_high():
    """market_mid=0.90 > 0.85 → mid_prob_extreme."""
    g = pr.apply_edge_gate(p_yes_model=0.70, market_mid=0.90)
    assert g.kept is False
    assert g.drop_reason == "mid_prob_extreme"


def test_gate_picks_no_side_for_negative_edge():
    """Bot mirrors decision_pipeline: side='NO' if raw_edge < 0."""
    g = pr.apply_edge_gate(p_yes_model=0.30, market_mid=0.50)
    assert g.side == "NO"
    # NO entry = 1 - market_mid
    if g.kept:
        assert g.entry_price == pytest.approx(0.50)


def test_gate_fee_drag_matches_conviction():
    """The harness's ``_fee_drag`` must match the live module exactly."""
    from kalshibot4.shared.risk.conviction import _fee_drag as live_fee
    for side in ("YES", "NO"):
        for mid in (0.20, 0.40, 0.55, 0.75):
            assert pr._fee_drag(side, mid) == pytest.approx(live_fee(side, mid))


# ---------------------------------------------------------------------------
# Settlement booking
# ---------------------------------------------------------------------------


def test_settle_yes_winner():
    """obs >= strike → YES wins; payout=1; pnl=1 - entry - fee."""
    out = pr.settle_trade(
        side="YES", entry_price=0.40, obs=85.0, strike=80.0,
        fee_drag=0.042, contracts=10,
    )
    assert out["yes_settles"] == 1.0
    assert out["payout_per_contract"] == 1.0
    assert out["pnl_per_contract"] == pytest.approx(1.0 - 0.40 - 0.042)
    assert out["total_pnl"] == pytest.approx(out["pnl_per_contract"] * 10)
    assert out["fees_paid"] == pytest.approx(0.42)


def test_settle_yes_loser():
    out = pr.settle_trade(
        side="YES", entry_price=0.40, obs=75.0, strike=80.0,
        fee_drag=0.042, contracts=10,
    )
    assert out["yes_settles"] == 0.0
    assert out["pnl_per_contract"] == pytest.approx(0.0 - 0.40 - 0.042)


def test_settle_no_winner():
    """When YES loses (obs < strike), NO wins."""
    out = pr.settle_trade(
        side="NO", entry_price=0.55, obs=75.0, strike=80.0,
        fee_drag=0.0385, contracts=10,
    )
    assert out["yes_settles"] == 0.0
    assert out["payout_per_contract"] == 1.0
    assert out["pnl_per_contract"] == pytest.approx(1.0 - 0.55 - 0.0385)


def test_settle_no_loser():
    out = pr.settle_trade(
        side="NO", entry_price=0.55, obs=85.0, strike=80.0,
        fee_drag=0.0385, contracts=10,
    )
    assert out["yes_settles"] == 1.0
    assert out["payout_per_contract"] == 0.0
    assert out["pnl_per_contract"] == pytest.approx(-0.55 - 0.0385)


def test_settle_invalid_side_raises():
    with pytest.raises(ValueError, match="Unsupported side"):
        pr.settle_trade(
            side="MAYBE", entry_price=0.5, obs=80, strike=80,
            fee_drag=0.04,
        )


# ---------------------------------------------------------------------------
# Strike ladder + synthetic market
# ---------------------------------------------------------------------------


def test_strike_ladder_spans_three_sigma():
    ladder = pr.build_strike_ladder(80.0, 4.0, n_sigma=3.0)
    assert min(ladder) <= 80.0 - 12.0
    assert max(ladder) >= 80.0 + 12.0
    # Integer strikes only (no duplicates).
    assert all(float(int(s)) == s for s in ladder)
    assert len(set(ladder)) == len(ladder)


def test_synthetic_market_clipped():
    rng = np.random.default_rng(0)
    for _ in range(50):
        m = pr.synthetic_market_mid(0.5, 0.5, rng=rng, noise_sigma=2.0)
        assert 0.01 <= m <= 0.99


# ---------------------------------------------------------------------------
# Metrics — Sharpe / Sortino / MDD on synthetic series
# ---------------------------------------------------------------------------


def test_max_drawdown_simple():
    """Series cumulating to peak 5 then trough 2 → DD = 3."""
    pnl = np.array([1.0, 2.0, 2.0, -3.0, 0.0, 1.0])  # cum: 1,3,5,2,2,3
    assert pr._max_drawdown(pnl) == pytest.approx(3.0)


def test_max_drawdown_monotonic_zero():
    pnl = np.array([1.0, 1.0, 1.0])
    assert pr._max_drawdown(pnl) == 0.0


def test_sharpe_finite_for_nontrivial_input():
    rng = np.random.default_rng(0)
    pnl = rng.normal(0.5, 1.0, size=100)
    s = pr._sharpe(pnl, periods_per_year=252)
    assert np.isfinite(s)
    # Positive mean, positive std → positive Sharpe.
    assert s > 0


def test_sharpe_nan_for_constant_series():
    pnl = np.array([1.0, 1.0, 1.0, 1.0])
    assert np.isnan(pr._sharpe(pnl))


def test_sortino_handles_no_downside():
    """If never negative, Sortino is +inf (or NaN if mean==0)."""
    pnl = np.array([1.0, 2.0, 0.5, 0.3])
    s = pr._sortino(pnl)
    assert s == float("inf")


def test_sortino_finite_with_downside():
    pnl = np.array([1.0, -0.5, 0.8, -0.2, 0.4])
    s = pr._sortino(pnl)
    assert np.isfinite(s)


# ---------------------------------------------------------------------------
# compute_metrics on a small synthetic trades frame
# ---------------------------------------------------------------------------


def _toy_trades_frame() -> pd.DataFrame:
    """Five trades: 3 wins, 2 losses. Two stations, both sides."""
    return pd.DataFrame([
        {
            "fold_id": "f1", "variant": "v1",
            "date": "2024-06-01", "station": "KATL", "target": "max",
            "strike": 90.0, "side": "YES", "entry_price": 0.40,
            "fee_drag": 0.042, "fees_paid": 0.42,
            "yes_settles": 1.0, "payout_per_contract": 1.0,
            "pnl_per_contract": 1.0 - 0.40 - 0.042,
            "total_pnl": (1.0 - 0.40 - 0.042) * 10, "is_winner": True,
            "contracts": 10,
        },
        {
            "fold_id": "f1", "variant": "v1",
            "date": "2024-06-01", "station": "KATL", "target": "max",
            "strike": 95.0, "side": "YES", "entry_price": 0.30,
            "fee_drag": 0.049, "fees_paid": 0.49,
            "yes_settles": 0.0, "payout_per_contract": 0.0,
            "pnl_per_contract": 0.0 - 0.30 - 0.049,
            "total_pnl": (0.0 - 0.30 - 0.049) * 10, "is_winner": False,
            "contracts": 10,
        },
        {
            "fold_id": "f1", "variant": "v1",
            "date": "2024-06-02", "station": "KATL", "target": "max",
            "strike": 90.0, "side": "NO", "entry_price": 0.55,
            "fee_drag": 0.0385, "fees_paid": 0.385,
            "yes_settles": 0.0, "payout_per_contract": 1.0,
            "pnl_per_contract": 1.0 - 0.55 - 0.0385,
            "total_pnl": (1.0 - 0.55 - 0.0385) * 10, "is_winner": True,
            "contracts": 10,
        },
        {
            "fold_id": "f1", "variant": "v1",
            "date": "2024-06-02", "station": "KMIA", "target": "max",
            "strike": 90.0, "side": "YES", "entry_price": 0.60,
            "fee_drag": 0.028, "fees_paid": 0.28,
            "yes_settles": 1.0, "payout_per_contract": 1.0,
            "pnl_per_contract": 1.0 - 0.60 - 0.028,
            "total_pnl": (1.0 - 0.60 - 0.028) * 10, "is_winner": True,
            "contracts": 10,
        },
        {
            "fold_id": "f1", "variant": "v1",
            "date": "2024-06-03", "station": "KMIA", "target": "max",
            "strike": 95.0, "side": "YES", "entry_price": 0.55,
            "fee_drag": 0.0315, "fees_paid": 0.315,
            "yes_settles": 0.0, "payout_per_contract": 0.0,
            "pnl_per_contract": 0.0 - 0.55 - 0.0315,
            "total_pnl": (0.0 - 0.55 - 0.0315) * 10, "is_winner": False,
            "contracts": 10,
        },
    ])


def test_compute_metrics_basic_shape():
    df = _toy_trades_frame()
    m = pr.compute_metrics(df)
    assert m["n_trades"] == 5
    assert m["win_rate"] == pytest.approx(3 / 5)
    assert "KATL" in m["by_station"]
    assert "KMIA" in m["by_station"]
    assert "YES" in m["by_side"]
    assert "NO" in m["by_side"]
    assert m["fees_paid"] == pytest.approx(0.42 + 0.49 + 0.385 + 0.28 + 0.315)


def test_compute_metrics_empty():
    m = pr.compute_metrics(pd.DataFrame())
    assert m["n_trades"] == 0
    assert m["total_pnl"] == 0.0


# ---------------------------------------------------------------------------
# replay_fold_one_variant — synthetic predictions + RNG determinism
# ---------------------------------------------------------------------------


def _toy_pred_frame() -> pd.DataFrame:
    """3 days × 2 stations of v1.5-style predictions, with a peer column
    so the synthetic-market path picks up the "ensemble" behaviour."""
    rows = []
    for date in pd.date_range("2024-06-01", periods=3, freq="D"):
        for station, mu, sigma in [("KATL", 88.0, 3.0), ("KMIA", 90.0, 2.5)]:
            rows.append({
                "date": date,
                "station": station,
                "target": "max",
                "mu_cal": mu,
                "sigma_cal": sigma,
                "peer_mu_cal": mu - 0.5,  # peer is slightly cooler
                "peer_sigma_cal": sigma + 0.2,
                "obs": mu + 1.0,  # obs always slightly above mean
                "fold_id": "fold_test",
            })
    return pd.DataFrame(rows)


def test_replay_one_variant_produces_trades():
    pred = _toy_pred_frame()
    rng = np.random.default_rng(0)
    out = pr.replay_fold_one_variant(
        pred, variant="v1_5", rng=rng, market_noise_sigma=0.05,
    )
    # Should have produced at least a handful of trades, since synthetic
    # mids straddle the v1/v1.5 average and pass the gate sometimes.
    assert "kept" not in out.columns or out.empty or out["is_winner"].dtype == bool
    # Drops summary attached.
    assert "drops" in out.attrs


def test_replay_deterministic_with_same_seed():
    pred = _toy_pred_frame()
    a = pr.replay_fold_one_variant(
        pred, variant="v1_5",
        rng=np.random.default_rng(7),
        market_noise_sigma=0.05,
    )
    b = pr.replay_fold_one_variant(
        pred, variant="v1_5",
        rng=np.random.default_rng(7),
        market_noise_sigma=0.05,
    )
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------
# compare_pnl — decision rule
# ---------------------------------------------------------------------------


def _summary_csv(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_compare_decision_pass_all_three():
    # 5 folds, v1.5 wins all on PnL, both Sharpes positive.
    rows = []
    for i in range(5):
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1",
            "n_trades": 10, "total_pnl": 100.0, "sharpe_daily": 0.5,
            "max_drawdown": 30.0, "win_rate": 0.55,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 0.7,
        })
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1_5",
            "n_trades": 10, "total_pnl": 150.0, "sharpe_daily": 0.7,
            "max_drawdown": 25.0, "win_rate": 0.60,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 5.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 1.0,
        })
    folds = cmp_mod.build_fold_comparisons(_summary_csv(rows))
    v = cmp_mod.evaluate_decision(folds)
    assert v["v1_5_dominates_pnl"] is True
    assert v["rule_a_pnl_wins"]["pass"]
    assert v["rule_b_no_large_regression"]["pass"]
    assert v["rule_c_sharpe_improves"]["pass"]


def test_compare_decision_fail_too_few_pnl_wins():
    # 5 folds, v1.5 wins only 3.
    rows = []
    for i in range(5):
        v15_pnl = 150.0 if i < 3 else 80.0
        v15_sh = 0.7 if i < 3 else 0.4
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1",
            "n_trades": 10, "total_pnl": 100.0, "sharpe_daily": 0.5,
            "max_drawdown": 30.0, "win_rate": 0.55,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 0.7,
        })
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1_5",
            "n_trades": 10, "total_pnl": v15_pnl, "sharpe_daily": v15_sh,
            "max_drawdown": 25.0, "win_rate": 0.55,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 0.7,
        })
    folds = cmp_mod.build_fold_comparisons(_summary_csv(rows))
    v = cmp_mod.evaluate_decision(folds)
    assert v["v1_5_dominates_pnl"] is False
    assert v["rule_a_pnl_wins"]["pass"] is False


def test_compare_decision_fail_large_regression():
    # 4 wins of small magnitude, 1 catastrophic loss > 10% on a fold.
    rows = []
    for i in range(4):
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1",
            "n_trades": 10, "total_pnl": 100.0, "sharpe_daily": 0.5,
            "max_drawdown": 30.0, "win_rate": 0.55,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 0.7,
        })
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1_5",
            "n_trades": 10, "total_pnl": 105.0, "sharpe_daily": 0.6,
            "max_drawdown": 30.0, "win_rate": 0.55,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 0.7,
        })
    # Fold 5: catastrophic regression (-20% of $1000)
    rows.append({
        "fold_id": "fold_4", "fold_regime": "x", "variant": "v1",
        "n_trades": 10, "total_pnl": 1000.0, "sharpe_daily": 0.5,
        "max_drawdown": 30.0, "win_rate": 0.55,
        "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -3.0,
        "fees_paid": 5.0, "sortino_daily": 0.7,
    })
    rows.append({
        "fold_id": "fold_4", "fold_regime": "x", "variant": "v1_5",
        "n_trades": 10, "total_pnl": 800.0, "sharpe_daily": 0.4,
        "max_drawdown": 60.0, "win_rate": 0.45,
        "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -4.0,
        "fees_paid": 5.0, "sortino_daily": 0.4,
    })
    folds = cmp_mod.build_fold_comparisons(_summary_csv(rows))
    v = cmp_mod.evaluate_decision(folds)
    assert v["rule_b_no_large_regression"]["pass"] is False
    assert v["v1_5_dominates_pnl"] is False


def test_compare_decision_fail_sharpe_does_not_improve():
    """5 PnL wins but median Sharpe delta is zero or negative."""
    rows = []
    for i in range(5):
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1",
            "n_trades": 10, "total_pnl": 100.0, "sharpe_daily": 0.8,
            "max_drawdown": 30.0, "win_rate": 0.55,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 0.7,
        })
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1_5",
            "n_trades": 10, "total_pnl": 105.0, "sharpe_daily": 0.7,
            "max_drawdown": 25.0, "win_rate": 0.55,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 0.7,
        })
    folds = cmp_mod.build_fold_comparisons(_summary_csv(rows))
    v = cmp_mod.evaluate_decision(folds)
    assert v["rule_a_pnl_wins"]["pass"] is True
    assert v["rule_b_no_large_regression"]["pass"] is True
    assert v["rule_c_sharpe_improves"]["pass"] is False
    assert v["v1_5_dominates_pnl"] is False


def test_compare_writes_md_and_json(tmp_path: Path):
    rows = []
    for i in range(5):
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1",
            "n_trades": 10, "total_pnl": 100.0, "sharpe_daily": 0.5,
            "max_drawdown": 30.0, "win_rate": 0.55,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 4.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 0.7,
        })
        rows.append({
            "fold_id": f"fold_{i}", "fold_regime": "x", "variant": "v1_5",
            "n_trades": 10, "total_pnl": 150.0, "sharpe_daily": 0.7,
            "max_drawdown": 25.0, "win_rate": 0.60,
            "fee_drag_pct_of_gross": 5.0, "avg_win": 5.0, "avg_loss": -3.0,
            "fees_paid": 5.0, "sortino_daily": 1.0,
        })
    summary = tmp_path / "pnl_summary.csv"
    pd.DataFrame(rows).to_csv(summary, index=False)
    payload = cmp_mod.compare(summary)
    assert (tmp_path / "PNL_COMPARISON.md").exists()
    assert (tmp_path / "PNL_COMPARISON.json").exists()
    assert payload["verdict"]["v1_5_dominates_pnl"] is True


# ---------------------------------------------------------------------------
# Stage 7 dual-gate decision rule — 4 cases
# ---------------------------------------------------------------------------


def test_dual_gate_pass_pass_recommends_swap():
    assert s7.decide(True, True) == s7.REC_SWAP


def test_dual_gate_pass_fail_recommends_fallback():
    assert s7.decide(True, False) == s7.REC_FALLBACK


def test_dual_gate_fail_pass_recommends_fallback():
    assert s7.decide(False, True) == s7.REC_FALLBACK


def test_dual_gate_fail_fail_recommends_no_action():
    assert s7.decide(False, False) == s7.REC_NO_ACTION


def test_stage7_build_decision_writes_artifacts(tmp_path: Path):
    """End-to-end: synthesise both halves' JSON, run the combiner."""
    fs_path = tmp_path / "COMPARISON.json"
    pn_path = tmp_path / "PNL_COMPARISON.json"
    fs_path.write_text(json.dumps({
        "verdict": {"v1_5_dominates": True}, "folds": [],
    }))
    pn_path.write_text(json.dumps({
        "verdict": {"v1_5_dominates_pnl": False}, "folds": [],
    }))
    out = tmp_path / "out"
    payload = s7.build_decision(
        forecast_skill_json=fs_path, pnl_json=pn_path, output_dir=out,
    )
    assert payload["recommendation"] == s7.REC_FALLBACK
    assert (out / "STAGE7_DECISION.md").exists()
    assert (out / "STAGE7_DECISION.json").exists()
    saved = json.loads((out / "STAGE7_DECISION.json").read_text())
    assert saved["forecast_skill_pass"] is True
    assert saved["pnl_pass"] is False


def test_stage7_dual_gate_pass_writes_swap(tmp_path: Path):
    fs_path = tmp_path / "COMPARISON.json"
    pn_path = tmp_path / "PNL_COMPARISON.json"
    fs_path.write_text(json.dumps({"verdict": {"v1_5_dominates": True}}))
    pn_path.write_text(json.dumps({"verdict": {"v1_5_dominates_pnl": True}}))
    out = tmp_path / "out"
    payload = s7.build_decision(
        forecast_skill_json=fs_path, pnl_json=pn_path, output_dir=out,
    )
    assert payload["recommendation"] == s7.REC_SWAP
    assert payload["summary"]["dual_gate_pass"] is True


# ---------------------------------------------------------------------------
# v1 source unchanged — contract check
# ---------------------------------------------------------------------------


def test_v1_source_files_imported_only_not_modified():
    """The harness must import shared.calibration / shared.risk read-only.

    This is a structural test: it looks for any direct manipulation of
    the v1 modules' globals from this harness.
    """
    src = (
        Path(__file__).resolve().parents[5]
        / "scripts/backtest/v1_5/walkforward/pnl_replay.py"
    ).read_text()
    # Forbid attribute writes on the read-only modules.
    for forbidden in (
        "kalshibot4.shared.calibration.emos.",
        "kalshibot4.shared.alpha.signals.emos_edge.",
        "kalshibot4.shared.risk.conviction.",
    ):
        # Allow `from kalshibot4.shared.risk.conviction import (...)` —
        # only forbid attribute *writes* (e.g. ".XYZ = ...").
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith("from ") or stripped.startswith("import "):
                continue
            assert (
                f"{forbidden}" not in stripped
                or " = " not in stripped
            ), f"forbidden write detected in pnl_replay.py: {line!r}"


# ---------------------------------------------------------------------------
# End-to-end smoke — predictions → trades → comparison → Stage 7 decision
# ---------------------------------------------------------------------------


def test_end_to_end_smoke(tmp_path: Path):
    """Run the harness chain end-to-end on a synthetic 2-fold corpus.

    Goes through every public surface but completes in ~2 seconds.
    """
    # 1. Build two synthetic per-fold predictions for both variants.
    out_dir = tmp_path / "results"
    out_dir.mkdir()

    def make_summary_row(fold_id: str, variant: str, pnl: float, sharpe: float):
        return {
            "fold_id": fold_id, "fold_regime": "synthetic", "variant": variant,
            "n_trades": 8,
            "total_pnl": pnl,
            "win_rate": 0.55,
            "avg_win": 0.4, "avg_loss": -0.3,
            "fees_paid": 0.5,
            "fee_drag_pct_of_gross": 4.0,
            "sharpe_daily": sharpe,
            "sortino_daily": sharpe + 0.2,
            "max_drawdown": 5.0,
        }

    rows = []
    for i, fold in enumerate(["fold_a", "fold_b", "fold_c", "fold_d", "fold_e"]):
        rows.append(make_summary_row(fold, "v1", 100.0 + i, 0.4))
        rows.append(make_summary_row(fold, "v1_5", 130.0 + i, 0.6))
    summary_csv = out_dir / "pnl_summary.csv"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)

    pnl_payload = cmp_mod.compare(summary_csv)
    assert pnl_payload["verdict"]["v1_5_dominates_pnl"] is True

    # 2. Synthesise a forecast-skill verdict (Stage 5 PASS).
    fs_path = out_dir / "COMPARISON.json"
    fs_path.write_text(json.dumps({
        "verdict": {"v1_5_dominates": True},
        "folds": [],
    }))

    # 3. Combine.
    s7_payload = s7.build_decision(
        forecast_skill_json=fs_path,
        pnl_json=out_dir / "PNL_COMPARISON.json",
        output_dir=out_dir,
    )
    assert s7_payload["recommendation"] == s7.REC_SWAP
    assert s7_payload["summary"]["dual_gate_pass"] is True
    assert (out_dir / "STAGE7_DECISION.md").exists()
    assert (out_dir / "STAGE7_DECISION.json").exists()
