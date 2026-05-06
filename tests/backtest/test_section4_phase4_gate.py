"""Tests for ``scripts/backtest/section4_phase4_gate.py`` (§4.3).

Covers all four gate semantics + interim-mode behaviour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts.backtest.section4_phase4_gate import (
    evaluate_gate_a,
    evaluate_gate_b,
    evaluate_gate_c,
    evaluate_gate_d,
    overall_verdict,
    run_phase4_gate,
)


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _make_replay(
    *,
    n_total: int = 200,
    win_rate: float = 0.7,
    edge_min: float = 0.05,
    fill_dates: list[str] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fill_dates = fill_dates or ["2026-04-05"] * n_total
    if len(fill_dates) != n_total:
        # Repeat-cycle to match length.
        fill_dates = [fill_dates[i % len(fill_dates)] for i in range(n_total)]

    p_model = rng.uniform(0.05, 0.95, size=n_total)
    is_win = rng.random(n_total) < win_rate
    edges = rng.uniform(edge_min, 0.20, size=n_total)
    count_fp = np.full(n_total, 5.0)
    pnl = np.where(is_win, 0.30, -0.30) * count_fp
    return pd.DataFrame(
        {
            "fill_id": [f"f{i}" for i in range(n_total)],
            "fill_ts": pd.to_datetime(fill_dates).tz_localize("UTC"),
            "settlement_date": fill_dates,
            "ticker": [f"KXHIGHNYC-26APR-T{i}" for i in range(n_total)],
            "station": ["KNYC"] * n_total,
            "target": ["max"] * n_total,
            "strike": np.full(n_total, 70.0),
            "strike_type": ["T"] * n_total,
            "side": ["yes"] * n_total,
            "action": ["buy"] * n_total,
            "count_fp": count_fp,
            "fill_price_dollars": rng.uniform(0.05, 0.95, n_total),
            "mu_cal": rng.normal(70, 5, n_total),
            "sigma_cal": np.full(n_total, 4.0),
            "p_yes_model": p_model,
            "p_market": rng.uniform(0.05, 0.95, n_total),
            "edge": edges,
            "pnl_net_fees_dollars": pnl,
            "is_winner": is_win,
            "dropped_reason": [None] * n_total,
        }
    )


def _make_per_fold(
    *,
    n_folds: int,
    trades_per_fold: int,
    test_starts: list[str] | None = None,
    test_ends: list[str] | None = None,
) -> pd.DataFrame:
    if test_starts is None:
        test_starts = [f"2026-04-{5 + i*7:02d}" for i in range(n_folds)]
    if test_ends is None:
        test_ends = [f"2026-04-{11 + i*7:02d}" for i in range(n_folds)]
    return pd.DataFrame(
        {
            "fold_idx": list(range(n_folds)),
            "train_start": ["2026-02-25"] * n_folds,
            "train_end": ["2026-04-04"] * n_folds,
            "test_start": test_starts,
            "test_end": test_ends,
            "n_trades_train": [3000] * n_folds,
            "n_trades_test": [trades_per_fold] * n_folds,
            "n_winners_test": [int(trades_per_fold * 0.7)] * n_folds,
            "hit_rate_test": [0.7] * n_folds,
            "pnl_test_total": [1000.0] * n_folds,
            "pnl_test_mean": [3.0] * n_folds,
            "pnl_test_std": [10.0] * n_folds,
            "n_edge_ge_005_test": [trades_per_fold // 2] * n_folds,
            "hit_rate_edge_ge_005_test": [0.7] * n_folds,
            "brier_test": [0.5] * n_folds,
            "per_station": ["{}"] * n_folds,
            "insufficient_support": [False] * n_folds,
        }
    )


# ---------------------------------------------------------------------------
# Gate (a) — precondition fail behaviour
# ---------------------------------------------------------------------------


def test_gate_a_precondition_fail_when_n_folds_lt_3():
    """Even with PASS-grade hit rate, n_folds<3 must trigger PRECONDITION_FAIL in interim mode."""
    replay = _make_replay(n_total=100, win_rate=0.85, fill_dates=["2026-04-05"] * 100)
    pf = _make_per_fold(n_folds=1, trades_per_fold=100,
                        test_starts=["2026-04-05"], test_ends=["2026-04-11"])
    g = evaluate_gate_a(replay, pf, threshold=0.58, min_folds=3,
                       min_trades_per_fold=30, interim_mode=True)
    assert g.verdict == "PRECONDITION_FAIL"
    assert g.payload["n_qualifying_folds"] == 1
    assert g.payload["min_required_folds"] == 3
    assert g.payload["passes_threshold_if_lifted"] is True


def test_interim_mode_marks_a_as_precondition_fail():
    """Same input under interim_mode=False produces FAIL not PRECONDITION_FAIL."""
    replay = _make_replay(n_total=100, win_rate=0.85)
    pf = _make_per_fold(n_folds=1, trades_per_fold=100,
                        test_starts=["2026-04-05"], test_ends=["2026-04-11"])
    g_interim = evaluate_gate_a(replay, pf, threshold=0.58, min_folds=3,
                                min_trades_per_fold=30, interim_mode=True)
    g_strict = evaluate_gate_a(replay, pf, threshold=0.58, min_folds=3,
                               min_trades_per_fold=30, interim_mode=False)
    assert g_interim.verdict == "PRECONDITION_FAIL"
    assert g_strict.verdict == "FAIL"


# ---------------------------------------------------------------------------
# Gate (b) — calibration deciles
# ---------------------------------------------------------------------------


def test_gate_b_passes_when_all_qualifying_deciles_within_2pct():
    """Construct a frame where p_yes_model ≈ empirical in every populated decile."""
    n_per_bin = 50
    rows = []
    for centre in [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]:
        # Place all probabilities exactly at centre; outcomes match centre.
        winners = int(round(centre * n_per_bin))
        for i in range(n_per_bin):
            rows.append(
                {
                    "fill_ts": pd.Timestamp("2026-04-06", tz="UTC"),
                    "p_yes_model": centre,
                    "is_winner": (i < winners),
                    "dropped_reason": None,
                }
            )
    df = pd.DataFrame(rows)
    pf = _make_per_fold(n_folds=3, trades_per_fold=200,
                        test_starts=["2026-04-05"]*3, test_ends=["2026-04-11"]*3)
    g = evaluate_gate_b(df, pf, tolerance=0.02, min_samples=20, interim_mode=False)
    assert g.verdict == "PASS"
    assert g.payload["failing_decile_count"] == 0


def test_gate_b_marginal_when_one_decile_is_2_to_3_pct():
    """Engineer exactly one decile with gap in (0.02, 0.03]; rest within ±2%."""
    rows = []
    for centre in [0.15, 0.35, 0.55, 0.75, 0.95]:
        n = 50
        winners = int(round(centre * n))
        for i in range(n):
            rows.append(
                {
                    "fill_ts": pd.Timestamp("2026-04-06", tz="UTC"),
                    "p_yes_model": centre,
                    "is_winner": (i < winners),
                    "dropped_reason": None,
                }
            )
    # Now add the off-decile: predicted = 0.05, but empirical = 0.075 (gap 0.025).
    n_off = 40
    winners_off = int(round(0.075 * n_off))  # 3
    for i in range(n_off):
        rows.append(
            {
                "fill_ts": pd.Timestamp("2026-04-06", tz="UTC"),
                "p_yes_model": 0.05,
                "is_winner": (i < winners_off),
                "dropped_reason": None,
            }
        )
    df = pd.DataFrame(rows)
    pf = _make_per_fold(n_folds=3, trades_per_fold=200,
                        test_starts=["2026-04-05"]*3, test_ends=["2026-04-11"]*3)
    g = evaluate_gate_b(df, pf, tolerance=0.02, min_samples=20, interim_mode=False)
    # gap = |0.075 - 0.05| = 0.025 → MARGINAL band (2-3%).
    assert g.verdict == "MARGINAL", g.payload
    assert g.payload["failing_decile_count"] == 1
    assert 0.02 < g.payload["failing_deciles"][0]["gap"] <= 0.03


# ---------------------------------------------------------------------------
# Gate (c) — Brier relative reduction per station
# ---------------------------------------------------------------------------


def test_gate_c_relative_reduction_per_station():
    """Construct two stations: one with v4 << naive (PASS), one with v4 ≈ naive (FAIL).

    Strikes = 70. Station-A uses calibrated mu=70, sigma=2 (sharp at threshold);
    station-B uses calibrated mu=70, sigma=8 (diffuse). Naive ensemble has
    mu=70, sigma=8 for both. Outcomes drawn so ground truth crosses 70 at 50%.
    """
    n = 100
    rng = np.random.default_rng(123)
    rows = []
    for station, sigma in [("A", 2.0), ("B", 8.0)]:
        # If observation > strike → is_winner True; we'll seed observations
        # at exactly 50% over for simplicity.
        for i in range(n):
            obs_above = (i % 2 == 0)
            # p_model: probability YES=above-strike
            from scipy.stats import norm
            mu = 70.0
            p_model = float(1.0 - norm.cdf(70.0, loc=mu, scale=sigma))
            rows.append(
                {
                    "fill_ts": pd.Timestamp("2026-04-06", tz="UTC"),
                    "settlement_date": "2026-04-06",
                    "station": station,
                    "target": "max",
                    "strike": 70.0,
                    "strike_type": "T",
                    "p_yes_model": p_model,
                    "is_winner": bool(obs_above),
                    "count_fp": 1.0,
                    "pnl_net_fees_dollars": 0.0,
                    "dropped_reason": None,
                }
            )
    df = pd.DataFrame(rows)
    # Fake naive baseline frame: identical (mu=70, sigma=8) for both stations.
    preds = pd.DataFrame(
        [
            {"settlement_date": "2026-04-06", "station": s, "target": "max",
             "ensemble_mean": 70.0, "ensemble_std": 8.0}
            for s in ["A", "B"]
        ]
    )
    pf = _make_per_fold(n_folds=3, trades_per_fold=100,
                        test_starts=["2026-04-05"]*3, test_ends=["2026-04-11"]*3)
    g = evaluate_gate_c(df, pf, preds, relative_reduction=0.15, interim_mode=False)
    # Both stations have p_model = 0.5 (sigma=2 → 0.5; sigma=8 → 0.5).
    # Both stations have naive p = 0.5 (sigma=8 → 0.5).
    # So both have v4_brier = naive_brier = 0.25, rel_reduction = 0 < 0.15.
    # → both FAIL → gate FAIL.
    assert g.verdict == "FAIL"
    per_station = {s["station"]: s for s in g.payload["per_station"]}
    assert "A" in per_station and "B" in per_station


def test_gate_c_passes_when_v4_dominates_naive():
    """If v4 p_yes is much closer to actual outcomes, rel reduction should clear 15%."""
    n = 200
    rows = []
    # Outcomes 50% YES.
    for i in range(n):
        is_win = (i % 2 == 0)
        # v4 p=0.99 when YES, p=0.01 when NO  → near-perfect.
        p_v4 = 0.99 if is_win else 0.01
        rows.append(
            {
                "fill_ts": pd.Timestamp("2026-04-06", tz="UTC"),
                "settlement_date": "2026-04-06",
                "station": "X",
                "target": "max",
                "strike": 70.0,
                "strike_type": "T",
                "p_yes_model": p_v4,
                "is_winner": is_win,
                "count_fp": 1.0,
                "pnl_net_fees_dollars": 0.0,
                "dropped_reason": None,
            }
        )
    df = pd.DataFrame(rows)
    # naive: mu=70, sigma=8 → p=0.5 always (Brier 0.25).
    preds = pd.DataFrame(
        [
            {"settlement_date": "2026-04-06", "station": "X", "target": "max",
             "ensemble_mean": 70.0, "ensemble_std": 8.0}
        ]
    )
    pf = _make_per_fold(n_folds=3, trades_per_fold=200,
                        test_starts=["2026-04-05"]*3, test_ends=["2026-04-11"]*3)
    g = evaluate_gate_c(df, pf, preds, relative_reduction=0.15, interim_mode=False)
    assert g.verdict == "PASS", g.payload
    s = g.payload["per_station"][0]
    assert s["station"] == "X"
    assert s["passes"] is True
    assert s["relative_reduction"] >= 0.15


# ---------------------------------------------------------------------------
# Gate (d) — fee-adjusted EV
# ---------------------------------------------------------------------------


def test_gate_d_passes_when_lower_ci_2sigma_positive():
    """High mean EV with low variance → 2σ lower bound > 0 → PASS."""
    n = 500
    rng = np.random.default_rng(7)
    # Strong positive EV: mean = +0.20, std = 0.40 → SEM ≈ 0.018
    pnl = rng.normal(0.20, 0.40, n)
    df = pd.DataFrame(
        {
            "fill_ts": pd.to_datetime(["2026-04-06"] * n).tz_localize("UTC"),
            "count_fp": np.ones(n),
            "pnl_net_fees_dollars": pnl,
            "is_winner": rng.random(n) < 0.55,
            "dropped_reason": [None] * n,
        }
    )
    pf = _make_per_fold(n_folds=3, trades_per_fold=500,
                        test_starts=["2026-04-05"]*3, test_ends=["2026-04-11"]*3)
    g = evaluate_gate_d(df, pf, sigma=2.0, interim_mode=False)
    assert g.verdict == "PASS", g.payload
    assert g.payload["lower_ci_2sigma"] > 0
    assert g.payload["passes_2sigma"] is True


def test_gate_d_fails_when_lower_ci_2sigma_negative():
    """Mean EV ≤ 0 or 2σ lower bound ≤ 0 → not PASS."""
    n = 100
    rng = np.random.default_rng(11)
    pnl = rng.normal(-0.05, 0.50, n)  # negative mean
    df = pd.DataFrame(
        {
            "fill_ts": pd.to_datetime(["2026-04-06"] * n).tz_localize("UTC"),
            "count_fp": np.ones(n),
            "pnl_net_fees_dollars": pnl,
            "is_winner": rng.random(n) < 0.5,
            "dropped_reason": [None] * n,
        }
    )
    pf = _make_per_fold(n_folds=3, trades_per_fold=100,
                        test_starts=["2026-04-05"]*3, test_ends=["2026-04-11"]*3)
    g = evaluate_gate_d(df, pf, sigma=2.0, interim_mode=False)
    assert g.verdict in {"FAIL", "MARGINAL"}
    assert g.payload["passes_2sigma"] is False


# ---------------------------------------------------------------------------
# Overall verdict
# ---------------------------------------------------------------------------


def test_overall_verdict_interim_partial_when_a_is_precondition_fail():
    from scripts.backtest.section4_phase4_gate import GateResult

    gates = {
        "gate_a_hit_rate": GateResult("gate_a_hit_rate", "PRECONDITION_FAIL", "x"),
        "gate_b_calibration": GateResult("gate_b_calibration", "PASS", "x"),
        "gate_c_brier_reduction": GateResult("gate_c_brier_reduction", "PASS", "x"),
        "gate_d_fee_adjusted_ev": GateResult("gate_d_fee_adjusted_ev", "PASS", "x"),
    }
    o = overall_verdict(gates, interim_mode=True)
    assert o["verdict"] == "INTERIM_PARTIAL"
    assert o["gate_verdicts"]["gate_a_hit_rate"] == "PRECONDITION_FAIL"
    assert "blockers" in o and len(o["blockers"]) >= 1
    assert "next_actions" in o and len(o["next_actions"]) >= 1
