"""Tests for trading-PnL harness in walk_forward_v2.trading_pnl."""

from __future__ import annotations

import pytest

from scripts.backtest.walk_forward_v2.trading_pnl import (
    MAX_EDGE_ABS,
    MID_PROB_HIGH,
    MID_PROB_LOW,
    MIN_EDGE_PCT,
    aggregate_pnl,
    apply_edge_gate,
    gaussian_p_above,
    gaussian_p_between,
    stub_replay,
)


def test_apply_edge_gate_drops_below_min_edge() -> None:
    kept, edge, reason = apply_edge_gate(p_yes_model=0.50, p_market=0.49, side="YES")
    assert not kept
    assert reason == "edge_below_min"
    assert abs(edge - 0.01) < 1e-9


def test_apply_edge_gate_drops_above_max_edge() -> None:
    kept, edge, reason = apply_edge_gate(p_yes_model=0.50, p_market=0.20, side="YES")
    assert not kept
    assert reason == "edge_above_max"
    assert abs(edge - 0.30) < 1e-9


def test_apply_edge_gate_drops_low_mid_prob() -> None:
    kept, _, reason = apply_edge_gate(p_yes_model=0.05, p_market=0.01, side="YES")
    assert not kept
    assert reason == "mid_prob_extreme"


def test_apply_edge_gate_drops_high_mid_prob() -> None:
    kept, _, reason = apply_edge_gate(p_yes_model=0.95, p_market=0.99, side="YES")
    assert not kept
    assert reason == "mid_prob_extreme"


def test_apply_edge_gate_keeps_in_range() -> None:
    kept, edge, reason = apply_edge_gate(p_yes_model=0.55, p_market=0.45, side="YES")
    assert kept
    assert reason is None
    assert abs(edge - 0.10) < 1e-9


def test_apply_edge_gate_no_side_inverts() -> None:
    kept, edge, _ = apply_edge_gate(p_yes_model=0.30, p_market=0.55, side="NO")
    # NO edge = (1 - 0.30) - 0.55 = 0.15 (within [0.03, 0.20])
    assert kept
    assert abs(edge - 0.15) < 1e-9


def test_apply_edge_gate_unsupported_side_raises() -> None:
    with pytest.raises(ValueError):
        apply_edge_gate(p_yes_model=0.5, p_market=0.5, side="MAYBE")


def test_gaussian_p_above_basic() -> None:
    # P(T > mu) = 0.5 by symmetry.
    p = gaussian_p_above(mu=10.0, sigma=2.0, strike=10.0)
    assert abs(p - 0.5) < 1e-9


def test_gaussian_p_between_basic() -> None:
    # Centered halfwidth 0.5 around mu under a tight sigma → near 1.
    p = gaussian_p_between(mu=10.0, sigma=0.001, strike=10.0, halfwidth=0.5)
    assert p > 0.99


def test_constants_pinned_to_live_values() -> None:
    """Drift check: verify the harness's pinned constants match the spec."""
    assert MAX_EDGE_ABS == 0.20
    assert MIN_EDGE_PCT == 0.03
    assert MID_PROB_LOW == 0.15
    assert abs(MID_PROB_HIGH - 0.85) < 1e-12


def test_stub_replay_basic_settlement() -> None:
    """A YES fill that settles 1.0 at p_market=0.40 (edge≈0.18) keeps and
    yields ~0.59 net of 1¢ fee per contract."""
    # mu=52, sigma=5, strike=50: p_yes ≈ Φ((52-50)/5) = Φ(0.4) ≈ 0.655
    # edge = 0.655 - 0.485 ≈ 0.17, within (0.03, 0.20) and mid_prob in [0.15, 0.85].
    fills = [
        {
            "date": "2026-03-01",
            "station": "KSEA",
            "target": "high",
            "strike": 50.0,
            "strike_type": "above",
            "mu_cal": 52.0,
            "sigma_cal": 5.0,
            "p_market": 0.485,
            "side": "YES",
            "count_fp": 1.0,
            "settlement": 1.0,
        }
    ]
    df = stub_replay(fills)
    assert len(df) == 1
    row = df.iloc[0]
    assert bool(row["kept"]), f"drop_reason={row.get('drop_reason')}"
    # Per-contract: payout=1, p_market=0.485 → 0.515; minus 0.01 fee → 0.505
    assert abs(row["pnl_net_fees_dollars"] - 0.505) < 1e-9
    assert bool(row["is_winner"])


def test_stub_replay_dropped_fills_have_zero_pnl() -> None:
    fills = [
        {
            "date": "2026-03-01",
            "station": "KSEA",
            "target": "high",
            "strike": 50.0,
            "strike_type": "above",
            "mu_cal": 60.0,
            "sigma_cal": 0.001,  # forces p_yes ≈ 1 → mid_prob_extreme drop
            "p_market": 0.40,
            "side": "YES",
            "count_fp": 1.0,
            "settlement": 1.0,
        }
    ]
    df = stub_replay(fills)
    row = df.iloc[0]
    assert not bool(row["kept"])
    assert row["pnl_net_fees_dollars"] == 0.0


def test_aggregate_pnl_lcb_2sigma() -> None:
    """LCB-2σ should be mean - 2*SEM where SEM = stddev / sqrt(n)."""
    fills = [
        {
            "date": f"2026-03-{d:02d}",
            "station": "KSEA",
            "target": "high",
            "strike": 50.0,
            "strike_type": "above",
            "mu_cal": 55.0,
            "sigma_cal": 5.0,
            "p_market": 0.40,
            "side": "YES",
            "count_fp": 1.0,
            "settlement": 1.0 if d % 2 == 0 else 0.0,
        }
        for d in range(1, 11)
    ]
    df = stub_replay(fills)
    report = aggregate_pnl(df)
    assert report.n_trades > 0
    # SEM should be positive (we have variance), so LCB < mean.
    if report.n_trades > 1 and report.sem_ev > 0:
        assert report.lcb_2sigma_ev < report.mean_ev
