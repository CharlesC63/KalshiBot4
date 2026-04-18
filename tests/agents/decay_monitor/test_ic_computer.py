"""Unit tests for `decay_monitor.ic_computer`.

Covers the live IC math (Spearman), the <10-trade gating, the degenerate
constant-input case, and the state classification transitions.
"""

from __future__ import annotations

from kalshibot4.agents.decay_monitor.ic_computer import (
    MIN_TRADES_FOR_IC,
    compare_to_baseline,
    compute_live_ic,
)
from kalshibot4.shared.models import TradeRecord


def _trade(
    trade_id: str,
    contribution: float,
    outcome: str,
    *,
    signal_id: str = "sig_a",
) -> TradeRecord:
    return TradeRecord(
        trade_id=trade_id,
        ticker="KXHIGHNY-25JAN01-T50",
        station="KNYC",
        side="buy_yes",
        action="close",
        price_cents=55,
        contracts=10,
        filled_at_utc="2026-04-18T12:00:00+00:00",
        conviction=75,
        edge_pct=0.05,
        signal_contributions={signal_id: contribution},
        settlement_outcome=outcome,  # type: ignore[arg-type]
    )


def test_compute_live_ic_returns_none_below_threshold():
    trades = [_trade(f"t{i}", float(i), "win") for i in range(MIN_TRADES_FOR_IC - 1)]
    assert compute_live_ic("sig_a", trades) is None


def test_compute_live_ic_skips_pending_and_push():
    # 9 settled + 5 unsettled → 9 valid, below threshold → None.
    wins = [_trade(f"w{i}", float(i), "win") for i in range(9)]
    pending = [_trade(f"p{i}", float(i), "pending") for i in range(3)]
    pushes = [_trade(f"x{i}", float(i), "push") for i in range(2)]
    assert compute_live_ic("sig_a", wins + pending + pushes) is None


def test_compute_live_ic_strong_positive_correlation():
    # High contribution -> win, low contribution -> loss. With all wins
    # tied at outcome=+1 and all losses tied at -1, Spearman hits ~0.87
    # (Pearson-on-ranks with heavy ties caps below 1.0), still well
    # above the 0.5 baseline-decay threshold.
    trades = []
    for i in range(5):
        trades.append(_trade(f"w{i}", 1.0 + i, "win"))
    for i in range(5):
        trades.append(_trade(f"l{i}", -1.0 - i, "loss"))
    ic = compute_live_ic("sig_a", trades)
    assert ic is not None
    assert ic > 0.8


def test_compute_live_ic_strong_negative_correlation():
    # High contribution -> loss (signal inverted).
    trades = []
    for i in range(5):
        trades.append(_trade(f"w{i}", 1.0 + i, "loss"))
    for i in range(5):
        trades.append(_trade(f"l{i}", -1.0 - i, "win"))
    ic = compute_live_ic("sig_a", trades)
    assert ic is not None
    assert ic < -0.8


def test_compute_live_ic_constant_predictions_returns_zero():
    trades = [
        _trade(f"w{i}", 0.5, "win" if i % 2 == 0 else "loss") for i in range(MIN_TRADES_FOR_IC)
    ]
    ic = compute_live_ic("sig_a", trades)
    assert ic == 0.0


def test_compute_live_ic_missing_signal_contribution_filtered():
    # sig_a has plenty of data; sig_b appears on zero trades → None.
    trades = [_trade(f"w{i}", float(i), "win") for i in range(MIN_TRADES_FOR_IC)]
    assert compute_live_ic("sig_b", trades) is None


def test_compare_to_baseline_healthy_when_above_ratio():
    # live_ic >= 0.5 * baseline → healthy.
    assert compare_to_baseline(live_ic=0.08, baseline_ic=0.10) == "healthy"
    assert compare_to_baseline(live_ic=0.10, baseline_ic=0.10) == "healthy"


def test_compare_to_baseline_decayed_when_below_ratio():
    # live_ic = 0.04 < 0.5 * 0.10 = 0.05 → decayed.
    assert compare_to_baseline(live_ic=0.04, baseline_ic=0.10) == "decayed"


def test_compare_to_baseline_critical_when_strongly_negative():
    assert compare_to_baseline(live_ic=-0.35, baseline_ic=0.10) == "critical"
    # Exactly at magnitude threshold (0.3) is NOT yet critical.
    assert compare_to_baseline(live_ic=-0.30, baseline_ic=0.10) == "decayed"


def test_compare_to_baseline_small_negative_is_not_critical():
    # IC = -0.1, |IC| < 0.3 magnitude floor. With positive baseline this
    # is well below 0.5 * baseline → decayed.
    assert compare_to_baseline(live_ic=-0.10, baseline_ic=0.10) == "decayed"


def test_compare_to_baseline_none_baseline_treats_mild_as_healthy():
    # Baseline unknown. A modest positive or small negative IC has nothing
    # to compare to and should NOT trigger a decay scale-down.
    assert compare_to_baseline(live_ic=0.02, baseline_ic=None) == "healthy"
    assert compare_to_baseline(live_ic=-0.10, baseline_ic=None) == "healthy"


def test_compare_to_baseline_none_baseline_still_criticals_on_inverted():
    # But a strongly inverted signal is critical regardless of baseline.
    assert compare_to_baseline(live_ic=-0.5, baseline_ic=None) == "critical"


def test_compare_to_baseline_nonpositive_baseline_treated_as_unknown():
    # Baseline <= 0 means the miner never found edge — don't scale down.
    assert compare_to_baseline(live_ic=-0.05, baseline_ic=0.0) == "healthy"
