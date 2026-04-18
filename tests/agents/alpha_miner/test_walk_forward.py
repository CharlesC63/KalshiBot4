"""Unit tests for `agents.alpha_miner.walk_forward`.

Covers:
- IC sign/magnitude on synthetic trades with a planted correlation
- Edge: <10 samples returns 0.0
- Edge: pending trades are skipped (not counted as 0)
- Edge: constant contributions or constant outcomes return 0.0
- `update_weights` normalization, clip-negative, all-zero fallback,
  all-negative fallback, new-signal backfill.
"""

from __future__ import annotations

from typing import Literal

import pytest

from kalshibot4.agents.alpha_miner.walk_forward import (
    MIN_TRADES_FOR_IC,
    compute_all_ics,
    compute_signal_ic,
    update_weights,
)
from kalshibot4.shared.models import AlphaWeightRecord, TradeRecord

Outcome = Literal["win", "loss", "push", "pending"]


def _make_trade(
    trade_id: str,
    contribution: float,
    outcome: Outcome,
    signal_id: str = "sig_a",
) -> TradeRecord:
    return TradeRecord(
        trade_id=trade_id,
        ticker="KXHIGHNY-T85",
        station="KNYC",
        side="buy_yes",
        action="open",
        price_cents=45,
        contracts=5,
        filled_at_utc="2026-04-18T12:00:00+00:00",
        conviction=72,
        edge_pct=0.05,
        signal_contributions={signal_id: contribution},
        settlement_outcome=outcome,
    )


def test_ic_positive_for_aligned_signal() -> None:
    # Positive contribution → win, negative → loss. Expect IC close to +1.
    trades: list[TradeRecord] = []
    for i in range(20):
        contribution = (i - 10) / 10.0  # -1.0 .. +0.9
        outcome: Outcome = "win" if contribution > 0 else "loss"
        trades.append(_make_trade(f"t{i}", contribution, outcome))
    ic = compute_signal_ic("sig_a", trades)
    assert ic > 0.8


def test_ic_negative_for_anti_aligned_signal() -> None:
    trades: list[TradeRecord] = []
    for i in range(20):
        contribution = (i - 10) / 10.0
        outcome: Outcome = "loss" if contribution > 0 else "win"
        trades.append(_make_trade(f"t{i}", contribution, outcome))
    ic = compute_signal_ic("sig_a", trades)
    assert ic < -0.8


def test_ic_zero_for_random_signal() -> None:
    # Alternating outcomes uncorrelated with monotone contribution but
    # the signed permutation here yields ~0 correlation in expectation.
    trades = [
        _make_trade("t0", 0.1, "win"),
        _make_trade("t1", 0.2, "loss"),
        _make_trade("t2", 0.3, "win"),
        _make_trade("t3", 0.4, "loss"),
        _make_trade("t4", 0.5, "win"),
        _make_trade("t5", 0.6, "loss"),
        _make_trade("t6", 0.7, "win"),
        _make_trade("t7", 0.8, "loss"),
        _make_trade("t8", 0.9, "win"),
        _make_trade("t9", 1.0, "loss"),
        _make_trade("t10", 1.1, "win"),
        _make_trade("t11", 1.2, "loss"),
    ]
    ic = compute_signal_ic("sig_a", trades)
    assert -0.5 < ic < 0.5


def test_ic_too_few_samples_returns_zero() -> None:
    trades = [_make_trade(f"t{i}", 0.1 * i, "win") for i in range(MIN_TRADES_FOR_IC - 1)]
    assert compute_signal_ic("sig_a", trades) == 0.0


def test_ic_pending_trades_skipped_but_non_pending_count() -> None:
    trades: list[TradeRecord] = []
    # 15 aligned trades (should drive IC positive).
    for i in range(15):
        c = (i - 7) / 7.0
        trades.append(_make_trade(f"t{i}", c, "win" if c > 0 else "loss"))
    # Add 20 pending trades — must be skipped, not counted as 0.
    for j in range(20):
        trades.append(_make_trade(f"p{j}", 0.5, "pending"))
    ic = compute_signal_ic("sig_a", trades)
    assert ic > 0.5


def test_ic_push_counts_as_zero_outcome() -> None:
    # With many pushes in a row we still have variance in contributions;
    # outcomes are all zero so scipy returns 0-correlation (not NaN) by
    # our explicit constant-outcome guard.
    trades = [_make_trade(f"t{i}", 0.1 * i, "push") for i in range(12)]
    assert compute_signal_ic("sig_a", trades) == 0.0


def test_ic_ignores_trades_missing_this_signal() -> None:
    trades: list[TradeRecord] = []
    # 12 trades for sig_a positively correlated.
    for i in range(12):
        c = (i - 5) / 5.0
        trades.append(_make_trade(f"a{i}", c, "win" if c > 0 else "loss", signal_id="sig_a"))
    # 5 trades for sig_b only — sig_a's IC should still be >0.
    for j in range(5):
        trades.append(_make_trade(f"b{j}", -1.0, "win", signal_id="sig_b"))
    ic = compute_signal_ic("sig_a", trades)
    assert ic > 0.5


def test_ic_constant_contribution_returns_zero() -> None:
    trades = [_make_trade(f"t{i}", 0.5, "win" if i % 2 else "loss") for i in range(15)]
    assert compute_signal_ic("sig_a", trades) == 0.0


def test_compute_all_ics_returns_every_signal() -> None:
    trades = [_make_trade(f"t{i}", 0.1 * i, "win") for i in range(12)]
    ids = ["sig_a", "sig_b", "sig_c"]
    result = compute_all_ics(trades, ids)
    assert set(result.keys()) == set(ids)
    # sig_b and sig_c have no contributions at all → 0.0
    assert result["sig_b"] == 0.0
    assert result["sig_c"] == 0.0


# ---- update_weights ----


def _existing(sid: str, weight: float, ic: float | None = None) -> AlphaWeightRecord:
    return AlphaWeightRecord(signal_id=sid, weight=weight, is_active=True, ic=ic)


def test_update_weights_normalizes_positive_ics() -> None:
    current = {
        "a": _existing("a", 0.5),
        "b": _existing("b", 0.5),
    }
    ics = {"a": 0.4, "b": 0.1}
    new = update_weights(current, ics)
    assert pytest.approx(new["a"].weight + new["b"].weight, abs=1e-9) == 1.0
    assert new["a"].weight == pytest.approx(0.8, abs=1e-9)
    assert new["b"].weight == pytest.approx(0.2, abs=1e-9)
    assert new["a"].is_active is True
    assert new["b"].is_active is True
    assert new["a"].source == "miner"
    assert new["a"].last_updated_utc != ""


def test_update_weights_clips_negative_ic_and_deactivates() -> None:
    current = {
        "a": _existing("a", 0.5),
        "b": _existing("b", 0.5),
    }
    ics = {"a": 0.4, "b": -0.2}
    new = update_weights(current, ics)
    assert new["a"].weight == pytest.approx(1.0, abs=1e-9)
    assert new["b"].weight == 0.0
    assert new["a"].is_active is True
    assert new["b"].is_active is False
    assert new["b"].ic == -0.2


def test_update_weights_zero_ic_is_inactive() -> None:
    current = {"a": _existing("a", 0.5)}
    ics = {"a": 0.0}
    new = update_weights(current, ics)
    # With denom=0 (single zero IC) weight collapses to 0.
    assert new["a"].weight == 0.0
    assert new["a"].is_active is False


def test_update_weights_all_negative_ic_fallback() -> None:
    current = {
        "a": _existing("a", 0.5),
        "b": _existing("b", 0.5),
    }
    ics = {"a": -0.1, "b": -0.3}
    new = update_weights(current, ics)
    # Every weight goes to 0 and every signal deactivates.
    assert new["a"].weight == 0.0
    assert new["b"].weight == 0.0
    assert new["a"].is_active is False
    assert new["b"].is_active is False


def test_update_weights_preserves_signal_id_and_stamps_metadata() -> None:
    current = {"a": _existing("a", 0.5)}
    new = update_weights(current, {"a": 0.2})
    assert new["a"].signal_id == "a"
    assert new["a"].source == "miner"
    # ISO-8601 with timezone marker (datetime.isoformat for UTC aware dt).
    assert "T" in new["a"].last_updated_utc
    assert new["a"].last_updated_utc.endswith("+00:00")


def test_update_weights_backfills_new_signal_not_in_current() -> None:
    current: dict[str, AlphaWeightRecord] = {}
    new = update_weights(current, {"brand_new": 0.3})
    assert "brand_new" in new
    assert new["brand_new"].weight == pytest.approx(1.0, abs=1e-9)
    assert new["brand_new"].is_active is True


def test_update_weights_does_not_touch_signals_absent_from_ics() -> None:
    current = {
        "a": _existing("a", 0.7),
        "stale": _existing("stale", 0.3, ic=0.05),
    }
    new = update_weights(current, {"a": 0.1})
    assert "stale" in new
    # Preserved as-is (not in ics input).
    assert new["stale"].weight == 0.3
    assert new["stale"].ic == 0.05
