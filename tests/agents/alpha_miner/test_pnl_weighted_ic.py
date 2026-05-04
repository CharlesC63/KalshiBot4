"""Tests for `agents.alpha_miner.pnl_weighted_ic` (PR-C4)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

from kalshibot4.agents.alpha_miner import pnl_weighted_ic as pic
from kalshibot4.agents.alpha_miner import walk_forward
from kalshibot4.shared.models import TradeRecord

Outcome = Literal["win", "loss", "push", "pending"]


def _make_trade(
    trade_id: str,
    contribution: float,
    outcome: Outcome,
    realized_pnl_cents: int | None,
    filled_at_utc: str = "2026-04-18T12:00:00+00:00",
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
        filled_at_utc=filled_at_utc,
        conviction=72,
        edge_pct=0.05,
        signal_contributions={signal_id: contribution},
        settlement_outcome=outcome,
        realized_pnl_cents=realized_pnl_cents,
    )


# ---------------------------------------------------------------------- #
# PnL-weighted IC                                                        #
# ---------------------------------------------------------------------- #


def test_pnl_weighted_ic_positive_when_contribution_predicts_pnl() -> None:
    trades: list[TradeRecord] = []
    for i in range(20):
        contribution = (i - 10) / 10.0
        # Realized PnL roughly proportional to contribution.
        pnl = int(contribution * 25)
        trades.append(
            _make_trade(
                f"t{i}", contribution, "win" if pnl > 0 else "loss",
                realized_pnl_cents=pnl,
            )
        )
    rho = pic.compute_pnl_weighted_ic("sig_a", trades)
    assert rho > 0.8


def test_pnl_weighted_ic_skips_pending_trades() -> None:
    trades = [
        _make_trade(f"t{i}", float(i), "pending", realized_pnl_cents=None)
        for i in range(20)
    ]
    rho = pic.compute_pnl_weighted_ic("sig_a", trades)
    assert rho == 0.0


def test_pnl_weighted_ic_zero_when_constant_pnl() -> None:
    trades = [
        _make_trade(f"t{i}", float(i), "win", realized_pnl_cents=10)
        for i in range(15)
    ]
    rho = pic.compute_pnl_weighted_ic("sig_a", trades)
    assert rho == 0.0


# ---------------------------------------------------------------------- #
# ML next-day predictor                                                   #
# ---------------------------------------------------------------------- #


def _planted_history(
    n_days: int,
    contribs_per_day: int = 6,
    seed: int = 0,
    signal_id: str = "sig_a",
) -> list[TradeRecord]:
    """Build n_days of trades with positive contribution-outcome alignment."""
    base = date(2026, 1, 1)
    trades: list[TradeRecord] = []
    for d in range(n_days):
        day_str = (base + timedelta(days=d)).isoformat()
        for k in range(contribs_per_day):
            contribution = (k - contribs_per_day / 2) / contribs_per_day
            outcome: Outcome = "win" if contribution > 0 else "loss"
            pnl = int(contribution * 20 + (seed + d) % 3)
            trades.append(
                _make_trade(
                    f"d{d}_t{k}", contribution, outcome,
                    realized_pnl_cents=pnl,
                    filled_at_utc=f"{day_str}T12:00:00+00:00",
                    signal_id=signal_id,
                )
            )
    return trades


def test_ml_predicted_returns_none_when_history_too_short() -> None:
    trades = _planted_history(n_days=4)
    pred, _n_train = pic.predict_next_day_ic_ml("sig_a", trades)
    assert pred is None


def test_ml_predicted_emits_in_range_score_with_long_history(monkeypatch) -> None:
    monkeypatch.setattr(pic, "MIN_ML_TRAINING_ROWS", 5)
    trades = _planted_history(n_days=20)
    pred, n_train = pic.predict_next_day_ic_ml("sig_a", trades)
    assert pred is not None
    assert -1.0 <= pred <= 1.0
    assert n_train >= 5


# ---------------------------------------------------------------------- #
# Blended IC                                                              #
# ---------------------------------------------------------------------- #


def test_blended_ic_falls_back_to_classical_with_no_pnl(monkeypatch) -> None:
    trades = [
        _make_trade(f"t{i}", float(i - 10), "win" if i > 10 else "loss",
                    realized_pnl_cents=None)
        for i in range(20)
    ]
    result = pic.compute_blended_ic("sig_a", trades)
    assert result.pnl_weighted_ic == 0.0
    assert result.ml_predicted_ic is None
    assert result.blended_ic == result.classical_ic


def test_blended_ic_uses_pnl_when_available_no_ml(monkeypatch) -> None:
    trades: list[TradeRecord] = []
    for i in range(15):
        c = (i - 7) / 7.0
        trades.append(
            _make_trade(f"t{i}", c, "win" if c > 0 else "loss",
                        realized_pnl_cents=int(c * 20))
        )
    result = pic.compute_blended_ic("sig_a", trades)
    assert result.pnl_weighted_ic > 0.5
    assert result.ml_predicted_ic is None  # short history → no ML
    assert result.blended_ic == result.pnl_weighted_ic


def test_compute_all_ics_blended_returns_per_signal_results() -> None:
    trades = _planted_history(n_days=15)
    out = pic.compute_all_ics_blended(trades, ["sig_a"])
    assert "sig_a" in out
    assert isinstance(out["sig_a"], pic.BlendedICResult)


# ---------------------------------------------------------------------- #
# Feature-flag wiring                                                    #
# ---------------------------------------------------------------------- #


def test_walk_forward_compute_all_ics_returns_classical_by_default(monkeypatch) -> None:
    monkeypatch.setattr(walk_forward, "USE_ML_BLENDED_IC", False)
    trades = _planted_history(n_days=15)
    ics = walk_forward.compute_all_ics(trades, ["sig_a"])
    assert "sig_a" in ics
    assert isinstance(ics["sig_a"], float)


def test_walk_forward_compute_all_ics_returns_blended_when_enabled(monkeypatch) -> None:
    monkeypatch.setattr(walk_forward, "USE_ML_BLENDED_IC", True)
    monkeypatch.setattr(pic, "MIN_ML_TRAINING_ROWS", 5)
    trades = _planted_history(n_days=20)
    ics = walk_forward.compute_all_ics(trades, ["sig_a"])
    assert "sig_a" in ics
    assert isinstance(ics["sig_a"], float)
    assert -1.0 <= ics["sig_a"] <= 1.0
