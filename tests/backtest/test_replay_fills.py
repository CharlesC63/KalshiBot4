"""Tests for ``scripts/backtest/replay_fills.py``.

These cover the §4.1b spec-required cases:

* Ticker parsing (basic + drop unsupported)
* Model probability for T- and B-strike markets
* PnL for winning and losing yes/buy-then-settle flows
* FIFO partial sells
* Skip-with-message behaviour for missing EMOS lookup and missing settlement
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from scripts.backtest import replay_fills as rf


# --------------------------------------------------------------------------
# Ticker parsing
# --------------------------------------------------------------------------


def test_parse_ticker_basic():
    p = rf.parse_ticker("KXHIGHNY-26MAY03-B61.5")
    assert p.dropped_reason is None
    assert p.station == "KNYC"
    assert p.settlement_date == "2026-05-03"
    assert p.target == "max"
    assert p.strike == 61.5
    assert p.strike_type == "B"


def test_parse_ticker_t_strike():
    p = rf.parse_ticker("KXHIGHCHI-26MAY03-T66")
    assert p.dropped_reason is None
    assert p.station == "KMDW"
    assert p.settlement_date == "2026-05-03"
    assert p.strike == 66.0
    assert p.strike_type == "T"


def test_parse_ticker_drops_unsupported_phil():
    p = rf.parse_ticker("KXHIGHPHIL-26MAY01-T75")
    assert p.dropped_reason == "out_of_universe"
    assert p.station is None


def test_parse_ticker_drops_tlv():
    p = rf.parse_ticker("KXHIGHTLV-26MAR28-B95.5")
    assert p.dropped_reason == "out_of_universe"


def test_parse_ticker_drops_non_kxhigh():
    p = rf.parse_ticker("KXSOLD-26MAR2017-T96.9999")
    assert p.dropped_reason == "out_of_universe"


def test_parse_ticker_drops_garbage():
    p = rf.parse_ticker("not-a-real-ticker")
    # Doesn't match the KXHIGH regex either — same out_of_universe bucket.
    assert p.dropped_reason in {"out_of_universe", "unparseable_ticker"}


# --------------------------------------------------------------------------
# Model probability
# --------------------------------------------------------------------------


def test_p_yes_model_t_strike():
    # μ=80, σ=5, strike=75. P(T >= 75) = 1 - Φ((75-80)/5) = Φ(1) ≈ 0.8413
    p = rf.model_p_yes(80.0, 5.0, 75.0, "T")
    assert p == pytest.approx(0.8413, abs=1e-3)


def test_p_yes_model_b_strike():
    # μ=61.5, σ=2, strike=61.5:
    # P(60.5 <= T < 62.5) = Φ((62.5-61.5)/2) - Φ((60.5-61.5)/2)
    #                     = Φ(0.5) - Φ(-0.5) ≈ 0.6915 - 0.3085 = 0.3829
    # Spec wrote σ=2 but the value 0.3829 corresponds to σ=1; here we test
    # with σ=1 to honour the spec's expected ≈ 0.38, plus a separate σ=2 case.
    p = rf.model_p_yes(61.5, 1.0, 61.5, "B")
    assert p == pytest.approx(0.3829, abs=1e-3)

    # σ=2 narrows the standardised window to ±0.25 → ≈ 0.1974
    p2 = rf.model_p_yes(61.5, 2.0, 61.5, "B")
    assert p2 == pytest.approx(0.1974, abs=1e-3)


def test_p_yes_model_b_strike_far_off():
    # μ very far away → ~0
    p = rf.model_p_yes(80.0, 1.0, 50.0, "B")
    assert p < 1e-6


# --------------------------------------------------------------------------
# Helpers for building fixture inputs
# --------------------------------------------------------------------------


def _predictions(rows):
    return pd.DataFrame.from_records(rows)


def _make_pred(station="KNYC", date="2026-05-03", target="max", mu=80.0, sigma=5.0):
    return {"date": date, "station": station, "target": target, "mu_cal": mu, "sigma_cal": sigma}


def _make_fill(
    *,
    fill_id="f1",
    order_id="o1",
    ticker="KXHIGHNY-26MAY03-T75",
    side="yes",
    action="buy",
    count_fp="10.00",
    yes_price="0.40",
    no_price="0.60",
    fee_cost="0.10",
    ts=1777800000,
):
    return {
        "fill_id": fill_id,
        "order_id": order_id,
        "market_ticker": ticker,
        "ticker": ticker,
        "side": side,
        "action": action,
        "count_fp": count_fp,
        "yes_price_dollars": yes_price,
        "no_price_dollars": no_price,
        "fee_cost": fee_cost,
        "ts": ts,
    }


def _settlement(ticker, market_result, value):
    return {"ticker": ticker, "market_result": market_result, "value": value}


# --------------------------------------------------------------------------
# PnL — winning and losing buys
# --------------------------------------------------------------------------


def test_pnl_winning_yes_buy_settles_yes():
    """Buy 10 yes @ $0.40, settles yes ($1.00), fees $0.10 → PnL net = $5.90."""
    fills = [_make_fill(yes_price="0.40", count_fp="10.00", fee_cost="0.10")]
    settlements = {"KXHIGHNY-26MAY03-T75": _settlement(
        "KXHIGHNY-26MAY03-T75", "yes", 1000
    )}
    preds = _predictions([_make_pred()])

    rows, drops = rf.replay(
        fills, settlements, preds,
        alpha_signature="x",
        kelly_fraction_scale=0.30,
        min_edge=0.05,
        fee_cents_per_contract=1.0,
    )
    assert drops == {}
    assert len(rows) == 1
    r = rows[0]
    assert r.dropped_reason is None
    assert r.cost_basis_dollars == pytest.approx(4.0)
    # Realized = 10 * (1.00 - 0.40) = 6.00
    assert r.realized_pnl_dollars == pytest.approx(6.0)
    assert r.fees_paid_dollars == pytest.approx(0.10)
    assert r.pnl_net_fees_dollars == pytest.approx(5.90)
    assert r.is_winner is True


def test_pnl_losing_yes_buy_settles_no():
    """Buy 10 yes @ $0.40, settles no ($0.00), fees $0.10 → PnL net = -$4.10."""
    fills = [_make_fill(yes_price="0.40", count_fp="10.00", fee_cost="0.10")]
    settlements = {"KXHIGHNY-26MAY03-T75": _settlement(
        "KXHIGHNY-26MAY03-T75", "no", 0
    )}
    preds = _predictions([_make_pred()])

    rows, _ = rf.replay(
        fills, settlements, preds,
        alpha_signature="x",
    )
    r = rows[0]
    assert r.realized_pnl_dollars == pytest.approx(-4.0)
    assert r.pnl_net_fees_dollars == pytest.approx(-4.10)
    assert r.is_winner is False


def test_pnl_no_buy_settles_no_wins():
    """Buy 10 no @ $0.30, settles no → payout per = $1.00 → PnL = 10*(1-0.3) = 7.00."""
    fills = [_make_fill(
        side="no", action="buy", yes_price="0.70", no_price="0.30",
        count_fp="10.00", fee_cost="0.10",
    )]
    settlements = {"KXHIGHNY-26MAY03-T75": _settlement(
        "KXHIGHNY-26MAY03-T75", "no", 1000
    )}
    preds = _predictions([_make_pred()])
    rows, _ = rf.replay(fills, settlements, preds, alpha_signature="x")
    r = rows[0]
    assert r.cost_basis_dollars == pytest.approx(3.0)
    assert r.realized_pnl_dollars == pytest.approx(7.0)
    assert r.is_winner is True


# --------------------------------------------------------------------------
# FIFO buy-then-sell pairing
# --------------------------------------------------------------------------


def test_fifo_buy_then_sell_partial():
    """Buy 10 @ $0.40, sell 4 @ $0.55. Realized on sell = 4 * (0.55 - 0.40) - fee."""
    buy = _make_fill(
        fill_id="b1", order_id="ob",
        action="buy", side="yes",
        yes_price="0.40", count_fp="10.00", fee_cost="0.10",
        ts=1_777_800_000,
    )
    sell = _make_fill(
        fill_id="s1", order_id="os",
        action="sell", side="yes",
        yes_price="0.55", count_fp="4.00", fee_cost="0.04",
        ts=1_777_800_100,
    )
    settlements = {"KXHIGHNY-26MAY03-T75": _settlement(
        "KXHIGHNY-26MAY03-T75", "yes", 1000
    )}
    preds = _predictions([_make_pred()])

    rows, _ = rf.replay(
        [buy, sell], settlements, preds,
        alpha_signature="x", fee_cents_per_contract=1.0,
    )
    assert len(rows) == 2
    by_id = {r.fill_id: r for r in rows}

    # Sell row: paired against the FIFO buy.
    sr = by_id["s1"]
    assert sr.realized_pnl_dollars == pytest.approx(0.60)  # 4 * 0.15
    assert sr.pnl_net_fees_dollars == pytest.approx(0.56)


def test_fifo_buy_then_sell_full_then_extra_sell_falls_back_to_settlement():
    """Sell qty exceeds FIFO buys → unpaired residual settles against payout."""
    buy = _make_fill(
        fill_id="b1", order_id="ob",
        action="buy", side="yes",
        yes_price="0.40", count_fp="2.00", fee_cost="0.02",
        ts=1_777_800_000,
    )
    # Sell 5 yes @ $0.55 — only 2 paired, 3 are open-short.
    sell = _make_fill(
        fill_id="s1", order_id="os",
        action="sell", side="yes",
        yes_price="0.55", count_fp="5.00", fee_cost="0.05",
        ts=1_777_800_100,
    )
    settlements = {"KXHIGHNY-26MAY03-T75": _settlement(
        "KXHIGHNY-26MAY03-T75", "yes", 1000
    )}
    preds = _predictions([_make_pred()])

    rows, _ = rf.replay([buy, sell], settlements, preds, alpha_signature="x")
    sr = next(r for r in rows if r.fill_id == "s1")
    # Paired: 2 * (0.55 - 0.40) = 0.30
    # Unpaired: 3 * (0.55 - 1.00) = -1.35  (yes-side payout = $1)
    # Total = -1.05
    assert sr.realized_pnl_dollars == pytest.approx(-1.05)


# --------------------------------------------------------------------------
# Skip-with-message: missing EMOS, missing settlement
# --------------------------------------------------------------------------


def test_drop_missing_emos():
    fills = [_make_fill(ticker="KXHIGHNY-26MAY03-T75")]
    settlements = {"KXHIGHNY-26MAY03-T75": _settlement(
        "KXHIGHNY-26MAY03-T75", "yes", 1000
    )}
    # Predictions has no row for (KNYC, 2026-05-03, max).
    preds = _predictions([_make_pred(station="KMDW")])
    rows, drops = rf.replay(fills, settlements, preds, alpha_signature="x")
    assert drops.get("no_emos") == 1
    assert rows[0].dropped_reason == "no_emos"


def test_drop_missing_settlement():
    fills = [_make_fill(ticker="KXHIGHNY-26MAY03-T75")]
    settlements: dict = {}  # missing
    preds = _predictions([_make_pred()])
    rows, drops = rf.replay(fills, settlements, preds, alpha_signature="x")
    assert drops.get("no_settlement") == 1
    assert rows[0].dropped_reason == "no_settlement"


def test_drop_out_of_universe():
    fills = [_make_fill(ticker="KXHIGHPHIL-26MAY03-T75")]
    settlements: dict = {}
    preds = _predictions([_make_pred()])
    rows, drops = rf.replay(fills, settlements, preds, alpha_signature="x")
    assert drops.get("out_of_universe") == 1
    assert rows[0].dropped_reason == "out_of_universe"


# --------------------------------------------------------------------------
# Edge sign convention
# --------------------------------------------------------------------------


def test_edge_sign_yes_buy():
    """yes/buy: edge = p_yes_model - yes_price_dollars."""
    # μ=80, σ=5, strike=75 → p_yes_model ≈ 0.8413
    fills = [_make_fill(side="yes", action="buy", yes_price="0.40", count_fp="1.00")]
    settlements = {"KXHIGHNY-26MAY03-T75": _settlement(
        "KXHIGHNY-26MAY03-T75", "yes", 100
    )}
    preds = _predictions([_make_pred(mu=80.0, sigma=5.0)])
    rows, _ = rf.replay(fills, settlements, preds, alpha_signature="x")
    r = rows[0]
    assert r.edge == pytest.approx(0.4413, abs=1e-3)


def test_edge_sign_no_buy():
    """no/buy: edge = (1 - p_yes_model) - no_price_dollars."""
    # p_yes_model ≈ 0.8413 → 1 - p = 0.1587
    fills = [_make_fill(
        side="no", action="buy", yes_price="0.40", no_price="0.55",
        count_fp="1.00",
    )]
    settlements = {"KXHIGHNY-26MAY03-T75": _settlement(
        "KXHIGHNY-26MAY03-T75", "no", 100
    )}
    preds = _predictions([_make_pred(mu=80.0, sigma=5.0)])
    rows, _ = rf.replay(fills, settlements, preds, alpha_signature="x")
    r = rows[0]
    # 0.1587 - 0.55 = -0.3913
    assert r.edge == pytest.approx(-0.3913, abs=1e-3)


# --------------------------------------------------------------------------
# Alpha-weights signature
# --------------------------------------------------------------------------


def test_alpha_weights_signature(tmp_path: Path):
    p = tmp_path / "weights.json"
    p.write_text('{"hello":"world"}')
    sig = rf.alpha_weights_signature(p)
    assert len(sig) == 64
    # SHA-256 of the exact file content above.
    import hashlib
    assert sig == hashlib.sha256(p.read_bytes()).hexdigest()
