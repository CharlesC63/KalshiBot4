"""Smoke tests for `kalshibot4.shared.kalshi.client` — pure-function pieces
(orderbook parsing, NO→YES conversion, signing, DRY_RUN interception).
Network paths are not exercised here; those belong in integration tests.
"""

from __future__ import annotations

import pytest

from kalshibot4.shared.kalshi import (
    KalshiMarket,
    KalshiWSClient,
    Orderbook,
    OrderResponse,
    Trade,
)
from kalshibot4.shared.kalshi.client import (
    TokenBucketRateLimiter,
    _no_bids_to_yes_asks,
    _parse_market_response,
    _parse_ob_levels,
    place_order,
)


def test_public_symbols_are_reexported():
    # These names must stay stable — they are the cross-agent import surface.
    assert KalshiMarket.__name__ == "KalshiMarket"
    assert Orderbook.__name__ == "Orderbook"
    assert OrderResponse.__name__ == "OrderResponse"
    assert Trade.__name__ == "Trade"
    assert KalshiWSClient.__name__ == "KalshiWSClient"


def test_parse_ob_levels_dollar_strings():
    # Kalshi v2 dollar-string format: "0.12" dollars + "5.00" size → 12¢, 5 contracts
    levels = [["0.1200", "5.00"], ["0.1500", "2.00"]]
    parsed = _parse_ob_levels(levels)
    assert parsed == [[12, 5], [15, 2]]


def test_parse_ob_levels_legacy_ints():
    # Legacy int-pair format: already in cents
    levels = [[12, 5], [15, 2]]
    parsed = _parse_ob_levels(levels)
    assert parsed == [[12, 5], [15, 2]]


def test_no_bids_to_yes_asks_conversion():
    # NO bid at P¢ = YES ask at (100-P)¢, sorted ascending on YES price.
    no_bids = [[30, 100], [25, 50], [20, 10]]
    yes_asks = _no_bids_to_yes_asks(no_bids)
    # 100-30=70, 100-25=75, 100-20=80 — must be sorted ascending
    assert yes_asks == [[70, 100], [75, 50], [80, 10]]


def test_orderbook_postinit_computes_mid_and_spread():
    ob = Orderbook(
        ticker="KXHIGHNY-26APR18-T85",
        timestamp=__import__("datetime").datetime.utcnow(),
        yes_bids=[[45, 100], [44, 50]],
        yes_asks=[[55, 100], [56, 50]],
    )
    assert ob.best_bid == 45
    assert ob.best_ask == 55
    assert ob.mid_price == 50.0
    assert ob.spread_cents == 10
    # Equal depth both sides → imbalance = 0
    assert ob.depth_imbalance == pytest.approx(0.0)


def test_orderbook_depth_imbalance_skewed_bids():
    ob = Orderbook(
        ticker="T",
        timestamp=__import__("datetime").datetime.utcnow(),
        yes_bids=[[45, 300]],
        yes_asks=[[55, 100]],
    )
    # total_bid=300, total_ask=100, total=400 → (300-100)/400 = 0.5
    assert ob.depth_imbalance == pytest.approx(0.5)


def test_parse_market_response_prefers_dollar_fields():
    market = {
        "ticker": "KXHIGHNY-26APR18-T85",
        "title": "NYC high",
        "status": "open",
        "yes_bid_dollars": "0.45",
        "yes_ask_dollars": "0.55",
        "last_price_dollars": "0.50",
        "volume_fp": "123.00",
    }
    m = _parse_market_response(market)
    assert m.yes_bid == pytest.approx(0.45)
    assert m.yes_ask == pytest.approx(0.55)
    assert m.last_price == pytest.approx(0.50)
    assert m.volume == 123


def test_parse_market_response_falls_back_to_cent_fields():
    market = {
        "ticker": "T",
        "status": "open",
        "yes_bid": 45,
        "yes_ask": 55,
        "last_price": 50,
        "volume": 10,
    }
    m = _parse_market_response(market)
    assert m.yes_bid == pytest.approx(0.45)
    assert m.yes_ask == pytest.approx(0.55)
    assert m.last_price == pytest.approx(0.50)


def test_place_order_dry_run_does_not_hit_network(monkeypatch):
    # DRY_RUN=True is the default; verify it never attempts a request.
    from kalshibot4.shared.kalshi import client as kc

    def boom(*args, **kwargs):
        raise AssertionError("DRY_RUN should intercept before _request is called")

    monkeypatch.setattr(kc, "_request", boom)
    monkeypatch.setattr(kc.settings, "DRY_RUN", True)

    resp = place_order("KXHIGHNY-26APR18-T85", side="yes", price_cents=45, contracts=10)
    assert resp.is_dry_run is True
    assert resp.status == "dry_run"
    assert resp.ticker == "KXHIGHNY-26APR18-T85"
    assert resp.order_id.startswith("dry_run_")


def test_place_order_rejects_bad_action():
    with pytest.raises(ValueError, match="action must be"):
        place_order("T", side="yes", price_cents=45, contracts=1, action="hodl")


def test_rate_limiter_allows_burst_without_sleep():
    rl = TokenBucketRateLimiter(rate=10.0, burst=10)
    # Bucket starts full; 10 acquires should be instant-ish.
    import time as _t

    t0 = _t.monotonic()
    for _ in range(10):
        rl.acquire_sync()
    elapsed = _t.monotonic() - t0
    # All 10 from burst should complete well under 0.5s.
    assert elapsed < 0.5


def test_ws_apply_single_delta_adds_level():
    import datetime as _dt

    existing = Orderbook(
        ticker="T",
        timestamp=_dt.datetime.utcnow(),
        yes_bids=[[45, 100]],
        yes_asks=[[55, 100]],
        no_bids_raw=[[45, 100]],
    )
    data = {"side": "no", "price_dollars": "0.50", "delta_fp": "20.00"}
    updated = KalshiWSClient._apply_single_delta(existing, data)
    # NO bid 50¢ with size 20 → YES ask (100-50)=50 appears
    assert [50, 20] in updated.yes_asks
    # YES asks stay sorted ascending
    assert updated.yes_asks == sorted(updated.yes_asks, key=lambda x: x[0])


def test_ws_apply_single_delta_removes_level():
    import datetime as _dt

    existing = Orderbook(
        ticker="T",
        timestamp=_dt.datetime.utcnow(),
        yes_bids=[[45, 100]],
        yes_asks=[[55, 100]],
        no_bids_raw=[[45, 100]],
    )
    # delta_fp=0 means remove the level entirely.
    data = {"side": "no", "price_dollars": "0.45", "delta_fp": "0"}
    updated = KalshiWSClient._apply_single_delta(existing, data)
    assert updated.no_bids_raw == []
    assert updated.yes_asks == []


# -----------------------------------------------------------------------------
# Bug 3 / KB4-PNF-303: get_portfolio_value_cents + get_balance split
# -----------------------------------------------------------------------------


def test_get_portfolio_value_cents_returns_int_cents(monkeypatch):
    """portfolio_value comes back as integer cents from /portfolio/balance."""
    from kalshibot4.shared.kalshi import client as kalshi_client

    captured = {}

    def fake_request(method, path, **kwargs):
        captured["method"] = method
        captured["path"] = path
        return {
            "balance": 30203,
            "portfolio_value": 11736,
            "balance_dollars": "302.03",
            "balance_breakdown": [],
        }

    monkeypatch.setattr(kalshi_client, "_request", fake_request)

    value = kalshi_client.get_portfolio_value_cents()
    assert value == 11736
    assert isinstance(value, int)
    assert captured == {"method": "GET", "path": "/portfolio/balance"}


def test_get_portfolio_value_cents_missing_field_defaults_to_zero(monkeypatch):
    """If Kalshi ever omits portfolio_value, we default to 0 (don't crash)."""
    from kalshibot4.shared.kalshi import client as kalshi_client

    monkeypatch.setattr(
        kalshi_client,
        "_request",
        lambda method, path, **kwargs: {"balance": 30203},
    )
    assert kalshi_client.get_portfolio_value_cents() == 0


def test_get_balance_still_returns_cash_dollars(monkeypatch):
    """get_balance() must still return cash-only balance in dollars (float).

    The Bug 3 fix splits cash (`balance`) from mark-to-market
    (`portfolio_value`); the legacy `get_balance` contract must not change.
    """
    from kalshibot4.shared.kalshi import client as kalshi_client

    monkeypatch.setattr(
        kalshi_client,
        "_request",
        lambda method, path, **kwargs: {
            "balance": 30203,
            "portfolio_value": 11736,
        },
    )
    bal = kalshi_client.get_balance()
    assert bal == 302.03
    assert isinstance(bal, float)
