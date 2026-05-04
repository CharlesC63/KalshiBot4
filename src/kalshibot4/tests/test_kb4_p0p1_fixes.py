"""Unit tests covering the 6 P0/P1 defect fixes (D, A, F, G, E, C).

These are pure-Python tests with no Redis / network / Kalshi dependencies;
all collaborators are stubbed. Run with:

    PYTHONPATH=src_snapshot/src:src python -m pytest \\
        src_snapshot/src/kalshibot4/tests/test_kb4_p0p1_fixes.py -v
"""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import MagicMock

from kalshibot4.shared.kalshi.client import (
    OrderResponse,
    _parse_order_response,
)
from kalshibot4.shared.kalshi.ws import KalshiWSClient


# ---------------------------------------------------------------------------
# Defect D — `_parse_order_response` reads `*_count_fp` correctly
# ---------------------------------------------------------------------------


class ParseOrderResponseTests(unittest.TestCase):
    def test_parses_fp_string_counts(self) -> None:
        raw = {
            "order_id": "abc",
            "status": "resting",
            "fill_count_fp": "3.00",
            "initial_count_fp": "13.00",
            "remaining_count_fp": "10.00",
            "client_order_id": "cli-1",
            "created_time": "2026-04-30T00:00:00Z",
            "last_update_time": "2026-04-30T00:00:01Z",
            "maker_fees_dollars": "0.05",
            "taker_fees_dollars": "0.00",
            "maker_fill_cost_dollars": "1.50",
            "taker_fill_cost_dollars": "0.00",
        }
        resp = _parse_order_response(
            raw, ticker="KXHIGHNYC-26APR30", side="yes",
            price_cents=42, contracts=13,
        )
        self.assertEqual(resp.fill_count, 3)
        self.assertEqual(resp.initial_count, 13)
        self.assertEqual(resp.remaining_count, 10)
        self.assertEqual(resp.client_order_id, "cli-1")
        self.assertEqual(resp.maker_fees_dollars, "0.05")
        self.assertFalse(resp.is_dry_run)

    def test_falls_back_when_fp_missing(self) -> None:
        # Missing all three *_count_fp -> defaults derive from contracts.
        resp = _parse_order_response(
            {"order_id": "x", "status": "resting"},
            ticker="T", side="yes", price_cents=10, contracts=7,
        )
        self.assertEqual(resp.initial_count, 7)
        self.assertEqual(resp.fill_count, 0)
        self.assertEqual(resp.remaining_count, 7)

    def test_orderresponse_dataclass_carries_new_fields(self) -> None:
        # Defect G: the response dataclass keeps the rich Kalshi payload.
        fields = set(OrderResponse.__dataclass_fields__)
        self.assertIn("remaining_count", fields)
        self.assertIn("fill_count", fields)
        self.assertIn("initial_count", fields)
        for f in (
            "client_order_id", "created_time", "last_update_time",
            "maker_fees_dollars", "taker_fees_dollars",
            "maker_fill_cost_dollars", "taker_fill_cost_dollars",
        ):
            self.assertIn(f, fields, f"missing OrderResponse field: {f}")


# ---------------------------------------------------------------------------
# Defect A — `is_pending_order` dedup gate via per-ticker SET
# ---------------------------------------------------------------------------


class _FakeRedisConn:
    """Minimal Redis-protocol stub for SET-only operations + pipelines."""
    def __init__(self) -> None:
        self.sets: dict[str, set[str]] = {}

    # primitive ops
    def sadd(self, key: str, *members: str) -> int:
        s = self.sets.setdefault(key, set())
        before = len(s)
        s.update(members)
        return len(s) - before

    def srem(self, key: str, *members: str) -> int:
        s = self.sets.get(key, set())
        before = len(s)
        for m in members:
            s.discard(m)
        return before - len(s)

    def scard(self, key: str) -> int:
        return len(self.sets.get(key, set()))

    def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    def expire(self, key: str, seconds: int) -> int:  # noqa: ARG002
        return 1

    def delete(self, key: str) -> int:
        return 1 if self.sets.pop(key, None) is not None else 0

    def scan_iter(self, match: str | None = None):
        # Minimal glob: only `prefix:*` patterns.
        if match and match.endswith("*"):
            prefix = match[:-1]
            return [k for k in list(self.sets) if k.startswith(prefix)]
        return list(self.sets)

    # pipeline
    def pipeline(self) -> "_FakePipeline":
        return _FakePipeline(self)


class _FakePipeline:
    def __init__(self, conn: _FakeRedisConn) -> None:
        self._conn = conn
        self._ops: list[tuple] = []

    def sadd(self, key, *members):
        self._ops.append(("sadd", key, members)); return self
    def srem(self, key, *members):
        self._ops.append(("srem", key, members)); return self
    def expire(self, key, seconds):
        self._ops.append(("expire", key, seconds)); return self
    def delete(self, key):
        self._ops.append(("delete", key)); return self

    def execute(self) -> list:
        for op in self._ops:
            if op[0] == "sadd":
                self._conn.sadd(op[1], *op[2])
            elif op[0] == "srem":
                self._conn.srem(op[1], *op[2])
            elif op[0] == "expire":
                self._conn.expire(op[1], op[2])
            elif op[0] == "delete":
                self._conn.delete(op[1])
        return [None] * len(self._ops)


class _FakeRC:
    def __init__(self) -> None:
        self.conn = _FakeRedisConn()


class PendingOrdersDedupTests(unittest.TestCase):
    def test_add_then_is_pending_then_remove(self) -> None:
        from kalshibot4.agents.trading import risk_state_redis as rsr

        rc = _FakeRC()
        ticker = "KXHIGHNYC-26APR30-T55"
        order_id = "ord-123"

        # No order yet -> dedup gate open.
        self.assertFalse(rsr.is_pending_order(rc, ticker))

        # Add: dedup gate now closed.
        rsr.add_pending_order(rc, ticker, order_id)
        self.assertTrue(rsr.is_pending_order(rc, ticker))

        # Distinct ticker still open.
        self.assertFalse(rsr.is_pending_order(rc, "KXOTHER"))

        # Remove: dedup gate re-opens.
        rsr.remove_pending_order(rc, ticker, order_id)
        self.assertFalse(rsr.is_pending_order(rc, ticker))

    def test_legacy_single_arg_form_preserved(self) -> None:
        # `startup.py:64` calls `rsr.get_pending_orders(rc)` with no ticker.
        from kalshibot4.agents.trading import risk_state_redis as rsr

        rc = _FakeRC()
        rsr.add_pending_order(rc, "legacy-order-1")  # legacy single-arg
        all_pending = rsr.get_pending_orders(rc)
        self.assertIn("legacy-order-1", all_pending)


# ---------------------------------------------------------------------------
# Defect F — subscription_sync early-returns when ws disconnected
# ---------------------------------------------------------------------------


class SubscriptionSyncGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_reconcile_once_skips_when_not_connected(self) -> None:
        from kalshibot4.agents.trading import subscription_sync

        rc = MagicMock()
        rc.get_active_tickers = MagicMock(return_value={"T1", "T2"})

        ws = MagicMock()
        # The Defect F gate keys off `connected`; force it to False.
        type(ws).connected = property(lambda _self: False)
        ws.subscribed_tickers = MagicMock(return_value=set())
        ws.subscribe = MagicMock()
        ws.unsubscribe = MagicMock()

        await subscription_sync.reconcile_once(rc, ws)

        # Crucially: no Redis read, no ws.subscribe, no ws.unsubscribe.
        rc.get_active_tickers.assert_not_called()
        ws.subscribe.assert_not_called()
        ws.unsubscribe.assert_not_called()


# ---------------------------------------------------------------------------
# Defect E — KalshiWSClient.get_mid_cents
# ---------------------------------------------------------------------------


class GetMidCentsTests(unittest.TestCase):
    def _make_client_with_book(
        self, yes_bids, yes_asks, no_bids_raw=None,
    ) -> KalshiWSClient:
        from kalshibot4.shared.kalshi.client import Orderbook
        from datetime import datetime

        client = KalshiWSClient(on_orderbook=_no_op)
        ob = Orderbook(
            ticker="T",
            timestamp=datetime.utcnow(),
            yes_bids=list(yes_bids),
            yes_asks=list(yes_asks),
            no_bids_raw=list(no_bids_raw or []),
        )
        client._orderbooks["T"] = ob
        return client

    def test_returns_mid_when_both_sides_present(self) -> None:
        client = self._make_client_with_book(
            yes_bids=[[40, 100]], yes_asks=[[44, 50]],
        )
        self.assertEqual(client.get_mid_cents("T"), 42)

    def test_returns_none_when_one_side_empty(self) -> None:
        client = self._make_client_with_book(
            yes_bids=[[40, 100]], yes_asks=[],
        )
        self.assertIsNone(client.get_mid_cents("T"))

    def test_returns_none_for_unknown_ticker(self) -> None:
        client = KalshiWSClient(on_orderbook=_no_op)
        self.assertIsNone(client.get_mid_cents("DOES_NOT_EXIST"))

    def test_no_side_returns_complement(self) -> None:
        client = self._make_client_with_book(
            yes_bids=[[40, 100]], yes_asks=[[44, 50]],
        )
        self.assertEqual(client.get_mid_cents("T", side="no"), 58)


async def _no_op(_ticker: str, _ob) -> None:
    return None


# ---------------------------------------------------------------------------
# Defect C — RECONCILE_INTERVAL_SEC env override
# ---------------------------------------------------------------------------


class ReconcileIntervalTests(unittest.TestCase):
    def test_default_is_300(self) -> None:
        import os
        from kalshibot4.agents.trading import reconcile

        prev = os.environ.pop("RECONCILE_INTERVAL_SEC", None)
        try:
            self.assertEqual(reconcile._resolve_reconcile_interval(), 300)
            self.assertEqual(reconcile._DEFAULT_RECONCILE_INTERVAL_SEC, 300)
        finally:
            if prev is not None:
                os.environ["RECONCILE_INTERVAL_SEC"] = prev

    def test_env_override(self) -> None:
        import os
        from kalshibot4.agents.trading import reconcile

        prev = os.environ.get("RECONCILE_INTERVAL_SEC")
        os.environ["RECONCILE_INTERVAL_SEC"] = "60"
        try:
            self.assertEqual(reconcile._resolve_reconcile_interval(), 60)
        finally:
            if prev is None:
                os.environ.pop("RECONCILE_INTERVAL_SEC", None)
            else:
                os.environ["RECONCILE_INTERVAL_SEC"] = prev

    def test_env_invalid_falls_back_to_default(self) -> None:
        import os
        from kalshibot4.agents.trading import reconcile

        prev = os.environ.get("RECONCILE_INTERVAL_SEC")
        os.environ["RECONCILE_INTERVAL_SEC"] = "not-a-number"
        try:
            self.assertEqual(reconcile._resolve_reconcile_interval(), 300)
        finally:
            if prev is None:
                os.environ.pop("RECONCILE_INTERVAL_SEC", None)
            else:
                os.environ["RECONCILE_INTERVAL_SEC"] = prev


if __name__ == "__main__":
    unittest.main()
