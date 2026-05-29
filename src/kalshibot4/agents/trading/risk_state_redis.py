"""Atomic Redis helpers for Agent 2 (Trading).

Thin wrapper around `shared.redis.client.RedisClient` that exposes the
narrow set of mutating operations Agent 2 needs. Each call is sync and
expected to be invoked via `asyncio.to_thread` from the hot path.

Design notes:
  * `RedisClient` itself already pipelines multi-step writes where it
    matters (`append_trade`, `replace_active_tickers`). Here we compose
    higher-level agent ops on top of those primitives.
  * `rebuild_live_risk_state()` is the boot-time hydrator: it reads
    every hot-state key and returns a `LiveRiskState` snapshot the
    decision pipeline can consume immediately.
  * All writes are best-effort and logged on failure — the trading
    loop must never crash because Redis blipped.
"""

from __future__ import annotations

import time
from collections.abc import Iterable

from loguru import logger

from kalshibot4.shared.redis import keys as K
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.risk.controls import LiveRiskState
from kalshibot4.shared.risk.equity import (
    MarkFn,
    compute_equity_cents,
    update_peak_equity,
)


def update_bankroll(rc: RedisClient, delta_cents: int) -> int:
    """Atomically add `delta_cents` to `bankroll_cents`. Returns new value."""
    new_value = rc.incr_int(K.BANKROLL_KEY, delta_cents)
    # Track peak for drawdown math.
    peak = rc.get_int(K.PEAK_BALANCE_KEY, default=0)
    if new_value > peak:
        rc.set_int(K.PEAK_BALANCE_KEY, new_value)
    return new_value


def set_bankroll(rc: RedisClient, balance_cents: int) -> None:
    """Overwrite `bankroll_cents` (used on startup reconciliation)."""
    rc.set_int(K.BANKROLL_KEY, balance_cents)
    peak = rc.get_int(K.PEAK_BALANCE_KEY, default=0)
    if balance_cents > peak:
        rc.set_int(K.PEAK_BALANCE_KEY, balance_cents)


def update_daily_pnl(rc: RedisClient, delta_cents: int) -> int:
    """Atomically add `delta_cents` to `daily_pnl_cents`. Returns new value."""
    return rc.incr_int(K.DAILY_PNL_KEY, delta_cents)


def update_weekly_pnl(rc: RedisClient, delta_cents: int) -> int:
    return rc.incr_int(K.WEEKLY_PNL_KEY, delta_cents)


# Mirrors ``reconcile.EQUITY_KEY`` ("equity_cents"), the total-equity high-water
# value the hourly reconcile loop writes. Duplicated as a literal (rather than
# imported) to avoid a reconcile <-> risk_state_redis import cycle.
_EQUITY_KEY = "equity_cents"


def read_drawdown_snapshot(rc: RedisClient) -> tuple[int, int, float]:
    """Read ``(daily_pnl_cents, equity_cents, equity_drawdown_pct)`` for ops metrics.

    Equity and peak-equity are maintained by the hourly reconcile loop
    (``reconcile.py`` / ``shared.risk.equity.update_peak_equity``); drawdown is
    derived as ``(peak - equity) / peak * 100``, clamped to ``[0, 100]``.

    Best-effort: on any Redis read failure returns ``(0, 0, 0.0)`` so the trading
    ops-metrics flush still emits a (safe, non-paging) datapoint rather than
    going silent — process liveness is covered separately by the heartbeat.
    """
    try:
        daily_pnl = int(rc.get_int(K.DAILY_PNL_KEY, default=0) or 0)
        equity = int(rc.get_int(_EQUITY_KEY, default=0) or 0)
        peak = int(rc.get_int(K.PEAK_EQUITY_KEY, default=0) or 0)
    except Exception as exc:
        logger.warning("read_drawdown_snapshot failed: {}", exc)
        return 0, 0, 0.0
    drawdown_pct = (peak - equity) / peak * 100.0 if peak > 0 and equity < peak else 0.0
    return daily_pnl, equity, max(0.0, min(100.0, drawdown_pct))


def bump_bracket(rc: RedisClient, city: str, date: str) -> int:
    """Increment the per-city-per-date bracket count. Returns new count."""
    return rc.incr_city_bracket(city, date)


def bump_city_deployed(rc: RedisClient, city: str, cents: int) -> int:
    """Add `cents` to `city_deployed_cents:{city}`. Returns new total."""
    return rc.incr_city_deployed(city, cents)


def bump_daily_deployed(rc: RedisClient, cents: int) -> int:
    """Add `cents` to the `daily_deployed_cents` counter (24h TTL)."""
    new_value = rc.incr_int(K.DAILY_DEPLOYED_KEY, cents)
    rc.conn.expire(K.DAILY_DEPLOYED_KEY, 86_400)
    return new_value


def bump_ticker_deployed(rc: RedisClient, ticker: str, cents: int) -> int:
    """Add `cents` to `ticker_deployed_cents:{ticker}` (24h TTL).

    Mirrors `bump_city_deployed`/`bump_daily_deployed` so the SoD reconciler
    can wipe per-ticker totals at the same cadence as the global daily one.
    """
    return rc.incr_ticker_deployed(ticker, cents)


def get_ticker_deployed(rc: RedisClient, ticker: str) -> int:
    """Read the per-ticker daily-deploy counter (cents)."""
    return rc.get_ticker_deployed(ticker)


def register_active_ticker(rc: RedisClient, ticker: str) -> None:
    """Insert `ticker` into the `active_tickers` set."""
    rc.add_active_tickers([ticker])


def remove_active_ticker(rc: RedisClient, ticker: str) -> None:
    rc.remove_active_ticker(ticker)


def set_cooldown(rc: RedisClient, ticker: str, seconds: int) -> None:
    """Arm the order-cooldown on `ticker` for `seconds`."""
    rc.set_order_cooldown(ticker, seconds)


def set_exit_cooldown(rc: RedisClient, ticker: str, seconds: int) -> None:
    rc.set_exit_cooldown(ticker, seconds)


def set_pause(rc: RedisClient, until_iso: str) -> None:
    """Set the global trading pause (consecutive-loss gate)."""
    rc.set_str(K.PAUSED_UNTIL_KEY, until_iso)


def increment_consecutive_losses(rc: RedisClient) -> int:
    return rc.incr_int(K.CONSECUTIVE_LOSSES_KEY, 1)


def reset_consecutive_losses(rc: RedisClient) -> None:
    rc.set_int(K.CONSECUTIVE_LOSSES_KEY, 0)


# --- Pending-orders dedup (Defect A) ---
#
# Layout: master index `pending_orders` (SET of order_ids) PLUS per-ticker
# SET keys `pending_orders:{ticker}` (each member = order_id). The decision
# pipeline checks the per-ticker key as the dedup gate; the master index is
# kept for backwards compatibility with `startup.py:64` and reconcilers that
# want a flat list. Both halves are written atomically via a pipeline so a
# Redis blip never leaves the index torn.

_PENDING_ORDERS_TTL_SECONDS = 24 * 3600  # 24h safety; reconciler refreshes


def _pending_orders_ticker_key(ticker: str) -> str:
    return f"{K.PENDING_ORDERS_KEY}:{ticker}"


def add_pending_order(
    rc: RedisClient,
    ticker_or_order_id: str,
    order_id: str | None = None,
) -> None:
    """Record an in-flight order for `ticker`.

    Two call shapes are supported for backwards compatibility:
      * `add_pending_order(rc, ticker, order_id)` — new (Defect A) form;
        writes to per-ticker SET *and* the master index atomically.
      * `add_pending_order(rc, order_id)` — legacy form; writes only to
        the master index. Used by `startup.py` callers that don't know
        the ticker.
    """
    if order_id is None:
        # Legacy single-arg form: only the master index gets the order_id.
        rc.conn.sadd(K.PENDING_ORDERS_KEY, ticker_or_order_id)
        return
    ticker = ticker_or_order_id
    per_ticker_key = _pending_orders_ticker_key(ticker)
    pipe = rc.conn.pipeline()
    pipe.sadd(per_ticker_key, order_id)
    pipe.expire(per_ticker_key, _PENDING_ORDERS_TTL_SECONDS)
    pipe.sadd(K.PENDING_ORDERS_KEY, order_id)
    pipe.execute()


def remove_pending_order(
    rc: RedisClient,
    ticker_or_order_id: str,
    order_id: str | None = None,
) -> None:
    """Drop an order from both the per-ticker SET and the master index.

    Two call shapes mirroring `add_pending_order` for compatibility.
    """
    if order_id is None:
        rc.conn.srem(K.PENDING_ORDERS_KEY, ticker_or_order_id)
        return
    ticker = ticker_or_order_id
    per_ticker_key = _pending_orders_ticker_key(ticker)
    pipe = rc.conn.pipeline()
    pipe.srem(per_ticker_key, order_id)
    pipe.srem(K.PENDING_ORDERS_KEY, order_id)
    pipe.execute()


def get_pending_orders(
    rc: RedisClient,
    ticker: str | None = None,
) -> set[str]:
    """Return pending order_ids. With `ticker`, scoped to that ticker only."""
    key = _pending_orders_ticker_key(ticker) if ticker else K.PENDING_ORDERS_KEY
    raw = rc.conn.smembers(key)
    if not raw:
        return set()
    return {m if isinstance(m, str) else m.decode() for m in raw}


def is_pending_order(rc: RedisClient, ticker: str) -> bool:
    """Defect A dedup gate: True iff we have at least one in-flight order on `ticker`."""
    try:
        count = rc.conn.scard(_pending_orders_ticker_key(ticker))
    except Exception as exc:
        logger.warning("is_pending_order: SCARD failed for {}: {}", ticker, exc)
        return False
    return int(count or 0) > 0


def rebuild_pending_orders_from_kalshi(
    rc: RedisClient,
    orders: list,
) -> None:
    """Rebuild `pending_orders:{ticker}` keys from authoritative Kalshi state.

    `orders` is a list of `OrderResponse` (or any object exposing `.ticker`,
    `.order_id`, `.remaining_count`). Only orders with `remaining_count > 0`
    count as still-resting. Closes the WS-miss gap that lets the decision
    pipeline re-fire on a ticker that already has an open order.
    """
    fresh: dict[str, set[str]] = {}
    fresh_master: set[str] = set()
    for o in orders or []:
        try:
            remaining = int(getattr(o, "remaining_count", 0) or 0)
        except (TypeError, ValueError):
            remaining = 0
        if remaining <= 0:
            continue
        ticker = getattr(o, "ticker", "")
        order_id = getattr(o, "order_id", "")
        if not ticker or not order_id:
            continue
        fresh.setdefault(ticker, set()).add(order_id)
        fresh_master.add(order_id)

    pattern = f"{K.PENDING_ORDERS_KEY}:*"
    try:
        existing_keys = list(rc.conn.scan_iter(match=pattern))
    except Exception as exc:
        logger.warning("rebuild_pending_orders: scan failed: {}", exc)
        existing_keys = []

    pipe = rc.conn.pipeline()
    for key in existing_keys:
        pipe.delete(key)
    pipe.delete(K.PENDING_ORDERS_KEY)
    for ticker, ids in fresh.items():
        per_key = _pending_orders_ticker_key(ticker)
        pipe.sadd(per_key, *ids)
        pipe.expire(per_key, _PENDING_ORDERS_TTL_SECONDS)
    if fresh_master:
        pipe.sadd(K.PENDING_ORDERS_KEY, *fresh_master)
    try:
        pipe.execute()
    except Exception as exc:
        logger.warning("rebuild_pending_orders: pipeline failed: {}", exc)


def _scan_city_deployed(rc: RedisClient) -> dict[str, int]:
    pattern = f"{K.CITY_DEPLOYED_PREFIX}*"
    out: dict[str, int] = {}
    iterator: Iterable[str | bytes] = rc.conn.scan_iter(match=pattern)  # type: ignore[assignment]
    for key in iterator:
        key_str = key.decode() if isinstance(key, bytes) else key
        city = key_str[len(K.CITY_DEPLOYED_PREFIX) :]
        out[city] = rc.get_int(key_str)
    return out


def rebuild_live_risk_state(
    rc: RedisClient,
    get_positions_fn=None,
    get_mark_fn: MarkFn | None = None,
) -> LiveRiskState:
    """Hydrate a `LiveRiskState` from Redis for the decision pipeline.

    Reads (with defaults) all hot-state keys — bankroll, peak balance,
    daily/weekly PnL, consecutive losses, pause expiry, daily deployment,
    per-city deployment map.

    Also computes **total equity** (cash + mark-to-market of open
    positions) and updates `PEAK_EQUITY_KEY` if the current equity is a
    new high-water mark. Drawdown is then derived from equity, not cash —
    deploying capital into positions no longer shows up as a "drawdown".

    `get_positions_fn` / `get_mark_fn` are injection points for tests or
    for a future WS-cache-backed mark lookup.
    """
    current = rc.get_int(K.BANKROLL_KEY, default=0)
    peak = rc.get_int(K.PEAK_BALANCE_KEY, default=current)
    daily = rc.get_int(K.DAILY_PNL_KEY, default=0)
    weekly = rc.get_int(K.WEEKLY_PNL_KEY, default=0)
    losses = rc.get_int(K.CONSECUTIVE_LOSSES_KEY, default=0)
    paused = rc.get_str(K.PAUSED_UNTIL_KEY)
    daily_deployed = rc.get_int(K.DAILY_DEPLOYED_KEY, default=0)
    city_deployed = _scan_city_deployed(rc)

    # Total equity = cash + mark-to-market of positions. A failure in
    # position fetch logs and returns cash-only equity (safe fallback).
    equity = compute_equity_cents(
        rc,
        get_positions_fn=get_positions_fn,
        get_mark_fn=get_mark_fn,
    )
    # Seed / update PEAK_EQUITY_KEY. If it's unset, seed with current
    # equity so first-run drawdown = 0 (not 100%). Persist ratchets upward.
    peak_equity = update_peak_equity(rc, equity)
    if peak_equity <= 0:
        # update_peak_equity only writes when equity > peak; if equity==0
        # (first boot, no balance yet) both stay 0 and drawdown_pct falls
        # back to the cash path — correct.
        peak_equity = equity

    logger.debug(
        "Hydrated LiveRiskState: balance={} peak={} equity={} peak_equity={} "
        "daily_pnl={} weekly_pnl={} losses={} paused_until={!r} "
        "daily_deployed={} cities={}",
        current,
        peak,
        equity,
        peak_equity,
        daily,
        weekly,
        losses,
        paused,
        daily_deployed,
        len(city_deployed),
    )

    return LiveRiskState(
        current_balance_cents=current,
        peak_balance_cents=peak if peak > 0 else current,
        daily_pnl_cents=daily,
        weekly_pnl_cents=weekly,
        consecutive_losses=losses,
        paused_until=paused,
        daily_deployed_cents=daily_deployed,
        city_deployed_cents=city_deployed,
        equity_cents=equity,
        peak_equity_cents=peak_equity,
    )


def now_monotonic() -> float:
    """Small indirection for tests that want to freeze time."""
    return time.monotonic()
