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


def add_pending_order(rc: RedisClient, order_id: str) -> None:
    rc.conn.sadd(K.PENDING_ORDERS_KEY, order_id)


def remove_pending_order(rc: RedisClient, order_id: str) -> None:
    rc.conn.srem(K.PENDING_ORDERS_KEY, order_id)


def get_pending_orders(rc: RedisClient) -> set[str]:
    raw = rc.conn.smembers(K.PENDING_ORDERS_KEY)
    if not raw:
        return set()
    return {m if isinstance(m, str) else m.decode() for m in raw}


def _scan_city_deployed(rc: RedisClient) -> dict[str, int]:
    pattern = f"{K.CITY_DEPLOYED_PREFIX}*"
    out: dict[str, int] = {}
    iterator: Iterable[str | bytes] = rc.conn.scan_iter(match=pattern)  # type: ignore[assignment]
    for key in iterator:
        key_str = key.decode() if isinstance(key, bytes) else key
        city = key_str[len(K.CITY_DEPLOYED_PREFIX) :]
        out[city] = rc.get_int(key_str)
    return out


def rebuild_live_risk_state(rc: RedisClient) -> LiveRiskState:
    """Hydrate a `LiveRiskState` from Redis for the decision pipeline.

    Reads (with defaults) all hot-state keys — bankroll, peak balance,
    daily/weekly PnL, consecutive losses, pause expiry, daily deployment,
    per-city deployment map.
    """
    current = rc.get_int(K.BANKROLL_KEY, default=0)
    peak = rc.get_int(K.PEAK_BALANCE_KEY, default=current)
    daily = rc.get_int(K.DAILY_PNL_KEY, default=0)
    weekly = rc.get_int(K.WEEKLY_PNL_KEY, default=0)
    losses = rc.get_int(K.CONSECUTIVE_LOSSES_KEY, default=0)
    paused = rc.get_str(K.PAUSED_UNTIL_KEY)
    daily_deployed = rc.get_int(K.DAILY_DEPLOYED_KEY, default=0)
    city_deployed = _scan_city_deployed(rc)

    logger.debug(
        "Hydrated LiveRiskState: balance={} peak={} daily_pnl={} weekly_pnl={} "
        "losses={} paused_until={!r} daily_deployed={} cities={}",
        current,
        peak,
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
    )


def now_monotonic() -> float:
    """Small indirection for tests that want to freeze time."""
    return time.monotonic()
