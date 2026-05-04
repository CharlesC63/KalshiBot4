"""Boot-time reconstruction for Agent 2.

`reconstruct_state(rc)` reads every piece of hot state Agent 2 needs
before it can safely start processing WS events:

  * `active_tickers` — the set we'll resubscribe the WS to.
  * `pending_orders`  — order IDs that were mid-flight at shutdown; we
    leave them alone but log them so we can alert if any are still
    resting past their close time.
  * `paused_until` + `daily_pnl` + `consecutive_losses` (via
    `rebuild_live_risk_state`) — drives whether `can_trade` lets us
    trade at all until the pause expires.

If nothing is populated (fresh Redis), we fall back to an empty set of
tickers — the next ingestion cycle will repopulate `active_tickers` via
market discovery.
"""

from __future__ import annotations

import asyncio

from loguru import logger

from kalshibot4.agents.trading import reconcile as reconcile_mod
from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.shared.kalshi import client as kalshi_client
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.risk.controls import LiveRiskState


async def reconstruct_state(rc: RedisClient) -> tuple[set[str], LiveRiskState]:
    """Return `(tickers_to_resubscribe, live_risk_state)`.

    Additionally calls `reconcile.reconcile_once` to resync `bankroll_cents`
    and `held_positions` from Kalshi after any crash/restart. This is the
    Finding-B fix: without this, Redis state silently drifts every time
    markets settle overnight.
    """
    # Pull Kalshi-authoritative balance & positions BEFORE hydrating so
    # the LiveRiskState we return already reflects reality. A failure here
    # is non-fatal — we log and fall through to the pure-Redis hydration.
    try:
        recon = await reconcile_mod.reconcile_once(rc, kalshi_client)
        if recon.success:
            logger.info(
                "startup.reconcile: balance={}c (was {}c), held={} (was {}), "
                "daily_pnl={}c",
                recon.new_bankroll_cents,
                recon.previous_bankroll_cents,
                len(recon.new_held),
                len(recon.previous_held),
                recon.daily_pnl_cents,
            )
        else:
            logger.warning(
                "startup.reconcile: failed ({}), falling back to Redis-only state",
                recon.error,
            )
    except Exception as exc:  # noqa: BLE001 — must not block boot
        logger.exception("startup.reconcile: crashed (swallowed): {}", exc)

    tickers = await asyncio.to_thread(rc.get_active_tickers)
    pending = await asyncio.to_thread(rsr.get_pending_orders, rc)
    state = await asyncio.to_thread(rsr.rebuild_live_risk_state, rc)

    logger.info(
        "startup.reconstruct_state: {} active tickers, {} pending orders, "
        "balance={}c daily_pnl={}c paused_until={!r}",
        len(tickers),
        len(pending),
        state.current_balance_cents,
        state.daily_pnl_cents,
        state.paused_until,
    )

    if pending:
        logger.warning(
            "startup.reconstruct_state: {} pending orders from previous session: {}",
            len(pending),
            sorted(pending),
        )

    return tickers, state
