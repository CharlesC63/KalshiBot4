"""Track L — Exit Manager.

The ONLY path by which the bot can sell a held position before Kalshi's
23:59 ET auto-settlement.

Trigger model: adverse reforecast. For each held position, re-run the
alpha stack and compute a signed `new_net_edge` (raw signed combined
edge, YES-direction positive). If the signal has flipped >10 ppt
AGAINST the entry side, we exit at the current best bid.

Two hard safety gates:

  1. Redis kill switch `exit_manager_enabled` (default False, re-read
     every loop iteration). When False the loop is a no-op.
  2. `dry_run` flag (env `EXIT_MANAGER_DRY_RUN`, default "true"). When
     True the manager logs exactly what it WOULD have sold but never
     calls `place_order`.

After a 7-day dry-run rehearsal the operator flips
`EXIT_MANAGER_DRY_RUN=false` in systemd env and restarts the service.
No code changes are required to go live.

Cadence: 30 seconds, driven by `ExitManager.loop()` which is launched
from `trading/main.py` as a concurrent task (same pattern as
`position_sync.sync_loop`).
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from loguru import logger

from kalshibot4.agents.trading.decision_pipeline import (
    DecisionContext,
    _apply_live_alpha_weights,
    _compute_combined_edge,
    _forecast_fingerprint,
    _safe_get_metar,
)
from kalshibot4.agents.trading.exit_manager_log import (
    ExitManagerLog,
    compute_realized_pnl_cents,
)
from kalshibot4.shared.kalshi import client as kalshi_client
from kalshibot4.shared.kalshi.client import Orderbook, Position
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.notifications import send_notification
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.settlement.parsing import (
    TICKER_PREFIX_TO_ICAO,
    parse_kalshi_market_structure,
)

# --- Tunables (read from env at call-time, no module-level caching) ----------

# The sole trigger threshold. Signed raw combined edge is YES-positive; a
# long YES is exited when new_net_edge < -0.10, a long NO when
# new_net_edge > +0.10.
ADVERSE_EDGE_THRESHOLD = 0.10

# Kill switch Redis key. Default False (unset).
KILL_SWITCH_KEY = "exit_manager_enabled"

# Main loop cadence in seconds.
DEFAULT_LOOP_INTERVAL_SEC = 30

# When disabled, how often do we emit a DEBUG heartbeat line. The loop
# itself still ticks every `DEFAULT_LOOP_INTERVAL_SEC` but logs silently
# between heartbeats.
DISABLED_HEARTBEAT_SEC = 600  # 10 minutes


@dataclass
class ExitDecision:
    """One potential exit computed by `evaluate_positions`."""

    market_ticker: str
    side: str  # "yes" or "no" — the side we hold
    size: int  # contracts held
    best_bid_cents: int  # price we'd sell at
    new_net_edge: float  # signed, YES-positive
    entry_net_edge: float | None  # if known from trade log
    entry_price_cents: float  # avg cost, in *entry-side* cents
    reason: str  # short reason tag


def _env_bool(name: str, default: bool) -> bool:
    """Read an env var as a bool. Missing/blank → default."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def should_exit(entry_side: str, new_net_edge: float, threshold: float = ADVERSE_EDGE_THRESHOLD) -> bool:
    """Decide whether a position should be exited right now.

    * Long YES: signal flipped away from YES → `new_net_edge < -threshold`.
    * Long NO:  signal flipped toward YES (away from NO) →
      `new_net_edge > +threshold`.
    """
    side = (entry_side or "").lower()
    if side == "yes":
        return new_net_edge < -abs(threshold)
    if side == "no":
        return new_net_edge > abs(threshold)
    return False


class ExitManager:
    """Evaluate open positions and — when live — submit closing orders."""

    def __init__(
        self,
        *,
        context: DecisionContext,
        redis_client: RedisClient,
        s3_client: Any | None = None,
        dry_run: bool | None = None,
        kalshi_client_module: Any = kalshi_client,
        log: ExitManagerLog | None = None,
        threshold: float = ADVERSE_EDGE_THRESHOLD,
        loop_interval_sec: int = DEFAULT_LOOP_INTERVAL_SEC,
    ) -> None:
        self.context = context
        self.redis = redis_client
        self.s3 = s3_client
        self.kalshi = kalshi_client_module
        self.threshold = threshold
        self.loop_interval_sec = int(loop_interval_sec)

        # Dry-run default is True; flips via env var only. 7-day gate.
        if dry_run is None:
            dry_run = _env_bool("EXIT_MANAGER_DRY_RUN", True)
        self.dry_run = bool(dry_run)

        # Kill switch is authoritative; re-read every tick.
        self.enabled = self._read_kill_switch()

        self.log = log or ExitManagerLog(s3_client=s3_client)

        self._last_disabled_heartbeat: datetime | None = None

        logger.info(
            "ExitManager init: dry_run={} enabled(at-startup)={} "
            "threshold={} loop_interval={}s",
            self.dry_run,
            self.enabled,
            self.threshold,
            self.loop_interval_sec,
        )

    # ----- kill switch ------------------------------------------------------

    def _read_kill_switch(self) -> bool:
        """Read `exit_manager_enabled` from Redis. Missing / bad → False."""
        try:
            raw = self.redis.get_str(KILL_SWITCH_KEY) or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("ExitManager: kill-switch read failed: {}", exc)
            return False
        return raw.strip().lower() in {"1", "true", "yes", "on"}

    def _disabled_heartbeat(self) -> None:
        now = datetime.now(tz=UTC)
        if (
            self._last_disabled_heartbeat is None
            or (now - self._last_disabled_heartbeat).total_seconds()
            >= DISABLED_HEARTBEAT_SEC
        ):
            logger.debug(
                "ExitManager: kill-switch disabled (key={}); no-op.",
                KILL_SWITCH_KEY,
            )
            self._last_disabled_heartbeat = now

    # ----- public API -------------------------------------------------------

    def reforecast_edge(self, ticker: str, orderbook: Orderbook) -> float | None:
        """Re-run the alpha stack for a single market. Returns signed raw edge.

        Returns `None` when the stack can't be evaluated (no forecast in
        Redis, missing station, etc.) — the caller treats `None` as "no
        decision", which is strictly safer than guessing.
        """
        try:
            title = self.context.market_titles.get(ticker, "")
            structure = parse_kalshi_market_structure(ticker, title)
            if not structure.station_icao:
                for prefix, icao in TICKER_PREFIX_TO_ICAO.items():
                    up = ticker.upper()
                    if up.startswith(prefix) or up.startswith(f"KX{prefix}"):
                        structure.station_icao = icao
                        break
            station = structure.station_icao
            if not station or structure.target_date is None:
                logger.debug("ExitManager.reforecast: no station/date for {}", ticker)
                return None

            target = "max" if structure.market_type == "high_temp" else "min"
            # Thread the market's settlement date through to the Redis read
            # so the exit-side re-forecast can never pick up a different-day
            # forecast. The ``structure.target_date is None`` guard a few
            # lines up makes ``.isoformat()`` safe. Incident 2026-05-26 §5.
            valid_date = structure.target_date.isoformat()
            forecast = self.context.redis.get_calibrated_forecast(
                station, target, valid_date
            )
            if forecast is None:
                logger.debug(
                    "ExitManager.reforecast: no forecast for {}/{}@{}",
                    station,
                    target,
                    valid_date,
                )
                return None

            _apply_live_alpha_weights(self.context)

            market_price_yes = (
                orderbook.mid_price / 100.0 if orderbook.mid_price else 0.5
            )
            # Seed the same `settlement_p_yes` context field the opens use
            # so emos_edge reads a valid prior.
            try:
                from kalshibot4.shared.settlement.intelligence import (
                    compute_settlement_probability,
                )

                settlement = compute_settlement_probability(
                    forecast,
                    ticker,
                    title,
                    station,
                    structure.target_date,
                )
                self.context.signal_context["settlement_p_yes"] = settlement.p_yes
            except Exception as exc:  # noqa: BLE001
                logger.debug("ExitManager.reforecast: settlement prob failed: {}", exc)

            metar_obs = _safe_get_metar(self.context.redis, station)
            fingerprint = _forecast_fingerprint(forecast)
            combined = _compute_combined_edge(
                ticker,
                station,
                market_price_yes,
                orderbook,
                forecast,
                self.context,
                target=target,
                target_date=structure.target_date,
                metar_obs=metar_obs,
                forecast_timestamp=fingerprint,
            )
            return float(combined.raw_edge)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ExitManager.reforecast_edge failed for {}: {}", ticker, exc)
            metrics.record_error("trading", "exit_manager_reforecast")
            return None

    def evaluate_positions(
        self,
        positions: list[Position] | None = None,
        *,
        orderbook_fetcher: Any = None,
        entry_edges: dict[str, float] | None = None,
    ) -> list[ExitDecision]:
        """Return the list of positions that should exit right now.

        This method is side-effect free w.r.t. Kalshi — it only READS
        the orderbook + forecasts and applies the trigger logic. Use
        `run_once()` to actually log and (when live) execute.

        Args:
            positions: override for `kalshi_client.get_positions()` —
                handy for the rehearsal script and tests.
            orderbook_fetcher: callable `(ticker) -> Orderbook | None`.
                Defaults to `kalshi_client.get_orderbook`.
            entry_edges: optional map of `ticker -> signed entry edge`
                if the caller has that context (e.g., pulled from the
                trade log). Used only for logging.
        """
        if orderbook_fetcher is None:
            orderbook_fetcher = self.kalshi.get_orderbook

        if positions is None:
            try:
                positions = self.kalshi.get_positions()
            except Exception as exc:  # noqa: BLE001
                logger.warning("ExitManager.evaluate: get_positions failed: {}", exc)
                return []

        decisions: list[ExitDecision] = []
        entry_edges = dict(entry_edges or {})

        for pos in positions:
            if getattr(pos, "contracts", 0) <= 0:
                continue
            ticker = pos.ticker
            try:
                ob = orderbook_fetcher(ticker)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "ExitManager.evaluate: get_orderbook failed for {}: {}",
                    ticker,
                    exc,
                )
                continue
            if ob is None:
                continue

            new_edge = self.reforecast_edge(ticker, ob)
            if new_edge is None:
                continue

            if not should_exit(pos.side, new_edge, self.threshold):
                continue

            best_bid_cents = _resolve_exit_bid_cents(ob, pos.side)
            if best_bid_cents is None:
                logger.debug(
                    "ExitManager.evaluate: {} has no {} bid to sell into; skipping",
                    ticker,
                    pos.side,
                )
                continue

            decisions.append(
                ExitDecision(
                    market_ticker=ticker,
                    side=pos.side,
                    size=int(pos.contracts),
                    best_bid_cents=int(best_bid_cents),
                    new_net_edge=float(new_edge),
                    entry_net_edge=entry_edges.get(ticker),
                    entry_price_cents=float(pos.avg_price_cents or 0.0),
                    reason=f"edge_flipped_{pos.side}",
                )
            )

        return decisions

    async def run_once(
        self,
        *,
        positions: list[Position] | None = None,
        orderbook_fetcher: Any = None,
        entry_edges: dict[str, float] | None = None,
    ) -> list[ExitDecision]:
        """One evaluation tick. Returns the decisions that were acted on.

        * Re-reads the kill switch.
        * If disabled → heartbeat + no-op.
        * If enabled + dry_run → log what would have sold, no order.
        * If enabled + live → place `sell` order for each decision,
          update bookkeeping, dispatch one batched notification.
        """
        self.enabled = self._read_kill_switch()
        if not self.enabled:
            self._disabled_heartbeat()
            return []

        # Do the (blocking) REST + alpha work off the event loop.
        decisions = await asyncio.to_thread(
            self.evaluate_positions,
            positions,
            orderbook_fetcher=orderbook_fetcher,
            entry_edges=entry_edges,
        )

        if not decisions:
            return []

        acted: list[ExitDecision] = []
        for d in decisions:
            action = "dry_run" if self.dry_run else "executed"
            entry_log = self.log.build_entry(
                market_ticker=d.market_ticker,
                entry_side=d.side,
                entry_net_edge=d.entry_net_edge,
                new_net_edge=d.new_net_edge,
                size=d.size,
                best_bid_cents=d.best_bid_cents,
                entry_price_cents=d.entry_price_cents,
                action=action,
                reason=d.reason,
                extras={"threshold": self.threshold},
            )

            if self.dry_run:
                self.log.append(entry_log)
                logger.info(
                    "ExitManager DRY-RUN would sell {} {} {}x @ {}c "
                    "(new_edge={:+.3f} realized={:+.0f}c)",
                    d.market_ticker,
                    d.side,
                    d.size,
                    d.best_bid_cents,
                    d.new_net_edge,
                    entry_log.realized_pnl_cents,
                )
                acted.append(d)
                metrics.TRADING_ORDERS_TOTAL.labels(
                    side=f"sell_{d.side}",
                    outcome="dry_run",
                ).inc()
                continue

            # LIVE path — place a real sell order at best_bid_cents.
            try:
                response = await asyncio.to_thread(
                    self.kalshi.place_order,
                    d.market_ticker,
                    d.side,        # side unchanged — we're selling THAT side
                    d.best_bid_cents,
                    d.size,
                    "limit",
                    "sell",
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "ExitManager: place_order(sell) failed for {}: {}",
                    d.market_ticker,
                    exc,
                )
                metrics.record_error("trading", "exit_manager_place_order")
                metrics.TRADING_ORDERS_TOTAL.labels(
                    side=f"sell_{d.side}",
                    outcome="rejected",
                ).inc()
                # Still log the attempt so the trail is complete.
                failed_entry = self.log.build_entry(
                    market_ticker=d.market_ticker,
                    entry_side=d.side,
                    entry_net_edge=d.entry_net_edge,
                    new_net_edge=d.new_net_edge,
                    size=d.size,
                    best_bid_cents=d.best_bid_cents,
                    entry_price_cents=d.entry_price_cents,
                    action="skipped",
                    reason=f"place_order_failed:{exc.__class__.__name__}",
                    extras={"threshold": self.threshold},
                )
                self.log.append(failed_entry)
                continue

            self.log.append(entry_log)
            acted.append(d)
            metrics.TRADING_ORDERS_TOTAL.labels(
                side=f"sell_{d.side}",
                outcome="filled" if getattr(response, "status", "") in {"filled", "resting", "dry_run"} else "canceled",
            ).inc()

            # Bookkeeping — arm an exit cooldown so position_sync doesn't
            # instantly re-add the ticker, and remove from active set.
            try:
                from kalshibot4.agents.trading import risk_state_redis as rsr

                await asyncio.to_thread(
                    rsr.set_exit_cooldown, self.redis, d.market_ticker, 300
                )
                await asyncio.to_thread(
                    rsr.remove_active_ticker, self.redis, d.market_ticker
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "ExitManager: post-exit bookkeeping failed for {}: {}",
                    d.market_ticker,
                    exc,
                )

        # Dispatch ONE batched in-app notification when live and we acted.
        if acted and not self.dry_run:
            self._dispatch_notification(acted)

        return acted

    async def loop(self, stop_event: asyncio.Event | None = None) -> None:
        """Run `run_once` forever on the configured cadence."""
        logger.info(
            "ExitManager.loop started (interval={}s, dry_run={})",
            self.loop_interval_sec,
            self.dry_run,
        )
        while True:
            if stop_event is not None and stop_event.is_set():
                logger.info("ExitManager.loop: stop_event set, exiting")
                return
            try:
                await self.run_once()
            except Exception as exc:  # noqa: BLE001
                logger.exception("ExitManager.loop tick crashed: {}", exc)
                metrics.record_error("trading", "exit_manager_loop")
            try:
                if stop_event is not None:
                    await asyncio.wait_for(
                        stop_event.wait(), timeout=self.loop_interval_sec
                    )
                    return
                await asyncio.sleep(self.loop_interval_sec)
            except TimeoutError:
                continue

    # ----- helpers ----------------------------------------------------------

    def _dispatch_notification(self, acted: list[ExitDecision]) -> None:
        """Send a single in-app notification summarising `acted`."""
        if not acted:
            return

        # Sum realized P&L in dollars for the batch (best-effort — we
        # recompute here using the same sign rule as the log).
        total_cents = 0.0
        for d in acted:
            total_cents += compute_realized_pnl_cents(
                entry_side=d.side,
                entry_price_cents=d.entry_price_cents,
                exit_price_cents=d.best_bid_cents,
                size=d.size,
            )
        total_dollars = total_cents / 100.0

        if len(acted) == 1:
            d = acted[0]
            title = "KB4 exit executed"
            body = (
                f"{d.market_ticker} {d.side} sold {d.size}@{d.best_bid_cents}c, "
                f"realized ${total_dollars:+.2f}, "
                f"reason: edge flipped to {d.new_net_edge:+.2f}"
            )
        else:
            tickers = ", ".join(a.market_ticker for a in acted)
            title = f"KB4 exits executed ({len(acted)})"
            body = (
                f"{len(acted)} positions closed, realized ${total_dollars:+.2f} total. "
                f"Markets: {tickers}"
            )
        try:
            send_notification(
                title=title,
                body=body,
                redis_client=self.redis,
                tags={"component": "exit_manager", "count": len(acted)},
            )
        except Exception as exc:  # noqa: BLE001
            # Notifications MUST NOT break the trading path.
            logger.warning("ExitManager: notification dispatch failed: {}", exc)


def _resolve_exit_bid_cents(orderbook: Orderbook, entry_side: str) -> int | None:
    """Return the cents-priced bid we'd sell into, in entry-side denomination.

    * YES position: sell into the best YES bid → `orderbook.best_bid`.
    * NO position: sell into the best NO bid → `orderbook.no_bids_raw[0][0]`.

    Returns None when that side of the book is empty.
    """
    side = (entry_side or "").lower()
    if side == "yes":
        bid = getattr(orderbook, "best_bid", None)
        if bid is None or bid <= 0:
            return None
        return int(bid)
    if side == "no":
        raw = getattr(orderbook, "no_bids_raw", None) or []
        if not raw:
            return None
        try:
            return int(raw[0][0])
        except (IndexError, TypeError, ValueError):
            return None
    return None


__all__ = [
    "ADVERSE_EDGE_THRESHOLD",
    "KILL_SWITCH_KEY",
    "ExitDecision",
    "ExitManager",
    "should_exit",
]


# Suppress unused-import warning for timedelta (kept in case future
# throttling is added); loguru/typing dont need it.
_ = timedelta
