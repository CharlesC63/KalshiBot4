"""Settlement / balance reconciliation for Agent 2 (Trading).

**Why this exists (Finding B, 2026-04-21 audit):**

Kalshi settles weather markets at ~23:59 local on the settlement date.
On settlement, the account balance is credited/debited on Kalshi's side
but there is NO WebSocket event delivered to the bot. Without this
reconcile loop, `bankroll_cents` in Redis will silently diverge from the
true account balance forever — poisoning Kelly sizing (under-sizes after
wins, over-sizes after losses) and the drawdown-halt math (which reads
`peak - bankroll`). The `get_balance()` / `get_positions()` helpers
already exist in `shared.kalshi.client`; this module is the missing
caller.

**Design:**

- A single coroutine `reconcile_once(rc, client)` that:
  1. Calls `get_balance()` → new `bankroll_cents`.
  2. Calls `get_positions()` → authoritative set of held tickers.
  3. Compares against Redis (`bankroll_cents`, `held_positions`) and
     logs the diff at INFO.
  4. Overwrites `bankroll_cents` via `rsr.set_bankroll` (which also
     bumps `peak_balance_cents` correctly).
  5. Overwrites `held_positions` if divergent.
  6. Captures/reads `bankroll_start_of_day_cents` (24h TTL) to compute
     `daily_pnl_cents = new_bankroll - start_of_day_bankroll`.
- A long-running `run_reconcile_loop(rc, client, stop_event)` that runs
  `reconcile_once` at a fixed interval (default 1h) AND additionally
  targets a quiet-window reconcile at 00:15 UTC (post-US-settlement).
- Called on startup from `agents.trading.startup.reconstruct_state` so
  Redis state resyncs after any crash or manual restart.

All external calls are wrapped — a failed reconcile **must not** crash
the trading service; the next iteration will retry.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

UTC = UTC

from loguru import logger  # noqa: E402 - kept below UTC re-export

from kalshibot4.agents.trading import risk_state_redis as rsr  # noqa: E402
from kalshibot4.agents.trading.position_sync import (  # noqa: E402
    HELD_POSITIONS_KEY,
    _replace_held_positions,
)
from kalshibot4.shared.kalshi import client as kalshi_client  # noqa: E402
from kalshibot4.shared.metrics import prometheus as metrics  # noqa: E402
from kalshibot4.shared.redis.client import RedisClient  # noqa: E402
from kalshibot4.shared.risk.equity import positions_market_value_cents  # noqa: E402

BANKROLL_SOD_KEY = "bankroll_start_of_day_cents"
BANKROLL_SOD_TTL_SECONDS = 86_400  # 24h

# Start-of-day EQUITY baseline (cash + mark-to-market of positions).
# `daily_pnl` must be driven by equity delta, not cash delta: buying
# $150 of contracts moves $150 from cash into position value, so equity
# is flat but bankroll drops $150. Using bankroll delta mis-reports this
# as a $150 loss. Same TTL / lifecycle as BANKROLL_SOD_KEY — both are
# captured together at SoD rollover and bumped together by capital events.
EQUITY_SOD_KEY = "equity_start_of_day_cents"
EQUITY_SOD_TTL_SECONDS = 86_400  # 24h

# Persisted snapshot of positions from the previous reconcile, used to
# estimate the upper bound on settlement credits in the current window.
# JSON: {ticker: {"contracts": int, "avg_price_cents": float}}.
RECONCILE_PREV_POSITIONS_KEY = "reconcile_prev_positions"
RECONCILE_PREV_POSITIONS_TTL_SECONDS = 7 * 86_400  # 7d safety

# Capital-event audit trail (deposits / withdrawals autonomously detected).
# Written as `capital_events:{ts}` JSON with a 30-day TTL.
CAPITAL_EVENT_KEY_PREFIX = "capital_events:"
CAPITAL_EVENT_TTL_SECONDS = 30 * 86_400

# Timestamp (ms) of the last reconcile that observed this bankroll —
# anchors the Kalshi-REST cross-check window. 24h TTL (if a reconcile
# hasn't run in a day something else is already broken).
RECONCILE_LAST_TS_KEY = "reconcile_last_ts_ms"
RECONCILE_LAST_TS_TTL_SECONDS = 86_400

# Minimum tolerance to absorb rounding, fees, and tiny discrepancies.
# Anything within +/- this band is treated as noise / P&L, not a capital event.
CAPITAL_EVENT_TOLERANCE_CENTS = 50  # $0.50

# Persisted mark-to-market snapshot (cents) from the most recent reconcile.
# Consumed by `cron_health_redis.py` as its primary equity source to avoid
# hammering Kalshi REST every hour. TTL is intentionally ~2h: if the
# reconciler crashes / stops, these keys expire and the health cron falls
# back to live Kalshi REST MtM. Atomic with bankroll/pnl writes in the
# `_atomic_sod_and_pnl_write` pipeline below.
POSITIONS_VALUE_KEY = "positions_value_cents"
EQUITY_KEY = "equity_cents"
RECONCILE_MTM_TTL_SECONDS = 2 * 3600  # 2h — expires if reconciler stalls

# How far to pad the Kalshi-REST cross-check window on each side to
# absorb clock skew / settlement-ledger latency.
CAPITAL_EVENT_WINDOW_PAD_SECONDS = 600  # ±10 minutes

# Conservative fallback used ONLY when we cannot estimate the settlement
# ceiling (e.g. first reconcile ever, no prev-positions snapshot yet).
# A capital event fires only if |actual_delta| > max(this, 50% of prev_bankroll).
CAPITAL_EVENT_FALLBACK_MIN_CENTS = 2_500  # $25


@dataclass
class ReconcileResult:
    """Outcome of one reconcile pass (returned for tests / metrics).

    `success=False` means the API call failed and Redis was NOT touched.
    `changed=True` means Redis state was written (balance or positions
    diverged from Kalshi).
    """

    success: bool = False
    changed: bool = False
    previous_bankroll_cents: int = 0
    new_bankroll_cents: int = 0
    previous_held: set[str] = field(default_factory=set)
    new_held: set[str] = field(default_factory=set)
    positions_added: set[str] = field(default_factory=set)
    positions_removed: set[str] = field(default_factory=set)
    start_of_day_bankroll_cents: int = 0
    start_of_day_equity_cents: int = 0
    new_equity_cents: int = 0
    positions_value_cents: int = 0
    daily_pnl_cents: int = 0
    error: str = ""
    # Capital-event classifier outputs. `capital_event_type` is one of
    # "" (none), "deposit", "withdrawal". `capital_event_cents` is the
    # signed size of the event (positive for deposit, negative for
    # withdrawal). `unexplained_delta_cents` is the bankroll change that
    # could not be attributed to fills or settlements.
    capital_event_type: str = ""
    capital_event_cents: int = 0
    unexplained_delta_cents: int = 0
    expected_balance_change_cents: int = 0
    actual_balance_change_cents: int = 0
    # Signed cash impact computed from Kalshi REST fills + settlements
    # in the window [prev_reconcile_ts - pad, now + pad]. Negative for
    # buy-dominated windows, positive for sell/settlement-dominated.
    kalshi_explained_cents: int = 0
    # True when the Kalshi REST cross-check succeeded; False when we
    # failed closed (treated the whole delta as trading P&L, no SoD bump).
    kalshi_cross_check_ok: bool = False


def signed_cash_delta_from_fill(fill: dict) -> int:
    """Return the signed cents impact of a single Kalshi fill on cash.

    Convention (our cash = `bankroll_cents`):
    - action='buy'  → cash DECREASES by (price_cents * count) → negative.
    - action='sell' → cash INCREASES by (price_cents * count) → positive.

    `side` ('yes'|'no') selects which price field to use. Kalshi returns
    the price in cents as an integer in `yes_price`/`no_price`. `count`
    (int) is preferred; falls back to `count_fp` (string) if needed.
    """
    side = str(fill.get("side", "yes")).lower()
    action = str(fill.get("action", "buy")).lower()
    price_cents = fill.get("yes_price") if side == "yes" else fill.get("no_price")
    if price_cents is None:
        # Best-effort fallback: price_dollars fields may exist.
        pd_field = (
            "yes_price_dollars" if side == "yes" else "no_price_dollars"
        )
        try:
            price_cents = round(float(fill.get(pd_field, 0.0)) * 100)
        except (TypeError, ValueError):
            price_cents = 0
    try:
        price_cents = int(price_cents)
    except (TypeError, ValueError):
        price_cents = 0

    count = fill.get("count")
    if count is None:
        try:
            count = int(float(fill.get("count_fp", 0)))
        except (TypeError, ValueError):
            count = 0
    try:
        count = int(count)
    except (TypeError, ValueError):
        count = 0

    gross = price_cents * count
    # Fees are included in Kalshi settlements/balance; per their API the
    # balance delta for a fill = gross premium. Fees are accounted
    # separately in settlements. We ignore fees here (the tolerance band
    # absorbs fee-level noise of a few cents per fill).
    return -gross if action == "buy" else gross


def signed_cash_delta_from_settlement(settlement: dict) -> int:
    """Return the signed cents impact of a settlement on cash.

    Kalshi's settlement `revenue` field is already the net cents credited
    to the account at settlement (100 * winning_contracts, or the cost
    basis returned for a 'void' settlement). Positive = credit (cash ↑).
    Settlements never DEBIT cash beyond zero — the cost was sunk at open.
    """
    rev = settlement.get("revenue")
    if rev is None:
        return 0
    try:
        return int(rev)
    except (TypeError, ValueError):
        return 0


async def _fetch_kalshi_explained_delta(
    client,
    window_start_ts: int,
    window_end_ts: int,
) -> tuple[int, int, int, bool]:
    """Sum signed cash impact from Kalshi REST fills+settlements in window.

    Returns (explained_cents, n_fills, n_settlements, ok). `ok=False`
    means the REST lookup failed — caller must fail CLOSED (treat the
    entire bankroll delta as trading P&L and skip SoD bumps).
    """
    try:
        fills = await asyncio.to_thread(
            client.get_fills, window_start_ts, window_end_ts
        )
    except Exception as exc:
        logger.warning("reconcile: get_fills failed ({}); failing closed on classifier", exc)
        metrics.record_error("trading", "reconcile_get_fills")
        return 0, 0, 0, False

    try:
        settlements = await asyncio.to_thread(
            client.get_settlements, window_start_ts, window_end_ts
        )
    except Exception as exc:
        logger.warning(
            "reconcile: get_settlements failed ({}); failing closed on classifier", exc
        )
        metrics.record_error("trading", "reconcile_get_settlements")
        return 0, 0, 0, False

    explained = 0
    for f in fills or []:
        explained += signed_cash_delta_from_fill(f)
    for s in settlements or []:
        explained += signed_cash_delta_from_settlement(s)
    return explained, len(fills or []), len(settlements or []), True


async def reconcile_once(
    rc: RedisClient,
    client=kalshi_client,
    get_mark_fn: Callable[[str, str], int | None] | None = None,
) -> ReconcileResult:
    """Pull balance + positions from Kalshi, overwrite Redis on divergence.

    Parameters
    ----------
    rc:
        Redis client (Agent 2's shared handle).
    client:
        Module exposing `get_balance() -> float` (dollars) and
        `get_positions() -> list[Position]`. Defaults to the real
        `shared.kalshi.client`; tests inject a stub.

    Returns
    -------
    ReconcileResult with the new/previous state. On any API failure,
    `success=False` and Redis is left untouched.
    """
    result = ReconcileResult()

    # 1. Pull balance (API call, sync → to_thread).
    try:
        balance_dollars: float = await asyncio.to_thread(client.get_balance)
    except Exception as exc:
        logger.exception("reconcile: get_balance failed: {}", exc)
        metrics.record_error("trading", "reconcile_get_balance")
        result.error = f"get_balance: {exc}"
        return result

    new_bankroll_cents = int(round(balance_dollars * 100))  # noqa: RUF046 - explicit int cast preserves contract

    # 2. Pull positions.
    try:
        positions = await asyncio.to_thread(client.get_positions)
    except Exception as exc:
        logger.exception("reconcile: get_positions failed: {}", exc)
        metrics.record_error("trading", "reconcile_get_positions")
        result.error = f"get_positions: {exc}"
        return result

    new_held: set[str] = {p.ticker for p in positions if getattr(p, "contracts", 0) > 0}

    # Bug 3 / KB4-PNF-303 fix (Option A): use Kalshi's authoritative
    # server-side `portfolio_value` (cents) from `/portfolio/balance` as the
    # mark-to-market value of open positions. The previous local computation
    # via `positions_market_value_cents` had to work around the fact that
    # `Position.market_price_cents` is hardcoded to 0.0 in the REST parser
    # (Kalshi's `/portfolio/positions` does NOT return a per-position mark)
    # and fell through to the conservative `avg_price_cents` ladder, which
    # systematically understated equity on profitable positions and
    # overstated it on losing positions. Kalshi's `portfolio_value` is the
    # ground-truth mid-priced mark across all open positions, so reconcile
    # now matches what the Kalshi web UI shows.
    #
    # Fallback: if the call fails (network blip, rate-limit, schema change),
    # we degrade gracefully to the previous local ladder so reconcile still
    # makes progress rather than aborting an entire cycle.
    try:
        positions_value_cents = await asyncio.to_thread(
            client.get_portfolio_value_cents
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning(
            "reconcile: get_portfolio_value_cents failed ({}); "
            "falling back to local positions_market_value_cents ladder",
            exc,
        )
        metrics.record_error("trading", "reconcile_portfolio_value")
        positions_value_cents = positions_market_value_cents(
            positions, get_mark_fn=get_mark_fn
        )

    # 3. Read previous Redis state.
    try:
        prev_bankroll = await asyncio.to_thread(rc.get_int, "bankroll_cents", 0)
        prev_held_raw = await asyncio.to_thread(rc.conn.smembers, HELD_POSITIONS_KEY)
        prev_positions_raw = await asyncio.to_thread(
            rc.get_str, RECONCILE_PREV_POSITIONS_KEY
        )
    except Exception as exc:
        logger.exception("reconcile: Redis read failed: {}", exc)
        metrics.record_error("trading", "reconcile_redis_read")
        result.error = f"redis_read: {exc}"
        return result

    prev_held: set[str] = {
        t.decode() if isinstance(t, bytes) else t for t in (prev_held_raw or set())
    }

    # Parse the per-ticker snapshot from the previous reconcile (if any).
    # Used to upper-bound the settlement credit that could have arrived in
    # this window. Absence just means this is the first post-upgrade
    # reconcile — we fall back to a conservative threshold below.
    prev_positions_map: dict[str, dict[str, float]] = {}
    if prev_positions_raw:
        try:
            parsed = json.loads(prev_positions_raw)
            if isinstance(parsed, dict):
                prev_positions_map = parsed
        except (ValueError, TypeError) as exc:
            logger.warning(
                "reconcile: could not parse {}: {}",
                RECONCILE_PREV_POSITIONS_KEY,
                exc,
            )

    # 4. Compute diffs.
    added = new_held - prev_held
    removed = prev_held - new_held
    balance_diff = new_bankroll_cents - prev_bankroll
    changed = bool(added or removed or balance_diff != 0)

    # 5. Start-of-day baselines (for daily PnL).
    #   - If `bankroll_start_of_day_cents` is absent, seed it with the NEW
    #     balance and 24h TTL — this is the first reconcile of the day.
    #   - If `equity_start_of_day_cents` is absent, seed it with the NEW
    #     equity (bankroll + positions_value) and 24h TTL.
    #   - On backfill (bankroll_sod exists but equity_sod is missing, e.g.
    #     first deploy of this fix mid-session), we reset equity_sod to the
    #     CURRENT equity and log a warning — today's daily_pnl baseline is
    #     reset (reads ~$0 now, accurate from here on).
    new_equity_cents = new_bankroll_cents + positions_value_cents

    try:
        sod_raw = await asyncio.to_thread(rc.get_str, BANKROLL_SOD_KEY)
    except Exception as exc:
        logger.warning("reconcile: could not read {}: {}", BANKROLL_SOD_KEY, exc)
        sod_raw = ""

    try:
        equity_sod_raw = await asyncio.to_thread(rc.get_str, EQUITY_SOD_KEY)
    except Exception as exc:
        logger.warning("reconcile: could not read {}: {}", EQUITY_SOD_KEY, exc)
        equity_sod_raw = ""

    sod_was_just_seeded = not sod_raw
    if not sod_raw:
        sod_cents = new_bankroll_cents
        try:
            await asyncio.to_thread(
                rc.set_str,
                BANKROLL_SOD_KEY,
                str(sod_cents),
                BANKROLL_SOD_TTL_SECONDS,
            )
            logger.info(
                "reconcile: seeded start-of-day bankroll = {}c (TTL 24h)",
                sod_cents,
            )
        except Exception as exc:
            logger.warning("reconcile: could not write {}: {}", BANKROLL_SOD_KEY, exc)
    else:
        try:
            sod_cents = int(sod_raw)
        except ValueError:
            logger.warning(
                "reconcile: {} has non-int value {!r}; reseeding",
                BANKROLL_SOD_KEY,
                sod_raw,
            )
            sod_cents = new_bankroll_cents
            try:
                await asyncio.to_thread(
                    rc.set_str,
                    BANKROLL_SOD_KEY,
                    str(sod_cents),
                    BANKROLL_SOD_TTL_SECONDS,
                )
            except Exception:
                pass

    # Equity SoD — seed or backfill.
    equity_sod_was_just_seeded = not equity_sod_raw  # noqa: F841 - kept as a future-use flag
    if not equity_sod_raw:
        equity_sod_cents = new_equity_cents
        # Distinguish "first reconcile ever" (sod_was_just_seeded == True)
        # from "backfill on existing session" (bankroll_sod already exists
        # but equity_sod doesn't — we're mid-day, resetting the baseline).
        if not sod_was_just_seeded:
            logger.warning(
                "reconcile: equity_start_of_day_cents missing but "
                "bankroll_start_of_day_cents exists; resetting equity SoD "
                "baseline to current equity={}c. Today's daily_pnl baseline "
                "is reset from this point forward.",
                equity_sod_cents,
            )
        else:
            logger.info(
                "reconcile: seeded start-of-day equity = {}c (TTL 24h)",
                equity_sod_cents,
            )
        try:
            await asyncio.to_thread(
                rc.set_str,
                EQUITY_SOD_KEY,
                str(equity_sod_cents),
                EQUITY_SOD_TTL_SECONDS,
            )
        except Exception as exc:
            logger.warning("reconcile: could not write {}: {}", EQUITY_SOD_KEY, exc)
    else:
        try:
            equity_sod_cents = int(equity_sod_raw)
        except ValueError:
            logger.warning(
                "reconcile: {} has non-int value {!r}; reseeding to current equity",
                EQUITY_SOD_KEY,
                equity_sod_raw,
            )
            equity_sod_cents = new_equity_cents
            try:
                await asyncio.to_thread(
                    rc.set_str,
                    EQUITY_SOD_KEY,
                    str(equity_sod_cents),
                    EQUITY_SOD_TTL_SECONDS,
                )
            except Exception:
                pass

    # 5b. Autonomous deposit / withdrawal classifier — Kalshi-REST backed.
    #
    # Between reconciles, cash in Redis is moved by:
    #   (a) `on_fill` (WS) — each observed fill debits/credits bankroll
    #       based on action/side/price/count.
    #   (b) Nothing else from the bot's side.
    #
    # Kalshi-side, cash moves for:
    #   (a') Fills (may arrive out-of-band — WS drop, restart, lag).
    #   (b')  Settlements at market resolution.
    #   (c')  User deposits/withdrawals (external ACH etc.).
    #
    # `actual_delta = new_bankroll - prev_bankroll` is the raw change
    # we observed in Redis. `explained_delta` is the signed cash impact
    # of all fills+settlements from Kalshi REST in the reconcile window
    # [prev_reconcile_ts - pad, now + pad] MINUS the fills that were
    # already applied to Redis by `on_fill` (i.e., sum_fill_delta equals
    # zero from Redis's POV only if every WS fill was successfully
    # processed — which on restart is NOT guaranteed).
    #
    # For the classifier:
    #   fill_delta_in_window     = Σ signed cash impact of Kalshi fills
    #                              in the window (negative on buys, pos on sells).
    #                              These fills ARE already reflected in Kalshi's
    #                              current balance, and mostly in Redis too via
    #                              `on_fill` — but not necessarily.
    #   settlement_delta_in_window = Σ `revenue` from settlements in window.
    #   explained_delta          = fill_delta + settlement_delta.
    #
    # Because `on_fill` applied the same fills to Redis already, for a
    # healthy session:  actual_delta ≈ settlement_delta (the settlement
    # credits that the WS never sees). For a restart where some fills
    # were missed:      actual_delta ≈ fill_delta (missed) + settlement_delta.
    #
    # Kalshi's `actual_delta` equals `explained_delta` MINUS whatever
    # fills `on_fill` already applied. Since we don't have a reliable
    # accounting of which fills hit `on_fill`, we use a PROTECTIVE
    # comparison: if |actual_delta - explained_delta| <= tolerance +
    # max_possible_missed_fills (bounded by window fill volume),
    # classify as trading_pnl.
    #
    # In practice we fall through to this simple rule: if the Kalshi REST
    # cross-check succeeded AND there were ANY fills or settlements in
    # the window, the delta is almost certainly trading activity — do
    # NOT bump SoD. Only classify as a capital event when:
    #   * Kalshi REST lookup succeeded AND
    #   * no fills/settlements in window explain the direction AND
    #   * |actual_delta| > tolerance AND
    #   * sign matches: deposits need actual_delta > 0 with no
    #     positive-explaining events; withdrawals need actual_delta < 0
    #     with no negative-explaining events.
    #
    # On REST failure → FAIL CLOSED: treat entire delta as trading_pnl,
    # no SoD bump, no capital_event record. Log warning.
    actual_delta = new_bankroll_cents - prev_bankroll

    # Determine the window to query. Anchor at `reconcile_last_ts_ms` if
    # present (the moment the previous reconcile took its bankroll
    # snapshot); otherwise use "now - 1 hour" as a conservative default.
    try:
        last_ts_raw = await asyncio.to_thread(rc.get_str, RECONCILE_LAST_TS_KEY)
    except Exception:
        last_ts_raw = ""
    now_ms = int(time.time() * 1000)
    if last_ts_raw:
        try:
            last_ts_ms = int(last_ts_raw)
        except (TypeError, ValueError):
            last_ts_ms = now_ms - 3_600_000
    else:
        last_ts_ms = now_ms - 3_600_000
    window_start_ts = (last_ts_ms // 1000) - CAPITAL_EVENT_WINDOW_PAD_SECONDS
    window_end_ts = (now_ms // 1000) + CAPITAL_EVENT_WINDOW_PAD_SECONDS

    # Skip the classifier on the very first reconcile of the day or when
    # the previous bankroll is untrustworthy — same guardrails as before.
    capital_event_type = ""
    capital_event_cents = 0
    unexplained_delta = 0
    kalshi_explained = 0
    kalshi_ok = False
    n_fills_in_window = 0
    n_settlements_in_window = 0

    skip_classifier = (
        sod_was_just_seeded
        or prev_bankroll <= 0
        or abs(actual_delta) <= CAPITAL_EVENT_TOLERANCE_CENTS
    )

    if not skip_classifier:
        (
            kalshi_explained,
            n_fills_in_window,
            n_settlements_in_window,
            kalshi_ok,
        ) = await _fetch_kalshi_explained_delta(
            client, window_start_ts, window_end_ts
        )

        if not kalshi_ok:
            # FAIL CLOSED: no SoD bump, no capital event. Treat the whole
            # delta as trading P&L — it's safer to under-count deposits
            # (daily_pnl gets a temporary lift) than to over-count them
            # (SoD runs away and blocks trading on green days).
            logger.warning(
                "reconcile: Kalshi REST cross-check failed; classifier "
                "skipped — treating delta {:+d}c as trading_pnl",
                actual_delta,
            )
        else:
            # With a successful REST cross-check, any fill/settlement
            # activity in the window is evidence of trading, not capital
            # movement. Classify as capital event only when NO trading
            # event can plausibly explain the observed direction.
            if actual_delta > CAPITAL_EVENT_TOLERANCE_CENTS:
                # Deposit candidate: positive delta in Redis. Settlements
                # can credit (positive); sells can credit (positive).
                if n_fills_in_window == 0 and n_settlements_in_window == 0:
                    # Nothing on Kalshi's side explains the credit — real
                    # deposit.
                    unexplained_delta = actual_delta
                    capital_event_type = "deposit"
                    capital_event_cents = actual_delta
                elif kalshi_explained >= CAPITAL_EVENT_TOLERANCE_CENTS:
                    # Kalshi shows positive cash events in the window —
                    # attribute the whole positive delta to trading.
                    pass
                elif actual_delta - max(0, kalshi_explained) > max(
                    CAPITAL_EVENT_FALLBACK_MIN_CENTS,
                    CAPITAL_EVENT_TOLERANCE_CENTS,
                ):
                    # Positive delta FAR exceeds Kalshi's positive
                    # explanation — treat residual as deposit.
                    residual = actual_delta - max(0, kalshi_explained)
                    unexplained_delta = residual
                    capital_event_type = "deposit"
                    capital_event_cents = residual
            elif actual_delta < -CAPITAL_EVENT_TOLERANCE_CENTS:
                # Withdrawal candidate: negative delta in Redis.
                if n_fills_in_window == 0 and n_settlements_in_window == 0:
                    # Nothing on Kalshi's side explains the debit — real
                    # withdrawal.
                    unexplained_delta = actual_delta
                    capital_event_type = "withdrawal"
                    capital_event_cents = actual_delta
                elif kalshi_explained <= -CAPITAL_EVENT_TOLERANCE_CENTS:
                    # Kalshi shows negative cash events (buy fills) in
                    # the window — attribute negative delta to trading.
                    pass
                elif actual_delta - min(0, kalshi_explained) < -max(
                    CAPITAL_EVENT_FALLBACK_MIN_CENTS,
                    CAPITAL_EVENT_TOLERANCE_CENTS,
                ):
                    # Negative delta FAR exceeds Kalshi's negative
                    # explanation — treat residual as withdrawal.
                    residual = actual_delta - min(0, kalshi_explained)
                    unexplained_delta = residual
                    capital_event_type = "withdrawal"
                    capital_event_cents = residual

    # Kept for backward-compat on the ReconcileResult fields; no longer
    # used as the primary classification signal.
    settlement_ceiling_cents = 0
    for ticker in removed:
        entry = prev_positions_map.get(ticker) or {}
        try:
            contracts = int(entry.get("contracts", 0))
        except (TypeError, ValueError):
            contracts = 0
        if contracts > 0:
            settlement_ceiling_cents += contracts * 100
    expected_change = settlement_ceiling_cents

    if capital_event_type:
        # Bump BOTH bankroll SoD and equity SoD by the capital-event amount
        # so daily_pnl stays correct. A $300 deposit raises bankroll by $300
        # AND equity by $300 (cash arrives; positions unchanged). A $50
        # withdrawal drops both by $50. Leaving equity_sod unchanged would
        # mis-report the deposit as +$300 daily P&L.
        sod_cents = sod_cents + capital_event_cents
        equity_sod_cents = equity_sod_cents + capital_event_cents
        logger.warning(
            "CAPITAL EVENT: {} detected: ${:.2f} "
            "(prev=${:.2f}, new=${:.2f}, kalshi_explained=${:.2f}, "
            "n_fills={}, n_settlements={}, unexplained=${:.2f})",
            capital_event_type,
            capital_event_cents / 100.0,
            prev_bankroll / 100.0,
            new_bankroll_cents / 100.0,
            kalshi_explained / 100.0,
            n_fills_in_window,
            n_settlements_in_window,
            unexplained_delta / 100.0,
        )

    # P&L is driven by EQUITY delta, not bankroll delta. See EQUITY_SOD_KEY
    # doc: buying contracts rotates cash into position value (equity flat)
    # but cash drops by the premium — the bankroll-delta formula would
    # mis-report this as a loss.
    daily_pnl = new_equity_cents - equity_sod_cents

    # 6. ATOMIC write of the dependent state. SoD bankroll, SoD equity,
    # and daily_pnl_cents MUST move together: `daily_pnl` is DERIVED from
    # equity_sod, and if a reader hits Redis between a SoD bump and a
    # daily_pnl write it sees an inconsistent snapshot (the exact
    # failure mode seen in production this morning).
    #
    # `bankroll_cents` + `peak_balance_cents` are written separately via
    # `rsr.set_bankroll` because they're owned by the broader risk-state
    # machinery and have their own peak-ratchet logic.
    try:
        def _atomic_sod_and_pnl_write() -> None:
            pipe = rc.conn.pipeline(transaction=True)
            pipe.set(BANKROLL_SOD_KEY, str(sod_cents), ex=BANKROLL_SOD_TTL_SECONDS)
            pipe.set(EQUITY_SOD_KEY, str(equity_sod_cents), ex=EQUITY_SOD_TTL_SECONDS)
            pipe.set("daily_pnl_cents", str(daily_pnl))
            # Persist MtM snapshot atomically with bankroll/pnl so readers
            # (e.g. cron_health_redis) never see a torn state. 2h TTL — if
            # the reconciler stops ticking these keys expire and consumers
            # fall back to live Kalshi REST.
            pipe.set(
                POSITIONS_VALUE_KEY,
                str(positions_value_cents),
                ex=RECONCILE_MTM_TTL_SECONDS,
            )
            pipe.set(
                EQUITY_KEY,
                str(new_equity_cents),
                ex=RECONCILE_MTM_TTL_SECONDS,
            )
            pipe.set(
                RECONCILE_LAST_TS_KEY,
                str(now_ms),
                ex=RECONCILE_LAST_TS_TTL_SECONDS,
            )
            if capital_event_type:
                event_key = f"{CAPITAL_EVENT_KEY_PREFIX}{now_ms}"
                event_payload = json.dumps(
                    {
                        "type": capital_event_type,
                        "delta_cents": capital_event_cents,
                        "prev_bankroll": prev_bankroll,
                        "new_bankroll": new_bankroll_cents,
                        "actual_delta": actual_delta,
                        "kalshi_explained": kalshi_explained,
                        "kalshi_cross_check_ok": kalshi_ok,
                        "n_fills_in_window": n_fills_in_window,
                        "n_settlements_in_window": n_settlements_in_window,
                        "unexplained": unexplained_delta,
                        "window_start_ts": window_start_ts,
                        "window_end_ts": window_end_ts,
                        "ts": datetime.now(tz=UTC).isoformat(),
                        "classifier_version": "v2-kalshi-rest",
                    },
                    separators=(",", ":"),
                )
                pipe.set(event_key, event_payload, ex=CAPITAL_EVENT_TTL_SECONDS)
            pipe.execute()

        await asyncio.to_thread(_atomic_sod_and_pnl_write)
    except Exception as exc:
        logger.warning(
            "reconcile: atomic SoD/daily_pnl write failed: {}; falling back "
            "to non-atomic best-effort writes",
            exc,
        )
        # Best-effort fallback — still write everything we can.
        try:
            await asyncio.to_thread(
                rc.set_str, BANKROLL_SOD_KEY, str(sod_cents), BANKROLL_SOD_TTL_SECONDS
            )
        except Exception:
            pass
        try:
            await asyncio.to_thread(
                rc.set_str, EQUITY_SOD_KEY, str(equity_sod_cents), EQUITY_SOD_TTL_SECONDS
            )
        except Exception:
            pass
        try:
            await asyncio.to_thread(rc.set_int, "daily_pnl_cents", daily_pnl)
        except Exception:
            pass
        # Best-effort MtM snapshot writes (same TTL as the atomic path).
        try:
            await asyncio.to_thread(
                rc.set_str,
                POSITIONS_VALUE_KEY,
                str(positions_value_cents),
                RECONCILE_MTM_TTL_SECONDS,
            )
        except Exception:
            pass
        try:
            await asyncio.to_thread(
                rc.set_str,
                EQUITY_KEY,
                str(new_equity_cents),
                RECONCILE_MTM_TTL_SECONDS,
            )
        except Exception:
            pass

    # `bankroll_cents` + peak ratchet (separate from the SoD/daily_pnl
    # atomic block above).
    try:
        await asyncio.to_thread(rsr.set_bankroll, rc, new_bankroll_cents)
    except Exception as exc:
        logger.exception("reconcile: set_bankroll failed: {}", exc)
        metrics.record_error("trading", "reconcile_set_bankroll")
        result.error = f"set_bankroll: {exc}"
        return result

    if added or removed:
        try:
            await asyncio.to_thread(_replace_held_positions, rc, new_held)
        except Exception as exc:
            logger.exception("reconcile: replace_held_positions failed: {}", exc)
            metrics.record_error("trading", "reconcile_set_held")
            # Partial success — balance is already updated. Continue.

    # 6b. Persist per-ticker snapshot of CURRENT positions for the NEXT
    # reconcile's settlement-ceiling computation. Serialized as a JSON
    # dict of {ticker: {contracts, avg_price_cents}} with a 7-day safety
    # TTL (well beyond the hourly reconcile cadence).
    try:
        snapshot: dict[str, dict[str, float]] = {}
        for p in positions:
            contracts = int(getattr(p, "contracts", 0) or 0)
            if contracts <= 0:
                continue
            ap = float(getattr(p, "avg_price_cents", 0.0) or 0.0)
            # FIX-R3B-4 / KB4-PNF-302 invariant on persisted snapshot.
            # client.get_positions() already clamps; this is belt+braces
            # for any other path that ever populates this snapshot.
            if not (0.0 <= ap <= 100.0):
                logger.critical(
                    "R3B-4 reconcile snapshot invariant violated for {} ap={} (zeroed)",
                    p.ticker, ap,
                )
                ap = 0.0
            snapshot[p.ticker] = {
                "contracts": contracts,
                "avg_price_cents": ap,
            }
        await asyncio.to_thread(
            rc.set_str,
            RECONCILE_PREV_POSITIONS_KEY,
            json.dumps(snapshot, separators=(",", ":")),
            RECONCILE_PREV_POSITIONS_TTL_SECONDS,
        )
    except Exception as exc:
        logger.warning(
            "reconcile: could not write {}: {}", RECONCILE_PREV_POSITIONS_KEY, exc
        )

    # 7. Prominent log line for journalctl. Preserves the cron-monitored
    # prefix "RECONCILE: bankroll ... daily_pnl=...c" — new fields
    # (equity_sod, equity) are appended at the end.
    logger.info(
        "RECONCILE: bankroll {}c -> {}c (diff {:+d}c), positions {} -> {} "
        "(added={}, removed={}), daily_pnl={}c, equity={}c, "
        "equity_sod={}c, positions_value={}c, kalshi_ok={}, "
        "kalshi_explained={}c, n_fills={}, n_settlements={}",
        prev_bankroll,
        new_bankroll_cents,
        balance_diff,
        len(prev_held),
        len(new_held),
        sorted(added) or "[]",
        sorted(removed) or "[]",
        daily_pnl,
        new_equity_cents,
        equity_sod_cents,
        positions_value_cents,
        kalshi_ok,
        kalshi_explained,
        n_fills_in_window,
        n_settlements_in_window,
    )

    # 8. Metrics.
    try:
        metrics.TRADING_BANKROLL_CENTS.set(new_bankroll_cents)
        metrics.TRADING_DAILY_PNL_CENTS.set(daily_pnl)
        metrics.heartbeat("trading.reconcile")
    except Exception:
        pass

    result.success = True
    result.changed = changed
    result.previous_bankroll_cents = prev_bankroll
    result.new_bankroll_cents = new_bankroll_cents
    result.previous_held = prev_held
    result.new_held = new_held
    result.positions_added = added
    result.positions_removed = removed
    result.start_of_day_bankroll_cents = sod_cents
    result.start_of_day_equity_cents = equity_sod_cents
    result.new_equity_cents = new_equity_cents
    result.positions_value_cents = positions_value_cents
    result.daily_pnl_cents = daily_pnl
    result.capital_event_type = capital_event_type
    result.capital_event_cents = capital_event_cents
    result.unexplained_delta_cents = unexplained_delta
    result.expected_balance_change_cents = expected_change
    result.actual_balance_change_cents = actual_delta
    result.kalshi_explained_cents = kalshi_explained
    result.kalshi_cross_check_ok = kalshi_ok
    return result


async def _reset_sod_baselines(rc: RedisClient, result: ReconcileResult) -> None:
    """Reset start-of-day baselines at the top of a new UTC day.

    Writes (all best-effort, called inside the caller's try/except):
      * `bankroll_start_of_day_cents` = new bankroll (TTL 24h)
      * `equity_start_of_day_cents`   = new equity   (TTL 24h)
      * `daily_pnl_cents`             = 0
      * `daily_deployed_cents`        = 0 (TTL 24h, matches bump path)

    The `daily_deployed_cents` reset closes a real bug: without it,
    yesterday's accumulated deployed notional carries into the new UTC
    day and the 0.7*equity portfolio Kelly cap starves new entries.
    There is no `set_daily_deployed` helper in `risk_state_redis.py`
    (only `bump_daily_deployed`), so we write the key directly with the
    same 86_400s TTL `bump_daily_deployed` applies.
    """
    await asyncio.to_thread(
        rc.set_str,
        BANKROLL_SOD_KEY,
        str(result.new_bankroll_cents),
        BANKROLL_SOD_TTL_SECONDS,
    )
    await asyncio.to_thread(
        rc.set_str,
        EQUITY_SOD_KEY,
        str(result.new_equity_cents),
        EQUITY_SOD_TTL_SECONDS,
    )
    await asyncio.to_thread(rc.set_int, "daily_pnl_cents", 0)
    # Reset the daily deploy budget too. Without this, yesterday's
    # accumulated deployed notional carries over and starves the
    # 0.7*equity cap. Preserve the same 24h TTL the bump path uses.
    await asyncio.to_thread(
        rc.conn.set, "daily_deployed_cents", "0", ex=86_400
    )


# Defect C: reconcile cadence dropped from 3600s -> 300s. Settlements only
# arrive via REST, so a 1h staleness was the upper bound on bankroll/peak
# divergence. 5 min keeps Kelly sizing close to actual equity. Override
# via `RECONCILE_INTERVAL_SEC` env var (e.g. 60s for tests, 900s for
# rate-limited environments).
_DEFAULT_RECONCILE_INTERVAL_SEC = 300


def _resolve_reconcile_interval(default: int = _DEFAULT_RECONCILE_INTERVAL_SEC) -> int:
    raw = os.environ.get("RECONCILE_INTERVAL_SEC")
    if raw is None:
        return default
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        logger.warning(
            "reconcile: invalid RECONCILE_INTERVAL_SEC={!r}; falling back to {}s",
            raw, default,
        )
        return default
    if parsed <= 0:
        logger.warning(
            "reconcile: non-positive RECONCILE_INTERVAL_SEC={}; falling back to {}s",
            parsed, default,
        )
        return default
    return parsed


async def run_reconcile_loop(
    rc: RedisClient,
    client=kalshi_client,
    stop_event: asyncio.Event | None = None,
    interval_seconds: int | None = None,
    get_mark_fn: Callable[[str, str], int | None] | None = None,
) -> None:
    """Run `reconcile_once` forever (or until `stop_event` fires).

    Cadence:
      - Every `interval_seconds` (default 1h) as a safety net.
      - Additionally: if the most recent loop iteration crossed the
        00:15 UTC boundary (i.e. the "quiet window" after US weather
        markets settle at 23:59 ET = 03:59 UTC on the NEXT calendar
        day, then 00:15 UTC the following midnight), we reconcile
        immediately. The hourly cadence already satisfies this, so the
        quiet-window logic is advisory — it just keeps a prominent
        "post-settlement" reconcile in the logs for operator review.

    A failed reconcile never crashes the loop; next iteration retries.
    """
    if interval_seconds is None:
        interval_seconds = _resolve_reconcile_interval()
    logger.info("reconcile: loop started (interval={}s)", interval_seconds)
    last_daily_marker: str = ""  # YYYY-MM-DD of last "post-settlement" reconcile

    while True:
        if stop_event is not None and stop_event.is_set():
            logger.info("reconcile: stop_event set, exiting loop")
            return

        now = datetime.now(tz=UTC)
        # 00:15 UTC ± 30min is considered the "quiet window" post-settlement.
        in_quiet_window = now.hour == 0 and now.minute < 30
        today_marker = now.date().isoformat()
        is_first_of_day = in_quiet_window and last_daily_marker != today_marker

        try:
            result = await reconcile_once(rc, client, get_mark_fn=get_mark_fn)
            if is_first_of_day and result.success:
                # Reset the start-of-day baselines at the top of a new UTC
                # day. BOTH bankroll_sod and equity_sod must be reset
                # together: daily_pnl is driven by equity_sod, bankroll_sod
                # is kept in sync for the capital-event classifier. We also
                # zero `daily_deployed_cents` so yesterday's deploy total
                # doesn't starve the 0.7*equity cap.
                try:
                    await _reset_sod_baselines(rc, result)
                    logger.info(
                        "RECONCILE (post-settlement window): reset start-of-day "
                        "bankroll = {}c, equity = {}c, daily_pnl = 0, "
                        "daily_deployed = 0",
                        result.new_bankroll_cents,
                        result.new_equity_cents,
                    )
                    last_daily_marker = today_marker
                except Exception as exc:
                    logger.warning("reconcile: failed to reset SoD: {}", exc)
        except Exception as exc:
            logger.exception("reconcile: iteration crashed (swallowed): {}", exc)

        try:
            if stop_event is not None:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
                return
            await asyncio.sleep(interval_seconds)
        except TimeoutError:
            continue
