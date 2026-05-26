"""Agent 2 decision chain — forecast → edge → probability → order.

One public coroutine — `decide_and_execute(ticker, orderbook, context)` —
runs the full gauntlet of checks for a single orderbook update and
either submits a maker order through `shared.kalshi.client.place_order`
or returns `None` with a logged rejection reason.

Order of operations (every rejection emits a `TRADING_ORDERS_TOTAL`
counter with `outcome="rejected"` and a distinct reason label so Grafana
can break out the funnel):

  1. Parse ticker via `settlement.parsing.parse_kalshi_market_structure`
  2. Fetch latest `CalibratedForecast` from Redis for the station+target
  3. Load live `alpha_weights:*` from Redis → seed the registry
  4. Compute `CombinedEdge` via `AlphaRegistry.compute_combined_edge`
  5. Compute `SettlementProbability` via `compute_settlement_probability`
  6. Conviction score (`risk.conviction.score`)
  7. Trade filter (`risk.trade_filter.check`)
  8. Risk controls (`can_trade`, `check_deployment_limits`, `get_size_multiplier`)
  9. Fee-aware Kelly (`compute_fee_aware_kelly` + `apply_risk_controls`)
 10. Place maker order via `kalshi.client.place_order` (DRY_RUN-gated)

The pipeline NEVER raises — all external calls are wrapped and on
failure emit `kb4_agent_errors_total{source="decision_pipeline"}` and
return `None`.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from loguru import logger

from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.shared.alpha import register_default_signals
from kalshibot4.shared.alpha.registry import (
    AlphaRegistry,
    CombinedEdge,
    SignalInputs,
)
from kalshibot4.shared.kalshi import client as kalshi_client
from kalshibot4.shared.kalshi.client import Orderbook, OrderResponse
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.models import CalibratedForecast, TradeRecord
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.risk import controls as controls_mod
from kalshibot4.shared.risk import conviction as conviction_mod
from kalshibot4.shared.risk import kelly as kelly_mod
from kalshibot4.shared.risk import trade_filter as trade_filter_mod
from kalshibot4.shared.risk.controls import LiveRiskState
from kalshibot4.shared.settlement.intelligence import compute_settlement_probability
from kalshibot4.shared.settlement.parsing import (
    TICKER_PREFIX_TO_ICAO,
    MarketStructure,
    parse_kalshi_market_structure,
)


def _band_kelly_mult(mid_prob: float) -> float:
    """FIX-EMOS-6 per-band Kelly multiplier.

    Bins follow the master roadmap: most-informed band [0.40,0.60) keeps
    full Kelly, soft shoulders [0.30,0.40) and [0.60,0.70) take 0.7x,
    lottery longshots [0.15,0.30) and [0.70,0.85) take 0.5x. Anything
    outside the dampened range falls back to 1.0 — extremes are already
    fenced by ``MAX_EDGE_ABS`` upstream.
    """
    if 0.40 <= mid_prob < 0.60:
        return 1.0
    if 0.30 <= mid_prob < 0.40 or 0.60 <= mid_prob < 0.70:
        return 0.7
    if 0.15 <= mid_prob < 0.30 or 0.70 <= mid_prob < 0.85:
        return 0.5
    return 1.0


@dataclass
class DecisionContext:
    """Per-cycle state Agent 2 passes into the pipeline.

    Construction happens in `main.py`; the WS handler carries this
    around and mutates only `signal_context` between ticks (that's the
    scratch space the opening-odds/microstructure signals read).
    """

    redis: RedisClient
    registry: AlphaRegistry
    market_titles: dict[str, str] = field(default_factory=dict)
    signal_context: dict[str, Any] = field(default_factory=dict)


def build_default_context(redis_client: RedisClient) -> DecisionContext:
    """Build a fresh context with the canonical 8 signals registered."""
    registry = AlphaRegistry()
    register_default_signals(registry)
    return DecisionContext(redis=redis_client, registry=registry)


async def decide_and_execute(
    ticker: str,
    orderbook: Orderbook,
    context: DecisionContext,
) -> TradeRecord | None:
    """Run the decision chain for one orderbook update.

    Returns a `TradeRecord` describing the placed (or dry-run) order on
    success, `None` on any rejection. Every rejection is logged with a
    `WHY:` prefix and emits a Prometheus counter.
    """
    try:
        return await _decide_and_execute_inner(ticker, orderbook, context)
    except Exception as exc:
        logger.exception("decision_pipeline crashed for {}: {}", ticker, exc)
        metrics.record_error("trading", "decision_pipeline")
        return None


async def _decide_and_execute_inner(
    ticker: str,
    orderbook: Orderbook,
    context: DecisionContext,
) -> TradeRecord | None:
    if orderbook.best_bid is None or orderbook.best_ask is None:
        return _reject(ticker, "empty_orderbook", "no bid or ask")

    title = context.market_titles.get(ticker, "")
    structure = parse_kalshi_market_structure(ticker, title)
    if not structure.station_icao:
        # Fall back to ticker prefix mapping.
        for prefix, icao in TICKER_PREFIX_TO_ICAO.items():
            if ticker.upper().startswith(prefix) or ticker.upper().startswith(f"KX{prefix}"):
                structure.station_icao = icao
                break

    station = structure.station_icao
    if not station:
        return _reject(ticker, "no_station", f"could not resolve station from {ticker!r}")

    if structure.target_date is None:
        return _reject(ticker, "no_target_date", f"ticker {ticker!r} missing settlement date")

    target = "max" if structure.market_type == "high_temp" else "min"

    # Thread the market's settlement date through to the Redis read so we
    # cannot pick up yesterday's (or any other day's) forecast for today's
    # ticker. See incident 2026-05-26 / dev1_audit.md §5.
    valid_date = structure.target_date.isoformat()
    forecast = await asyncio.to_thread(
        context.redis.get_calibrated_forecast,
        station,
        target,
        valid_date,
    )
    if forecast is None:
        return _reject(
            ticker,
            "no_forecast",
            f"no CalibratedForecast in Redis for {station}/{target}@{valid_date}",
        )

    # Apply live alpha weights to the registry before computing.
    await asyncio.to_thread(_apply_live_alpha_weights, context)

    market_price_yes = orderbook.mid_price / 100.0 if orderbook.mid_price else 0.5
    combined = _compute_combined_edge(
        ticker, station, market_price_yes, orderbook, forecast, context
    )

    if abs(combined.raw_edge) < 1e-6:
        return _reject(ticker, "zero_edge", "combined edge is 0")

    # Side selection: positive edge → YES is underpriced → buy YES.
    side = "YES" if combined.raw_edge > 0 else "NO"

    settlement = compute_settlement_probability(
        forecast,
        ticker,
        title,
        station,
        structure.target_date,
    )

    conviction = conviction_mod.score(
        raw_edge=abs(combined.raw_edge),
        confidence=combined.confidence,
        market_price_yes=market_price_yes,
        city=_city_from_station(station),
        side=side,
        local_hour=datetime.now(tz=UTC).hour,
        ensemble_std=forecast.sigma_cal,
    )

    if not conviction.passes_conviction:
        return _reject(
            ticker,
            "low_conviction",
            f"{conviction.total_score:.1f} < {conviction.min_conviction_for_city} "
            f"(edge_pass={conviction.passes_min_edge})",
        )

    risk_state = await asyncio.to_thread(rsr.rebuild_live_risk_state, context.redis)

    can_trade_decision = controls_mod.can_trade(
        state=risk_state,
        conviction_score=conviction.total_score,
    )
    if not can_trade_decision.allowed:
        if can_trade_decision.pause_now_until:
            await asyncio.to_thread(
                rsr.set_pause, context.redis, can_trade_decision.pause_now_until
            )
        return _reject(ticker, "controls_block", can_trade_decision.reason)

    active_tickers = await asyncio.to_thread(context.redis.get_active_tickers)
    bracket_map = _load_bracket_map(context.redis, structure, ticker)
    filter_result = trade_filter_mod.check(
        ticker=ticker,
        city=_city_from_station(station),
        side=side,
        raw_edge=abs(combined.raw_edge),
        market_price_yes=market_price_yes,
        bankroll_cents=risk_state.current_balance_cents,
        active_tickers=active_tickers,
        city_date_brackets=bracket_map,
    )
    if not filter_result.passed:
        return _reject(
            ticker,
            f"filter_{filter_result.rejected_by}",
            filter_result.rejection_reason,
        )

    size_multiplier = controls_mod.get_size_multiplier(risk_state)
    if size_multiplier <= 0:
        return _reject(ticker, "drawdown_halt", "size multiplier is 0 (drawdown halt)")

    # Maker order at best bid (YES) or best NO-side bid (NO) — one cent better than top-of-book.
    if side == "YES":
        best_bid = orderbook.best_bid or 0
        price_cents = max(1, min(99, int(best_bid)))
    else:
        # NO side: raw NO bids store the price we'd PAY on NO.
        best_no = orderbook.no_bids_raw[0][0] if orderbook.no_bids_raw else 50
        price_cents = max(1, min(99, int(best_no)))

    kelly_fraction = kelly_mod.compute_fee_aware_kelly(
        p_yes=settlement.p_yes,
        market_price_cents=int(market_price_yes * 100),
        is_buy_yes=(side == "YES"),
        is_maker=True,
    )

    # FIX-EMOS-5: per-station Kelly dampener (training_n)
    training_n = int(getattr(forecast, "training_n", 0) or 0)
    station_kelly_mult = max(0.05, min(1.0, training_n / 30.0))

    # FIX-EMOS-6: per-band Kelly dampener (mid_prob)
    band_kelly_mult = _band_kelly_mult(market_price_yes)

    dampener = station_kelly_mult * band_kelly_mult
    kelly_fraction_pre = kelly_fraction
    kelly_fraction = kelly_fraction * dampener

    metrics.KELLY_STATION_MULTIPLIER.labels(station=station).set(station_kelly_mult)
    metrics.KELLY_BAND_MULTIPLIER.set(band_kelly_mult)
    metrics.KELLY_COMBINED_DAMPENER.set(dampener)

    logger.info(
        "kelly_dampener station={} training_n={} station_mult={:.3f} "
        "mid_prob={:.3f} band_mult={:.3f} dampener={:.3f} "
        "kelly_pre={:.4f} kelly_post={:.4f}",
        station,
        training_n,
        station_kelly_mult,
        market_price_yes,
        band_kelly_mult,
        dampener,
        kelly_fraction_pre,
        kelly_fraction,
    )

    if kelly_fraction <= 0:
        return _reject(ticker, "kelly_zero", "fee-aware Kelly fraction is 0")

    bankroll_dollars = max(0.0, risk_state.current_balance_cents / 100.0)
    raw_dollars = kelly_fraction * bankroll_dollars * size_multiplier
    raw_contracts = int(raw_dollars * 100 / price_cents) if price_cents > 0 else 0

    sized = kelly_mod.SizedOrder(
        ticker=ticker,
        side=side,
        price_cents=price_cents,
        contracts=raw_contracts,
        expected_edge_cents=abs(combined.raw_edge) * 100.0,
        kelly_fraction=kelly_fraction,
    )
    current_exposure = 0.0  # portfolio Kelly exposure tracked via daily_deployed
    sized = kelly_mod.apply_risk_controls(
        sized,
        bankroll=bankroll_dollars,
        current_exposure=current_exposure,
        spread_cents=orderbook.spread_cents,
    )

    if sized.contracts <= 0:
        return _reject(
            ticker,
            "kelly_risk_gate",
            "; ".join(sized.risk_controls_applied) or "0 contracts after risk controls",
        )

    # Deployment caps (daily + per-city).
    position_cents = sized.contracts * sized.price_cents
    deploy_decision = controls_mod.check_deployment_limits(
        state=risk_state,
        position_cents=position_cents,
        city=_city_from_station(station),
    )
    if not deploy_decision.allowed:
        return _reject(ticker, "deploy_cap", deploy_decision.reason)

    if deploy_decision.adjusted_position_cents < position_cents:
        # shrink to the cap
        sized.contracts = max(
            0, deploy_decision.adjusted_position_cents // max(1, sized.price_cents)
        )
        if sized.contracts <= 0:
            return _reject(ticker, "deploy_cap_shrink_zero", "deploy cap shrink → 0 contracts")

    # Cooldown — skip if we just placed on this ticker recently.
    if await asyncio.to_thread(context.redis.is_order_cooldown, ticker):
        return _reject(ticker, "order_cooldown", "order cooldown active")

    # --- DISPATCH ---
    kalshi_side = "yes" if side == "YES" else "no"
    logger.info(
        "PLACE: {} {} {}x @ {}c conv={:.1f} kelly={:.3f} edge={:.3f}",
        ticker,
        side,
        sized.contracts,
        sized.price_cents,
        conviction.total_score,
        kelly_fraction,
        combined.raw_edge,
    )
    try:
        response: OrderResponse = await asyncio.to_thread(
            kalshi_client.place_order,
            ticker,
            kalshi_side,
            sized.price_cents,
            sized.contracts,
            "limit",
            "buy",
        )
    except Exception as exc:
        logger.exception("Kalshi place_order failed for {}: {}", ticker, exc)
        metrics.record_error("trading", "kalshi_place_order")
        metrics.TRADING_ORDERS_TOTAL.labels(
            side=_side_label(side, "buy"),
            outcome="rejected",
        ).inc()
        return None

    metrics.TRADING_ORDERS_TOTAL.labels(
        side=_side_label(side, "buy"),
        outcome="filled" if response.status in {"filled", "resting", "dry_run"} else "canceled",
    ).inc()

    # Post-dispatch bookkeeping: cooldown, bracket bump, active tickers.
    await asyncio.to_thread(context.redis.set_order_cooldown, ticker, 30)
    await asyncio.to_thread(rsr.register_active_ticker, context.redis, ticker)
    if structure.target_date is not None:
        await asyncio.to_thread(
            rsr.bump_bracket,
            context.redis,
            _city_from_station(station),
            structure.target_date.isoformat(),
        )
    await asyncio.to_thread(
        rsr.bump_city_deployed,
        context.redis,
        _city_from_station(station),
        position_cents,
    )
    await asyncio.to_thread(rsr.bump_daily_deployed, context.redis, position_cents)

    record = TradeRecord(
        trade_id=response.order_id or f"local_{uuid.uuid4().hex[:12]}",
        ticker=ticker,
        station=station,
        side="buy_yes" if side == "YES" else "buy_no",
        action="open",
        price_cents=sized.price_cents,
        contracts=sized.contracts,
        filled_at_utc=datetime.now(tz=UTC).isoformat(),
        conviction=round(conviction.total_score),
        edge_pct=float(combined.raw_edge),
        signal_contributions=dict(combined.signal_breakdown),
        dry_run=response.is_dry_run,
    )
    return record


def _reject(ticker: str, reason: str, detail: str) -> None:
    """Log a rejection + bump the order counter. Returns None implicitly."""
    logger.info("WHY reject {} [{}] {}", ticker, reason, detail)
    metrics.TRADING_ORDERS_TOTAL.labels(side="na", outcome=f"rejected_{reason}").inc()


def _side_label(side: str, action: str) -> str:
    """Map to the `TRADING_ORDERS_TOTAL` side label enum."""
    if action == "buy":
        return "buy_yes" if side == "YES" else "buy_no"
    return "sell_yes" if side == "YES" else "sell_no"


def _city_from_station(station: str) -> str:
    """Collapse station → short city key used by conviction/controls."""
    return {
        "KNYC": "NY", "KMIA": "MIA", "KMDW": "CHI", "KHOU": "HOU",
        "KPHX": "PHX", "KDFW": "DFW", "KDEN": "DEN", "KATL": "ATL",
        "KLAX": "LAX", "KSFO": "SFO", "KBOS": "BOS", "KSEA": "SEA",
        "KDCA": "DC", "KMSP": "MSP", "KLAS": "LAS",
    }.get(station, station)  # fmt: skip


def _apply_live_alpha_weights(context: DecisionContext) -> None:
    """Pull `alpha_weights:*` from Redis → push into the registry."""
    weights = context.redis.get_all_alpha_weights()
    for signal_id, rec in weights.items():
        context.registry.set_weight(signal_id, rec.weight)
        context.registry.set_active(signal_id, rec.is_active)
        if rec.ic is not None:
            context.registry.set_ic(signal_id, rec.ic)


def _compute_combined_edge(
    ticker: str,
    station: str,
    market_price_yes: float,
    orderbook: Orderbook,
    forecast: CalibratedForecast,
    context: DecisionContext,
) -> CombinedEdge:
    inputs = SignalInputs(
        station=station,
        market_ticker=ticker,
        market_price_yes=market_price_yes,
        calibrated_forecast=forecast,
        orderbook=orderbook,
        context=context.signal_context,
    )
    return context.registry.compute_combined_edge(inputs)


def _load_bracket_map(
    rc: RedisClient,
    structure: MarketStructure,
    ticker: str,
) -> dict[str, int]:
    """Build the `{city:date -> count}` map the trade_filter wants."""
    if structure.target_date is None:
        return {}
    city = _city_from_station(structure.station_icao)
    # Filter uses the KEY format "{city}:{settle_date}" where settle_date
    # is the middle segment of the ticker (`KXHIGHNY-26APR16-T85` → `26APR16`).
    ticker_date = ticker.split("-")[1] if "-" in ticker else ""
    if not ticker_date:
        return {}
    count = rc.get_city_bracket(city, structure.target_date.isoformat())
    return {f"{city}:{ticker_date}": count}


# Hydration helpers for snapshot / position sync modules ---------------------


async def hydrate_live_risk_state(rc: RedisClient) -> LiveRiskState:
    """Public helper for other modules that need the same snapshot."""
    return await asyncio.to_thread(rsr.rebuild_live_risk_state, rc)
