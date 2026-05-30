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
import json
import math
import os
import statistics
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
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
from kalshibot4.shared.models import CalibratedForecast, EMOSParams, TradeRecord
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
    # FIX-R1 (kb4_round2): the alpha watchdog flips this event when
    # the live alpha portfolio goes degenerate. The decision pipeline
    # below short-circuits on it, replacing the deleted kill-bridge
    # with a reversible PAUSE (process keeps running, watchdog clears
    # on recovery). Round-1 wired the producer; round-2 wires the
    # consumer.
    stop_trading_event: asyncio.Event | None = None


def build_default_context(redis_client: RedisClient) -> DecisionContext:
    """Build a fresh context with the canonical 9 signals registered."""
    registry = AlphaRegistry()
    register_default_signals(registry)
    ctx = DecisionContext(redis=redis_client, registry=registry)
    # FIX-R3B-3: hand the redis_client into signal_context so opening_odds
    # (and any future cross-tick signal) can persist its anchor across
    # process restarts. Read-only contract: signals MUST NOT mutate Redis
    # outside their own namespaced key prefix.
    ctx.signal_context["redis_client"] = redis_client
    return ctx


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

    # FIX-R1 (kb4_round2): alpha-watchdog pause gate. The watchdog
    # flips `stop_trading_event` after 3 consecutive degenerate
    # alpha-portfolio reads; clear it when health returns. Until
    # that happens, refuse to open new positions. Reversible — the
    # process stays alive (no kill-bridge); the next healthy cycle
    # auto-resumes trading.
    if (
        context.stop_trading_event is not None
        and context.stop_trading_event.is_set()
    ):
        return _reject(
            ticker,
            "alpha_watchdog_paused",
            "alpha portfolio degenerate — watchdog paused trading",
        )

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

    # Finding C wiring (2026-04-21 audit): HOURS_BEFORE_CLOSE env is now
    # respected. `0` disables the filter. Settlement-time proxy = target_date
    # + 1 day @ 06:00 UTC (midpoint across US time zones; always biases TOWARD
    # accepting markets, i.e. it *over*-estimates hours-remaining, so this is
    # a strict ceiling that can only reject markets clearly too far out).
    hours_cap = _resolved_hours_before_close()
    if hours_cap > 0:
        settle_at = datetime.combine(
            structure.target_date + timedelta(days=1),
            time(hour=6, minute=0, tzinfo=UTC),
        )
        hours_remaining = (settle_at - datetime.now(tz=UTC)).total_seconds() / 3600.0
        if hours_remaining > hours_cap:
            return _reject(
                ticker,
                "hours_before_close",
                f"settlement ~{hours_remaining:.1f}h away > cap {hours_cap}h",
            )

    target = "max" if structure.market_type == "high_temp" else "min"

    # Thread the market's settlement date through to the Redis read so we
    # cannot pick up yesterday's (or any other day's) forecast for today's
    # ticker. See incident 2026-05-26 / dev1_audit.md §5. The
    # ``structure.target_date is None`` guard one frame up keeps this safe.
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

    # READINESS GATE: refuse to open positions on a (station, target) whose EMOS
    # calibration has effectively NOT been fit. Two failure modes count as
    # "uncalibrated": (1) identity passthrough params (a==0, b==1, c==1, d==1) —
    # the refit fell back to the raw ensemble Gaussian for lack of data — and
    # (2) training_n below the readiness floor — too few samples to trust the fit.
    # Either way the CalibratedForecast is just the uncorrected NWP mean/spread
    # wearing a "calibrated" label, and the 60-day OOS review showed trading those
    # markets (e.g. Denver-max, Philadelphia) loses money. We gate here — after
    # the forecast is in hand but BEFORE settlement/edge — so the reject takes the
    # same path as no_forecast/zero_edge.
    #
    # We judge ``forecast.params_used``: these are exactly the params that produced
    # THIS forecast's mu_cal/sigma_cal (for v2 stations, EMOSParamsV2.to_v1(),
    # carrying the real coefficients + training_n). A forecast persisted without
    # params deserialises to identity defaults (client.get_calibrated_forecast),
    # which this gate then correctly rejects. We deliberately do NOT fall back to
    # RedisClient.get_emos_params: it reads the v1 ``emos_params:`` key (v2 fits live
    # under ``emos_params_v2:``), and "rescuing" a forecast whose own params are
    # identity would re-admit a distribution that was computed WITHOUT a real fit.
    # Flag-gated (READINESS_GATE_ENABLED, default True) and backward-compatible:
    # disable to restore prior behaviour exactly.
    gate_enabled, min_training_n = _readiness_gate_params()
    if gate_enabled and _is_uncalibrated_market(forecast.params_used, min_training_n):
        metrics.UNCALIBRATED_MARKET_REJECT_TOTAL.labels(station=station, target=target).inc()
        return _reject(
            ticker,
            "uncalibrated_market",
            f"{station}/{target} EMOS uncalibrated (identity-passthrough or "
            f"training_n={forecast.params_used.training_n} < {min_training_n})",
        )

    # Apply live alpha weights to the registry before computing.
    await asyncio.to_thread(_apply_live_alpha_weights, context)

    market_price_yes = orderbook.mid_price / 100.0 if orderbook.mid_price else 0.5

    # Spread-aware sigma floor: a tightly-calibrated EMOS sigma_cal can imply
    # near-certainty even when NBM/GFS/ECMWF disagree, so a forecast miss turns
    # into a large bet in the wrong direction. Floor sigma_cal at
    # SIGMA_FLOOR_K * inter-model std (needs >=2 finite model means). Done BEFORE
    # the probability + edge computations so the widened sigma propagates to
    # both. This only ever raises sigma (lowers confidence/edge), never lowers it.
    sigma_floor_enabled, sigma_floor_k = _sigma_floor_params()
    if sigma_floor_enabled:
        inter_model_std = await asyncio.to_thread(
            _inter_model_std, context.redis, station, target, valid_date
        )
        if inter_model_std is not None:
            floored_sigma = max(forecast.sigma_cal, sigma_floor_k * inter_model_std)
            if floored_sigma > forecast.sigma_cal:
                old_sigma = forecast.sigma_cal
                forecast.sigma_cal = floored_sigma
                logger.info(
                    "SIGMA_FLOOR applied {}/{}@{}: sigma_cal {:.3f} -> {:.3f} "
                    "(inter_model_std={:.3f}, k={:.3f})",
                    station,
                    target,
                    valid_date,
                    old_sigma,
                    floored_sigma,
                    inter_model_std,
                    sigma_floor_k,
                )

    # Settlement probability is our EMOS-calibrated P(YES) — compute FIRST so
    # the `emos_edge` alpha signal can read it from signal_context. This is
    # the primary edge source validated by the 60-day 2026 OOS backtest
    # (Spearman IC=0.335, win rate 87% at |edge|>=0.03).
    settlement = compute_settlement_probability(
        forecast,
        ticker,
        title,
        station,
        structure.target_date,
    )
    context.signal_context["settlement_p_yes"] = settlement.p_yes

    # Fetch METAR observations + compute forecast fingerprint so metar_momentum,
    # intraday_trend, and stale_market_detector can actually run. Both reads are
    # advisory — on failure we fall back to None and the consuming signals
    # short-circuit to edge=0.0 (they all null-guard).
    metar_obs = await asyncio.to_thread(_safe_get_metar, context.redis, station)
    forecast_fingerprint = _forecast_fingerprint(forecast)

    combined = _compute_combined_edge(
        ticker, station, market_price_yes, orderbook, forecast, context,
        target=target, target_date=structure.target_date,
        metar_obs=metar_obs, forecast_timestamp=forecast_fingerprint,
    )

    if abs(combined.raw_edge) < 1e-6:
        return _reject(ticker, "zero_edge", "combined edge is 0")

    # Side selection: positive edge → YES is underpriced → buy YES.
    side = "YES" if combined.raw_edge > 0 else "NO"

    # Hard upper cap on |edge|. Trades at |edge|>MAX_EDGE_ABS tend to rely on
    # forecast-skill artifacts that won't reproduce live (see
    # backtest_skeptical_reaudit.md — 80% of inflated OOS returns came from
    # this tail). Skip them.
    max_edge_abs = _resolved_max_edge_abs()
    if abs(combined.raw_edge) > max_edge_abs:
        logger.info(
            "SKIP: edge_abs {:.4f} > MAX_EDGE_ABS {:.4f} (tail risk, "
            "forecast likely overconfident)",
            abs(combined.raw_edge),
            max_edge_abs,
        )
        return _reject(
            ticker,
            "edge_abs_tail",
            f"|edge|={abs(combined.raw_edge):.4f} > {max_edge_abs:.4f}",
        )

    # YES-side lottery guard: buying YES at mid_prob <0.15 has poor OOS WR
    # (29%, 2/7 in the 60-day re-audit). Skip those — edge, if any, is
    # variance noise on a lottery ticket.
    mid_prob = market_price_yes
    if side == "YES" and mid_prob < 0.15:
        logger.info(
            "SKIP: YES-side lottery (mid_prob {:.4f} < 0.15)", mid_prob
        )
        return _reject(
            ticker,
            "yes_lottery",
            f"YES at mid_prob={mid_prob:.4f} < 0.15",
        )

    # 40-50c band tightener (Track C, 2026-05-01 calibration audit).
    # Bucket 40-50c showed -8.2pp hit-rate miss and -26% ROI in the live
    # trade ledger — selection problem. Tighten the edge_abs floor in this
    # band only (other bands unchanged): require |edge| > 0.06 (vs the
    # global 0.04 floor implied by MIN_NET_EDGE + fees) before this band
    # is allowed past pre-conviction filters.
    edge_abs = abs(combined.raw_edge)
    if 0.40 <= mid_prob < 0.50 and edge_abs <= 0.06:
        logger.info(
            "SKIP: blocked_by_low_conviction_40_50 mid_prob={:.4f} edge_abs={:.4f}",
            mid_prob,
            edge_abs,
        )
        return _reject(
            ticker,
            "low_conviction_40_50",
            f"mid_prob={mid_prob:.4f} in [0.40,0.50), "
            f"edge_abs={edge_abs:.4f} <= 0.06 (band-tightened floor)",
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
        score_pass = conviction.total_score >= conviction.min_conviction_for_city
        return _reject(
            ticker,
            "low_conviction",
            f"score={conviction.total_score:.1f} "
            f"(min={conviction.min_conviction_for_city}, pass={score_pass}) "
            f"edge={conviction.fee_adjusted_edge*100:+.1f}c "
            f"(pass={conviction.passes_min_edge})",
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
    # Track B (2026-05-01): per-ticker daily $ cap, defense-in-depth.
    ticker_deployed_cents = await asyncio.to_thread(
        rsr.get_ticker_deployed, context.redis, ticker
    )
    filter_result = trade_filter_mod.check(
        ticker=ticker,
        city=_city_from_station(station),
        side=side,
        raw_edge=abs(combined.raw_edge),
        market_price_yes=market_price_yes,
        bankroll_cents=risk_state.current_balance_cents,
        active_tickers=active_tickers,
        city_date_brackets=bracket_map,
        ticker_deployed_cents=ticker_deployed_cents,
        proposed_cost_cents=0,  # pre-sizing pass; sizing path re-checks below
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
    if kelly_fraction <= 0:
        return _reject(ticker, "kelly_zero", "fee-aware Kelly fraction is 0")

    # Track D (2026-05-01): 60-70c band-specific Kelly dampener.
    # Bucket 60-70c is calibrated correctly (74.4% pred / 75.8% actual) but
    # lost -$1,798 (-28.3% ROI) on fees + adverse selection — sizing problem.
    # Multiply final size by 0.70 in this band only (see `_band_kelly_mult`).
    band_mult = _band_kelly_mult(market_price_yes)
    if band_mult != 1.0:
        prev_kf = kelly_fraction
        kelly_fraction = kelly_fraction * band_mult
        logger.info(
            "size_dampener_60_70_applied ticker={} mid_prob={:.4f} "
            "kelly={:.4f}->{:.4f} (x0.70)",
            ticker,
            market_price_yes,
            prev_kf,
            kelly_fraction,
        )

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

    # Asymmetric-payoff notional cap.
    # Rationale: Kelly is driven by (edge, variance) and is blind to raw payoff
    # asymmetry at the tails (e.g. 98c NO = 2c max gain vs 98c max loss). When
    # max_gain_per_contract is tiny, cap notional at a small fixed dollar amount
    # regardless of what Kelly proposed. See 2026-04-21 MIA incident.
    sized = _apply_asymmetric_payoff_cap(sized, ticker=ticker)
    if sized.contracts <= 0:
        return _reject(
            ticker,
            "asymmetric_cap_shrink_zero",
            "asymmetric-payoff cap shrank order to 0 contracts",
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
        position_cents = sized.contracts * sized.price_cents

    # Track B (2026-05-01): re-check the per-ticker daily $ cap now that we
    # know the post-shrink proposed cost. Same source of truth as the pre-
    # sizing trade_filter pass; this is the authoritative gate.
    proj_ticker_cents = ticker_deployed_cents + position_cents
    final_filter = trade_filter_mod.check(
        ticker=ticker,
        city=_city_from_station(station),
        side=side,
        raw_edge=abs(combined.raw_edge),
        market_price_yes=market_price_yes,
        bankroll_cents=risk_state.current_balance_cents,
        active_tickers=active_tickers,
        city_date_brackets=bracket_map,
        ticker_deployed_cents=ticker_deployed_cents,
        proposed_cost_cents=position_cents,
    )
    if not final_filter.passed and final_filter.rejected_by == "max_cost_per_ticker":
        logger.info(
            "max_cost_per_ticker_block ticker={} already_cents={} "
            "proposed_cents={} projected_cents={}",
            ticker,
            ticker_deployed_cents,
            position_cents,
            proj_ticker_cents,
        )
        return _reject(
            ticker,
            "max_cost_per_ticker",
            final_filter.rejection_reason,
        )

    # Cooldown — skip if we just placed on this ticker recently.
    if await asyncio.to_thread(context.redis.is_order_cooldown, ticker):
        return _reject(ticker, "order_cooldown", "order cooldown active")

    # Defect A dedup gate: skip if we already have a resting order on this
    # ticker. Authoritative state is the per-ticker `pending_orders:{ticker}`
    # SET, written on successful place and torn down on full fill / by the
    # periodic Kalshi-REST reconciler.
    if await asyncio.to_thread(rsr.is_pending_order, context.redis, ticker):
        return _reject(ticker, "already_resting", "pending order already on ticker")

    # --- DISPATCH ---
    kalshi_side = "yes" if side == "YES" else "no"

    # Shadow-mode logging: when SHADOW_MODE+DRY_RUN are both true, emit a
    # structured JSON line summarising the decision that would have been
    # placed. Purely observational; the DRY_RUN gate inside place_order
    # still short-circuits the real order.
    _emit_shadow_decision(
        ticker=ticker,
        side=kalshi_side,
        edge=float(combined.raw_edge),
        p_model=float(settlement.p_yes),
        mid_prob=float(mid_prob),
        kelly_fraction=float(kelly_fraction),
        contracts=int(sized.contracts),
        price_cents=int(sized.price_cents),
    )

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

    # Defect A: record the in-flight order so re-firings on this ticker are
    # blocked until fill / cancel. Skip on dry-run (no real order_id).
    # Use both `resting` and `executed` — Kalshi may immediately match a
    # marketable maker order, in which case status is `executed` and the
    # WS fill follow-up will clean us up.
    if (
        not response.is_dry_run
        and response.order_id
        and response.status in {"resting", "executed"}
    ):
        await asyncio.to_thread(
            rsr.add_pending_order, context.redis, ticker, response.order_id
        )

    # Defect G: persist a place-time record to `trades_log` immediately so
    # the audit trail covers orders that never fill (cancelled / expired)
    # and so fee attribution has the original Kalshi response in hand.
    try:
        place_record = TradeRecord(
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
        await asyncio.to_thread(context.redis.append_trade, place_record)
    except Exception as exc:
        logger.warning("decision_pipeline: place-time trades_log append failed: {}", exc)

    # FIX-E (kb4_p1) decision_ctx: persist decision-time context indexed by
    # order_id so the WS-fill handler can hydrate signal_contributions /
    # conviction / edge_pct on the trade_history/*.jsonl record. Without this
    # the live-IC alpha-miner pipeline cannot validate any signal post-hoc
    # (every record was ending up with empty signal_contributions). 7-day TTL
    # covers normal settle-out.
    try:
        ctx_key = f"decision_ctx:{place_record.trade_id}"
        ctx_payload = {
            "signal_contributions": dict(combined.signal_breakdown),
            "conviction": int(round(conviction.total_score)),  # noqa: RUF046 - explicit int cast preserves contract
            "edge_pct": float(combined.raw_edge),
            "dry_run": bool(response.is_dry_run),
            "ticker": ticker,
            "station": station,
            "side": "buy_yes" if side == "YES" else "buy_no",
            "placed_at_utc": datetime.now(tz=UTC).isoformat(),
        }
        await asyncio.to_thread(
            context.redis.conn.setex,
            ctx_key,
            7 * 24 * 3600,  # 7-day TTL
            json.dumps(ctx_payload),
        )
    except Exception as exc:
        logger.warning("decision_pipeline: decision_ctx setex failed: {}", exc)


    # Post-dispatch bookkeeping: cooldown, bracket bump, active tickers.
    # Cooldown lengthened from 30s -> 300s (Defect A): even with the
    # pending-orders dedup gate, this is the belt-and-braces backup so we
    # don't immediately re-arm on cancel.
    await asyncio.to_thread(context.redis.set_order_cooldown, ticker, 300)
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
    # Track B: per-ticker daily-deploy bump (mirrors city/daily counters).
    await asyncio.to_thread(
        rsr.bump_ticker_deployed, context.redis, ticker, position_cents
    )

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


# Observability-alarms (P0.7): "gating" rejections are the two reasons that
# mean a market we WANTED to price could not be priced because its forecast was
# absent or its calibration was untrustworthy. A spike means a forecast blackout
# or a calibration outage — exactly the silent failure P0.7 targets. The trading
# ops-metrics flush (main.py) drains this and mirrors it to
# KB4/Trading:GatingRejectCount, which the kb4-no-forecast-rate alarm watches.
#
# This counter is mutated only from the event-loop thread (``_reject`` is sync
# and called within the decision coroutines with no intervening await), so a
# plain int is safe — no lock needed.
_GATING_REJECT_REASONS = frozenset({"no_forecast", "uncalibrated_market"})
_gating_reject_count = 0


def drain_gating_reject_count() -> int:
    """Return gating rejects since the last call, then reset (per-interval delta)."""
    global _gating_reject_count
    n = _gating_reject_count
    _gating_reject_count = 0
    return n


def _reject(ticker: str, reason: str, detail: str) -> None:
    """Log a rejection + bump the order counter. Returns None implicitly."""
    logger.info("WHY reject {} [{}] {}", ticker, reason, detail)
    metrics.TRADING_ORDERS_TOTAL.labels(side="na", outcome=f"rejected_{reason}").inc()
    if reason in _GATING_REJECT_REASONS:
        global _gating_reject_count
        _gating_reject_count += 1


def _side_label(side: str, action: str) -> str:
    """Map to the `TRADING_ORDERS_TOTAL` side label enum."""
    if action == "buy":
        return "buy_yes" if side == "YES" else "buy_no"
    return "sell_yes" if side == "YES" else "sell_no"


def _band_kelly_mult(market_price_yes: float) -> float:
    """Track-D (2026-05-01) band-specific Kelly dampener multiplier.

    The 60-70c mid-price band is calibrated correctly but historically lost money
    on fees + adverse selection (a sizing problem, not an edge problem), so size
    is shrunk to 0.70x there; every other band passes through at 1.0. Pure helper
    extracted from the inline call site in `_decide_and_execute_inner` — the
    returned multiplier is exactly what the inline expression already applied, so
    behaviour is unchanged.
    """
    if 0.60 <= market_price_yes < 0.70:
        return 0.70
    return 1.0


def _resolved_max_edge_abs() -> float:
    """Read `Settings.MAX_EDGE_ABS`. Defensive default 0.20.

    On any settings-read failure, return 0.20 so the guard behaves as the
    intended tight default even under misconfiguration — never loosens.
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        val = float(_s.MAX_EDGE_ABS)
    except Exception:
        return 0.20
    if val <= 0:
        return 0.20
    return val


def _shadow_mode_enabled() -> bool:
    """Return True iff SHADOW_MODE=true AND DRY_RUN=true.

    DRY_RUN overrides: when DRY_RUN=false the bot behaves normally and
    does not emit SHADOW_DECISION lines (the real PLACE log covers it).
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        return bool(_s.SHADOW_MODE) and bool(_s.DRY_RUN)
    except Exception:
        return False


def _asymmetric_cap_params() -> tuple[int, int]:
    """Return (max_gain_threshold_cents, cap_notional_cents) from Settings.

    Defensive: on any read failure fall back to the documented defaults
    (10c threshold, 500c cap) so the guard still engages under misconfiguration.
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        threshold = int(_s.ASYMMETRIC_PAYOFF_MAX_GAIN_THRESHOLD_CENTS)
        cap = int(_s.ASYMMETRIC_PAYOFF_CAP_NOTIONAL_CENTS)
    except Exception:
        return 10, 500
    if threshold < 0:
        threshold = 0
    if cap < 0:
        cap = 0
    return threshold, cap


def _readiness_gate_params() -> tuple[bool, int]:
    """Return (enabled, min_training_n) for the uncalibrated-market readiness gate.

    Defensive: on any settings-read failure, fail SAFE — keep the gate enabled
    with the documented default floor (120). A misconfigured ``Settings`` should
    refuse to trade markets it cannot prove are calibrated, never wave them
    through. A negative floor is clamped to 0.
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        enabled = bool(_s.READINESS_GATE_ENABLED)
        min_n = int(_s.READINESS_MIN_TRAINING_N)
    except Exception:
        return True, 120
    if min_n < 0:
        min_n = 0
    return enabled, min_n


def _is_uncalibrated_market(params: EMOSParams | None, min_training_n: int) -> bool:
    """True iff a (station, target)'s EMOS calibration is not trustworthy.

    Three cases count as uncalibrated, matching the readiness brief:
      * No params at all (``None``) — nothing was ever fit.
      * Identity passthrough (``a==0 and b==1 and c==1 and d==1``) — the refit
        fell back to the raw ensemble Gaussian for lack of data.
      * ``training_n`` below ``min_training_n`` — too few samples to trust the fit.

    A market is calibrated only when it has real (non-identity) params AND
    ``training_n >= min_training_n`` (the floor itself passes).
    """
    if params is None:
        return True
    if params.a == 0.0 and params.b == 1.0 and params.c == 1.0 and params.d == 1.0:
        return True
    if params.training_n < min_training_n:
        return True
    return False


def _sigma_floor_params() -> tuple[bool, float]:
    """Return (enabled, k) for the inter-model-spread sigma floor.

    Defensive: on any settings-read failure, disable the floor (return
    ``(False, 1.0)``) so a misconfigured ``Settings`` can never crash the
    pipeline. The floor is a safety widening, so failing open to "no floor"
    simply preserves today's behaviour rather than applying a bad multiplier.
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        enabled = bool(_s.SIGMA_FLOOR_ENABLED)
        k = float(_s.SIGMA_FLOOR_K)
    except Exception:
        return False, 1.0
    if k < 0:
        k = 0.0
    return enabled, k


def _inter_model_std(
    redis: RedisClient,
    station: str,
    target: str,
    valid_date: str,
) -> float | None:
    """Sample std (n-1) of the available NWP model daily-extreme means.

    Pulls the NBM, GFS and ECMWF forecast means for ``(station, target,
    valid_date)`` from Redis, skips any that are missing or non-finite, and
    returns their sample standard deviation — or ``None`` if fewer than two
    models report a finite mean. This is the genuine inter-model disagreement
    used to floor the EMOS sigma so a tight calibrated sigma can't imply a
    confidence the models themselves don't support. Each read is guarded so a
    Redis failure degrades to "no floor" rather than raising.
    """
    means: list[float] = []
    # NOTE: the getters take (station, valid_date, target) in that order.
    for getter in (
        redis.get_nbm_forecast_mean,
        redis.get_gfs_forecast_mean,
        redis.get_ecmwf_forecast_mean,
    ):
        try:
            value = getter(station, valid_date, target)
        except Exception:
            value = None
        if value is None or math.isnan(value) or math.isinf(value):
            continue
        means.append(float(value))
    if len(means) < 2:
        return None
    return statistics.stdev(means)


def _apply_asymmetric_payoff_cap(
    sized: kelly_mod.SizedOrder,
    *,
    ticker: str,
) -> kelly_mod.SizedOrder:
    """Clamp notional for tiny-max-gain trades (per the 2026-04-21 MIA postmortem).

    max_gain_per_contract, following the operator spec verbatim:
      * NO-side buy  -> max_gain = (100 - price_paid_cents)
          (e.g. 98c NO: max_gain = 2c, then max_loss = 98c — the bad asymmetry)
      * YES-side buy -> max_gain = price_paid_cents
          (e.g. 92c YES: max_gain = 92c — NOT flagged; 5c YES: max_gain = 5c — flagged)

    The rule only catches the "huge loss, tiny win" direction. The mirror
    asymmetry (tiny loss, huge win) is fine from a risk standpoint and is
    intentionally NOT capped. Config constants:
        Settings.ASYMMETRIC_PAYOFF_MAX_GAIN_THRESHOLD_CENTS (default 10)
        Settings.ASYMMETRIC_PAYOFF_CAP_NOTIONAL_CENTS       (default 500)
    """
    threshold_cents, cap_cents = _asymmetric_cap_params()
    if threshold_cents <= 0 or cap_cents < 0:
        return sized

    price_cents = int(sized.price_cents)
    if price_cents <= 0 or price_cents >= 100:
        return sized

    side_u = str(sized.side).upper()
    if side_u == "NO":
        max_gain_per_contract_cents = 100 - price_cents
    elif side_u == "YES":
        max_gain_per_contract_cents = price_cents
    else:
        # Unknown side — be conservative and use min(price, 100-price)
        # so either convention trips the cap if either would.
        max_gain_per_contract_cents = min(price_cents, 100 - price_cents)
    if max_gain_per_contract_cents >= threshold_cents:
        return sized

    original_notional_cents = int(sized.contracts) * price_cents
    if original_notional_cents <= cap_cents:
        return sized

    capped_contracts = cap_cents // price_cents
    capped_notional_cents = capped_contracts * price_cents

    payload = {
        "ts": datetime.now(tz=UTC).isoformat(),
        "event": "asymmetric_payoff_cap_applied",
        "market": ticker,
        "side": sized.side,
        "price_cents": price_cents,
        "price_dollars": round(price_cents / 100.0, 4),
        "max_gain_per_contract_cents": max_gain_per_contract_cents,
        "threshold_cents": threshold_cents,
        "original_contracts": int(sized.contracts),
        "original_notional_cents": original_notional_cents,
        "capped_contracts": int(capped_contracts),
        "capped_notional_cents": int(capped_notional_cents),
        "cap_notional_cents": cap_cents,
    }
    logger.warning(json.dumps(payload, separators=(",", ":")))
    try:
        metrics.TRADING_ASYMMETRIC_CAP_APPLIED_TOTAL.labels(side=sized.side).inc()
    except Exception:
        pass

    sized.contracts = int(capped_contracts)
    # Annotate the risk_controls_applied list so downstream logs/records
    # carry evidence the cap fired on this order.
    try:
        sized.risk_controls_applied = list(sized.risk_controls_applied) + [  # noqa: RUF005 - keep explicit list concat to preserve type
            f"asymmetric_payoff_cap:{original_notional_cents}->{capped_notional_cents}"
        ]
    except Exception:
        pass
    return sized


def _emit_shadow_decision(
    *,
    ticker: str,
    side: str,
    edge: float,
    p_model: float,
    mid_prob: float,
    kelly_fraction: float,
    contracts: int,
    price_cents: int,
) -> None:
    """Emit a SHADOW_DECISION JSON log line (only when SHADOW_MODE+DRY_RUN)."""
    if not _shadow_mode_enabled():
        return
    payload = {
        "ts": datetime.now(tz=UTC).isoformat(),
        "event": "SHADOW_DECISION",
        "ticker": ticker,
        "side": side,
        "edge": round(edge, 6),
        "p_model": round(p_model, 6),
        "mid_prob": round(mid_prob, 6),
        "kelly_fraction": round(kelly_fraction, 6),
        "intended_n_contracts": contracts,
        "intended_cost_cents": contracts * price_cents,
        "would_place": True,
        "skip_reasons": [],
    }
    logger.info(json.dumps(payload, separators=(",", ":")))


def _resolved_hours_before_close() -> int:
    """Read `Settings.HOURS_BEFORE_CLOSE`. `0` disables the filter.

    Defensive: on any settings-read failure, return 0 (no filter) so the
    pipeline behaves exactly as pre-Finding-C — we never add risk via a
    misconfigured env read.
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        return max(0, int(_s.HOURS_BEFORE_CLOSE or 0))
    except Exception:
        return 0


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
    *,
    target: str = "max",
    target_date: object | None = None,
    metar_obs: list | None = None,
    forecast_timestamp: object | None = None,
) -> CombinedEdge:
    # Pull per-model forecast fields (NBM + GFS/ECMWF) from Redis. Misses
    # yield `None`; consuming signals treat `None` as 0.0 edge.
    nbm_mean = nbm_std = gfs_mean = ecmwf_mean = None
    if target_date is not None:
        valid_date_iso = (
            target_date.isoformat() if hasattr(target_date, "isoformat")
            else str(target_date)
        )
        try:
            nbm_mean = context.redis.get_nbm_forecast_mean(
                station, valid_date_iso, target
            )
            nbm_std = context.redis.get_nbm_forecast_std(
                station, valid_date_iso, target
            )
            gfs_mean = context.redis.get_gfs_forecast_mean(
                station, valid_date_iso, target
            )
            ecmwf_mean = context.redis.get_ecmwf_forecast_mean(
                station, valid_date_iso, target
            )
        except Exception as exc:
            # Never block trading on a Redis read failure for these
            # advisory fields — log and continue with None.
            logger.warning("per-model Redis read failed for %s: %s", station, exc)
    inputs = SignalInputs(
        station=station,
        market_ticker=ticker,
        market_price_yes=market_price_yes,
        calibrated_forecast=forecast,
        orderbook=orderbook,
        metar_obs=metar_obs,
        forecast_timestamp=forecast_timestamp,
        nbm_forecast_mean=nbm_mean,
        nbm_forecast_std=nbm_std,
        gfs_forecast_mean=gfs_mean,
        ecmwf_forecast_mean=ecmwf_mean,
        context=context.signal_context,
    )
    _log_signal_inputs_debug(inputs)
    return context.registry.compute_combined_edge(inputs)


def _safe_get_metar(rc: RedisClient, station: str) -> list | None:
    """Pull METAR history from Redis; return None on any failure so signals skip gracefully."""
    try:
        obs = rc.get_metar(station)
    except Exception as exc:
        logger.debug("metar fetch failed for {}: {}", station, exc)
        return None
    return obs or None


def _forecast_fingerprint(
    forecast: CalibratedForecast | None,
) -> tuple[str, float] | None:
    """Stable identity token for a forecast publish.

    Used by `stale_market_detector` to decide whether the calibrated forecast
    has been refreshed since the last tick. Combines the target `valid_date`
    (rolls over once per day) with a rounded `mu_cal` (changes whenever Agent 1
    re-calibrates). Signals treat this as an opaque hashable token — any
    change vs. the prior value is interpreted as 'new forecast available'.
    """
    if forecast is None:
        return None
    vd = getattr(forecast, "valid_date", "") or ""
    mu = float(getattr(forecast, "mu_cal", 0.0) or 0.0)
    return (vd, round(mu, 2))


def _log_signal_inputs_debug(inputs: SignalInputs) -> None:
    """Log non-None-ness of each SignalInputs field when SIGNAL_INPUTS_DEBUG=true.

    Gated behind an env flag so it's zero-cost in normal production. Enable
    via `SIGNAL_INPUTS_DEBUG=true` to see a one-liner per decision showing
    which input fields are populated. This helps confirm each of the 9
    alpha signals is receiving the data it needs at decision time.
    """
    if os.getenv("SIGNAL_INPUTS_DEBUG", "").lower() not in {"1", "true", "yes"}:
        return
    logger.info(
        "SIGNAL_INPUTS station={} ticker={} mpy={:.3f} cf={} metar_n={} "
        "orderbook={} fc_ts={} nbm_mean={} gfs_mean={} ecmwf_mean={} "
        "grand_pdf={} nws_fc={} ctx_keys={}",
        inputs.station,
        inputs.market_ticker,
        inputs.market_price_yes,
        inputs.calibrated_forecast is not None,
        len(inputs.metar_obs) if inputs.metar_obs else 0,
        inputs.orderbook is not None,
        inputs.forecast_timestamp,
        inputs.nbm_forecast_mean,
        inputs.gfs_forecast_mean,
        inputs.ecmwf_forecast_mean,
        inputs.grand_ensemble_pdf is not None,
        inputs.nws_forecast is not None,
        sorted(inputs.context.keys()) if inputs.context else [],
    )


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
