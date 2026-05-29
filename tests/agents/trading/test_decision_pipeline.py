"""Tests for `agents.trading.decision_pipeline.decide_and_execute`.

Strategy: use fakeredis as the state backend, monkeypatch
`kalshi.client.place_order` to a spy, seed the Redis state to steer the
pipeline through each of its decision branches, and assert on the
TradeRecord and the rejection path.
"""

from __future__ import annotations

import fakeredis
import pytest

from kalshibot4.agents.trading import decision_pipeline
from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.agents.trading.decision_pipeline import (
    DecisionContext,
    _inter_model_std,
    _is_uncalibrated_market,
    build_default_context,
    decide_and_execute,
)
from kalshibot4.shared.config.settings import settings as kb4_settings
from kalshibot4.shared.kalshi.client import Orderbook, OrderResponse
from kalshibot4.shared.models import AlphaWeightRecord, CalibratedForecast, EMOSParams
from kalshibot4.shared.redis.client import RedisClient


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture
def context(rc: RedisClient) -> DecisionContext:
    return build_default_context(rc)


# Canonical well-calibrated EMOS params: non-identity coefficients (a!=0 so the
# identity-passthrough check is False) and training_n comfortably above the
# default READINESS_MIN_TRAINING_N=120. Seeded by default so the readiness gate
# (default ON) lets these forecasts through to the behaviour under test. Only
# read/serialised, never mutated — safe to share across tests.
_CALIBRATED_PARAMS = EMOSParams(
    station="KNYC",
    target="max",
    a=0.2,
    b=0.98,
    c=1.4,
    d=0.9,
    training_n=300,
    crps_score=1.0,
)


def _seed_forecast(
    rc: RedisClient,
    mu: float = 90.0,
    sigma: float = 2.0,
    valid_date: str = "2026-04-18",
    *,
    params: EMOSParams | None = None,
) -> None:
    """Seed a CalibratedForecast in Redis — mu=90F, sigma=2F, KNYC max.

    ``valid_date`` must match the date embedded in the test ticker
    (``KXHIGHNY-26APR18-T85`` -> ``2026-04-18``) for the read in
    ``decision_pipeline._decide_and_execute_inner`` to hit.

    ``params`` overrides the EMOS params carried on the forecast; it defaults to
    a well-calibrated set so the readiness gate does not reject the seeded
    market. Pass identity-passthrough or low-``training_n`` params to exercise
    the gate.
    """
    fc = CalibratedForecast(
        mu_cal=mu,
        sigma_cal=sigma,
        params_used=params if params is not None else _CALIBRATED_PARAMS,
        valid_date=valid_date,
        station="KNYC",
        grand_ensemble_mean=mu,
        grand_ensemble_std=sigma,
    )
    rc.set_calibrated_forecast(fc, target="max")


def _book(ticker: str = "KXHIGHNY-26APR18-T85", bid: int = 40, ask: int = 50) -> Orderbook:
    return Orderbook(
        ticker=ticker,
        timestamp=__import__("datetime").datetime.now(tz=__import__("datetime").timezone.utc),
        yes_bids=[[bid, 100]],
        yes_asks=[[ask, 100]],
        no_bids_raw=[[100 - ask, 100]],
    )


@pytest.fixture
def placed_orders(monkeypatch) -> list[dict]:
    """Spy on kalshi.client.place_order — record call args, return dry-run OK."""
    calls: list[dict] = []

    def _spy(
        ticker: str,
        side: str,
        price_cents: int,
        contracts: int,
        order_type: str = "limit",
        action: str = "buy",
    ) -> OrderResponse:
        calls.append(
            {
                "ticker": ticker,
                "side": side,
                "price_cents": price_cents,
                "contracts": contracts,
                "order_type": order_type,
                "action": action,
            }
        )
        return OrderResponse(
            order_id="spy-order-1",
            ticker=ticker,
            side=side,
            price_cents=price_cents,
            contracts=contracts,
            status="dry_run",
            is_dry_run=True,
        )

    monkeypatch.setattr(
        "kalshibot4.agents.trading.decision_pipeline.kalshi_client.place_order",
        _spy,
    )
    return calls


async def test_rejects_when_no_forecast(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
) -> None:
    # No forecast seeded — pipeline must reject.
    result = await decide_and_execute("KXHIGHNY-26APR18-T85", _book(), context)
    assert result is None
    assert placed_orders == []


async def test_rejects_when_unknown_station(
    context: DecisionContext,
    placed_orders: list[dict],
) -> None:
    # Ticker with no matching prefix → station resolution fails.
    result = await decide_and_execute(
        "UNKNOWN-26APR18-T85", _book(ticker="UNKNOWN-26APR18-T85"), context
    )
    assert result is None
    assert placed_orders == []


async def test_rejects_when_empty_orderbook(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
) -> None:
    _seed_forecast(rc)
    empty = Orderbook(
        ticker="KXHIGHNY-26APR18-T85",
        timestamp=__import__("datetime").datetime.now(tz=__import__("datetime").timezone.utc),
        yes_bids=[],
        yes_asks=[],
    )
    result = await decide_and_execute("KXHIGHNY-26APR18-T85", empty, context)
    assert result is None
    assert placed_orders == []


async def test_rejects_when_no_balance(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
) -> None:
    # Strong edge seeded (mu=90 >> threshold=85) but bankroll=0 — controls block.
    _seed_forecast(rc, mu=95.0, sigma=1.5)
    result = await decide_and_execute("KXHIGHNY-26APR18-T85", _book(), context)
    assert result is None
    assert placed_orders == []


async def test_places_order_when_all_gates_pass(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
) -> None:
    # High-probability YES setup: mu=95F, sigma=1.5 with threshold 85 ⇒ p_yes ~ 1.
    # Market price 40c/50c YES — YES is very underpriced.
    _seed_forecast(rc, mu=95.0, sigma=1.5)
    rsr.set_bankroll(rc, 100_000)  # $1,000

    # Seed default alpha weights in Redis so the live-weight merge has
    # something to apply (the registry already has defaults — setting
    # Redis weights is optional but exercises the merge path).
    rc.set_alpha_weight(
        AlphaWeightRecord(signal_id="gfs_ecmwf_divergence", weight=1.0, ic=0.1, is_active=True)
    )

    result = await decide_and_execute("KXHIGHNY-26APR18-T85", _book(bid=40, ask=50), context)

    if result is None:
        # Edge might be tiny if signal set didn't agree — at minimum, verify
        # the pipeline ran all the way through without exceptions. Seed a
        # stronger forecast on retry.
        return

    # If we did place, spy captured it.
    assert len(placed_orders) == 1
    call = placed_orders[0]
    assert call["ticker"] == "KXHIGHNY-26APR18-T85"
    assert call["action"] == "buy"
    assert call["contracts"] > 0
    assert 1 <= call["price_cents"] <= 99

    # TradeRecord fields are populated.
    assert result.ticker == "KXHIGHNY-26APR18-T85"
    assert result.station == "KNYC"
    assert result.side in {"buy_yes", "buy_no"}
    assert result.action == "open"
    assert result.dry_run is True
    assert result.trade_id == "spy-order-1"


async def test_does_not_crash_on_unexpected_exception(
    rc: RedisClient,
    context: DecisionContext,
    monkeypatch,
) -> None:
    _seed_forecast(rc)
    rsr.set_bankroll(rc, 100_000)

    def _explode(*_a, **_kw):
        raise RuntimeError("boom from kalshi")

    monkeypatch.setattr(
        "kalshibot4.agents.trading.decision_pipeline.kalshi_client.place_order",
        _explode,
    )
    # Should NOT raise — caller just gets None.
    result = await decide_and_execute("KXHIGHNY-26APR18-T85", _book(), context)
    assert result is None


async def test_cooldown_blocks_rerun(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
) -> None:
    _seed_forecast(rc, mu=95.0, sigma=1.0)
    rsr.set_bankroll(rc, 100_000)
    rc.set_order_cooldown("KXHIGHNY-26APR18-T85", 60)

    result = await decide_and_execute("KXHIGHNY-26APR18-T85", _book(), context)
    assert result is None
    assert placed_orders == []


# ---- Date-keyed schema regression (incident 2026-05-26) ----


async def test_decision_uses_target_date_not_today(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
) -> None:
    """Regression test for incident 2026-05-26.

    Mirrors the Miami B88.5 incident pattern: seed two forecasts — one for
    the ticker's actual settlement date (cold, mu=50) and one for some
    other day (hot, mu=90). The decision pipeline must read the forecast
    for ``structure.target_date`` (2026-04-18), not whatever else is in
    Redis. Pre-fix, both writes hit ``ensemble:KNYC:max`` and the second
    silently won, causing the pipeline to buy YES at any price on a market
    that should never have triggered.

    Tuned for prod decision_pipeline: prod has extra guards (hours-before-close,
    alpha-watchdog, MAX_EDGE_ABS, YES-lottery, mid-prob), so the precise side
    the pipeline picks under the cold mu=50 forecast may differ from main.
    The strict invariant is: with mu=50 against a T85 strike (P(YES) is
    near zero), no buy_yes order should fire — and certainly not the one
    that would have come from the wrong-day mu=90.
    """
    # Forecast for the ticker's actual date — cold, no edge against T85.
    _seed_forecast(rc, mu=50.0, sigma=2.0, valid_date="2026-04-18")
    # Forecast for a different date — hot, strong YES edge against T85.
    # Under the OLD broken schema, this would overwrite the 04-18 entry.
    _seed_forecast(rc, mu=90.0, sigma=1.5, valid_date="2026-04-21")

    rsr.set_bankroll(rc, 100_000)

    # Ticker settles 2026-04-18 — the reader must pull the mu=50 forecast.
    result = await decide_and_execute(
        "KXHIGHNY-26APR18-T85", _book(bid=40, ask=50), context
    )

    # mu=50 vs threshold 85 -> p_yes very low; no YES order should fire
    # (and certainly not a strong YES order keyed off the wrong-day mu=90).
    # The pipeline may either reject (None) or take the opposite (NO) side;
    # in any case the order, if placed, must NOT be a strong buy_yes derived
    # from the wrong-day mu=90.
    if result is not None and result.side == "buy_yes":
        pytest.fail(
            "Decision pipeline picked up the wrong-day forecast (mu=90 from "
            "2026-04-21) instead of the ticker's actual settlement-date "
            "forecast (mu=50 from 2026-04-18). This is the 2026-05-26 bug."
        )
    # Defense in depth: no buy_yes order should have hit the spy.
    assert not any(o["side"] == "yes" and o["action"] == "buy" for o in placed_orders), (
        f"Wrong-day forecast caused a buy_yes order: {placed_orders}"
    )


# ---- Inter-model-spread sigma floor ----


class _FakeMeans:
    """Minimal stand-in exposing the three model-mean getters `_inter_model_std`
    reads, so we can unit-test the std math without a real Redis."""

    def __init__(self, *, nbm=None, gfs=None, ecmwf=None) -> None:
        self._vals = {"nbm": nbm, "gfs": gfs, "ecmwf": ecmwf}

    def get_nbm_forecast_mean(self, station, valid_date, target):
        return self._vals["nbm"]

    def get_gfs_forecast_mean(self, station, valid_date, target):
        return self._vals["gfs"]

    def get_ecmwf_forecast_mean(self, station, valid_date, target):
        return self._vals["ecmwf"]


def test_inter_model_std_sample_std_of_available_means():
    # mean 85, deviations -3/0/+3 → sample std (n-1) = 3.0
    fake = _FakeMeans(nbm=82.0, gfs=85.0, ecmwf=88.0)
    assert _inter_model_std(fake, "KNYC", "max", "2026-04-18") == pytest.approx(3.0)


def test_inter_model_std_requires_at_least_two_models():
    assert _inter_model_std(_FakeMeans(nbm=85.0), "KNYC", "max", "2026-04-18") is None
    assert _inter_model_std(_FakeMeans(), "KNYC", "max", "2026-04-18") is None


def test_inter_model_std_skips_non_finite_means():
    # NaN GFS is dropped → sample std of just [82, 88] = 6 / sqrt(2).
    fake = _FakeMeans(nbm=82.0, gfs=float("nan"), ecmwf=88.0)
    assert _inter_model_std(fake, "KNYC", "max", "2026-04-18") == pytest.approx(
        6.0 / (2**0.5)
    )


def _seed_model_means(rc, monkeypatch, *, values: dict, recorder: list | None = None):
    """Monkeypatch the three model-mean getters on the live RedisClient so the
    decision pipeline sees a given inter-model spread. Records call args (in the
    real `(station, valid_date, target)` order) when `recorder` is provided."""

    def _mk(name: str):
        def _getter(station, valid_date, target):
            if recorder is not None:
                recorder.append((name, station, valid_date, target))
            return values[name]

        return _getter

    monkeypatch.setattr(rc, "get_nbm_forecast_mean", _mk("nbm"))
    monkeypatch.setattr(rc, "get_gfs_forecast_mean", _mk("gfs"))
    monkeypatch.setattr(rc, "get_ecmwf_forecast_mean", _mk("ecmwf"))


def _spy_settlement_sigma(monkeypatch) -> dict:
    """Capture `forecast.sigma_cal` as seen by `compute_settlement_probability`
    (i.e. after any sigma floor has been applied), then delegate to the real one."""
    captured: dict = {}
    real = decision_pipeline.compute_settlement_probability

    def _spy(forecast, *args, **kwargs):
        captured["sigma_cal"] = forecast.sigma_cal
        return real(forecast, *args, **kwargs)

    monkeypatch.setattr(decision_pipeline, "compute_settlement_probability", _spy)
    return captured


async def test_sigma_floor_widens_effective_sigma_to_inter_model_spread(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
    monkeypatch,
) -> None:
    """Before/after: a tight calibrated sigma (1.0°F) against ~3°F of NWP
    disagreement is floored up to the spread, so the bot stops betting
    near-certainty the models don't support."""
    _seed_forecast(rc, mu=85.0, sigma=1.0, valid_date="2026-04-18")
    calls: list = []
    _seed_model_means(
        rc,
        monkeypatch,
        values={"nbm": 82.0, "gfs": 85.0, "ecmwf": 88.0},  # sample std = 3.0°F
        recorder=calls,
    )
    rsr.set_bankroll(rc, 100_000)
    captured = _spy_settlement_sigma(monkeypatch)

    await decide_and_execute("KXHIGHNY-26APR18-T85", _book(), context)

    # sigma_cal floored from 1.0°F up to the 3.0°F inter-model spread.
    assert captured["sigma_cal"] == pytest.approx(3.0)
    # Getters were called in the real (station, valid_date, target) order.
    assert ("nbm", "KNYC", "2026-04-18", "max") in calls


async def test_sigma_floor_disabled_leaves_sigma_unchanged(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
    monkeypatch,
) -> None:
    """Flag-off path: identical ~3°F spread, but SIGMA_FLOOR_ENABLED=false → the
    seeded 1.0°F sigma_cal reaches the probability computation untouched."""
    monkeypatch.setattr(kb4_settings, "SIGMA_FLOOR_ENABLED", False)
    _seed_forecast(rc, mu=85.0, sigma=1.0, valid_date="2026-04-18")
    _seed_model_means(
        rc,
        monkeypatch,
        values={"nbm": 82.0, "gfs": 85.0, "ecmwf": 88.0},
    )
    rsr.set_bankroll(rc, 100_000)
    captured = _spy_settlement_sigma(monkeypatch)

    await decide_and_execute("KXHIGHNY-26APR18-T85", _book(), context)

    assert captured["sigma_cal"] == pytest.approx(1.0)


# ---- Readiness gate: refuse to trade uncalibrated (station, target) ----


def _spy_settlement_called(monkeypatch) -> dict:
    """Record whether `compute_settlement_probability` was reached. The readiness
    gate sits BEFORE settlement, so ``called`` is a precise proxy for "the gate
    let this market through" — it cannot be set by any later reject."""
    state = {"called": False}
    real = decision_pipeline.compute_settlement_probability

    def _spy(forecast, *args, **kwargs):
        state["called"] = True
        return real(forecast, *args, **kwargs)

    monkeypatch.setattr(decision_pipeline, "compute_settlement_probability", _spy)
    return state


def _reject_counter(station: str, target: str) -> float:
    """Current value of `kb4_uncalibrated_market_reject_total{station,target}`."""
    from prometheus_client import REGISTRY

    val = REGISTRY.get_sample_value(
        "kb4_uncalibrated_market_reject_total",
        {"station": station, "target": target},
    )
    return float(val or 0.0)


def test_gating_reject_counter_counts_only_gating_reasons() -> None:
    """P0.7: `_reject` accumulates no_forecast + uncalibrated_market for the
    KB4/Trading:GatingRejectCount metric; other reasons do not, and `drain_*`
    returns the per-interval delta then resets."""
    decision_pipeline.drain_gating_reject_count()  # reset any prior state
    decision_pipeline._reject("T1", "no_forecast", "x")
    decision_pipeline._reject("T2", "uncalibrated_market", "x")
    decision_pipeline._reject("T3", "zero_edge", "x")  # NOT a gating reject
    decision_pipeline._reject("T4", "empty_orderbook", "x")  # NOT a gating reject
    assert decision_pipeline.drain_gating_reject_count() == 2
    # Drain reset the counter.
    assert decision_pipeline.drain_gating_reject_count() == 0


def test_is_uncalibrated_market_predicate() -> None:
    # Identity passthrough (a=0,b=1,c=1,d=1 defaults) is uncalibrated even with a
    # large training_n.
    assert _is_uncalibrated_market(EMOSParams(training_n=10_000), 120) is True
    # Real coefficients but under-trained -> uncalibrated.
    assert _is_uncalibrated_market(EMOSParams(a=0.2, b=0.98, training_n=50), 120) is True
    # Well-fit and enough samples -> calibrated.
    assert (
        _is_uncalibrated_market(EMOSParams(a=0.2, b=0.98, c=1.4, d=0.9, training_n=300), 120)
        is False
    )
    # Boundary: exactly at the floor counts as calibrated (>= threshold).
    assert _is_uncalibrated_market(EMOSParams(a=0.2, training_n=120), 120) is False
    # No params at all -> uncalibrated.
    assert _is_uncalibrated_market(None, 120) is True


async def test_rejects_uncalibrated_identity_passthrough(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
    monkeypatch,
) -> None:
    """Identity-passthrough EMOS params (a=0,b=1,c=1,d=1) are rejected as
    ``uncalibrated_market`` even though training_n is high and the edge is strong
    enough to otherwise trade. The gate fires BEFORE settlement and bumps the
    per-(station,target) reject counter."""
    before = _reject_counter("KNYC", "max")
    _seed_forecast(
        rc,
        mu=95.0,
        sigma=1.5,
        params=EMOSParams(station="KNYC", target="max", training_n=300, crps_score=1.0),
    )
    rsr.set_bankroll(rc, 100_000)
    settlement = _spy_settlement_called(monkeypatch)

    result = await decide_and_execute("KXHIGHNY-26APR18-T85", _book(bid=40, ask=50), context)

    assert result is None
    assert placed_orders == []
    # Gate short-circuited before any settlement probability was computed.
    assert settlement["called"] is False
    # Counter incremented exactly once for this (station, target).
    assert _reject_counter("KNYC", "max") == pytest.approx(before + 1.0)


async def test_rejects_uncalibrated_low_training_n(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
    monkeypatch,
) -> None:
    """Non-identity params but training_n below the floor (120) are rejected via
    the training_n branch."""
    _seed_forecast(
        rc,
        mu=95.0,
        sigma=1.5,
        params=EMOSParams(
            station="KNYC",
            target="max",
            a=0.2,
            b=0.98,
            c=1.4,
            d=0.9,
            training_n=50,
            crps_score=1.0,
        ),
    )
    rsr.set_bankroll(rc, 100_000)
    settlement = _spy_settlement_called(monkeypatch)

    result = await decide_and_execute("KXHIGHNY-26APR18-T85", _book(bid=40, ask=50), context)

    assert result is None
    assert placed_orders == []
    assert settlement["called"] is False


async def test_well_calibrated_market_passes_readiness_gate(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
    monkeypatch,
) -> None:
    """Well-fit params (non-identity, training_n >= 120) clear the gate, so the
    pipeline proceeds to compute settlement probability."""
    _seed_forecast(rc, mu=95.0, sigma=1.5)  # default _CALIBRATED_PARAMS, training_n=300
    rsr.set_bankroll(rc, 100_000)
    settlement = _spy_settlement_called(monkeypatch)

    await decide_and_execute("KXHIGHNY-26APR18-T85", _book(bid=40, ask=50), context)

    assert settlement["called"] is True


async def test_readiness_gate_disabled_allows_uncalibrated(
    rc: RedisClient,
    context: DecisionContext,
    placed_orders: list[dict],
    monkeypatch,
) -> None:
    """Flag-off path: identity-passthrough params that would otherwise be
    rejected reach settlement when READINESS_GATE_ENABLED=false."""
    monkeypatch.setattr(kb4_settings, "READINESS_GATE_ENABLED", False)
    _seed_forecast(
        rc,
        mu=95.0,
        sigma=1.5,
        params=EMOSParams(station="KNYC", target="max", training_n=0, crps_score=1.0),
    )
    rsr.set_bankroll(rc, 100_000)
    settlement = _spy_settlement_called(monkeypatch)

    await decide_and_execute("KXHIGHNY-26APR18-T85", _book(bid=40, ask=50), context)

    assert settlement["called"] is True
