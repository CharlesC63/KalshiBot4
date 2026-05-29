"""Tests for the P0.7 ops-metrics -> CloudWatch bridge.

Covers:
  * ``emit_trading_ops`` / ``emit_ingestion_ops`` land real datapoints in the
    right namespace (moto CloudWatch, round-tripped via get_metric_average).
  * ``risk_state_redis.read_drawdown_snapshot`` derives PnL/equity/drawdown.
  * the trading + ingestion flush loops wire the accumulators -> emit and honour
    the CLOUDWATCH_OPS_METRICS_ENABLED kill-switch.

NOTE on imports: ``kalshibot4.agents.trading.__init__`` does ``from .main import
main``, which rebinds the package's ``main`` attribute to the coroutine. So we
import the loop coroutines via ``from ...main import <fn>`` (which reads from the
real submodule object) rather than ``from kalshibot4.agents.trading import main``
(which would hand back the rebound function).
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import boto3
import fakeredis
import pytest
from moto import mock_aws

from kalshibot4.agents.ingestion.main import ops_metrics_loop as ingestion_ops_loop
from kalshibot4.agents.trading import decision_pipeline
from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.agents.trading.main import _ops_metrics_loop as trading_ops_loop
from kalshibot4.shared.aws.cloudwatch import CloudWatchClient
from kalshibot4.shared.config.settings import settings as kb4_settings
from kalshibot4.shared.metrics import ops_cloudwatch as ops
from kalshibot4.shared.redis import keys as K
from kalshibot4.shared.redis.client import RedisClient


@pytest.fixture
def cw_trading() -> Iterator[CloudWatchClient]:
    with mock_aws():
        conn = boto3.client("cloudwatch", region_name="us-east-1")
        yield CloudWatchClient(conn=conn, namespace=ops.NS_TRADING)


@pytest.fixture
def cw_ingestion() -> Iterator[CloudWatchClient]:
    with mock_aws():
        conn = boto3.client("cloudwatch", region_name="us-east-1")
        yield CloudWatchClient(conn=conn, namespace=ops.NS_INGESTION)


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


# --------------------------------------------------------------------------- #
# emit_* land datapoints in the right namespace                               #
# --------------------------------------------------------------------------- #


def test_emit_trading_ops_lands_all_datapoints(cw_trading: CloudWatchClient) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    read_end = now + timedelta(seconds=1)  # CloudWatch EndTime is exclusive
    ops.emit_trading_ops(
        cw_trading,
        daily_pnl_cents=-1234.0,
        equity_drawdown_pct=12.5,
        gating_reject_count=7,
        now=now,
    )
    for name, expected in [
        (ops.M_TRADING_HEARTBEAT, 1.0),
        (ops.M_DAILY_PNL_CENTS, -1234.0),
        (ops.M_EQUITY_DRAWDOWN_PCT, 12.5),
        (ops.M_GATING_REJECT_COUNT, 7.0),
    ]:
        avg = cw_trading.get_metric_average(name, dimensions={}, window_hours=1, end_time=read_end)
        assert avg == pytest.approx(expected), name


def test_emit_ingestion_ops_lands_all_datapoints(cw_ingestion: CloudWatchClient) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    read_end = now + timedelta(seconds=1)
    ops.emit_ingestion_ops(
        cw_ingestion,
        forecast_age_seconds=842.0,
        v1_fallback_count=3,
        now=now,
    )
    assert cw_ingestion.get_metric_average(
        ops.M_FORECAST_FRESHNESS_AGE, dimensions={}, window_hours=1, end_time=read_end
    ) == pytest.approx(842.0)
    assert cw_ingestion.get_metric_average(
        ops.M_EMOS_V1_FALLBACK_COUNT, dimensions={}, window_hours=1, end_time=read_end
    ) == pytest.approx(3.0)


def test_emit_trading_ops_heartbeat_zero_when_not_alive(cw_trading: CloudWatchClient) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    read_end = now + timedelta(seconds=1)
    ops.emit_trading_ops(
        cw_trading,
        daily_pnl_cents=0.0,
        equity_drawdown_pct=0.0,
        gating_reject_count=0,
        alive=False,
        now=now,
    )
    assert cw_trading.get_metric_average(
        ops.M_TRADING_HEARTBEAT, dimensions={}, window_hours=1, end_time=read_end
    ) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# read_drawdown_snapshot                                                       #
# --------------------------------------------------------------------------- #


def test_read_drawdown_snapshot_computes_drawdown(rc: RedisClient) -> None:
    rc.set_int(K.DAILY_PNL_KEY, -5000)
    rc.set_int("equity_cents", 8500)
    rc.set_int(K.PEAK_EQUITY_KEY, 10000)
    daily_pnl, equity, dd = rsr.read_drawdown_snapshot(rc)
    assert daily_pnl == -5000
    assert equity == 8500
    assert dd == pytest.approx(15.0)  # (10000-8500)/10000 * 100


def test_read_drawdown_snapshot_no_peak_is_zero_drawdown(rc: RedisClient) -> None:
    # Fresh state: nothing written -> peak 0 -> drawdown 0 (not 100%).
    daily_pnl, equity, dd = rsr.read_drawdown_snapshot(rc)
    assert (daily_pnl, equity, dd) == (0, 0, 0.0)


def test_read_drawdown_snapshot_equity_above_peak_is_zero(rc: RedisClient) -> None:
    rc.set_int("equity_cents", 12000)
    rc.set_int(K.PEAK_EQUITY_KEY, 10000)
    _, _, dd = rsr.read_drawdown_snapshot(rc)
    assert dd == 0.0


# --------------------------------------------------------------------------- #
# Flush loops: wiring + kill-switch                                            #
# --------------------------------------------------------------------------- #


async def test_trading_ops_loop_emits_and_drains(monkeypatch, rc: RedisClient) -> None:
    captured: dict = {}
    stop_event = asyncio.Event()

    def _fake_emit(cw, **kwargs) -> None:
        captured.update(kwargs)
        stop_event.set()  # one iteration, then the loop's wait returns

    monkeypatch.setattr(ops, "emit_trading_ops", _fake_emit)
    monkeypatch.setattr(
        CloudWatchClient, "from_settings", classmethod(lambda cls, namespace=None: object())
    )
    monkeypatch.setattr(kb4_settings, "CLOUDWATCH_OPS_METRICS_ENABLED", True, raising=False)

    # Seed risk state + two gating rejects to be drained.
    rc.set_int(K.DAILY_PNL_KEY, -777)
    rc.set_int("equity_cents", 9000)
    rc.set_int(K.PEAK_EQUITY_KEY, 10000)
    decision_pipeline.drain_gating_reject_count()  # reset
    decision_pipeline._reject("T", "no_forecast", "x")
    decision_pipeline._reject("T", "uncalibrated_market", "x")

    await asyncio.wait_for(
        trading_ops_loop(rc, stop_event=stop_event, interval_seconds=1), timeout=5
    )
    assert captured["daily_pnl_cents"] == -777
    assert captured["equity_drawdown_pct"] == pytest.approx(10.0)
    assert captured["gating_reject_count"] == 2
    # Drain semantics: the loop reset the counter.
    assert decision_pipeline.drain_gating_reject_count() == 0


async def test_trading_ops_loop_disabled_is_noop(monkeypatch, rc: RedisClient) -> None:
    called = {"emit": False}
    monkeypatch.setattr(
        ops, "emit_trading_ops", lambda *a, **k: called.__setitem__("emit", True)
    )
    monkeypatch.setattr(kb4_settings, "CLOUDWATCH_OPS_METRICS_ENABLED", False, raising=False)
    await asyncio.wait_for(
        trading_ops_loop(rc, stop_event=asyncio.Event(), interval_seconds=1), timeout=5
    )
    assert called["emit"] is False


async def test_ingestion_ops_loop_emits_freshness_and_fallbacks(monkeypatch) -> None:
    from kalshibot4.agents.ingestion import emos_predict

    captured: dict = {}
    stop_event = asyncio.Event()

    def _fake_emit(cw, **kwargs) -> None:
        captured.update(kwargs)
        stop_event.set()

    monkeypatch.setattr(ops, "emit_ingestion_ops", _fake_emit)
    monkeypatch.setattr(
        CloudWatchClient, "from_settings", classmethod(lambda cls, namespace=None: object())
    )
    monkeypatch.setattr(kb4_settings, "CLOUDWATCH_OPS_METRICS_ENABLED", True, raising=False)
    monkeypatch.setattr(kb4_settings, "CLOUDWATCH_OPS_FLUSH_SEC", 1, raising=False)

    emos_predict.drain_v1_fallback_count()  # reset
    emos_predict._bump_v1_fallback()
    emos_predict._bump_v1_fallback()
    emos_predict.mark_forecast_write()

    await asyncio.wait_for(ingestion_ops_loop(stop_event), timeout=5)
    assert captured["v1_fallback_count"] == 2
    assert captured["forecast_age_seconds"] >= 0.0
    assert emos_predict.drain_v1_fallback_count() == 0  # loop drained it
