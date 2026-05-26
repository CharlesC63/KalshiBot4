"""Integration tests for `shared.redis.client` using fakeredis.

Tests target the typed round-trips (set then get) + schema validation +
TTL plumbing. No live Redis required.
"""

from __future__ import annotations

from datetime import UTC, datetime

import fakeredis
import pytest

from kalshibot4.shared.config import settings
from kalshibot4.shared.models import (
    AlphaWeightRecord,
    CalibratedForecast,
    EMOSParams,
    EMOSParamsV2,
    MetarObs,
    TradeRecord,
)
from kalshibot4.shared.redis import keys as K
from kalshibot4.shared.redis.client import RedisClient, _dumps


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


def _forecast(mu: float = 85.0, sigma: float = 2.0) -> CalibratedForecast:
    return CalibratedForecast(
        mu_cal=mu,
        sigma_cal=sigma,
        params_used=EMOSParams(station="KNYC", target="max"),
        valid_date="2026-04-18",
        station="KNYC",
        grand_ensemble_mean=84.5,
        grand_ensemble_std=2.1,
    )


def _metar(ts: datetime, temp_f: float = 70.0) -> MetarObs:
    return MetarObs(
        station="KNYC",
        obs_time_utc=ts,
        temp_f=temp_f,
        dewpoint_f=55.0,
        raw_metar="KNYC 181234Z ...",
    )


def test_calibrated_forecast_roundtrip(rc: RedisClient) -> None:
    fc = _forecast()
    rc.set_calibrated_forecast(fc, target="max")
    out = rc.get_calibrated_forecast("KNYC", "max", "2026-04-18")
    assert out is not None
    assert out.mu_cal == 85.0
    assert out.sigma_cal == 2.0
    assert out.station == "KNYC"
    assert out.valid_date == "2026-04-18"


def test_calibrated_forecast_missing_returns_none(rc: RedisClient) -> None:
    assert rc.get_calibrated_forecast("KNYC", "max", "2026-04-18") is None


def test_calibrated_forecast_ttl_set(rc: RedisClient) -> None:
    rc.set_calibrated_forecast(_forecast(), target="max")
    ttl = rc.conn.ttl(K.ensemble("KNYC", "max", "2026-04-18"))
    assert 0 < ttl <= settings.REDIS_TTL_ENSEMBLE


# ---- Date-keyed schema regression tests (incident 2026-05-26) ----
#
# These three tests pin the invariants that the
# ``fix/ensemble-date-keyed-schema`` patch is meant to enforce. See
# ``dev1_audit.md`` section 7 (Tests 1-3) for the rationale.


def test_calibrated_forecast_two_dates_coexist(rc: RedisClient) -> None:
    """Two forecasts for the same (station, target) on different days must
    both be retrievable independently — they cannot overwrite one another.
    Pre-fix, both writes collapsed onto a single ``ensemble:KNYC:max`` key
    and the second clobbered the first.
    """
    fc_d1 = CalibratedForecast(
        mu_cal=50.0,
        sigma_cal=2.0,
        params_used=EMOSParams(station="KNYC", target="max"),
        valid_date="2026-05-26",
        station="KNYC",
        grand_ensemble_mean=50.0,
        grand_ensemble_std=2.0,
    )
    fc_d2 = CalibratedForecast(
        mu_cal=90.0,
        sigma_cal=3.0,
        params_used=EMOSParams(station="KNYC", target="max"),
        valid_date="2026-05-27",
        station="KNYC",
        grand_ensemble_mean=90.0,
        grand_ensemble_std=3.0,
    )
    rc.set_calibrated_forecast(fc_d1, target="max")
    rc.set_calibrated_forecast(fc_d2, target="max")

    out_d1 = rc.get_calibrated_forecast("KNYC", "max", "2026-05-26")
    out_d2 = rc.get_calibrated_forecast("KNYC", "max", "2026-05-27")
    assert out_d1 is not None and out_d1.mu_cal == 50.0
    assert out_d2 is not None and out_d2.mu_cal == 90.0
    # And the underlying keys must actually be different.
    assert K.ensemble("KNYC", "max", "2026-05-26") != K.ensemble(
        "KNYC", "max", "2026-05-27"
    )


def test_set_calibrated_forecast_rejects_missing_valid_date(
    rc: RedisClient,
) -> None:
    """Writer-side guard: a ``CalibratedForecast`` with an empty
    ``valid_date`` must raise rather than silently produce a malformed key.
    """
    bad = CalibratedForecast(
        mu_cal=85.0,
        sigma_cal=2.0,
        params_used=EMOSParams(station="KNYC", target="max"),
        valid_date="",  # the bug surface
        station="KNYC",
        grand_ensemble_mean=85.0,
        grand_ensemble_std=2.0,
    )
    with pytest.raises(ValueError, match="valid_date is empty"):
        rc.set_calibrated_forecast(bad, target="max")


def test_get_calibrated_forecast_wrong_date_returns_none(
    rc: RedisClient,
) -> None:
    """No silent cross-day fallback: a read against the wrong date must miss,
    even if a forecast exists for the same (station, target) on another day.
    """
    rc.set_calibrated_forecast(_forecast(), target="max")  # valid_date 2026-04-18
    assert rc.get_calibrated_forecast("KNYC", "max", "2026-06-01") is None
    # Sanity check: the right day still resolves.
    assert rc.get_calibrated_forecast("KNYC", "max", "2026-04-18") is not None


def test_metar_history_roundtrip(rc: RedisClient) -> None:
    obs_list = [
        _metar(datetime(2026, 4, 18, 12, tzinfo=UTC), 70.0),
        _metar(datetime(2026, 4, 18, 13, tzinfo=UTC), 71.0),
    ]
    rc.set_metar_history("KNYC", obs_list)
    out = rc.get_metar("KNYC")
    assert len(out) == 2
    assert out[0].temp_f == 70.0
    assert out[1].temp_f == 71.0
    assert out[0].obs_time_utc.year == 2026


def test_metar_missing_returns_empty(rc: RedisClient) -> None:
    assert rc.get_metar("KNYC") == []


def test_emos_params_roundtrip(rc: RedisClient) -> None:
    params = EMOSParams(
        a=0.1,
        b=1.05,
        c=0.5,
        d=1.2,
        station="KNYC",
        target="max",
        training_n=30,
    )
    rc.set_emos_params(params)
    out = rc.get_emos_params("KNYC", "max")
    assert out is not None
    assert out.b == 1.05
    assert out.training_n == 30


def test_emos_params_v2_roundtrip(rc: RedisClient) -> None:
    """v2 params with seasonal coefficients round-trip through Redis."""
    params = EMOSParamsV2(
        coefficients={
            "intercept": 0.2,
            "mu_slope": 1.02,
            "sin_doy": 0.1,
            "cos_doy": -0.05,
            "sin_doy2": 0.01,
            "cos_doy2": -0.01,
            "var_intercept": 0.4,
            "var_slope": 1.1,
            "var_sin_doy": 0.02,
            "var_cos_doy": -0.02,
        },
        station="KNYC",
        target="max",
        training_n=365,
    )
    rc.set_emos_params_v2(params)
    out = rc.get_emos_params_v2("KNYC", "max")
    assert out is not None
    assert out.coefficients["mu_slope"] == pytest.approx(1.02)
    assert out.coefficients["sin_doy"] == pytest.approx(0.1)
    assert out.training_n == 365
    # v1 key family is independent — v2 write must not populate v1 slot.
    assert rc.get_emos_params("KNYC", "max") is None


def test_emos_params_v2_missing_returns_none(rc: RedisClient) -> None:
    assert rc.get_emos_params_v2("KNYC", "max") is None


def test_emos_params_v2_schema_mismatch_skips(rc: RedisClient) -> None:
    rc.conn.set(
        K.emos_params_v2("KNYC", "max"),
        '{"coefficients":{"intercept":0,"mu_slope":1},"station":"KNYC",'
        '"target":"max","schema_version":"0"}',
    )
    assert rc.get_emos_params_v2("KNYC", "max") is None


def test_alpha_weight_roundtrip(rc: RedisClient) -> None:
    rec = AlphaWeightRecord(
        signal_id="gumbel_tail_no",
        weight=0.35,
        ic=0.12,
        is_active=True,
    )
    rc.set_alpha_weight(rec)
    out = rc.get_alpha_weight("gumbel_tail_no")
    assert out is not None
    assert out.weight == 0.35
    assert out.ic == 0.12


def test_get_all_alpha_weights(rc: RedisClient) -> None:
    rc.set_alpha_weight(AlphaWeightRecord(signal_id="a", weight=0.1))
    rc.set_alpha_weight(AlphaWeightRecord(signal_id="b", weight=0.2))
    rc.set_alpha_weight(AlphaWeightRecord(signal_id="c", weight=0.3))
    out = rc.get_all_alpha_weights()
    assert set(out.keys()) == {"a", "b", "c"}
    assert out["b"].weight == 0.2


def test_trades_log_append_and_read(rc: RedisClient) -> None:
    t1 = TradeRecord(
        trade_id="t1",
        ticker="KXHIGHNY-T85",
        station="KNYC",
        side="buy_yes",
        action="open",
        price_cents=45,
        contracts=5,
        filled_at_utc="2026-04-18T12:00:00+00:00",
        conviction=72,
        edge_pct=0.05,
    )
    t2 = TradeRecord(
        trade_id="t2",
        ticker="KXHIGHNY-T85",
        station="KNYC",
        side="sell_yes",
        action="close",
        price_cents=55,
        contracts=5,
        filled_at_utc="2026-04-18T15:00:00+00:00",
        conviction=72,
        edge_pct=0.05,
        realized_pnl_cents=50,
        settlement_outcome="win",
    )
    rc.append_trade(t1, ts=100.0)
    rc.append_trade(t2, ts=200.0)
    out = rc.read_trades_log()
    assert len(out) == 2
    # reverse-chronological (highest score first)
    assert out[0].trade_id == "t2"
    assert out[1].trade_id == "t1"


def test_trades_log_ring_buffer(rc: RedisClient) -> None:
    for i in range(120):
        rec = TradeRecord(
            trade_id=f"t{i}",
            ticker="T",
            station="KNYC",
            side="buy_yes",
            action="open",
            price_cents=50,
            contracts=1,
            filled_at_utc="2026-04-18T12:00:00+00:00",
            conviction=70,
            edge_pct=0.04,
        )
        rc.append_trade(rec, ts=float(i), cap=100)
    assert rc.conn.zcard(K.TRADES_LOG_KEY) == 100
    out = rc.read_trades_log(limit=100)
    # newest 100 retained: t119 down to t20
    assert out[0].trade_id == "t119"
    assert out[-1].trade_id == "t20"


def test_int_roundtrip(rc: RedisClient) -> None:
    rc.set_int(K.BANKROLL_KEY, 10_000)
    assert rc.get_int(K.BANKROLL_KEY) == 10_000
    assert rc.incr_int(K.BANKROLL_KEY, -500) == 9_500


def test_int_missing_default(rc: RedisClient) -> None:
    assert rc.get_int("nope", default=42) == 42


def test_city_brackets(rc: RedisClient) -> None:
    assert rc.incr_city_bracket("NY", "2026-04-18") == 1
    assert rc.incr_city_bracket("NY", "2026-04-18") == 2
    assert rc.get_city_bracket("NY", "2026-04-18") == 2
    ttl = rc.conn.ttl(K.city_date_brackets("NY", "2026-04-18"))
    assert ttl > 0


def test_cooldowns(rc: RedisClient) -> None:
    rc.set_order_cooldown("T", seconds=60)
    assert rc.is_order_cooldown("T")
    assert not rc.is_order_cooldown("OTHER")
    rc.set_exit_cooldown("T", seconds=60)
    assert rc.is_exit_cooldown("T")


def test_active_tickers(rc: RedisClient) -> None:
    assert rc.get_active_tickers() == set()
    rc.add_active_tickers(["A", "B", "C"])
    assert rc.get_active_tickers() == {"A", "B", "C"}
    rc.remove_active_ticker("B")
    assert rc.get_active_tickers() == {"A", "C"}
    rc.replace_active_tickers(["X", "Y"])
    assert rc.get_active_tickers() == {"X", "Y"}


def test_schema_version_mismatch_skips(rc: RedisClient) -> None:
    # Manually plant a v0 payload — client should refuse it.
    rc.conn.set(
        K.ensemble("KNYC", "max", "2026-04-18"),
        '{"mu_cal":85,"sigma_cal":2,"schema_version":"0"}',
    )
    assert rc.get_calibrated_forecast("KNYC", "max", "2026-04-18") is None


def test_dumps_helper_carries_schema_version() -> None:
    payload = _dumps(_forecast())
    assert '"schema_version":"1"' in payload
