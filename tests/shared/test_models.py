"""Tests for cross-agent wire contracts in `shared.models`."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from kalshibot4.shared.models import (
    SCHEMA_VERSION,
    AlphaWeightRecord,
    CalibratedForecast,
    EMOSParams,
    EnsemblePercentiles,
    MetarObs,
    RiskStateSnapshot,
    TradeRecord,
    to_jsonable,
)


def test_every_wire_type_has_schema_version():
    for cls in (
        MetarObs,
        EnsemblePercentiles,
        EMOSParams,
        CalibratedForecast,
        AlphaWeightRecord,
        TradeRecord,
        RiskStateSnapshot,
    ):
        assert "schema_version" in cls.__dataclass_fields__, (
            f"{cls.__name__} missing schema_version"
        )


def test_calibrated_forecast_prob_math():
    params = EMOSParams(a=0, b=1, c=1, d=1, station="KNYC", target="max")
    f = CalibratedForecast(mu_cal=75.0, sigma_cal=5.0, params_used=params)

    # Symmetric around the mean
    assert f.prob_above(75.0) == pytest.approx(0.5, abs=1e-6)
    assert f.prob_below(75.0) == pytest.approx(0.5, abs=1e-6)
    # 2-sigma tails
    assert f.prob_above(85.0) == pytest.approx(0.02275, abs=1e-4)
    # prob_in_range must equal prob_above(low) - prob_above(high)
    assert f.prob_in_range(70.0, 80.0) == pytest.approx(0.6827, abs=1e-3)


def test_calibrated_forecast_degenerate_sigma():
    params = EMOSParams()
    f = CalibratedForecast(mu_cal=80.0, sigma_cal=0.0, params_used=params)
    assert f.prob_above(70.0) == 1.0
    assert f.prob_above(90.0) == 0.0


def test_to_jsonable_roundtrip_metar():
    obs = MetarObs(
        station="KNYC",
        obs_time_utc=datetime(2026, 4, 18, 14, 51, tzinfo=UTC),
        temp_f=68.5,
        dewpoint_f=45.1,
        raw_metar="METAR KNYC 181451Z ...",
    )
    payload = to_jsonable(obs)
    # JSON-roundtrip must succeed
    s = json.dumps(payload)
    parsed = json.loads(s)
    assert parsed["station"] == "KNYC"
    assert parsed["temp_f"] == 68.5
    assert parsed["obs_time_utc"].startswith("2026-04-18T14:51")
    assert parsed["schema_version"] == SCHEMA_VERSION


def test_trade_record_defaults_are_safe():
    r = TradeRecord(
        trade_id="t1",
        ticker="KXHIGHNY-26APR18-T85",
        station="KNYC",
        side="buy_no",
        action="open",
        price_cents=15,
        contracts=10,
        filled_at_utc="2026-04-18T13:00:00+00:00",
        conviction=72,
        edge_pct=0.05,
    )
    assert r.settlement_outcome == "pending"
    assert r.dry_run is True  # safe-by-default


def test_risk_snapshot_roundtrip():
    s = RiskStateSnapshot(
        snapshot_utc="2026-04-18T13:00:00+00:00",
        bankroll_cents=120_000,
        daily_pnl_cents=-500,
        weekly_pnl_cents=2_000,
        consecutive_losses=1,
        city_deployed_cents={"NYC": 8_000},
        city_date_brackets={"NYC:2026-04-19": 1},
    )
    payload = to_jsonable(s)
    parsed = json.loads(json.dumps(payload))
    assert parsed["bankroll_cents"] == 120_000
    assert parsed["city_deployed_cents"]["NYC"] == 8_000
