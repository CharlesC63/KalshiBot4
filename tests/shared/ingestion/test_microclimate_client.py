"""Tests for OpenMeteoMicroclimateClient (Phase F)."""

from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from kalshibot4.shared.ingestion.microclimate_client import (
    MicroclimateRecord,
    OpenMeteoMicroclimateClient,
    STATION_COORDS,
    _aggregate_daily,
    _circular_mean_deg,
)


class FakeRedis:
    """In-memory Redis stub supporting get_str / set_str."""

    def __init__(self):
        self.store: dict[str, str] = {}

    def get_str(self, key: str) -> str:
        return self.store.get(key, "")

    def set_str(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value


def _fake_payload(local_date: str = "2026-05-05") -> dict[str, Any]:
    """Minimal Open-Meteo payload covering KNYC's required variables."""
    times = []
    for d_offset in (-1, 0, 1):
        from datetime import datetime, timedelta
        base = datetime.strptime(local_date, "%Y-%m-%d") + timedelta(days=d_offset)
        for h in range(24):
            ts = (base.replace(hour=h)).strftime("%Y-%m-%dT%H:%M")
            times.append(ts)
    n = len(times)
    return {
        "utc_offset_seconds": -14400,  # EDT
        "hourly": {
            "time": times,
            "cloud_cover": [50.0] * n,
            "wind_speed_10m": [3.0] * n,
            "shortwave_radiation": [200.0] * n,
            "wind_direction_850hPa": [180.0] * n,
        },
    }


def test_circular_mean_basic():
    # 0 and 360 are the same heading; circular mean lives in [0, 360).
    val = _circular_mean_deg([0.0, 360.0, 0.0])
    assert val == pytest.approx(0.0, abs=1e-3) or val == pytest.approx(360.0, abs=1e-3)
    # Mean of 350 and 10 should wrap around to ~0.
    wrap = _circular_mean_deg([350.0, 10.0])
    assert wrap == pytest.approx(0.0, abs=1.0) or wrap == pytest.approx(360.0, abs=1.0)
    val2 = _circular_mean_deg([10.0, 20.0])
    assert 10 <= val2 <= 20


def test_aggregate_daily_policies():
    assert _aggregate_daily("temperature_2m", [1.0, 2.0, 3.0]) == pytest.approx(2.0)
    assert _aggregate_daily("precipitation", [0.5, 1.5, 2.0]) == pytest.approx(4.0)
    assert _aggregate_daily("cape", [10.0, 50.0, 30.0]) == pytest.approx(50.0)
    wd = _aggregate_daily("wind_direction_10m", [350.0, 10.0])
    assert wd == pytest.approx(0.0, abs=2.0) or wd == pytest.approx(360.0, abs=2.0)


def test_record_to_feature_data_shape():
    rec = MicroclimateRecord(
        station="KNYC",
        date="2026-05-05",
        fetched_at=time.time(),
        daily={"cloud_cover": 50.0, "wind_speed_10m": 3.0},
        hourly_utc_slice={"cloud_cover_h19": 60.0},
    )
    fd = rec.to_feature_data()
    assert set(fd.keys()) == {"cloud_cover", "wind_speed_10m", "cloud_cover_h19"}
    for v in fd.values():
        assert isinstance(v, np.ndarray)
        assert v.shape == (1,)
        assert v.dtype == np.float64


def test_unknown_station_returns_none():
    client = OpenMeteoMicroclimateClient(redis_client=None)
    assert client.get_feature_data("KNOTREAL", "2026-05-05") is None


def test_cache_hit_skips_network():
    rc = FakeRedis()
    rec = MicroclimateRecord(
        station="KNYC",
        date="2026-05-05",
        fetched_at=time.time(),
        daily={
            "cloud_cover": 50.0,
            "wind_speed_10m": 3.0,
            "shortwave_radiation": 200.0,
            "wind_direction_850hpa": 180.0,
        },
        hourly_utc_slice={},
    )
    client = OpenMeteoMicroclimateClient(redis_client=rc)
    client._store_cached(rec)

    # Patch network so a hit would explode if called.
    with patch.object(
        client._session, "get",
        side_effect=AssertionError("network should not be called"),
    ):
        fd = client.get_feature_data("KNYC", "2026-05-05")
    assert fd is not None
    assert "cloud_cover" in fd
    assert fd["cloud_cover"][0] == pytest.approx(50.0)


def test_stale_cache_triggers_refetch():
    rc = FakeRedis()
    # Stale: fetched 7 hours ago; default TTL is 6h.
    stale_rec = MicroclimateRecord(
        station="KNYC",
        date="2026-05-05",
        fetched_at=time.time() - 7 * 3600,
        daily={
            "cloud_cover": 50.0,
            "wind_speed_10m": 3.0,
            "shortwave_radiation": 200.0,
            "wind_direction_850hpa": 180.0,
        },
        hourly_utc_slice={},
    )
    client = OpenMeteoMicroclimateClient(redis_client=rc)
    client._store_cached(stale_rec)

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = _fake_payload("2026-05-05")
    with patch.object(client._session, "get", return_value=fake_resp) as mock_get:
        fd = client.get_feature_data("KNYC", "2026-05-05")
    assert mock_get.called
    assert fd is not None


def test_fetch_returns_feature_data():
    rc = FakeRedis()
    client = OpenMeteoMicroclimateClient(redis_client=rc)
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = _fake_payload("2026-05-05")
    with patch.object(client._session, "get", return_value=fake_resp):
        fd = client.get_feature_data("KNYC", "2026-05-05")
    assert fd is not None
    # All KNYC raw inputs should be present.
    for k in ("cloud_cover", "wind_speed_10m", "shortwave_radiation",
              "wind_direction_850hpa"):
        assert k in fd
        assert fd[k].shape == (1,)


def test_network_failure_returns_none():
    client = OpenMeteoMicroclimateClient(redis_client=FakeRedis())
    fake_resp = MagicMock()
    fake_resp.status_code = 503
    fake_resp.text = "service unavailable"
    with patch.object(client._session, "get", return_value=fake_resp):
        fd = client.get_feature_data("KNYC", "2026-05-05")
    assert fd is None


def test_station_coords_match_overlap_cities():
    """Coords should cover all 5 Stage 2 stations."""
    expected = {"KMDW", "KDEN", "KLAX", "KMIA", "KNYC"}
    assert expected.issubset(STATION_COORDS.keys())
