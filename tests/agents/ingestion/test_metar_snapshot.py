"""Tests for Agent 1's METAR snapshot loop (post PR A — NWS batch fetch)."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import numpy as np
import pytest

from kalshibot4.agents.ingestion import metar_snapshot
from kalshibot4.shared.models import MetarObs


def _make_obs(station: str, hour: int) -> MetarObs:
    return MetarObs(
        station=station,
        obs_time_utc=datetime(2026, 4, 18, hour, 0, tzinfo=UTC),
        temp_f=60.0,
        dewpoint_f=np.nan,
        raw_metar=f"METAR {station} ...",
    )


@pytest.mark.asyncio
async def test_snapshot_writes_per_station_via_batch(monkeypatch):
    stations = ["KNYC", "KMDW", "KLAX"]
    batch = {
        "KNYC": [_make_obs("KNYC", 12), _make_obs("KNYC", 11)],
        "KMDW": [_make_obs("KMDW", 12)],
        "KLAX": [],  # no obs — should not be written
    }

    calls: list[tuple[str, int]] = []

    def fake_batch(icaos, hours_back=6):
        assert sorted(icaos) == sorted(stations)
        assert hours_back == 6
        return batch

    monkeypatch.setattr(metar_snapshot, "fetch_recent_metars_batch", fake_batch)

    rc = MagicMock()

    def record(station, obs):
        calls.append((station, len(obs)))

    rc.set_metar_history.side_effect = record

    counts = await metar_snapshot.snapshot_all_stations(rc, stations, hours_back=6)

    assert counts == {"KNYC": 2, "KMDW": 1, "KLAX": 0}
    # KLAX had no obs → no Redis write for it.
    written = dict(calls)
    assert written == {"KNYC": 2, "KMDW": 1}
    assert rc.set_metar_history.call_count == 2


@pytest.mark.asyncio
async def test_snapshot_swallows_batch_errors(monkeypatch):
    stations = ["KNYC"]

    def boom(icaos, hours_back=6):
        raise RuntimeError("NWS down")

    monkeypatch.setattr(metar_snapshot, "fetch_recent_metars_batch", boom)

    rc = MagicMock()
    counts = await metar_snapshot.snapshot_all_stations(rc, stations, hours_back=6)
    assert counts == {"KNYC": 0}
    rc.set_metar_history.assert_not_called()
