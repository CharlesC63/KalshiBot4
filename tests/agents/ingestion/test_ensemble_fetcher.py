"""Unit tests for `agents.ingestion.ensemble_fetcher`.

We stub out `fetch_ensemble` (the network-hitting bit) and feed the rest of
the module synthetic `EnsembleData`, then verify:

  * a valid-PDF day yields exactly one `EnsemblePercentiles` row per target,
  * NaN / empty PDFs are dropped,
  * a raising fetcher is tolerated (logged + skipped),
  * the concurrent orchestrator merges per-station results.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from kalshibot4.agents.ingestion import ensemble_fetcher
from kalshibot4.shared.ingestion.ensemble import EnsembleData


def _synthetic_ensemble(icao: str = "KNYC") -> EnsembleData:
    """Build a 2-day, 3-model EnsembleData with realistic shapes."""
    d1 = date(2026, 4, 18)
    d2 = date(2026, 4, 19)
    models = {"gfs": 3, "ifs": 4, "aifs": 2}  # small member counts for speed

    # Pivoted [valid_date, model] index with one column per member.
    max_rows = []
    min_rows = []
    for d in (d1, d2):
        for model, n_members in models.items():
            max_vals = {
                i: 70.0 + i + (0.5 if d == d2 else 0.0) for i in range(n_members)
            }
            min_vals = {
                i: 50.0 + i + (0.5 if d == d2 else 0.0) for i in range(n_members)
            }
            max_rows.append({"valid_date": d, "model": model, **max_vals})
            min_rows.append({"valid_date": d, "model": model, **min_vals})

    max_temps = pd.DataFrame(max_rows).set_index(["valid_date", "model"])
    min_temps = pd.DataFrame(min_rows).set_index(["valid_date", "model"])
    return EnsembleData(
        raw_df=pd.DataFrame(columns=["valid_time", "model", "member", "temp_2m_c"]),
        max_temps=max_temps,
        min_temps=min_temps,
        hrrr_hourly=pd.DataFrame(),
        nbm_max=pd.Series(dtype=float),
        nbm_min=pd.Series(dtype=float),
        station_icao=icao,
        fetch_time=datetime.now(UTC),
    )


def test_fetch_one_station_sync_assembles_pdfs() -> None:
    ed = _synthetic_ensemble("KNYC")
    with patch.object(ensemble_fetcher, "fetch_ensemble", return_value=ed):
        out = ensemble_fetcher._fetch_one_station_sync("KNYC")
    # 2 days x 2 targets = 4 entries.
    assert len(out) == 4
    keys = sorted((k.target, k.valid_date) for k in out)
    assert keys == [
        ("max", "2026-04-18"),
        ("max", "2026-04-19"),
        ("min", "2026-04-18"),
        ("min", "2026-04-19"),
    ]
    for key, p in out.items():
        assert p.station == "KNYC"
        assert p.target == key.target
        assert p.n_members == 9  # 3 + 4 + 2 across all models for that (date, target)
        # All gfs values {70, 71, 72} → mean 71. All ifs {70-73} → 71.5.
        assert p.gfs_mean is not None
        assert p.ecmwf_mean is not None


def test_fetch_one_station_sync_missing_coords() -> None:
    out = ensemble_fetcher._fetch_one_station_sync("KXXX_NOT_IN_YAML")
    assert out == {}


def test_fetch_one_station_sync_tolerates_fetch_exception() -> None:
    def _boom(*args: object, **kwargs: object) -> EnsembleData:
        raise RuntimeError("open-meteo is down")

    with patch.object(ensemble_fetcher, "fetch_ensemble", side_effect=_boom):
        out = ensemble_fetcher._fetch_one_station_sync("KNYC")
    assert out == {}


def test_fetch_one_station_sync_drops_empty_pdfs() -> None:
    """An EnsembleData with all-empty frames yields an all-NaN PDF — we drop it."""
    empty_ed = EnsembleData(
        raw_df=pd.DataFrame(columns=["valid_time", "model", "member", "temp_2m_c"]),
        max_temps=pd.DataFrame(),
        min_temps=pd.DataFrame(),
        hrrr_hourly=pd.DataFrame(),
        nbm_max=pd.Series(dtype=float),
        nbm_min=pd.Series(dtype=float),
        station_icao="KNYC",
        fetch_time=datetime.now(UTC),
    )
    with patch.object(ensemble_fetcher, "fetch_ensemble", return_value=empty_ed):
        out = ensemble_fetcher._fetch_one_station_sync("KNYC")
    assert out == {}


def test_pdf_to_percentiles_captures_model_means() -> None:
    """Verify the gfs/ecmwf_mean projection uses the right model slices."""
    from kalshibot4.shared.ingestion.ensemble import GrandEnsemblePDF

    pdf = GrandEnsemblePDF(
        member_values=np.array([70.0, 71.0, 72.0, 80.0, 81.0]),
        mean=74.8,
        std=5.0,
        p10=70.0,
        p25=71.0,
        p50=72.0,
        p75=80.0,
        p90=81.0,
        prob_above=lambda t: 0.0,
        prob_below=lambda t: 0.0,
        model_slices={
            "gfs": np.array([70.0, 71.0, 72.0]),
            "ifs": np.array([80.0, 81.0]),
        },
    )
    percentiles = ensemble_fetcher._pdf_to_percentiles(
        station="KNYC",
        target="max",
        valid_date=date(2026, 4, 18),
        pdf=pdf,
    )
    assert percentiles.gfs_mean == pytest.approx(71.0)
    assert percentiles.ecmwf_mean == pytest.approx(80.5)
    assert percentiles.n_members == 5
    assert percentiles.valid_date == "2026-04-18"


@pytest.mark.asyncio
async def test_fetch_all_stations_merges_and_tolerates_failures() -> None:
    """Stub per-station fetches; verify concurrent orchestration merges dicts."""
    from kalshibot4.shared.models import EnsemblePercentiles

    def _make_percentile(station: str) -> EnsemblePercentiles:
        return EnsemblePercentiles(
            station=station,
            target="max",
            valid_date="2026-04-18",
            p10=70.0,
            p25=71.0,
            p50=72.0,
            p75=73.0,
            p90=74.0,
            mean=72.0,
            std=1.0,
            n_members=9,
            gfs_mean=71.0,
            ecmwf_mean=72.5,
        )

    def _stub(station: str) -> dict[ensemble_fetcher.EnsembleKey, EnsemblePercentiles]:
        if station == "KMDW":
            return {}  # simulate per-station failure
        key = ensemble_fetcher.EnsembleKey(station, "max", "2026-04-18")
        return {key: _make_percentile(station)}

    with patch.object(ensemble_fetcher, "_fetch_one_station_sync", side_effect=_stub):
        result = await ensemble_fetcher.fetch_all_stations(
            stations=["KNYC", "KMDW", "KBOS"],
            max_concurrency=3,
        )
    stations_in_result = {k.station for k in result}
    assert stations_in_result == {"KNYC", "KBOS"}
