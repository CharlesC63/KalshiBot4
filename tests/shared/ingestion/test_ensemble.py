"""Unit tests for `kalshibot4.shared.ingestion.ensemble` — pure pandas/numpy
helpers only. `fetch_ensemble()` hits the Open-Meteo network and belongs in
integration tests."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from kalshibot4.shared.ingestion.ensemble import (
    EnsembleData,
    GrandEnsemblePDF,
    _build_daily_extremes,
    _celsius_to_fahrenheit,
    compute_grand_ensemble_pdf,
)


def test_celsius_to_fahrenheit_scalar():
    assert _celsius_to_fahrenheit(0.0) == pytest.approx(32.0)
    assert _celsius_to_fahrenheit(100.0) == pytest.approx(212.0)
    assert _celsius_to_fahrenheit(-40.0) == pytest.approx(-40.0)


def test_celsius_to_fahrenheit_array():
    arr = np.array([0.0, 100.0, -40.0])
    out = _celsius_to_fahrenheit(arr)
    assert np.allclose(out, [32.0, 212.0, -40.0])


def _hourly_frame(model: str, n_members: int, start: datetime) -> pd.DataFrame:
    """Build a toy hourly frame (24h by n_members) for one model."""
    times = [start + timedelta(hours=h) for h in range(24)]
    rows = []
    for m in range(n_members):
        for i, t in enumerate(times):
            # Sin-ish daily cycle in Celsius so max != min.
            temp_c = 20.0 + 5.0 * np.sin(i / 24.0 * 2 * np.pi) + 0.1 * m
            rows.append({"valid_time": t, "model": model, "member": m, "temp_2m_c": temp_c})
    return pd.DataFrame(rows)


def test_build_daily_extremes_shapes_and_unit():
    # Two models, two members each, one UTC day.
    start = datetime(2026, 4, 18, 0, 0)
    raw = pd.concat(
        [
            _hourly_frame("gfs", 2, start),
            _hourly_frame("ifs", 2, start),
        ],
        ignore_index=True,
    )
    max_df, min_df = _build_daily_extremes(raw)
    # MultiIndex: (valid_date, model); columns = member
    assert {"valid_date", "model"} <= set(max_df.index.names)
    # Both models present for the day
    assert "gfs" in max_df.index.get_level_values("model").unique()
    assert "ifs" in max_df.index.get_level_values("model").unique()
    # °F conversion: sin peak at +5°C → 25°C → 77°F
    assert max_df.max().max() > 70.0
    # min is a trough near 15°C → 59°F
    assert min_df.min().min() < 65.0
    # Max >= Min elementwise
    assert (max_df.to_numpy() >= min_df.to_numpy()).all()


def test_build_daily_extremes_empty():
    empty = pd.DataFrame(columns=["valid_time", "model", "member", "temp_2m_c"])
    max_df, min_df = _build_daily_extremes(empty)
    assert max_df.empty and min_df.empty


def _straddle_frame(model: str, n_members: int) -> pd.DataFrame:
    """24 hourly rows on UTC day 2026-04-18 with temp rising monotonically with
    the UTC hour. For KLAX (LST = UTC-8h, DST-ignored) these 24 UTC-hours span
    TWO local days, so local-day extremes must differ from the UTC-day result."""
    from datetime import UTC

    base = datetime(2026, 4, 18, 0, 0, tzinfo=UTC)
    rows = []
    for m in range(n_members):
        for h in range(24):
            rows.append(
                {
                    "valid_time": base + timedelta(hours=h),
                    "model": model,
                    "member": m,
                    "temp_2m_c": float(h),  # rises 0 → 23 °C across the UTC day
                }
            )
    return pd.DataFrame(rows)


def test_build_daily_extremes_local_day_differs_from_utc_for_western_station():
    """Worked KLAX example: UTC bins all 24 hours into one day; LST splits them
    across 04-17 (UTC 00-07) and 04-18 (UTC 08-23), changing both extremes."""
    raw = _straddle_frame("gfs", 2)

    max_utc, min_utc = _build_daily_extremes(raw)  # flag-off → legacy UTC day
    max_loc, min_loc = _build_daily_extremes(raw, "KLAX", use_local_day=True)

    utc_dates = sorted(set(max_utc.index.get_level_values("valid_date")))
    loc_dates = sorted(set(max_loc.index.get_level_values("valid_date")))
    assert utc_dates == [date(2026, 4, 18)]
    assert loc_dates == [date(2026, 4, 17), date(2026, 4, 18)]

    # UTC-day max is hour 23 (23 °C → 73.4 °F). Local 04-17 only sees UTC hours
    # 00-07, so its max (hour 7 = 7 °C → 44.6 °F) is strictly cooler.
    utc_max_f = max_utc.loc[(date(2026, 4, 18), "gfs")].max()
    loc_0417_max_f = max_loc.loc[(date(2026, 4, 17), "gfs")].max()
    assert utc_max_f == pytest.approx(73.4)
    assert loc_0417_max_f == pytest.approx(44.6)
    assert loc_0417_max_f < utc_max_f

    # UTC-day min is hour 0 (0 °C → 32 °F), which belongs to local 04-17, so
    # local 04-18's min (hour 8 = 8 °C → 46.4 °F) is strictly warmer.
    utc_min_f = min_utc.loc[(date(2026, 4, 18), "gfs")].min()
    loc_0418_min_f = min_loc.loc[(date(2026, 4, 18), "gfs")].min()
    assert utc_min_f == pytest.approx(32.0)
    assert loc_0418_min_f == pytest.approx(46.4)
    assert loc_0418_min_f > utc_min_f


def test_build_daily_extremes_local_day_requires_station():
    raw = _straddle_frame("gfs", 1)
    with pytest.raises(ValueError):
        _build_daily_extremes(raw, use_local_day=True)  # station_icao omitted


def test_compute_grand_ensemble_pdf_concatenates_in_canonical_order():
    # Build max_temps with GFS=2 members, IFS=3 members, AIFS=1 member for one date.
    target_date = date(2026, 4, 18)
    index = pd.MultiIndex.from_tuples(
        [(target_date, "gfs"), (target_date, "ifs"), (target_date, "aifs")],
        names=["valid_date", "model"],
    )
    # Pad with NaNs to a common width of 3 members; dropna inside handles ragged.
    max_temps = pd.DataFrame(
        [
            [70.0, 71.0, np.nan],  # gfs → 2 members
            [72.0, 73.0, 74.0],  # ifs → 3 members
            [75.0, np.nan, np.nan],  # aifs → 1 member
        ],
        index=index,
        columns=[0, 1, 2],
    )
    # min not used by this test; give it an empty frame
    ed = EnsembleData(
        raw_df=pd.DataFrame(),
        max_temps=max_temps,
        min_temps=pd.DataFrame(),
        hrrr_hourly=pd.DataFrame(),
        nbm_max=pd.Series(dtype=float),
        nbm_min=pd.Series(dtype=float),
        station_icao="KNYC",
    )
    pdf = compute_grand_ensemble_pdf(ed, valid_date=target_date, target="max")
    assert isinstance(pdf, GrandEnsemblePDF)
    # Canonical order gfs → ifs → aifs; 2 + 3 + 1 = 6 members
    assert list(pdf.member_values) == [70.0, 71.0, 72.0, 73.0, 74.0, 75.0]
    assert set(pdf.model_slices.keys()) == {"gfs", "ifs", "aifs"}
    assert pdf.mean == pytest.approx(72.5)
    # Empirical probability functions
    assert pdf.prob_above(70.0) == pytest.approx(5.0 / 6.0)
    assert pdf.prob_below(70.0) == pytest.approx(0.0)
    # Percentiles are sorted
    assert pdf.p10 <= pdf.p25 <= pdf.p50 <= pdf.p75 <= pdf.p90


def test_compute_grand_ensemble_pdf_missing_date_returns_nan_safe_pdf():
    target_date = date(2026, 4, 18)
    other_date = date(2026, 4, 19)
    index = pd.MultiIndex.from_tuples([(other_date, "gfs")], names=["valid_date", "model"])
    max_temps = pd.DataFrame([[70.0]], index=index, columns=[0])
    ed = EnsembleData(
        raw_df=pd.DataFrame(),
        max_temps=max_temps,
        min_temps=pd.DataFrame(),
        hrrr_hourly=pd.DataFrame(),
        nbm_max=pd.Series(dtype=float),
        nbm_min=pd.Series(dtype=float),
    )
    pdf = compute_grand_ensemble_pdf(ed, valid_date=target_date, target="max")
    # No data for this date → single-NaN member array, probability fallbacks to 0.5
    assert pdf.prob_above(100.0) == 0.5
    assert pdf.prob_below(-100.0) == 0.5
