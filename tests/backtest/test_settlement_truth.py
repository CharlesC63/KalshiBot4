"""Tests for ``resolve_settlement_truth`` and friends.

Covers:
- ``hf_asos`` forced path.
- ``iem_asos`` forced path.
- ``auto`` policy: HF-ASOS preferred when coverage \u2265 threshold.
- ``auto`` policy: IEM fallback when coverage below threshold.
- ``auto`` policy: IEM fallback when HF coverage is fine but no in-tolerance sample exists.
- Batch resolver produces correct counters.
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.simulate_pnl import (  # noqa: E402
    HF_ASOS_SAMPLES_PER_DAY,
    hf_asos_coverage,
    resolve_settlement_truth,
    resolve_truths_dataframe,
)


def _make_hf_obs(
    station: str,
    date: str,
    n: int,
    base_temp: float = 25.0,
    close_time_offset_min: int = 0,
) -> pd.DataFrame:
    """Build a dense 2-min HF-ASOS slice."""
    start = pd.Timestamp(f"{date}T00:00:00Z")
    ts = [start + pd.Timedelta(minutes=2 * i) for i in range(n)]
    return pd.DataFrame({
        "station": [station] * n,
        "timestamp_utc": pd.to_datetime(ts, utc=True),
        "air_temp_c": [base_temp + i * 0.01 for i in range(n)],
    })


def _make_iem_obs(station: str, date: str, obs: float, target: str = "max") -> pd.DataFrame:
    return pd.DataFrame({
        "station": [station],
        "date": [date],
        "target": [target],
        "obs": [obs],
    })


class TestCoverage:
    def test_full_day(self):
        hf = _make_hf_obs("KNYC", "2024-07-01", n=HF_ASOS_SAMPLES_PER_DAY)
        cov = hf_asos_coverage(hf, "KNYC", "2024-07-01")
        assert cov == pytest.approx(1.0, abs=1e-9)

    def test_half_day(self):
        hf = _make_hf_obs("KNYC", "2024-07-01", n=HF_ASOS_SAMPLES_PER_DAY // 2)
        cov = hf_asos_coverage(hf, "KNYC", "2024-07-01")
        assert cov == pytest.approx(0.5, abs=1e-9)

    def test_other_station_zero(self):
        hf = _make_hf_obs("KNYC", "2024-07-01", n=HF_ASOS_SAMPLES_PER_DAY)
        assert hf_asos_coverage(hf, "KMDW", "2024-07-01") == 0.0

    def test_empty_obs_zero(self):
        assert hf_asos_coverage(pd.DataFrame(), "KNYC", "2024-07-01") == 0.0


class TestForcedSources:
    def test_force_hf_asos(self):
        hf = _make_hf_obs("KNYC", "2024-07-01", n=HF_ASOS_SAMPLES_PER_DAY)
        # Close time at 12:00 UTC \u2192 sample at index 360.
        res = resolve_settlement_truth(
            source="hf_asos",
            station="KNYC",
            settlement_date="2024-07-01",
            close_time_utc="2024-07-01T12:00:00Z",
            hf_asos_obs=hf,
        )
        assert res.source == "hf_asos"
        # Nearest sample: 25.0 + 360*0.01 = 28.6.
        assert res.observation == pytest.approx(25.0 + 360 * 0.01, abs=1e-6)

    def test_force_iem_asos(self):
        iem = _make_iem_obs("KNYC", "2024-07-01", obs=91.3, target="max")
        res = resolve_settlement_truth(
            source="iem_asos",
            station="KNYC",
            settlement_date="2024-07-01",
            close_time_utc=None,
            target="max",
            iem_asos_obs=iem,
        )
        assert res.source == "iem_asos"
        assert res.observation == pytest.approx(91.3, abs=1e-9)

    def test_invalid_source_raises(self):
        with pytest.raises(ValueError):
            resolve_settlement_truth(
                source="nope",  # type: ignore[arg-type]
                station="KNYC",
                settlement_date="2024-07-01",
                close_time_utc=None,
            )


class TestAutoPolicy:
    def test_auto_prefers_hf_when_coverage_high(self):
        hf = _make_hf_obs("KNYC", "2024-07-01", n=HF_ASOS_SAMPLES_PER_DAY)
        iem = _make_iem_obs("KNYC", "2024-07-01", obs=91.3)
        res = resolve_settlement_truth(
            source="auto",
            station="KNYC",
            settlement_date="2024-07-01",
            close_time_utc="2024-07-01T12:00:00Z",
            target="max",
            hf_asos_obs=hf,
            iem_asos_obs=iem,
            coverage_threshold=0.5,
        )
        assert res.source == "hf_asos"
        assert res.coverage >= 0.5

    def test_auto_falls_back_to_iem_when_coverage_low(self):
        # Only 100 samples on the day \u2192 coverage \u2248 14%.
        hf = _make_hf_obs("KNYC", "2024-07-01", n=100)
        iem = _make_iem_obs("KNYC", "2024-07-01", obs=91.3)
        res = resolve_settlement_truth(
            source="auto",
            station="KNYC",
            settlement_date="2024-07-01",
            close_time_utc="2024-07-01T12:00:00Z",
            target="max",
            hf_asos_obs=hf,
            iem_asos_obs=iem,
            coverage_threshold=0.5,
        )
        assert res.source == "iem_asos"
        assert res.observation == pytest.approx(91.3, abs=1e-9)

    def test_auto_falls_back_when_no_in_tolerance_sample(self):
        # Full day of HF data but only before noon \u2014 close at 18:00 has no
        # nearby sample.
        hf = _make_hf_obs("KNYC", "2024-07-01", n=HF_ASOS_SAMPLES_PER_DAY // 2)
        iem = _make_iem_obs("KNYC", "2024-07-01", obs=91.3)
        res = resolve_settlement_truth(
            source="auto",
            station="KNYC",
            settlement_date="2024-07-01",
            close_time_utc="2024-07-01T18:00:00Z",
            target="max",
            hf_asos_obs=hf,
            iem_asos_obs=iem,
            coverage_threshold=0.5,
        )
        # Coverage is exactly 0.5 so threshold met, but the 18:00 close time
        # is far outside the morning HF window \u2192 fall back.
        assert res.source == "iem_asos"

    def test_auto_returns_none_when_both_unavailable(self):
        res = resolve_settlement_truth(
            source="auto",
            station="KNYC",
            settlement_date="2024-07-01",
            close_time_utc="2024-07-01T12:00:00Z",
            target="max",
            hf_asos_obs=pd.DataFrame(),
            iem_asos_obs=pd.DataFrame(),
        )
        assert res.source == "none"


class TestBatchResolver:
    def test_counters_match(self):
        hf_knyc = _make_hf_obs("KNYC", "2024-07-01", n=HF_ASOS_SAMPLES_PER_DAY)
        hf_kmdw = _make_hf_obs("KMDW", "2024-07-01", n=50)  # low coverage
        hf = pd.concat([hf_knyc, hf_kmdw], ignore_index=True)
        iem = pd.concat([
            _make_iem_obs("KNYC", "2024-07-01", obs=91.3),
            _make_iem_obs("KMDW", "2024-07-01", obs=88.5),
            _make_iem_obs("KBOS", "2024-07-01", obs=85.0),
        ], ignore_index=True)

        contracts = pd.DataFrame({
            "station": ["KNYC", "KMDW", "KBOS"],
            "settlement_date": ["2024-07-01"] * 3,
            "close_time_utc": ["2024-07-01T12:00:00Z"] * 3,
            "target": ["max"] * 3,
        })

        resolved, counters = resolve_truths_dataframe(
            contracts, source="auto", hf_asos_obs=hf, iem_asos_obs=iem,
            coverage_threshold=0.5,
        )
        assert counters["hf_asos"] == 1  # KNYC only
        assert counters["iem_asos"] == 2  # KMDW (low cov) + KBOS (no HF)
        assert counters["none"] == 0

        # Output columns added.
        for col in ("observation", "truth_source", "hf_coverage"):
            assert col in resolved.columns
        assert set(resolved["truth_source"]) == {"hf_asos", "iem_asos"}
