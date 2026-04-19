"""Tests for ``compute_short_lead_crps`` and the per-stage summary helper.

Uses synthetic predictions and observations with exact closed-form CRPS
for a Gaussian forecast.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.compute_metrics import (  # noqa: E402
    compute_short_lead_crps,
    short_lead_stage_summary,
)
from scripts.backtest.metrics import crps_gaussian_batch  # noqa: E402


def _make_predictions(
    station: str,
    forecast_times: list[str],
    leads: list[int],
    mus: list[float],
    sigmas: list[float],
    stage: str = "stage1",
) -> pd.DataFrame:
    return pd.DataFrame({
        "station": [station] * len(forecast_times),
        "forecast_time_utc": pd.to_datetime(forecast_times, utc=True),
        "lead_hours": leads,
        "mu": mus,
        "sigma": sigmas,
        "stage": [stage] * len(forecast_times),
    })


def _make_obs(station: str, timestamps: list[str], temps: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "station": [station] * len(timestamps),
        "timestamp_utc": pd.to_datetime(timestamps, utc=True),
        "air_temp_c": temps,
    })


class TestComputeShortLeadCRPS:
    def test_exact_crps_match_for_within_tolerance(self):
        # One forecast at 12:00 UTC, lead = 1h \u2192 valid at 13:00 UTC.
        preds = _make_predictions(
            station="KNYC",
            forecast_times=["2024-07-01T12:00:00Z"],
            leads=[1],
            mus=[25.0],
            sigmas=[1.0],
        )
        # Observation at 13:00:30 UTC (within \u00b12min tolerance).
        obs = _make_obs("KNYC", ["2024-07-01T13:00:30Z"], [26.0])
        out = compute_short_lead_crps(preds, obs, lead_hours=3)
        assert len(out) == 1
        row = out.iloc[0]
        assert row["station"] == "KNYC"
        assert row["n"] == 1
        expected = float(crps_gaussian_batch(np.array([25.0]), np.array([1.0]), np.array([26.0]))[0])
        assert row["crps"] == pytest.approx(expected, rel=1e-6)

    def test_drops_predictions_beyond_lead_cutoff(self):
        preds = _make_predictions(
            station="KNYC",
            forecast_times=["2024-07-01T12:00:00Z", "2024-07-01T12:00:00Z"],
            leads=[1, 24],  # second is beyond 3h cutoff
            mus=[25.0, 30.0],
            sigmas=[1.0, 2.0],
        )
        obs = _make_obs(
            "KNYC",
            ["2024-07-01T13:00:00Z", "2024-07-02T12:00:00Z"],
            [26.0, 30.0],
        )
        out = compute_short_lead_crps(preds, obs, lead_hours=3)
        # Only the lead=1 forecast is included \u2192 n=1.
        assert len(out) == 1
        assert out.iloc[0]["n"] == 1

    def test_tolerance_drops_far_samples(self):
        preds = _make_predictions(
            station="KNYC",
            forecast_times=["2024-07-01T12:00:00Z"],
            leads=[1],
            mus=[25.0],
            sigmas=[1.0],
        )
        # Observation 10 minutes later \u2014 outside \u00b12min tolerance.
        obs = _make_obs("KNYC", ["2024-07-01T13:10:00Z"], [26.0])
        out = compute_short_lead_crps(preds, obs, lead_hours=3)
        # No samples pair up \u2192 empty result.
        assert out.empty

    def test_multiple_stations_and_stages(self):
        preds_a = _make_predictions(
            station="KNYC",
            forecast_times=[
                "2024-07-01T12:00:00Z",
                "2024-07-01T13:00:00Z",
            ],
            leads=[1, 1],
            mus=[25.0, 25.0],
            sigmas=[1.0, 1.0],
            stage="stage1",
        )
        preds_b = _make_predictions(
            station="KMDW",
            forecast_times=["2024-07-01T12:00:00Z"],
            leads=[2],
            mus=[22.0],
            sigmas=[0.5],
            stage="stage2",
        )
        obs = pd.concat([
            _make_obs(
                "KNYC",
                ["2024-07-01T13:00:00Z", "2024-07-01T14:00:00Z"],
                [26.0, 25.5],
            ),
            _make_obs("KMDW", ["2024-07-01T14:00:00Z"], [22.5]),
        ], ignore_index=True)
        out = compute_short_lead_crps(preds_a.copy().pipe(lambda df: pd.concat([df, preds_b], ignore_index=True)), obs, lead_hours=3)
        # Two groups: (KNYC, stage1) with n=2; (KMDW, stage2) with n=1.
        groups = {(r["station"], r["stage"]): r["n"] for _, r in out.iterrows()}
        assert groups[("KNYC", "stage1")] == 2
        assert groups[("KMDW", "stage2")] == 1

    def test_empty_inputs_return_empty(self):
        empty_preds = pd.DataFrame(
            columns=["station", "forecast_time_utc", "lead_hours", "mu", "sigma", "stage"]
        )
        obs = _make_obs("KNYC", ["2024-07-01T13:00:00Z"], [26.0])
        out = compute_short_lead_crps(empty_preds, obs, lead_hours=3)
        assert out.empty

    def test_brier_columns_present(self):
        preds = _make_predictions(
            station="KNYC",
            forecast_times=["2024-07-01T12:00:00Z"],
            leads=[1],
            mus=[25.0],
            sigmas=[1.0],
        )
        obs = _make_obs("KNYC", ["2024-07-01T13:00:00Z"], [26.0])
        out = compute_short_lead_crps(preds, obs, lead_hours=3, brier_thresholds=(20.0, 30.0))
        assert "brier_20" in out.columns
        assert "brier_30" in out.columns
        # Brier scores are in [0, 1].
        assert 0.0 <= out.iloc[0]["brier_20"] <= 1.0
        assert 0.0 <= out.iloc[0]["brier_30"] <= 1.0


class TestStageSummary:
    def test_weighted_mean_crps(self):
        df = pd.DataFrame({
            "station": ["KNYC", "KMDW"],
            "stage": ["stage1", "stage1"],
            "n": [2, 3],
            "crps": [0.2, 0.4],
            "brier_20": [0.1, 0.2],
        })
        summary = short_lead_stage_summary(df)
        assert len(summary) == 1
        row = summary.iloc[0]
        assert row["stage"] == "stage1"
        assert row["n_stations"] == 2
        assert row["n"] == 5
        # Weighted CRPS = (0.2*2 + 0.4*3) / 5 = 0.32
        assert row["crps"] == pytest.approx(0.32, abs=1e-9)
        # Weighted Brier_20 = (0.1*2 + 0.2*3) / 5 = 0.16
        assert row["brier_20"] == pytest.approx(0.16, abs=1e-9)

    def test_empty_input(self):
        summary = short_lead_stage_summary(pd.DataFrame())
        assert summary.empty
