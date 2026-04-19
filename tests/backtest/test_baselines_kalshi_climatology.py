"""Tests for ``baselines.climatology_from_kalshi`` (Task D add-on)."""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_kalshi_historical import (  # noqa: E402
    OUTPUT_COLUMNS,
    rows_to_dataframe,
    write_partitioned,
)
from scripts.backtest.baselines import climatology_from_kalshi  # noqa: E402


def _row(strike: float, resolution: str, station: str = "KNYC") -> dict:
    return {
        "ticker": f"KXHIGHNY-T{int(strike)}",
        "event_ticker": "KXHIGHNY-E",
        "series_ticker": "KXHIGHNY",
        "station": station,
        "target": "high",
        "strike": strike,
        "strike_type": "above",
        "strike_upper": float("nan"),
        "open_time": pd.Timestamp("2024-07-01", tz="UTC"),
        "close_time": pd.Timestamp("2024-07-01T04:59", tz="UTC"),
        "settle_time": pd.Timestamp("2024-07-01T12:00", tz="UTC"),
        "resolution": resolution,
        "volume": 10,
        "open_interest_peak": 5,
        "yes_settlement_price": 100.0 if resolution == "yes" else 0.0,
    }


def test_climatology_groups_by_strike_and_computes_yes_rate(tmp_path):
    rows = [
        _row(80.0, "yes"),
        _row(80.0, "no"),
        _row(80.0, "yes"),
        _row(82.0, "no"),
        _row(82.0, "no"),
    ]
    df = rows_to_dataframe(rows)
    # Ensure OUTPUT_COLUMNS order preserved after rows_to_dataframe
    assert list(df.columns) == OUTPUT_COLUMNS
    write_partitioned(df, tmp_path)

    result = climatology_from_kalshi(tmp_path, "KNYC", target="high")
    result_by_strike = {r.strike: r for r in result.itertuples()}
    assert result_by_strike[80.0].n == 3
    # 2/3 YES
    assert round(result_by_strike[80.0].yes_rate, 3) == round(2 / 3, 3)
    assert result_by_strike[82.0].n == 2
    assert result_by_strike[82.0].yes_rate == 0.0


def test_climatology_returns_empty_for_missing_station(tmp_path):
    result = climatology_from_kalshi(tmp_path, "KXYZ", target="high")
    assert list(result.columns) == ["strike", "strike_type", "n", "yes_rate"]
    assert len(result) == 0
