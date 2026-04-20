"""Tests for ``resolve_settlement_truth`` and friends.

Covers:
- ``iem_asos`` forced path returns the matching daily obs.
- ``auto`` is an alias for ``iem_asos`` (HF-ASOS has been removed).
- Unknown source values raise ``ValueError``.
- Missing IEM obs yields ``source == "none"``.
- Batch resolver produces correct counters and output columns.
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.simulate_pnl import (  # noqa: E402
    resolve_settlement_truth,
    resolve_truths_dataframe,
)


def _make_iem_obs(station: str, date: str, obs: float, target: str = "max") -> pd.DataFrame:
    return pd.DataFrame({
        "station": [station],
        "date": [date],
        "target": [target],
        "obs": [obs],
    })


class TestForcedSources:
    def test_force_iem_asos(self):
        iem = _make_iem_obs("KNYC", "2024-07-01", obs=91.3, target="max")
        res = resolve_settlement_truth(
            source="iem_asos",
            station="KNYC",
            settlement_date="2024-07-01",
            target="max",
            iem_asos_obs=iem,
        )
        assert res.source == "iem_asos"
        assert res.observation == pytest.approx(91.3, abs=1e-9)

    def test_auto_uses_iem(self):
        iem = _make_iem_obs("KNYC", "2024-07-01", obs=91.3, target="max")
        res = resolve_settlement_truth(
            source="auto",
            station="KNYC",
            settlement_date="2024-07-01",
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
            )

    def test_missing_iem_yields_none(self):
        res = resolve_settlement_truth(
            source="auto",
            station="KNYC",
            settlement_date="2024-07-01",
            target="max",
            iem_asos_obs=pd.DataFrame(),
        )
        assert res.source == "none"


class TestBatchResolver:
    def test_counters_match(self):
        iem = pd.concat([
            _make_iem_obs("KNYC", "2024-07-01", obs=91.3),
            _make_iem_obs("KMDW", "2024-07-01", obs=88.5),
            # KBOS intentionally missing from IEM obs.
        ], ignore_index=True)

        contracts = pd.DataFrame({
            "station": ["KNYC", "KMDW", "KBOS"],
            "settlement_date": ["2024-07-01"] * 3,
            "target": ["max"] * 3,
        })

        resolved, counters = resolve_truths_dataframe(
            contracts, source="auto", iem_asos_obs=iem,
        )
        assert counters["iem_asos"] == 2  # KNYC + KMDW
        assert counters["none"] == 1      # KBOS has no IEM obs

        # Output columns added.
        for col in ("observation", "truth_source"):
            assert col in resolved.columns
        assert set(resolved["truth_source"]) == {"iem_asos", "none"}
