"""FIX-EMOS-5 / FIX-EMOS-6: per-station + per-band Kelly dampeners.

These dampeners shrink the fee-aware Kelly fraction whenever EMOS is
under-trained (``training_n < 30``) or the market is parked in a
known low-edge mid-price band. The combined multiplier is the product of
``station_mult * band_mult`` and is applied to ``kelly_fraction`` in
``decision_pipeline._decide_and_execute_inner`` directly after
``compute_fee_aware_kelly``.
"""

from __future__ import annotations

import pytest

from kalshibot4.agents.trading.decision_pipeline import _band_kelly_mult


def _station_mult(training_n: int) -> float:
    """Mirror of the inline FIX-EMOS-5 expression so tests can target it
    without invoking the full decision pipeline."""
    return max(0.05, min(1.0, training_n / 30.0))


# ---- FIX-EMOS-5 (station / training_n) ----


def test_station_mult_at_n8_is_about_027() -> None:
    assert _station_mult(8) == pytest.approx(8 / 30.0, abs=1e-9)
    assert _station_mult(8) == pytest.approx(0.2667, abs=1e-3)


def test_station_mult_at_n30_is_10() -> None:
    assert _station_mult(30) == pytest.approx(1.0)
    assert _station_mult(60) == pytest.approx(1.0)


def test_station_mult_floors_at_005_when_n0() -> None:
    assert _station_mult(0) == pytest.approx(0.05)
    assert _station_mult(-5) == pytest.approx(0.05)
    assert _station_mult(1) == pytest.approx(0.05)  # 1/30 ≈ 0.033 -> floored


# ---- FIX-EMOS-6 (band / mid_prob) ----


def test_band_mult_at_50pct_is_10() -> None:
    assert _band_kelly_mult(0.50) == 1.0
    assert _band_kelly_mult(0.40) == 1.0
    assert _band_kelly_mult(0.59) == 1.0


def test_band_mult_at_25pct_is_05_lottery() -> None:
    assert _band_kelly_mult(0.25) == 0.5
    assert _band_kelly_mult(0.15) == 0.5
    assert _band_kelly_mult(0.29) == 0.5


def test_band_mult_at_80pct_is_05_lottery() -> None:
    assert _band_kelly_mult(0.80) == 0.5
    assert _band_kelly_mult(0.70) == 0.5
    assert _band_kelly_mult(0.84) == 0.5


def test_band_mult_at_35pct_is_07() -> None:
    assert _band_kelly_mult(0.35) == 0.7
    assert _band_kelly_mult(0.30) == 0.7
    assert _band_kelly_mult(0.39) == 0.7


def test_band_mult_at_65pct_is_07() -> None:
    assert _band_kelly_mult(0.65) == 0.7
    assert _band_kelly_mult(0.60) == 0.7
    assert _band_kelly_mult(0.69) == 0.7


def test_band_mult_outside_bands_is_10() -> None:
    # Below the lottery floor and above the lottery ceiling: pass-through.
    assert _band_kelly_mult(0.05) == 1.0
    assert _band_kelly_mult(0.14) == 1.0
    assert _band_kelly_mult(0.85) == 1.0
    assert _band_kelly_mult(0.95) == 1.0


# ---- Combined ----


def test_combined_dampener_at_n8_50pct_is_027() -> None:
    """training_n=8 (station_mult≈0.267) x mid_prob=0.50 (band_mult=1.0)."""
    combined = _station_mult(8) * _band_kelly_mult(0.50)
    assert combined == pytest.approx(8 / 30.0, abs=1e-9)
    assert combined == pytest.approx(0.2667, abs=1e-3)


def test_kelly_post_dampener_floor_at_n0_50pct_is_0025x_kelly_pre() -> None:
    """Floor case: training_n=0 (floored to 0.05) x lottery mid_prob (0.5)
    = 0.025x Kelly. The brief calls this out as the practical worst-case
    dampener so the existing ``kelly_fraction <= 0`` guard remains
    correct (0.025 * positive Kelly is still > 0)."""
    kelly_pre = 0.10
    combined = _station_mult(0) * _band_kelly_mult(0.25)
    kelly_post = kelly_pre * combined
    assert combined == pytest.approx(0.025)
    assert kelly_post == pytest.approx(kelly_pre * 0.025)
    assert kelly_post > 0
