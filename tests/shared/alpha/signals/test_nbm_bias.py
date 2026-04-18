"""Tests for `shared.alpha.signals.nbm_bias`."""

from __future__ import annotations

from dataclasses import dataclass

from kalshibot4.shared.alpha.registry import SignalInputs
from kalshibot4.shared.alpha.signals.nbm_bias import MAX_EDGE, compute


@dataclass
class _PDF:
    model_slices: dict
    mean: float = 75.0


@dataclass
class _CF:
    mean: float = 75.0
    std: float = 3.0


def test_missing_pdf_returns_zero() -> None:
    assert compute(SignalInputs()) == 0.0


def test_gfs_warmer_than_nbm_yields_positive_edge() -> None:
    pdf = _PDF(model_slices={"gfs": [78.0] * 31}, mean=75.0)
    inputs = SignalInputs(grand_ensemble_pdf=pdf, calibrated_forecast=_CF())
    edge = compute(inputs)
    assert edge > 0
    assert edge <= MAX_EDGE


def test_gfs_cooler_yields_negative_edge() -> None:
    pdf = _PDF(model_slices={"gfs": [72.0] * 31}, mean=75.0)
    inputs = SignalInputs(grand_ensemble_pdf=pdf, calibrated_forecast=_CF())
    assert compute(inputs) < 0


def test_below_threshold_returns_zero() -> None:
    pdf = _PDF(model_slices={"gfs": [75.5] * 31}, mean=75.0)
    inputs = SignalInputs(grand_ensemble_pdf=pdf, calibrated_forecast=_CF())
    assert compute(inputs) == 0.0
