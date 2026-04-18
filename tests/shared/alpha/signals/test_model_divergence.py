"""Tests for `shared.alpha.signals.model_divergence`."""

from __future__ import annotations

from dataclasses import dataclass

from kalshibot4.shared.alpha.registry import SignalInputs
from kalshibot4.shared.alpha.signals.model_divergence import MAX_EDGE, compute


@dataclass
class _PDF:
    model_slices: dict
    mean: float = 75.0


@dataclass
class _CF:
    mean: float = 75.0
    std: float = 3.0


def test_returns_zero_when_pdf_missing() -> None:
    assert compute(SignalInputs()) == 0.0


def test_returns_zero_below_threshold() -> None:
    pdf = _PDF(model_slices={"gfs": [75.0] * 31, "ifs": [75.5] * 51})
    inputs = SignalInputs(grand_ensemble_pdf=pdf, calibrated_forecast=_CF())
    assert compute(inputs) == 0.0


def test_positive_edge_when_ecmwf_warmer() -> None:
    pdf = _PDF(model_slices={"gfs": [70.0] * 31, "ifs": [76.0] * 51})
    inputs = SignalInputs(grand_ensemble_pdf=pdf, calibrated_forecast=_CF())
    edge = compute(inputs)
    assert edge > 0
    assert edge <= MAX_EDGE


def test_negative_edge_when_ecmwf_cooler() -> None:
    pdf = _PDF(model_slices={"gfs": [76.0] * 31, "ifs": [70.0] * 51})
    inputs = SignalInputs(grand_ensemble_pdf=pdf, calibrated_forecast=_CF())
    assert compute(inputs) < 0


def test_handles_aifs_only_as_ecmwf() -> None:
    pdf = _PDF(model_slices={"gfs": [70.0] * 31, "aifs": [76.0] * 51})
    inputs = SignalInputs(grand_ensemble_pdf=pdf, calibrated_forecast=_CF())
    assert compute(inputs) > 0


def test_too_few_valid_members_returns_zero() -> None:
    pdf = _PDF(model_slices={"gfs": [70.0] * 2, "ifs": [76.0] * 51})
    inputs = SignalInputs(grand_ensemble_pdf=pdf, calibrated_forecast=_CF())
    assert compute(inputs) == 0.0
