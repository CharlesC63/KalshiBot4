"""Tests for the bound-clip warning helper (issue #9).

Verifies that ``warn_on_bound_clip`` emits loguru WARNINGs exactly when
a fitted coefficient lies within ``threshold`` of either bound, and
leaves interior fits silent.
"""

from __future__ import annotations

import logging

import pytest
from _pytest.logging import LogCaptureFixture
from loguru import logger

from kalshibot4.shared.calibration.v2._bound_check import warn_on_bound_clip


@pytest.fixture
def loguru_caplog(caplog: LogCaptureFixture) -> LogCaptureFixture:
    """Route loguru sinks into pytest's caplog so records are capturable."""
    handler_id = logger.add(
        caplog.handler,
        level=0,
        format="{message}",
        filter=lambda record: True,
    )
    caplog.set_level(logging.WARNING)
    yield caplog
    logger.remove(handler_id)


def test_no_warning_when_fit_interior(loguru_caplog: LogCaptureFixture) -> None:
    """Coefficients well inside their bounds produce no WARNING record."""
    names = ["intercept", "mu_slope", "var_intercept"]
    bounds = [(-30.0, 30.0), (0.1, 2.0), (0.01, 200.0)]
    values = [0.5, 1.0, 50.0]  # all comfortably interior

    clips = warn_on_bound_clip(
        values=values,
        bounds=bounds,
        names=names,
        station="KDEN",
        target="max",
        module="seasonal",
    )

    assert clips == []
    warning_records = [
        r for r in loguru_caplog.records if r.levelno >= logging.WARNING
    ]
    assert warning_records == []


def test_warns_when_coefficient_at_upper_bound(
    loguru_caplog: LogCaptureFixture,
) -> None:
    """σ clipped to σ_max triggers a WARNING with correct metadata."""
    names = ["intercept", "mu_slope", "var_intercept"]
    bounds = [(-30.0, 30.0), (0.1, 2.0), (0.01, 200.0)]
    # var_intercept saturated at its upper bound (200.0).
    values = [0.0, 1.0, 199.95]

    clips = warn_on_bound_clip(
        values=values,
        bounds=bounds,
        names=names,
        station="KDEN",
        target="max",
        module="seasonal",
    )

    assert len(clips) == 1
    clip = clips[0]
    assert clip["coefficient"] == "var_intercept"
    assert clip["side"] == "upper"
    assert clip["bound"] == pytest.approx(200.0)
    assert clip["value"] == pytest.approx(199.95)
    # (200 - 199.95) / (200 - 0.01) ≈ 2.5e-4, well under 1%.
    assert 0.0 <= float(clip["distance_fraction"]) < 0.01  # type: ignore[arg-type]

    warning_records = [
        r for r in loguru_caplog.records if r.levelno >= logging.WARNING
    ]
    assert len(warning_records) == 1
    msg = warning_records[0].getMessage()
    # Log line must carry station, target, module, coefficient, and bound.
    assert "KDEN" in msg
    assert "max" in msg
    assert "seasonal" in msg
    assert "var_intercept" in msg
    assert "upper" in msg


def test_warns_when_coefficient_at_lower_bound(
    loguru_caplog: LogCaptureFixture,
) -> None:
    """A value clipped to the lower bound is flagged on the lower side."""
    names = ["mu_slope"]
    bounds = [(0.1, 2.0)]
    values = [0.10005]  # essentially at the lower bound

    clips = warn_on_bound_clip(
        values=values,
        bounds=bounds,
        names=names,
        station="KLAX",
        target="min",
        module="seasonal",
    )

    assert len(clips) == 1
    assert clips[0]["side"] == "lower"
    assert clips[0]["coefficient"] == "mu_slope"

    warning_records = [
        r for r in loguru_caplog.records if r.levelno >= logging.WARNING
    ]
    assert len(warning_records) == 1


def test_warning_threshold_configurable(
    loguru_caplog: LogCaptureFixture,
) -> None:
    """Default 1% vs a wider 10% threshold behave differently."""
    names = ["var_intercept"]
    bounds = [(0.0, 100.0)]
    # 5% away from upper bound: silent at 1%, loud at 10%.
    values = [95.0]

    # Default threshold (1%) → no warning.
    clips_default = warn_on_bound_clip(
        values=values,
        bounds=bounds,
        names=names,
        station="KDEN",
        target="max",
        module="seasonal",
    )
    assert clips_default == []

    # Loose threshold (10%) → warning.
    clips_loose = warn_on_bound_clip(
        values=values,
        bounds=bounds,
        names=names,
        station="KDEN",
        target="max",
        module="seasonal",
        threshold=0.10,
    )
    assert len(clips_loose) == 1
    assert clips_loose[0]["coefficient"] == "var_intercept"
    assert clips_loose[0]["side"] == "upper"


def test_none_bounds_are_skipped(loguru_caplog: LogCaptureFixture) -> None:
    """Unbounded coefficients (``None`` on either side) produce no warnings."""
    names = ["a", "b"]
    bounds = [(None, 10.0), (-5.0, None)]
    values = [9.99, -4.99]  # would clip if bounds were finite

    clips = warn_on_bound_clip(
        values=values,
        bounds=bounds,
        names=names,
        station="KMDW",
        target="max",
        module="seasonal",
    )

    assert clips == []
    warning_records = [
        r for r in loguru_caplog.records if r.levelno >= logging.WARNING
    ]
    assert warning_records == []


def test_invalid_threshold_raises() -> None:
    """Threshold outside (0, 0.5] is rejected eagerly."""
    with pytest.raises(ValueError):
        warn_on_bound_clip(
            values=[0.0],
            bounds=[(-1.0, 1.0)],
            names=["x"],
            threshold=0.0,
        )
    with pytest.raises(ValueError):
        warn_on_bound_clip(
            values=[0.0],
            bounds=[(-1.0, 1.0)],
            names=["x"],
            threshold=0.6,
        )
