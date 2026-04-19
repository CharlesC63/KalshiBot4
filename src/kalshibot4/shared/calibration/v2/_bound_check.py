"""Shared helper: warn when a bounded L-BFGS-B fit clips to its bounds.

A coefficient within ``threshold`` (default 1%) of either end of its
``(lo, hi)`` range after optimisation is a red flag: it usually means the
bounds are misspecified for the data (e.g. swapped argument order, wrong
unit, or a pathological training sample). Rather than silently returning
a saturated fit, we emit a ``loguru`` WARNING so miscalibration is
visible in logs and can be investigated.

Used by Stage 1 (:mod:`seasonal`) and Stage 5
(:mod:`distributions`) EMOS fits. See issue #9.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from loguru import logger

_DEFAULT_THRESHOLD: float = 0.01


def warn_on_bound_clip(
    values: Iterable[float],
    bounds: Sequence[tuple[float | None, float | None]],
    names: Sequence[str],
    *,
    station: str = "",
    target: str = "",
    module: str = "",
    threshold: float = _DEFAULT_THRESHOLD,
) -> list[dict[str, object]]:
    """Emit a WARNING for every coefficient clipped to its bound.

    A coefficient ``x`` with finite bounds ``(lo, hi)`` is considered
    clipped when its normalised distance to either bound,
    ``(x - lo) / (hi - lo)`` or ``(hi - x) / (hi - lo)``, is strictly
    less than ``threshold``.

    Args:
        values: Fitted coefficient values, in the same order as ``bounds``
            and ``names``.
        bounds: Sequence of ``(lo, hi)`` pairs. ``None`` on either side is
            treated as unbounded on that side and skipped.
        names: Human-readable coefficient names, same length as ``bounds``.
        station: ICAO identifier for log context.
        target: Forecast target (e.g. "max", "min") for log context.
        module: Calling module name (e.g. "seasonal", "skewed_logistic")
            for log context.
        threshold: Fraction of ``hi - lo`` inside which a value is flagged.
            Default 0.01 (1%). Must be in (0, 0.5].

    Returns:
        A list of clip records (dicts) — one per offending coefficient.
        Useful for tests and for structured downstream logging.
    """
    if not (0.0 < threshold <= 0.5):
        raise ValueError(
            f"warn_on_bound_clip: threshold must be in (0, 0.5]; got {threshold}"
        )

    vals = list(values)
    clips: list[dict[str, object]] = []

    for name, val, bnd in zip(names, vals, bounds, strict=False):
        lo, hi = bnd
        if lo is None or hi is None:
            continue
        width = float(hi) - float(lo)
        if width <= 0.0:
            continue

        lo_dist = (float(val) - float(lo)) / width
        hi_dist = (float(hi) - float(val)) / width

        if lo_dist < threshold:
            clips.append({
                "coefficient": name,
                "value": float(val),
                "bound": float(lo),
                "side": "lower",
                "distance_fraction": float(lo_dist),
            })
            logger.warning(
                "bound-clip [{}] {}/{} coef={} value={:.6g} at lower bound={:.6g} "
                "(distance {:.2%} of range {:.6g})",
                module, station, target, name, float(val), float(lo),
                float(lo_dist), width,
            )
        elif hi_dist < threshold:
            clips.append({
                "coefficient": name,
                "value": float(val),
                "bound": float(hi),
                "side": "upper",
                "distance_fraction": float(hi_dist),
            })
            logger.warning(
                "bound-clip [{}] {}/{} coef={} value={:.6g} at upper bound={:.6g} "
                "(distance {:.2%} of range {:.6g})",
                module, station, target, name, float(val), float(hi),
                float(hi_dist), width,
            )

    return clips
