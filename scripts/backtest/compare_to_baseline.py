"""Compare a fresh ``metrics.json`` against a stored baseline.

Used by the nightly regression workflow and humans to detect whether
any tracked verification metric drifted beyond a configured tolerance
since the last known-good run.

Metric semantics
----------------

* ``overall.crps`` — fractional increase tolerance (default 5 %).
  A rise above ``baseline * (1 + tol)`` fails.
* ``overall.brier`` — absolute increase tolerance (default 0.02).
  A rise above ``baseline + tol`` fails. The scalar "brier" is taken
  from either a top-level ``brier`` float or the mean of a
  ``brier_scores`` dict (keyed by threshold string such as ``"80F"``).
* ``by_station_target.<key>.crps`` — same fractional rule as
  ``overall.crps`` if the baseline specifies a value for that key.

Behaviour
---------

* Exits 0 when every tracked metric is within tolerance.
* Exits 1 with a human-readable stderr summary when any metric drifts.
* ``--update`` overwrites the baseline file with the fresh numbers,
  preserving a git-friendly layout (``indent=2``, sorted keys, trailing
  newline). Intended for manual baseline refreshes; the CI workflow
  never passes this flag.

Usage
-----
::

    python scripts/backtest/compare_to_baseline.py \\
        --metrics <path/to/metrics.json> \\
        --baseline <path/to/baseline.json> \\
        --tolerance-crps 0.05 \\
        --tolerance-brier 0.02
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Metric extraction helpers
# ---------------------------------------------------------------------------


def _extract_scalar_brier(section: dict[str, Any]) -> float | None:
    """Pull a single Brier scalar from a metrics section.

    Prefers a top-level ``brier`` float (useful for baseline files that
    explicitly choose a representative Brier); otherwise falls back to
    the unweighted mean of ``brier_scores`` values.
    """
    if "brier" in section and isinstance(section["brier"], (int, float)):
        return float(section["brier"])
    scores = section.get("brier_scores")
    if isinstance(scores, dict) and scores:
        vals = [float(v) for v in scores.values() if isinstance(v, (int, float))]
        if vals:
            return sum(vals) / len(vals)
    return None


def _extract_crps(section: dict[str, Any]) -> float | None:
    v = section.get("crps")
    if isinstance(v, (int, float)):
        return float(v)
    return None


# ---------------------------------------------------------------------------
# Comparison core
# ---------------------------------------------------------------------------


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def compare_metrics(
    metrics: dict[str, Any],
    baseline: dict[str, Any],
    tolerance_crps: float,
    tolerance_brier: float,
) -> tuple[list[str], list[str]]:
    """Return (failures, passes) lists of one-line strings."""
    failures: list[str] = []
    passes: list[str] = []

    overall_m = metrics.get("overall", {})
    overall_b = baseline.get("overall", {})

    # Overall CRPS (fractional tolerance).
    crps_m = _extract_crps(overall_m)
    crps_b = _extract_crps(overall_b)
    if crps_b is not None and crps_m is not None:
        allowed = crps_b * (1.0 + tolerance_crps)
        pct = (crps_m - crps_b) / crps_b * 100.0 if crps_b != 0 else float("inf")
        label = f"overall.crps {_fmt(crps_m)} vs baseline {_fmt(crps_b)} ({pct:+.1f}%)"
        if crps_m > allowed:
            failures.append(
                f"FAIL: {label} exceeds tolerance {tolerance_crps * 100:.1f}%"
            )
        else:
            passes.append(f"OK:   {label} within {tolerance_crps * 100:.1f}%")

    # Overall Brier (absolute tolerance).
    brier_m = _extract_scalar_brier(overall_m)
    brier_b = _extract_scalar_brier(overall_b)
    if brier_b is not None and brier_m is not None:
        delta = brier_m - brier_b
        label = (
            f"overall.brier {_fmt(brier_m)} vs baseline {_fmt(brier_b)} "
            f"(delta {delta:+.4f})"
        )
        if delta > tolerance_brier:
            failures.append(
                f"FAIL: {label} exceeds tolerance {tolerance_brier:+.4f}"
            )
        else:
            passes.append(f"OK:   {label} within {tolerance_brier:+.4f}")

    # Per-(station, target) CRPS if the baseline specifies them.
    by_b = baseline.get("by_station_target", {}) or {}
    by_m = metrics.get("by_station_target", {}) or {}
    for key, b_section in sorted(by_b.items()):
        if not isinstance(b_section, dict):
            continue
        cb = _extract_crps(b_section)
        if cb is None:
            continue
        m_section = by_m.get(key)
        if not isinstance(m_section, dict):
            failures.append(
                f"FAIL: by_station_target.{key} missing from fresh metrics"
            )
            continue
        cm = _extract_crps(m_section)
        if cm is None:
            failures.append(
                f"FAIL: by_station_target.{key}.crps missing from fresh metrics"
            )
            continue
        allowed = cb * (1.0 + tolerance_crps)
        pct = (cm - cb) / cb * 100.0 if cb != 0 else float("inf")
        label = (
            f"by_station_target.{key}.crps {_fmt(cm)} vs baseline "
            f"{_fmt(cb)} ({pct:+.1f}%)"
        )
        if cm > allowed:
            failures.append(
                f"FAIL: {label} exceeds tolerance {tolerance_crps * 100:.1f}%"
            )
        else:
            passes.append(f"OK:   {label} within {tolerance_crps * 100:.1f}%")

    return failures, passes


# ---------------------------------------------------------------------------
# Baseline update (manual only)
# ---------------------------------------------------------------------------


def update_baseline(
    baseline_path: Path,
    metrics: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    """Overwrite baseline's metric sections with fresh values, preserving
    other fields (``baseline_id``, ``created_utc``, ``tolerances`` etc.).

    Returns the new baseline dict that was written.
    """
    new_baseline = dict(baseline)

    overall_m = metrics.get("overall", {}) or {}
    new_overall: dict[str, Any] = {}
    if (crps := _extract_crps(overall_m)) is not None:
        new_overall["crps"] = crps
    if (brier := _extract_scalar_brier(overall_m)) is not None:
        new_overall["brier"] = brier
    for k in ("sharpness", "bias", "mae", "pit_chi2_stat", "pit_chi2_pvalue"):
        v = overall_m.get(k)
        if isinstance(v, (int, float)):
            new_overall[k] = float(v)
    if new_overall:
        new_baseline["overall"] = new_overall

    by_m = metrics.get("by_station_target", {}) or {}
    new_by: dict[str, Any] = {}
    for key, section in by_m.items():
        if not isinstance(section, dict):
            continue
        entry: dict[str, Any] = {}
        if (c := _extract_crps(section)) is not None:
            entry["crps"] = c
        if (b := _extract_scalar_brier(section)) is not None:
            entry["brier"] = b
        if entry:
            new_by[key] = entry
    if new_by:
        new_baseline["by_station_target"] = new_by

    baseline_path.write_text(
        json.dumps(new_baseline, indent=2, sort_keys=True) + "\n"
    )
    return new_baseline


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        print(f"ERROR: {label} file not found: {path}", file=sys.stderr)
        sys.exit(2)
    try:
        with path.open() as f:
            data: dict[str, Any] = json.load(f)
            return data
    except json.JSONDecodeError as exc:
        print(f"ERROR: {label} file is not valid JSON: {path}: {exc}", file=sys.stderr)
        sys.exit(2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare backtest metrics.json against a stored baseline."
    )
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--tolerance-crps", type=float, default=0.05)
    parser.add_argument("--tolerance-brier", type=float, default=0.02)
    parser.add_argument(
        "--update",
        action="store_true",
        help="Overwrite the baseline file with the fresh metrics. "
        "For manual refresh only; never used in CI.",
    )
    args = parser.parse_args(argv)

    metrics = _load_json(args.metrics, "metrics")
    baseline = _load_json(args.baseline, "baseline")

    if args.update:
        update_baseline(args.baseline, metrics, baseline)
        print(f"Updated baseline at {args.baseline}")
        return 0

    failures, passes = compare_metrics(
        metrics=metrics,
        baseline=baseline,
        tolerance_crps=args.tolerance_crps,
        tolerance_brier=args.tolerance_brier,
    )

    for line in passes:
        print(line)

    if failures:
        print("", file=sys.stderr)
        for line in failures:
            print(line, file=sys.stderr)
        print(
            f"\nFAIL: {len(failures)} metric(s) exceeded tolerance "
            f"(passed: {len(passes)})",
            file=sys.stderr,
        )
        return 1

    total = len(passes)
    print(f"OK: {total} metric(s) within tolerance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
