"""Phase E.5 — synthetic backtest of the isotonic tail correction.

Stand-alone offline harness that:

1. Synthesises three regimes (well-calibrated, mild under-dispersion,
   heavy fat tail) with a known ground-truth ``k`` per regime.
2. Fits :class:`IsotonicTailModel` on each.
3. Reports the recovered isotonic mapping at a grid of ``|z|`` values
   alongside the classical scalar ``σ_obs``, so reviewers can see by
   inspection whether the ML fit dominates the classical scalar in the
   tail.

Output is markdown written to ``/home/user/workspace/kb4_isotonic_tail_backtest.md``.
This file is the artifact attached to PR-E5 — there is no real-data
training run because trade-history fitting belongs to the populator job
which only runs on the ingestion EC2.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from loguru import logger
from scipy.stats import norm
from scipy.stats import t as student_t

from kalshibot4.shared.calibration.isotonic_tail import (
    apply_isotonic_correction,
    fit_isotonic_tail,
)

DEFAULT_OUTPUT = Path("/home/user/workspace/kb4_isotonic_tail_backtest.md")
GRID_Z = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
SAMPLES = 5_000


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    sampler: str  # "normal" | "scaled_normal" | "student_t"
    scale: float = 1.0
    df: int = 5


SCENARIOS = (
    Scenario(
        name="calibrated",
        description="z_obs ~ N(0,1) — forecast is perfectly calibrated.",
        sampler="normal",
    ),
    Scenario(
        name="mild_under_dispersion",
        description="z_obs ~ N(0, 1.4) — EMOS sigma 40% too narrow.",
        sampler="scaled_normal",
        scale=1.4,
    ),
    Scenario(
        name="fat_tail_t5",
        description="z_obs ~ Student-t(df=5) — symmetric fat tails (matches FIX-EMOS-7 H3).",
        sampler="student_t",
        df=5,
    ),
)


def _draw(scenario: Scenario, rng: np.random.Generator, n: int) -> np.ndarray:
    if scenario.sampler == "normal":
        return rng.standard_normal(n)
    if scenario.sampler == "scaled_normal":
        return scenario.scale * rng.standard_normal(n)
    if scenario.sampler == "student_t":
        return student_t.rvs(scenario.df, size=n, random_state=rng)
    raise ValueError(scenario.sampler)


def _qq_pairs(z_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same QQ-pairing as the populator — see populate_tail_cal_residual_stats."""
    abs_obs_sorted = np.sort(np.abs(z_obs))
    n = abs_obs_sorted.size
    pp = (np.arange(1, n + 1) - 0.5) / n
    z_pred = norm.ppf(0.5 + pp / 2)
    return z_pred, abs_obs_sorted


def run(output_path: Path, samples: int = SAMPLES, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    fit_utc = datetime.now(UTC).isoformat()
    rows: list[str] = []
    rows.append("# Phase E.5 — Isotonic Tail Correction Backtest\n")
    rows.append(f"_Generated: {fit_utc}_\n")
    rows.append(
        f"Each scenario draws **{samples:,}** samples, fits an `IsotonicTailModel` on the "
        "QQ-paired (|z_pred|, |z_obs|) tuples, and reports `k_iso(z) = "
        "ẑ_obs / |z_pred|` on a tail grid. The classical scalar is `std(z_obs)` "
        "(`k_st`).\n"
    )
    for scenario in SCENARIOS:
        z_obs = _draw(scenario, rng, samples)
        x, y = _qq_pairs(z_obs)
        model = fit_isotonic_tail(x, y, fit_utc=fit_utc)
        k_classical = float(np.std(z_obs))
        rows.append(f"\n## `{scenario.name}` — {scenario.description}\n")
        rows.append(f"* `n = {samples}`")
        rows.append(f"* `k_classical = std(z_obs) = {k_classical:.3f}`")
        if model is None:
            rows.append("* **Isotonic fit refused** (degenerate input).")
            continue
        rows.append(f"* `model.training_n = {model.training_n}`")
        rows.append(f"* `model.rmse = {model.rmse:.4f}`")
        rows.append(f"* `model.z_pred_min/max = ({model.z_pred_min:.2f}, {model.z_pred_max:.2f})`")
        rows.append("\n| z | k_iso(z) | k_combined = max(k_classical, k_iso) |")
        rows.append("|---|----------|--------------------------------------|")
        for z in GRID_Z:
            k_iso = apply_isotonic_correction(model, z)
            k_combined = max(k_classical, k_iso)
            rows.append(f"| {z:.1f} | {k_iso:.3f} | {min(3.0, k_combined):.3f} |")

    rows.append(
        "\n## Pass criteria\n"
        "1. **calibrated**: every `k_iso` in `[1.0, 1.1)` and `k_classical ≈ 1.0`.\n"
        "2. **mild_under_dispersion**: `k_iso(2.0) ≈ k_classical ≈ 1.4`.\n"
        "3. **fat_tail_t5**: `k_iso(2.5)` strictly larger than `k_iso(1.0)` (the "
        "isotonic fit must surface the heavier tail; the classical scalar cannot).\n"
        "\nRunning this offline before flipping `TAIL_CAL_ISOTONIC=true` in staging "
        "is the recommended sign-off step for the FIX-EMOS-7 follow-up.\n"
    )
    output_path.write_text("\n".join(rows))
    logger.info("Wrote backtest report to {}", output_path)


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="backtest_isotonic_tail")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--samples", type=int, default=SAMPLES)
    ap.add_argument("--seed", type=int, default=7)
    return ap


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    run(args.output, samples=args.samples, seed=args.seed)
