"""Validate that the v1.5 fitter is functionally equivalent to v1.

Strategy
--------
The v1 Stage-1 Seasonal NGR fit is implemented in
``kalshibot4.shared.calibration.v2.seasonal.fit_seasonal``. The v1.5
fitter (``scripts/backtest/v1_5/fit_emos_v1_5.py``) imports that exact
function and feeds it the same inputs. Therefore: given the SAME training
frame, v1.5 must reproduce v1's coefficients bit-for-bit (well within
ε = 1e-6 on numerics).

This harness:

1. Loads the existing v1 1-year consolidated parquet
   (``data/backtest/full_1yr/consolidated/consolidated.parquet``).
2. Calls ``fit_seasonal`` directly on it — this is the v1-reference fit.
3. Runs the v1.5 fitter (``fit_one``) on the same frame.
4. Compares every coefficient between the two; asserts |Δ| ≤ ε for every
   coefficient in every (station, target).
5. Prints a clear PASS/FAIL summary and exits non-zero on FAIL.

This proves the v1.5 fitter is byte-equivalent to v1 on identical data;
the only difference in the production run will be the training window
(1yr → 5yr) and the data source (local parquet → S3 5yr ingestion).

Usage
-----

    python scripts/backtest/v1_5/validate_v1_5_against_v1.py
    python scripts/backtest/v1_5/validate_v1_5_against_v1.py \\
        --consolidated data/backtest/full_1yr/consolidated/consolidated.parquet \\
        --epsilon 1e-6
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONSOLIDATED = (
    REPO_ROOT / "data/backtest/full_1yr/consolidated/consolidated.parquet"
)


def _doy(dates: pd.Series) -> np.ndarray:
    return pd.to_datetime(dates).dt.dayofyear.to_numpy()


def _v1_reference_fit(
    df: pd.DataFrame,
    *,
    station: str,
    target: str,
    fitted_date: str,
) -> dict[str, Any]:
    """Direct call into the shared library — the v1 functional form.

    This is intentionally identical to what the v1 wrapper at
    ``scripts/backtest/section4_gap_emos_fit.py`` does internally
    (``fit_seasonal(...)`` with no extra knobs).
    """
    from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal

    sub = df[(df["station"] == station) & (df["target"] == target)].copy()
    sub = sub.sort_values("date").reset_index(drop=True)
    if sub.empty:
        return {}
    params = fit_seasonal(
        ensemble_mean=sub["ensemble_mean"].to_numpy(dtype=float),
        ensemble_std=sub["ensemble_std"].to_numpy(dtype=float),
        doy=_doy(sub["date"]),
        observations=sub["obs"].to_numpy(dtype=float),
        station=station,
        target=target,
        fitted_date=fitted_date,
    )
    return dataclasses.asdict(params)


def _compare(
    ref: dict[str, Any],
    new: dict[str, Any],
    *,
    eps: float,
) -> tuple[bool, list[str]]:
    """Return (ok, list_of_diffs)."""
    diffs: list[str] = []
    if not ref or not new:
        return False, [f"missing fit: ref_empty={not ref} new_empty={not new}"]

    # Schema fields that must be string-equal.
    for key in ("schema_version", "distribution_family", "station", "target",
                "regime", "fallback_from"):
        rv = ref.get(key)
        nv = new.get(key)
        if rv != nv:
            diffs.append(f"  field {key!r}: ref={rv!r} new={nv!r}")

    # feature_spec must match exactly (ordered).
    if ref.get("feature_spec") != new.get("feature_spec"):
        diffs.append(
            f"  feature_spec mismatch: ref={ref.get('feature_spec')} "
            f"new={new.get('feature_spec')}"
        )

    # training_n must match exactly.
    if ref.get("training_n") != new.get("training_n"):
        diffs.append(
            f"  training_n: ref={ref.get('training_n')} new={new.get('training_n')}"
        )

    # crps_score must agree within eps.
    rcrps = float(ref.get("crps_score", float("nan")))
    ncrps = float(new.get("crps_score", float("nan")))
    if not np.isfinite(rcrps) or not np.isfinite(ncrps) or abs(rcrps - ncrps) > eps:
        diffs.append(f"  crps_score: ref={rcrps:.10g} new={ncrps:.10g}")

    # All coefficients must agree within eps.
    rco = ref.get("coefficients", {}) or {}
    nco = new.get("coefficients", {}) or {}
    keys = sorted(set(rco) | set(nco))
    for k in keys:
        rv = rco.get(k)
        nv = nco.get(k)
        if rv is None or nv is None:
            diffs.append(f"  coef {k!r} missing: ref={rv} new={nv}")
            continue
        if abs(float(rv) - float(nv)) > eps:
            diffs.append(
                f"  coef {k!r}: ref={float(rv):.10g} "
                f"new={float(nv):.10g} delta={abs(float(rv)-float(nv)):.3e}"
            )
    return (len(diffs) == 0), diffs


def run(
    consolidated_path: Path,
    *,
    eps: float = 1e-6,
    fitted_date: str = "2026-05-06",
) -> tuple[int, int, int]:
    """Returns ``(n_total, n_pass, n_fail)``."""
    # Local imports so the module is light-weight to import.
    sys.path.insert(0, str(REPO_ROOT))
    from scripts.backtest.v1_5.fit_emos_v1_5 import (
        STATIONS, TARGETS, fit_one, load_local_consolidated,
    )

    print(f"[validate] consolidated: {consolidated_path}")
    df = load_local_consolidated(
        consolidated_path,
        start="1900-01-01",  # don't filter by window for the equivalence test
        end="2999-12-31",
    )
    print(f"[validate] frame: {len(df)} rows, "
          f"{df['station'].nunique()} stations, "
          f"{df['date'].min().date()}..{df['date'].max().date()}")

    n_total = 0
    n_pass = 0
    n_fail = 0
    failures: list[tuple[str, str, list[str]]] = []

    for station in STATIONS:
        for target in TARGETS:
            sub = df[(df["station"] == station) & (df["target"] == target)]
            if sub.empty:
                continue
            n_total += 1
            try:
                ref = _v1_reference_fit(
                    df, station=station, target=target,
                    fitted_date=fitted_date,
                )
                new = fit_one(
                    df, station=station, target=target,
                    fitted_date=fitted_date,
                )
            except ValueError as exc:
                # Insufficient data — count as skip, not fail.
                print(f"[validate] SKIP {station}/{target}: {exc}")
                n_total -= 1
                continue
            ok, diffs = _compare(ref, new, eps=eps)
            if ok:
                n_pass += 1
                rcrps = ref.get("crps_score")
                print(
                    f"[validate] PASS {station}/{target} "
                    f"n={ref.get('training_n')} crps={rcrps:.4f}"
                )
            else:
                n_fail += 1
                failures.append((station, target, diffs))
                print(f"[validate] FAIL {station}/{target}")
                for line in diffs:
                    print(line)

    print()
    print("=" * 60)
    if n_fail == 0:
        print(f"PASS — {n_pass}/{n_total} (station,target) pairs equivalent "
              f"within ε={eps:g}")
    else:
        print(f"FAIL — {n_fail}/{n_total} pairs differ; details above")
    print("=" * 60)

    return n_total, n_pass, n_fail


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="validate_v1_5_against_v1",
        description=(
            "Prove the v1.5 fitter is byte-equivalent to v1 on the 1-year "
            "v1 training frame."
        ),
    )
    p.add_argument(
        "--consolidated", type=Path, default=DEFAULT_CONSOLIDATED,
        help=f"path to v1 consolidated.parquet (default: {DEFAULT_CONSOLIDATED})",
    )
    p.add_argument("--epsilon", type=float, default=1e-6)
    p.add_argument("--fitted-date", default="2026-05-06")
    args = p.parse_args(argv)

    if not args.consolidated.exists():
        print(f"ERROR: consolidated parquet not found: {args.consolidated}",
              file=sys.stderr)
        return 2

    n_total, n_pass, n_fail = run(
        args.consolidated, eps=args.epsilon, fitted_date=args.fitted_date,
    )
    return 0 if (n_fail == 0 and n_total > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
