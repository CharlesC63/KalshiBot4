"""EMOS v1 vs v1.5 walk-forward comparison report.

Reads ``summary.csv`` produced by ``run_walkforward.py`` (one row per
``(fold, variant)``) and emits two artifacts in the same directory:

* ``COMPARISON.md`` — human-readable per-fold + aggregate table.
* ``COMPARISON.json`` — machine-readable verdict including the boolean
  ``v1_5_dominates``.

Decision rule (Stage 7 gate):
    v1.5 dominates iff ALL THREE hold —
      (a) CRPS strictly improves (lower) on ≥ 4 of 5 mandatory folds.
      (b) No fold regresses by more than 5% relative to v1 on CRPS.
      (c) The 0.0-0.1 decile diagnostic improves (|delta| smaller) on
          aggregate (median across folds where both variants populate
          the bucket).

The optional Fold 6 (``fold_2025_full_year``) is reported but excluded
from the count in (a)/(b). It is used as a tie-breaker only.

DO NOT modify trading bot decision logic.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Decision-rule constants — exported for the test suite.
# ---------------------------------------------------------------------------

#: Minimum number of mandatory folds where v1.5 must beat v1 on CRPS.
MIN_CRPS_WINS: int = 4
#: Total mandatory folds.
N_MANDATORY_FOLDS: int = 5
#: A fold's CRPS regression is fatal if it exceeds this fraction of v1's CRPS.
MAX_CRPS_REGRESSION_FRAC: float = 0.05
#: Optional fold ids — reported but excluded from the dominance count.
OPTIONAL_FOLD_IDS: tuple[str, ...] = ("fold_2025_full_year",)


@dataclass
class FoldComparison:
    fold_id: str
    fold_regime: str | None
    v1_crps: float | None
    v1_5_crps: float | None
    crps_delta: float | None  # v1.5 - v1 (negative = v1.5 better)
    crps_pct_delta: float | None  # (v1.5 - v1) / v1
    v1_decile_rms: float | None
    v1_5_decile_rms: float | None
    v1_decile_low_delta: float | None  # 0.0-0.1 bucket: empirical - predicted
    v1_5_decile_low_delta: float | None
    v1_cov80_err: float | None
    v1_5_cov80_err: float | None
    optional: bool


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def _pivot_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Pivot the long-form summary to one row per fold with v1/v1_5 columns."""
    wanted_variants = {"v1", "v1_5"}
    sub = summary[summary["variant"].isin(wanted_variants)].copy()
    if sub.empty:
        raise ValueError(
            "summary.csv contains no rows for variants v1 or v1_5"
        )
    metric_cols = [
        c for c in summary.columns
        if c not in {"fold_id", "fold_regime", "variant"}
    ]
    pivoted = sub.pivot(
        index=["fold_id", "fold_regime"],
        columns="variant",
        values=metric_cols,
    )
    # Flatten the multiindex.
    pivoted.columns = [f"{var}__{metric}" for metric, var in pivoted.columns]
    pivoted = pivoted.reset_index()
    return pivoted


def _safe_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v):
        return None
    return v


def build_fold_comparisons(summary: pd.DataFrame) -> list[FoldComparison]:
    pivoted = _pivot_summary(summary)
    out: list[FoldComparison] = []
    for _, row in pivoted.iterrows():
        v1_crps = _safe_float(row.get("v1__crps_mean"))
        v1_5_crps = _safe_float(row.get("v1_5__crps_mean"))
        delta = (
            v1_5_crps - v1_crps
            if (v1_crps is not None and v1_5_crps is not None)
            else None
        )
        pct = (
            delta / v1_crps
            if (delta is not None and v1_crps not in (None, 0.0))
            else None
        )
        out.append(FoldComparison(
            fold_id=str(row["fold_id"]),
            fold_regime=(
                None if pd.isna(row.get("fold_regime"))
                else str(row.get("fold_regime"))
            ),
            v1_crps=v1_crps,
            v1_5_crps=v1_5_crps,
            crps_delta=delta,
            crps_pct_delta=pct,
            v1_decile_rms=_safe_float(row.get("v1__brier_decile_rms")),
            v1_5_decile_rms=_safe_float(row.get("v1_5__brier_decile_rms")),
            v1_decile_low_delta=_safe_float(row.get("v1__decile_0_to_0_1_delta")),
            v1_5_decile_low_delta=_safe_float(
                row.get("v1_5__decile_0_to_0_1_delta")
            ),
            v1_cov80_err=_safe_float(row.get("v1__coverage_80_error")),
            v1_5_cov80_err=_safe_float(row.get("v1_5__coverage_80_error")),
            optional=str(row["fold_id"]) in OPTIONAL_FOLD_IDS,
        ))
    return out


# ---------------------------------------------------------------------------
# Decision rule
# ---------------------------------------------------------------------------


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def evaluate_decision(
    folds: list[FoldComparison],
) -> dict[str, Any]:
    """Apply the Stage 7 decision rule, return a verdict dict."""
    mandatory = [f for f in folds if not f.optional]

    # Rule (a): CRPS wins on ≥ MIN_CRPS_WINS folds.
    wins = 0
    losses = 0
    eligible = 0
    worst_regression_pct = 0.0
    worst_fold = None
    for f in mandatory:
        if f.v1_crps is None or f.v1_5_crps is None:
            continue
        eligible += 1
        if f.v1_5_crps < f.v1_crps:
            wins += 1
        elif f.v1_5_crps > f.v1_crps:
            losses += 1
            if f.crps_pct_delta is not None and f.crps_pct_delta > worst_regression_pct:
                worst_regression_pct = f.crps_pct_delta
                worst_fold = f.fold_id

    rule_a_pass = wins >= MIN_CRPS_WINS

    # Rule (b): no fold regresses by > MAX_CRPS_REGRESSION_FRAC.
    rule_b_pass = worst_regression_pct <= MAX_CRPS_REGRESSION_FRAC

    # Rule (c): 0.0-0.1 decile diagnostic improves on aggregate (smaller |delta|).
    v1_lows = [
        abs(f.v1_decile_low_delta)
        for f in mandatory if f.v1_decile_low_delta is not None
    ]
    v1_5_lows = [
        abs(f.v1_5_decile_low_delta)
        for f in mandatory if f.v1_5_decile_low_delta is not None
    ]
    v1_low_median = _median(v1_lows)
    v1_5_low_median = _median(v1_5_lows)
    if v1_low_median is None or v1_5_low_median is None:
        rule_c_pass = False  # no data → fail closed
    else:
        rule_c_pass = v1_5_low_median < v1_low_median

    # Aggregate: median CRPS improvement, sign test (one-sided binomial).
    crps_pcts = [
        f.crps_pct_delta for f in mandatory
        if f.crps_pct_delta is not None
    ]
    median_crps_pct = _median(crps_pcts)
    sign_test_p = _sign_test_p_value(wins, eligible) if eligible else None

    return {
        "rule_a_crps_wins": {
            "wins": wins,
            "losses": losses,
            "eligible_folds": eligible,
            "min_required": MIN_CRPS_WINS,
            "pass": rule_a_pass,
        },
        "rule_b_no_large_regression": {
            "max_allowed_pct": MAX_CRPS_REGRESSION_FRAC,
            "worst_regression_pct": worst_regression_pct,
            "worst_fold": worst_fold,
            "pass": rule_b_pass,
        },
        "rule_c_decile_low_improves": {
            "v1_median_abs_delta": v1_low_median,
            "v1_5_median_abs_delta": v1_5_low_median,
            "pass": rule_c_pass,
        },
        "aggregate": {
            "median_crps_pct_delta": median_crps_pct,
            "sign_test_p_value": sign_test_p,
        },
        "v1_5_dominates": bool(rule_a_pass and rule_b_pass and rule_c_pass),
    }


def _sign_test_p_value(wins: int, n: int) -> float | None:
    """One-sided exact binomial p-value under H0: P(win)=0.5.

    Returns ``P(K >= wins | n, p=0.5)``. Pure-Python so we avoid pulling
    scipy where it is not already required.
    """
    if n <= 0 or wins < 0 or wins > n:
        return None

    def binom_coef(n: int, k: int) -> int:
        if k < 0 or k > n:
            return 0
        k = min(k, n - k)
        out = 1
        for i in range(k):
            out = out * (n - i) // (i + 1)
        return out

    total = sum(binom_coef(n, k) for k in range(wins, n + 1))
    return total / (2 ** n)


# ---------------------------------------------------------------------------
# Markdown writer
# ---------------------------------------------------------------------------


def _fmt(x: float | None, fmt: str = ".4f") -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "n/a"
    return f"{x:{fmt}}"


def render_markdown(
    folds: list[FoldComparison], verdict: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# EMOS v1 vs v1.5 — walk-forward comparison\n")
    lines.append(
        "Generated by `scripts/backtest/v1_5/walkforward/compare_v1_v15.py`. "
        "DO NOT MERGE on the basis of this report alone — the Stage 7 gate "
        "also requires the trading-bot replay (sister harness PR #114).\n"
    )
    lines.append("## Per-fold CRPS\n")
    lines.append(
        "| Fold | Regime | v1 CRPS | v1.5 CRPS | Δ (v1.5 − v1) | Δ % | "
        "v1 dec-RMS | v1.5 dec-RMS | v1 0-0.1 Δ | v1.5 0-0.1 Δ | "
        "v1 80%-PI err | v1.5 80%-PI err | optional |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    for f in folds:
        lines.append(
            "| {id} | {reg} | {a} | {b} | {d} | {p} | {ar} | {br} | "
            "{al} | {bl} | {ac} | {bc} | {opt} |".format(
                id=f.fold_id,
                reg=f.fold_regime or "",
                a=_fmt(f.v1_crps),
                b=_fmt(f.v1_5_crps),
                d=_fmt(f.crps_delta),
                p=("n/a" if f.crps_pct_delta is None
                    else f"{f.crps_pct_delta * 100:+.2f}%"),
                ar=_fmt(f.v1_decile_rms),
                br=_fmt(f.v1_5_decile_rms),
                al=_fmt(f.v1_decile_low_delta),
                bl=_fmt(f.v1_5_decile_low_delta),
                ac=_fmt(f.v1_cov80_err),
                bc=_fmt(f.v1_5_cov80_err),
                opt="✓" if f.optional else "",
            )
        )
    lines.append("")
    lines.append("## Decision rule\n")
    a = verdict["rule_a_crps_wins"]
    b = verdict["rule_b_no_large_regression"]
    c = verdict["rule_c_decile_low_improves"]
    agg = verdict["aggregate"]

    def _check(p: bool) -> str:
        return "PASS" if p else "FAIL"

    lines.append(
        f"* **(a) CRPS wins ≥ {a['min_required']}/{N_MANDATORY_FOLDS}**: "
        f"{a['wins']} wins, {a['losses']} losses on {a['eligible_folds']} "
        f"eligible folds → {_check(a['pass'])}"
    )
    lines.append(
        f"* **(b) No fold regresses by > "
        f"{int(b['max_allowed_pct'] * 100)}%**: worst = "
        f"{b['worst_regression_pct'] * 100:+.2f}% "
        f"({b['worst_fold'] or 'none'}) → {_check(b['pass'])}"
    )
    lines.append(
        f"* **(c) 0.0-0.1 decile |delta| (median) improves**: "
        f"v1={_fmt(c['v1_median_abs_delta'])}, "
        f"v1.5={_fmt(c['v1_5_median_abs_delta'])} → {_check(c['pass'])}"
    )
    lines.append("")
    lines.append("### Aggregate\n")
    lines.append(
        f"* Median CRPS percentage delta: "
        f"{(agg['median_crps_pct_delta'] * 100):+.2f}%"
        if agg["median_crps_pct_delta"] is not None
        else "* Median CRPS percentage delta: n/a"
    )
    lines.append(
        f"* Sign-test p-value (one-sided): "
        f"{_fmt(agg['sign_test_p_value'])}"
    )
    lines.append("")
    final = "**v1.5 DOMINATES**" if verdict["v1_5_dominates"] else "**v1.5 does NOT dominate**"
    lines.append(f"## Verdict — {final}\n")
    lines.append(
        "Stage 7 gate requires v1_5_dominates=true here AND a non-regressing "
        "trading-PnL replay from the sister harness. NO swap on this report alone.\n"
    )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def compare(
    summary_csv: Path,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """End-to-end: read summary.csv → write COMPARISON.{md,json} → return verdict."""
    summary_csv = Path(summary_csv)
    if not summary_csv.exists():
        raise FileNotFoundError(f"summary.csv not found: {summary_csv}")
    summary = pd.read_csv(summary_csv)
    folds = build_fold_comparisons(summary)
    verdict = evaluate_decision(folds)
    md = render_markdown(folds, verdict)

    out_dir = Path(output_dir or summary_csv.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "COMPARISON.md"
    json_path = out_dir / "COMPARISON.json"
    md_path.write_text(md)
    payload = {
        "verdict": verdict,
        "folds": [f.__dict__ for f in folds],
        "summary_csv": str(summary_csv),
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="compare_v1_v15",
        description="Generate the EMOS v1 vs v1.5 walk-forward comparison report.",
    )
    p.add_argument(
        "--summary",
        default="models/emos_v1_5/walkforward_results/summary.csv",
        type=Path,
    )
    p.add_argument(
        "--output-dir",
        default=None,
        type=Path,
        help="directory for COMPARISON.md / .json (default: summary.csv's dir)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    payload = compare(args.summary, output_dir=args.output_dir)
    json.dump(payload["verdict"], sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
