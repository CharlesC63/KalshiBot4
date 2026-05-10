"""EMOS v1 vs v1.5 trading-PnL comparison report (Stage 6).

Counterpart to ``compare_v1_v15.py`` (forecast-skill). Reads the
per-fold ``pnl_summary.csv`` produced by ``pnl_replay.py`` and emits

* ``PNL_COMPARISON.md`` — human-readable per-fold + aggregate table.
* ``PNL_COMPARISON.json`` — machine-readable verdict, including the
  boolean ``v1_5_dominates_pnl``.

PnL decision rule (Stage 7 — trading half of the dual gate)
-----------------------------------------------------------
``v1.5 dominates trading`` iff ALL THREE hold across the 5 mandatory
folds:

* **(a) Total PnL improves on ≥ 4 / 5 folds** —
  ``pnl_v1_5 > pnl_v1`` strictly.
* **(b) No fold regresses by > 10 %** —
  ``(pnl_v1_5 - pnl_v1) / max(|pnl_v1|, 1)`` does not fall below
  ``-0.10`` on any mandatory fold (denominator floored at 1 in absolute
  terms so the rule remains well-defined when a fold's v1 PnL is
  near-zero or negative).
* **(c) Sharpe improves on net** — the median per-fold Sharpe delta
  ``sharpe_v1_5 - sharpe_v1`` across the 5 mandatory folds is strictly
  positive.

These thresholds intentionally match the user's Stage 6 spec verbatim.

The decision is **OR-paired** with the forecast-skill verdict from
``compare_v1_v15.py``: only when BOTH gates pass does Stage 7 swap
v1 → v1.5. See ``stage7_decision.py`` for the combined decision.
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

# Decision-rule constants — exported so the test suite can pin them.

#: Minimum number of mandatory folds where v1.5 must beat v1 on total PnL.
MIN_PNL_WINS: int = 4
#: Total mandatory folds.
N_MANDATORY_FOLDS: int = 5
#: A fold's PnL regression is fatal if it exceeds this fraction.
MAX_PNL_REGRESSION_FRAC: float = 0.10
#: Optional fold ids — reported but excluded from the dominance count.
OPTIONAL_FOLD_IDS: tuple[str, ...] = ("fold_2025_full_year",)


@dataclass
class FoldPnLComparison:
    fold_id: str
    fold_regime: str | None
    v1_n_trades: int | None
    v1_5_n_trades: int | None
    v1_total_pnl: float | None
    v1_5_total_pnl: float | None
    pnl_delta: float | None
    pnl_pct_delta: float | None
    v1_sharpe: float | None
    v1_5_sharpe: float | None
    sharpe_delta: float | None
    v1_max_dd: float | None
    v1_5_max_dd: float | None
    v1_win_rate: float | None
    v1_5_win_rate: float | None
    v1_fee_drag_pct: float | None
    v1_5_fee_drag_pct: float | None
    v1_avg_win: float | None
    v1_5_avg_win: float | None
    v1_avg_loss: float | None
    v1_5_avg_loss: float | None
    optional: bool


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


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


def _safe_int(x: Any) -> int | None:
    if x is None:
        return None
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _pivot_summary(summary: pd.DataFrame) -> pd.DataFrame:
    sub = summary[summary["variant"].isin({"v1", "v1_5"})].copy()
    if sub.empty:
        raise ValueError("pnl_summary.csv has no rows for variants v1 or v1_5")
    metric_cols = [
        c for c in summary.columns
        if c not in {"fold_id", "fold_regime", "variant"}
    ]
    pivoted = sub.pivot(
        index=["fold_id", "fold_regime"],
        columns="variant",
        values=metric_cols,
    )
    pivoted.columns = [f"{var}__{metric}" for metric, var in pivoted.columns]
    return pivoted.reset_index()


def build_fold_comparisons(summary: pd.DataFrame) -> list[FoldPnLComparison]:
    pivoted = _pivot_summary(summary)
    out: list[FoldPnLComparison] = []
    for _, row in pivoted.iterrows():
        v1_pnl = _safe_float(row.get("v1__total_pnl"))
        v1_5_pnl = _safe_float(row.get("v1_5__total_pnl"))
        delta = (
            v1_5_pnl - v1_pnl
            if (v1_pnl is not None and v1_5_pnl is not None) else None
        )
        # Denominator floored at 1 so the percentage stays well-defined
        # when v1 PnL is near zero or negative.
        denom = max(abs(v1_pnl), 1.0) if v1_pnl is not None else None
        pct = (delta / denom) if (delta is not None and denom) else None

        v1_sh = _safe_float(row.get("v1__sharpe_daily"))
        v1_5_sh = _safe_float(row.get("v1_5__sharpe_daily"))
        sh_delta = (
            v1_5_sh - v1_sh
            if (v1_sh is not None and v1_5_sh is not None) else None
        )

        out.append(FoldPnLComparison(
            fold_id=str(row["fold_id"]),
            fold_regime=(
                None if pd.isna(row.get("fold_regime"))
                else str(row.get("fold_regime"))
            ),
            v1_n_trades=_safe_int(row.get("v1__n_trades")),
            v1_5_n_trades=_safe_int(row.get("v1_5__n_trades")),
            v1_total_pnl=v1_pnl,
            v1_5_total_pnl=v1_5_pnl,
            pnl_delta=delta,
            pnl_pct_delta=pct,
            v1_sharpe=v1_sh,
            v1_5_sharpe=v1_5_sh,
            sharpe_delta=sh_delta,
            v1_max_dd=_safe_float(row.get("v1__max_drawdown")),
            v1_5_max_dd=_safe_float(row.get("v1_5__max_drawdown")),
            v1_win_rate=_safe_float(row.get("v1__win_rate")),
            v1_5_win_rate=_safe_float(row.get("v1_5__win_rate")),
            v1_fee_drag_pct=_safe_float(row.get("v1__fee_drag_pct_of_gross")),
            v1_5_fee_drag_pct=_safe_float(
                row.get("v1_5__fee_drag_pct_of_gross")
            ),
            v1_avg_win=_safe_float(row.get("v1__avg_win")),
            v1_5_avg_win=_safe_float(row.get("v1_5__avg_win")),
            v1_avg_loss=_safe_float(row.get("v1__avg_loss")),
            v1_5_avg_loss=_safe_float(row.get("v1_5__avg_loss")),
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


def _sign_test_p_value(wins: int, n: int) -> float | None:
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


def evaluate_decision(folds: list[FoldPnLComparison]) -> dict[str, Any]:
    """Apply the trading-half decision rule, return a verdict dict."""
    mandatory = [f for f in folds if not f.optional]

    wins, losses, eligible = 0, 0, 0
    worst_regression_pct = 0.0
    worst_fold = None
    for f in mandatory:
        if f.v1_total_pnl is None or f.v1_5_total_pnl is None:
            continue
        eligible += 1
        if f.v1_5_total_pnl > f.v1_total_pnl:
            wins += 1
        elif f.v1_5_total_pnl < f.v1_total_pnl:
            losses += 1
        if f.pnl_pct_delta is not None and f.pnl_pct_delta < worst_regression_pct:
            worst_regression_pct = f.pnl_pct_delta
            worst_fold = f.fold_id

    rule_a_pass = wins >= MIN_PNL_WINS

    # Rule (b): no fold regresses by more than MAX_PNL_REGRESSION_FRAC
    # (signed: regression is *negative* pct delta).
    rule_b_pass = worst_regression_pct >= -MAX_PNL_REGRESSION_FRAC

    # Rule (c): median Sharpe delta strictly positive across mandatory folds.
    sharpe_deltas = [
        f.sharpe_delta for f in mandatory
        if f.sharpe_delta is not None and not math.isnan(f.sharpe_delta)
    ]
    median_sharpe_delta = _median(sharpe_deltas)
    rule_c_pass = median_sharpe_delta is not None and median_sharpe_delta > 0.0

    # Aggregate diagnostics.
    total_v1 = sum(
        f.v1_total_pnl for f in mandatory if f.v1_total_pnl is not None
    )
    total_v1_5 = sum(
        f.v1_5_total_pnl for f in mandatory if f.v1_5_total_pnl is not None
    )
    sign_test_p = _sign_test_p_value(wins, eligible) if eligible else None

    return {
        "rule_a_pnl_wins": {
            "wins": wins,
            "losses": losses,
            "eligible_folds": eligible,
            "min_required": MIN_PNL_WINS,
            "pass": rule_a_pass,
        },
        "rule_b_no_large_regression": {
            "max_allowed_loss_pct": MAX_PNL_REGRESSION_FRAC,
            "worst_regression_pct": worst_regression_pct,
            "worst_fold": worst_fold,
            "pass": rule_b_pass,
        },
        "rule_c_sharpe_improves": {
            "median_sharpe_delta": median_sharpe_delta,
            "n_eligible": len(sharpe_deltas),
            "pass": rule_c_pass,
        },
        "aggregate": {
            "total_pnl_v1": total_v1,
            "total_pnl_v1_5": total_v1_5,
            "total_pnl_delta": total_v1_5 - total_v1,
            "sign_test_p_value": sign_test_p,
        },
        "v1_5_dominates_pnl": bool(rule_a_pass and rule_b_pass and rule_c_pass),
    }


# ---------------------------------------------------------------------------
# Markdown writer
# ---------------------------------------------------------------------------


def _fmt(x: float | None, fmt: str = ".2f") -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "n/a"
    return f"{x:{fmt}}"


def render_markdown(
    folds: list[FoldPnLComparison], verdict: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# EMOS v1 vs v1.5 — trading-PnL replay comparison\n")
    lines.append(
        "Generated by `scripts/backtest/v1_5/walkforward/compare_pnl.py` "
        "(Stage 6). DO NOT MERGE on this report alone — Stage 7's full "
        "dual gate ALSO requires the forecast-skill verdict from "
        "`compare_v1_v15.py`. See `stage7_decision.py` for the combined "
        "decision.\n"
    )

    lines.append("## Per-fold trading PnL\n")
    lines.append(
        "| Fold | Regime | n_trades v1 / v1.5 | PnL v1 ($) | PnL v1.5 ($) | "
        "Δ ($) | Δ % | Sharpe v1 | Sharpe v1.5 | Win-rate v1 / v1.5 | "
        "MaxDD v1 / v1.5 | Fee drag % v1 / v1.5 | optional |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    for f in folds:
        lines.append(
            "| {id} | {reg} | {na}/{nb} | {a} | {b} | {d} | {p} | "
            "{sa} | {sb} | {wa}/{wb} | {da}/{db} | {fa}/{fb} | {opt} |".format(
                id=f.fold_id,
                reg=f.fold_regime or "",
                na=f.v1_n_trades if f.v1_n_trades is not None else "n/a",
                nb=f.v1_5_n_trades if f.v1_5_n_trades is not None else "n/a",
                a=_fmt(f.v1_total_pnl, ".2f"),
                b=_fmt(f.v1_5_total_pnl, ".2f"),
                d=_fmt(f.pnl_delta, "+.2f"),
                p=("n/a" if f.pnl_pct_delta is None
                    else f"{f.pnl_pct_delta * 100:+.2f}%"),
                sa=_fmt(f.v1_sharpe, ".3f"),
                sb=_fmt(f.v1_5_sharpe, ".3f"),
                wa=_fmt(f.v1_win_rate, ".3f"),
                wb=_fmt(f.v1_5_win_rate, ".3f"),
                da=_fmt(f.v1_max_dd, ".2f"),
                db=_fmt(f.v1_5_max_dd, ".2f"),
                fa=_fmt(f.v1_fee_drag_pct, ".2f"),
                fb=_fmt(f.v1_5_fee_drag_pct, ".2f"),
                opt="✓" if f.optional else "",
            )
        )
    lines.append("")

    a = verdict["rule_a_pnl_wins"]
    b = verdict["rule_b_no_large_regression"]
    c = verdict["rule_c_sharpe_improves"]
    agg = verdict["aggregate"]

    def _check(p: bool) -> str:
        return "PASS" if p else "FAIL"

    lines.append("## Decision rule (PnL half of Stage 7 dual gate)\n")
    lines.append(
        f"* **(a) PnL improves on ≥ {a['min_required']}/{N_MANDATORY_FOLDS}**: "
        f"{a['wins']} wins, {a['losses']} losses on {a['eligible_folds']} "
        f"eligible folds → {_check(a['pass'])}"
    )
    lines.append(
        f"* **(b) No fold regresses by > "
        f"{int(b['max_allowed_loss_pct'] * 100)}%**: worst = "
        f"{b['worst_regression_pct'] * 100:+.2f}% "
        f"({b['worst_fold'] or 'none'}) → {_check(b['pass'])}"
    )
    median_sd_str = (
        f"{c['median_sharpe_delta']:+.3f}"
        if c['median_sharpe_delta'] is not None else "n/a"
    )
    lines.append(
        f"* **(c) Median Sharpe delta > 0**: {median_sd_str} "
        f"(n={c['n_eligible']}) → {_check(c['pass'])}"
    )
    lines.append("")
    lines.append("### Aggregate\n")
    lines.append(f"* Total PnL v1: ${agg['total_pnl_v1']:.2f}")
    lines.append(f"* Total PnL v1.5: ${agg['total_pnl_v1_5']:.2f}")
    lines.append(f"* Δ Total: ${agg['total_pnl_delta']:+.2f}")
    if agg["sign_test_p_value"] is not None:
        lines.append(
            f"* Sign-test p-value (one-sided): "
            f"{agg['sign_test_p_value']:.4f}"
        )
    lines.append("")
    final = (
        "**v1.5 DOMINATES TRADING**" if verdict["v1_5_dominates_pnl"]
        else "**v1.5 does NOT dominate trading**"
    )
    lines.append(f"## PnL verdict — {final}\n")
    lines.append(
        "Stage 7's full gate combines this verdict with the forecast-skill "
        "verdict in `COMPARISON.json` via `stage7_decision.py`. NO swap "
        "on a single half — fallback to the `bias_correction` patch when "
        "either half fails.\n"
    )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def compare(
    summary_csv: Path, *, output_dir: Path | None = None,
) -> dict[str, Any]:
    summary_csv = Path(summary_csv)
    if not summary_csv.exists():
        raise FileNotFoundError(f"pnl_summary.csv not found: {summary_csv}")
    summary = pd.read_csv(summary_csv)
    folds = build_fold_comparisons(summary)
    verdict = evaluate_decision(folds)
    md = render_markdown(folds, verdict)

    out_dir = Path(output_dir or summary_csv.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "PNL_COMPARISON.md"
    json_path = out_dir / "PNL_COMPARISON.json"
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
        prog="compare_pnl",
        description=(
            "Generate the EMOS v1 vs v1.5 trading-PnL comparison report "
            "(Stage 6 — trading half of the Stage 7 dual gate)."
        ),
    )
    p.add_argument(
        "--summary", required=True,
        help="Path to pnl_summary.csv produced by pnl_replay.py.",
    )
    p.add_argument(
        "--output-dir", default=None,
        help="Where to write PNL_COMPARISON.{md,json} (default: same dir).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary_csv = Path(args.summary).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else None
    payload = compare(summary_csv, output_dir=out_dir)
    json.dump(payload["verdict"], sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
