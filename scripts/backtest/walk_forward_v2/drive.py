"""Walk-forward driver for the KB4 EMOS rebuild project (Stage 1a).

Splits a (station, target, date, ensemble_mean, ensemble_std, obs) parquet
into rolling-origin folds, runs the forecast-skill harness on each test
partition against a calibration artifact, and (when production fills are
available) wraps the production §4.1b/§4.2/§4.3 chain to reproduce binding
gate verdicts. Aggregates everything into a markdown report under
``kb4_audit/walk_forward_v2_report_<timestamp>.md``.

CLI
---
::

    python -m scripts.backtest.walk_forward_v2.drive \\
        --consolidated data/backtest/section4_gap_fill/consolidated.parquet \\
        --artifact     data/backtest/results/section4_unified_predictions.parquet \\
        --n_folds      5 \\
        --out          kb4_audit/walk_forward_v2_report.md

The driver is read-only against ``emos_edge.py``, ``conviction.py``, and
the v1 fitter source. It only reads the calibration artifact passed via
``--artifact``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .forecast_skill import ForecastSkillReport, compute_forecast_skill
from .trading_pnl import (
    DEFAULT_ALPHA_WEIGHTS,
    DEFAULT_FILLS,
    DEFAULT_SETTLEMENTS,
    TradingPnLReport,
    compute_trading_pnl,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Fold splitting
# ---------------------------------------------------------------------------


def make_rolling_origin_folds(
    dates: np.ndarray, n_folds: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rolling-origin folds, all roughly equal-sized test partitions.

    For each fold ``k`` (0-indexed):
      - test  = unique dates in slice ``[k·step, (k+1)·step)``
      - train = unique dates strictly *before* the test window

    Fold 0's training window is empty (cold start) — by convention we still
    include it so the harness can evaluate on the very first slice if the
    caller treats "fold 0" as a separate eyeball pass. Most callers should
    skip fold 0 when training is required.

    Returns a list of (train_idx, test_idx) tuples; indices into ``dates``.
    """
    if n_folds < 1:
        raise ValueError(f"n_folds must be ≥ 1, got {n_folds}")
    dates = np.asarray(dates)
    unique_dates = np.unique(dates)
    n_unique = len(unique_dates)
    if n_unique < n_folds:
        raise ValueError(
            f"n_folds={n_folds} but only {n_unique} unique dates — "
            "shrink n_folds or feed a longer corpus."
        )
    step = max(1, n_unique // n_folds)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        test_start = k * step
        test_end = n_unique if k == n_folds - 1 else (k + 1) * step
        if test_start >= n_unique:
            break
        test_dates = unique_dates[test_start:test_end]
        train_dates = unique_dates[:test_start]
        train_mask = np.isin(dates, train_dates) if len(train_dates) else np.zeros(len(dates), dtype=bool)
        test_mask = np.isin(dates, test_dates)
        folds.append((np.where(train_mask)[0], np.where(test_mask)[0]))
    return folds


def assert_no_leakage(
    folds: list[tuple[np.ndarray, np.ndarray]], dates: np.ndarray
) -> None:
    """Sanity check: no train and test fold ever overlap by date."""
    for k, (train_idx, test_idx) in enumerate(folds):
        train_dates = set(dates[train_idx].tolist())
        test_dates = set(dates[test_idx].tolist())
        overlap = train_dates & test_dates
        if overlap:
            raise AssertionError(
                f"Fold {k} has {len(overlap)} dates leaking from train into test: "
                f"{sorted(overlap)[:5]}..."
            )


# ---------------------------------------------------------------------------
# §4.3 binding-mode reproduction (wraps existing scripts)
# ---------------------------------------------------------------------------


def run_phase4_gate_reproduction(
    *,
    predictions_path: Path,
    fills_path: Path = DEFAULT_FILLS,
    settlements_path: Path = DEFAULT_SETTLEMENTS,
    alpha_weights_path: Path = DEFAULT_ALPHA_WEIGHTS,
    output_dir: Path,
) -> dict[str, Any]:
    """Run replay + aggregate + phase4 gate against a calibration artifact.

    Returns the parsed phase4_gate_report.json (a dict with ``gates`` and
    ``overall``). Used by Stage 1a to reproduce the §4.3 binding-mode
    failure documented in SESSION_PERSISTENT_LOG.md.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_path = output_dir / "replay_results.parquet"
    summary_path = output_dir / "replay_summary.json"
    per_fold_path = output_dir / "per_fold_metrics.parquet"
    per_fold_summary = output_dir / "per_fold_summary.json"
    gate_json = output_dir / "phase4_gate_report.json"
    gate_html = output_dir / "phase4_gate_report.html"
    gate_png = output_dir / "reliability_diagram.png"

    cmds = [
        [
            sys.executable,
            "-m",
            "scripts.backtest.replay_fills",
            "--fills",
            str(fills_path),
            "--settlements",
            str(settlements_path),
            "--predictions",
            str(predictions_path),
            "--alpha-weights",
            str(alpha_weights_path),
            "--output",
            str(replay_path),
            "--summary-output",
            str(summary_path),
            "--kelly-fraction",
            "0.30",
            "--min-edge",
            "0.05",
            "--fee-cents-per-contract",
            "1.0",
        ],
        [
            sys.executable,
            "-m",
            "scripts.backtest.aggregate_replay_by_fold",
            "--replay",
            str(replay_path),
            "--train-days",
            "30",
            "--test-days",
            "7",
            "--slide-days",
            "7",
            "--output",
            str(per_fold_path),
            "--summary",
            str(per_fold_summary),
        ],
        [
            sys.executable,
            "-m",
            "scripts.backtest.section4_phase4_gate",
            "--replay",
            str(replay_path),
            "--per-fold",
            str(per_fold_path),
            "--per-fold-summary",
            str(per_fold_summary),
            "--predictions",
            str(predictions_path),
            "--output-json",
            str(gate_json),
            "--output-html",
            str(gate_html),
            "--output-reliability-png",
            str(gate_png),
            "--hit-rate-threshold",
            "0.58",
            "--calibration-tolerance",
            "0.02",
            "--calibration-min-samples",
            "20",
            "--brier-relative-reduction",
            "0.15",
            "--ev-confidence-sigma",
            "2.0",
        ],
    ]
    for cmd in cmds:
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)

    with open(gate_json) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Per-fold orchestration
# ---------------------------------------------------------------------------


def run_walk_forward(
    consolidated: pd.DataFrame,
    artifact: pd.DataFrame,
    *,
    n_folds: int = 5,
    fitter: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Run forecast-skill on each test fold against ``artifact``.

    If ``fitter`` is supplied, it must take a training DataFrame (the
    consolidated rows for the train partition) and return a calibrated frame
    matching ``artifact``'s schema. When ``fitter`` is None we evaluate the
    passed-in artifact verbatim across all folds (the v1 reproduction case).
    """
    consolidated = consolidated.copy()
    consolidated["date"] = pd.to_datetime(consolidated["date"]).dt.strftime("%Y-%m-%d")
    dates = consolidated["date"].to_numpy()
    folds = make_rolling_origin_folds(dates, n_folds=n_folds)
    assert_no_leakage(folds, dates)

    fold_reports: list[ForecastSkillReport] = []
    fold_metadata: list[dict[str, Any]] = []
    for k, (train_idx, test_idx) in enumerate(folds):
        train_df = consolidated.iloc[train_idx]
        test_df = consolidated.iloc[test_idx]
        if fitter is not None and len(train_df) > 0:
            fold_artifact = fitter(train_df)
        else:
            fold_artifact = artifact
        report = compute_forecast_skill(test_df, fold_artifact, fold_idx=k)
        fold_reports.append(report)
        fold_metadata.append(
            {
                "fold_idx": k,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "test_start": test_df["date"].min() if len(test_df) else None,
                "test_end": test_df["date"].max() if len(test_df) else None,
            }
        )
    return {"folds": fold_reports, "metadata": fold_metadata}


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def render_markdown(
    *,
    consolidated_path: Path,
    artifact_path: Path,
    n_folds: int,
    walk_forward: dict[str, Any],
    pnl_report: TradingPnLReport | None,
    gate_reproduction: dict[str, Any] | None,
    timestamp: str,
) -> str:
    lines: list[str] = []
    lines.append(f"# Walk-Forward v2 — Stage 1a report — {timestamp}\n")
    lines.append(f"- consolidated: `{consolidated_path}`")
    lines.append(f"- calibration artifact: `{artifact_path}`")
    lines.append(f"- n_folds: {n_folds}")
    lines.append("")

    # Forecast-skill section
    lines.append("## Forecast skill (per fold)\n")
    lines.append("| fold | n_train | n_test | test_start | test_end | n_rows | join_loss | mean_CRPS |")
    lines.append("| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |")
    for meta, rep in zip(walk_forward["metadata"], walk_forward["folds"], strict=True):
        s = rep.summary
        lines.append(
            f"| {meta['fold_idx']} | {meta['n_train']} | {meta['n_test']} | "
            f"{meta['test_start']} | {meta['test_end']} | "
            f"{s.get('n_rows', 0)} | {s.get('join_loss', 0)} | "
            f"{s.get('overall_mean_crps', float('nan')):.4f} |"
        )
    lines.append("")

    # Coverage at PIs (last fold)
    if walk_forward["folds"]:
        last = walk_forward["folds"][-1]
        if not last.coverage.empty:
            lines.append("## Coverage at 50/80/90% PIs (last fold)\n")
            lines.append("| nominal | empirical | n |")
            lines.append("| ---: | ---: | ---: |")
            for _, row in last.coverage.iterrows():
                lines.append(
                    f"| {row['nominal']:.2f} | {row['empirical']:.4f} | {int(row['n'])} |"
                )
            lines.append("")

    # 0.0–0.1 decile diagnostic
    lines.append("## Diagnostic: 0.0–0.1 decile (per fold)\n")
    lines.append("| fold | n | mean_p_yes_model | empirical_hit_rate | gap |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for meta, rep in zip(walk_forward["metadata"], walk_forward["folds"], strict=True):
        d = rep.decile_0_to_0_1
        lines.append(
            f"| {meta['fold_idx']} | {d.get('n', 0)} | "
            f"{d.get('mean_p_yes_model')} | {d.get('empirical_hit_rate')} | "
            f"{d.get('gap')} |"
        )
    lines.append("")

    # PnL section
    lines.append("## Trading PnL (overall)\n")
    if pnl_report is None:
        lines.append("_PnL harness skipped (no production fills supplied)._\n")
    else:
        lines.append(f"- n_trades: {pnl_report.n_trades}")
        lines.append(f"- realized_pnl: ${pnl_report.realized_pnl:.2f}")
        lines.append(f"- mean_ev: {pnl_report.mean_ev:.6f}")
        lines.append(f"- sem: {pnl_report.sem_ev:.6f}")
        lines.append(f"- LCB-2σ: {pnl_report.lcb_2sigma_ev:.6f}")
        lines.append(f"- max_drawdown: ${pnl_report.max_drawdown:.2f}")
        lines.append("")

    # §4.3 binding-mode reproduction
    if gate_reproduction is not None:
        lines.append("## §4.3 binding-mode reproduction\n")
        gates = gate_reproduction.get("gates", {})
        overall = gate_reproduction.get("overall", {})
        lines.append(f"- overall verdict: **{overall.get('verdict')}**")
        for gname in (
            "gate_a_hit_rate",
            "gate_b_calibration",
            "gate_c_brier_reduction",
            "gate_d_fee_adjusted_ev",
        ):
            g = gates.get(gname, {})
            lines.append(f"  - **{gname}**: {g.get('verdict')} — {g.get('reason', '')}")
        lines.append("")
        lines.append("### Gate values for reproduction matching\n")
        ga = gates.get("gate_a_hit_rate", {})
        gb = gates.get("gate_b_calibration", {})
        gc = gates.get("gate_c_brier_reduction", {})
        gd = gates.get("gate_d_fee_adjusted_ev", {})
        lines.append("| gate | metric | value |")
        lines.append("| --- | --- | ---: |")
        lines.append(f"| a | hit rate at edge≥0.05 | {ga.get('value')} |")
        lines.append(
            f"| b | qualifying / failing deciles | "
            f"{gb.get('qualifying_decile_count')} / {gb.get('failing_decile_count')} |"
        )
        lines.append(f"| c | overall relative reduction | {gc.get('overall_relative_reduction')} |")
        lines.append(f"| d | mean EV | {gd.get('mean_ev')} |")
        lines.append(f"| d | LCB-2σ | {gd.get('lower_ci_2sigma')} |")
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Walk-Forward v2 driver — dual harness for KB4 EMOS rebuild.",
    )
    p.add_argument(
        "--consolidated",
        type=Path,
        required=True,
        help="Path to consolidated.parquet with [station, target, date, "
        "ensemble_mean, ensemble_std, obs].",
    )
    p.add_argument(
        "--artifact",
        type=Path,
        required=True,
        help="Path to calibration artifact (parquet with mu_cal/sigma_cal). "
        "For v1 reproduction, use section4_unified_predictions.parquet.",
    )
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Markdown report path. Defaults to kb4_audit/walk_forward_v2_report_<ts>.md.",
    )
    p.add_argument(
        "--reproduce-phase4-gate",
        action="store_true",
        help="Run replay + aggregate + phase4 gate to reproduce §4.3 binding numbers.",
    )
    p.add_argument(
        "--phase4-output-dir",
        type=Path,
        default=Path("data/backtest/results/walk_forward_v2_replay"),
    )
    p.add_argument(
        "--skip-pnl",
        action="store_true",
        help="Skip the trading-PnL harness (Stage 3+ requires Kalshi history).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    timestamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    consolidated = pd.read_parquet(args.consolidated)
    artifact = pd.read_parquet(args.artifact)

    walk_forward = run_walk_forward(
        consolidated, artifact, n_folds=args.n_folds, fitter=None
    )

    pnl_report: TradingPnLReport | None = None
    if not args.skip_pnl:
        try:
            pnl_report = compute_trading_pnl(predictions_path=args.artifact)
        except FileNotFoundError as exc:
            print(f"[walk_forward_v2] PnL harness skipped: {exc}")

    gate_reproduction: dict[str, Any] | None = None
    if args.reproduce_phase4_gate:
        gate_reproduction = run_phase4_gate_reproduction(
            predictions_path=args.artifact,
            output_dir=REPO_ROOT / args.phase4_output_dir,
        )

    md = render_markdown(
        consolidated_path=args.consolidated,
        artifact_path=args.artifact,
        n_folds=args.n_folds,
        walk_forward=walk_forward,
        pnl_report=pnl_report,
        gate_reproduction=gate_reproduction,
        timestamp=timestamp,
    )

    if args.out is None:
        out = REPO_ROOT.parent / "kb4_audit" / f"walk_forward_v2_report_{timestamp}.md"
    else:
        out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
