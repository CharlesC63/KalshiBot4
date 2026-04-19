"""Compute verification metrics from backtest results parquet.

Reads the predictions parquet written by ``run_backtest.py`` and emits:
- ``metrics.json`` — all verification metrics per station/target.
- ``report.html`` — jinja2-rendered HTML report with embedded charts.

Usage
-----
::

    python scripts/backtest/compute_metrics.py \\
        --input-dir data/backtest/results/stage1 \\
        --output-dir data/backtest/reports/stage1
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from scripts.backtest.metrics import (
    brier_score,
    compute_all_metrics,
    crps_gaussian_batch,
    pit_values,
    reliability_diagram_data,
)

SHORT_LEAD_BRIER_THRESHOLDS: tuple[float, ...] = (0.0, 10.0, 20.0, 30.0)


def _load_predictions(input_dir: Path) -> pd.DataFrame:
    pred_path = input_dir / "predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"No predictions.parquet in {input_dir}")
    return pd.read_parquet(pred_path)


def _plot_pit_histogram(pit: np.ndarray, title: str = "PIT Histogram") -> str:
    """Return a base64-encoded PNG of a PIT histogram."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(pit, bins=10, range=(0, 1), density=True, color="steelblue", alpha=0.7)
        ax.axhline(1.0, color="red", linestyle="--", linewidth=1, label="Uniform")
        ax.set_xlabel("PIT Value")
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend(fontsize=8)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode()
    except ImportError:
        return ""


def _plot_reliability(
    rel: dict,
    threshold: float = 80.0,
) -> str:
    """Return a base64-encoded PNG of a reliability diagram."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fp = rel["forecast_prob"]
        of = rel["observed_freq"]
        valid = [(f, o) for f, o in zip(fp, of, strict=False) if not (isinstance(o, float) and np.isnan(o))]
        if not valid:
            return ""
        fp_v, of_v = zip(*valid, strict=False)

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect")
        ax.scatter(fp_v, of_v, color="steelblue", s=30)
        ax.plot(fp_v, of_v, color="steelblue", linewidth=1)
        ax.set_xlabel("Forecast Probability")
        ax.set_ylabel("Observed Frequency")
        ax.set_title(f"Reliability Diagram (>{threshold}°F)")
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode()
    except ImportError:
        return ""


def compute_metrics_from_df(df: pd.DataFrame) -> dict:
    """Compute all metrics for a single (station, target) slice."""
    valid = df.dropna(subset=["mu_cal", "sigma_cal", "obs"])
    if valid.empty:
        return {}

    mus = valid["mu_cal"].values
    sigmas = valid["sigma_cal"].values
    obs = valid["obs"].values
    fams = valid["distribution_family"].values if "distribution_family" in valid.columns else None
    metrics = compute_all_metrics(mus, sigmas, obs, distribution_families=fams)

    pit = pit_values(mus, sigmas, obs)
    metrics["pit_histogram_b64"] = _plot_pit_histogram(pit)

    rel = reliability_diagram_data(mus, sigmas, obs, threshold=80.0)
    metrics["reliability_b64"] = _plot_reliability(rel, threshold=80.0)
    metrics["reliability_data"] = rel

    return metrics


def compute_metrics_all(
    input_dir: Path,
    output_dir: Path,
    short_lead_predictions: pd.DataFrame | None = None,
    hf_asos_obs: pd.DataFrame | None = None,
    short_lead_hours: int = 3,
) -> dict:
    """Compute metrics for all station/target combinations.

    Args:
        input_dir: Directory containing ``predictions.parquet``.
        output_dir: Directory where ``metrics.json`` + ``report.html`` are written.
        short_lead_predictions: Optional short-lead forecast DataFrame
            (see :func:`compute_short_lead_crps`). When provided with
            ``hf_asos_obs``, an additional "Short-lead CRPS vs HF-ASOS"
            section is rendered.
        hf_asos_obs: Optional HF-ASOS observation DataFrame.
        short_lead_hours: Lead cutoff passed through to
            :func:`compute_short_lead_crps`.
    """
    df = _load_predictions(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: dict = {"by_station_target": {}, "overall": {}}

    all_mus, all_sigmas, all_obs = [], [], []
    all_families: list = []

    for station in df["station"].unique():
        for target in df["target"].unique():
            mask = (df["station"] == station) & (df["target"] == target)
            slice_df = df[mask]
            if slice_df.empty:
                continue

            key = f"{station}/{target}"
            m = compute_metrics_from_df(slice_df)
            # Remove non-JSON-serialisable b64 strings from the metrics JSON
            # (they go into the HTML report separately).
            m_clean = {k: v for k, v in m.items() if not k.endswith("_b64")}
            all_metrics["by_station_target"][key] = m_clean

            valid = slice_df.dropna(subset=["mu_cal", "sigma_cal", "obs"])
            all_mus.append(valid["mu_cal"].values)
            all_sigmas.append(valid["sigma_cal"].values)
            all_obs.append(valid["obs"].values)
            if "distribution_family" in valid.columns:
                all_families.append(valid["distribution_family"].values)

            logger.info("{}: CRPS={:.4f}", key, m_clean.get("crps", float("nan")))

    if all_mus:
        mus_all = np.concatenate(all_mus)
        sigmas_all = np.concatenate(all_sigmas)
        obs_all = np.concatenate(all_obs)
        fams_all = np.concatenate(all_families) if all_families else None
        overall = compute_all_metrics(
            mus_all, sigmas_all, obs_all, distribution_families=fams_all
        )
        m_clean_overall = {k: v for k, v in overall.items() if not k.endswith("_b64")}
        all_metrics["overall"] = m_clean_overall
        logger.info("Overall CRPS: {:.4f}", m_clean_overall.get("crps", float("nan")))

    # Write metrics JSON.
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    logger.info("Saved metrics to {}", metrics_path)

    # Optional short-lead CRPS vs HF-ASOS truth.
    short_lead_df: pd.DataFrame | None = None
    short_lead_summary: pd.DataFrame | None = None
    if short_lead_predictions is not None and hf_asos_obs is not None:
        short_lead_df = compute_short_lead_crps(
            short_lead_predictions, hf_asos_obs, lead_hours=short_lead_hours
        )
        short_lead_summary = short_lead_stage_summary(short_lead_df)
        all_metrics["short_lead_crps"] = short_lead_df.to_dict(orient="records")
        all_metrics["short_lead_summary"] = short_lead_summary.to_dict(orient="records")

        # Re-write metrics JSON to include short-lead data.
        with metrics_path.open("w") as f:
            json.dump(all_metrics, f, indent=2, default=str)

    # Write HTML report.
    _render_html_report(
        df,
        all_metrics,
        output_dir,
        short_lead_df=short_lead_df,
        short_lead_summary=short_lead_summary,
    )

    return all_metrics


# ---------------------------------------------------------------------------
# Short-lead CRPS against HF-ASOS 2-min truth
# ---------------------------------------------------------------------------


def compute_short_lead_crps(
    predictions: pd.DataFrame,
    hf_asos_obs: pd.DataFrame,
    lead_hours: int = 3,
    tolerance: pd.Timedelta | None = None,
    brier_thresholds: tuple[float, ...] = SHORT_LEAD_BRIER_THRESHOLDS,
) -> pd.DataFrame:
    """CRPS and Brier-at-strikes for short-lead forecasts vs HF-ASOS truth.

    Joins each forecast (``forecast_time_utc`` + ``lead_hours``) to the
    nearest HF-ASOS observation at the valid time, using
    :func:`pandas.merge_asof` with a ``\u00b12min`` tolerance. Predictions
    with a lead greater than ``lead_hours`` are dropped.

    Args:
        predictions: DataFrame with columns ``station``, ``forecast_time_utc``,
            ``lead_hours``, ``mu``, ``sigma``, and optionally ``stage``.
            ``forecast_time_utc`` must be tz-aware (or ISO-8601 parseable).
        hf_asos_obs: DataFrame with columns ``station``, ``timestamp_utc``,
            and ``air_temp_c``. The target observation column is
            ``air_temp_c`` to match the HF-ASOS backfill schema.
        lead_hours: Maximum lead in hours to include (inclusive).
        tolerance: Asof-join tolerance. Defaults to 2 minutes.
        brier_thresholds: Temperature thresholds (same units as obs) at
            which to report Brier scores.

    Returns:
        DataFrame with one row per ``(station, stage)`` group containing:
        ``station``, ``stage``, ``n``, ``crps``, and one
        ``brier_{threshold}`` column per entry in ``brier_thresholds``.
    """
    empty = pd.DataFrame(
        columns=["station", "stage", "n", "crps"]
        + [f"brier_{t:g}" for t in brier_thresholds]
    )
    if predictions is None or predictions.empty or hf_asos_obs is None or hf_asos_obs.empty:
        return empty

    tol = tolerance if tolerance is not None else pd.Timedelta("2min")

    preds = predictions.copy()
    preds["forecast_time_utc"] = pd.to_datetime(preds["forecast_time_utc"], utc=True)
    preds = preds[preds["lead_hours"] <= lead_hours].copy()
    if preds.empty:
        return empty
    preds["valid_time_utc"] = preds["forecast_time_utc"] + pd.to_timedelta(
        preds["lead_hours"], unit="h"
    )
    if "stage" not in preds.columns:
        preds["stage"] = "default"

    obs = hf_asos_obs.copy()
    obs["timestamp_utc"] = pd.to_datetime(obs["timestamp_utc"], utc=True)
    obs = obs[["station", "timestamp_utc", "air_temp_c"]].dropna(subset=["air_temp_c"])

    # merge_asof requires sort by the "on" column.
    preds_sorted = preds.sort_values("valid_time_utc")
    obs_sorted = obs.sort_values("timestamp_utc")

    merged = pd.merge_asof(
        preds_sorted,
        obs_sorted,
        left_on="valid_time_utc",
        right_on="timestamp_utc",
        by="station",
        direction="nearest",
        tolerance=tol,
    )
    merged = merged.dropna(subset=["air_temp_c", "mu", "sigma"])
    if merged.empty:
        return empty

    rows: list[dict] = []
    for (station, stage), grp in merged.groupby(["station", "stage"], sort=True):
        mus = grp["mu"].to_numpy(dtype=float)
        sigmas = grp["sigma"].to_numpy(dtype=float)
        obs_vals = grp["air_temp_c"].to_numpy(dtype=float)
        crps_vals = crps_gaussian_batch(mus, sigmas, obs_vals)
        # ``brier_score`` keys thresholds as ``f"{t}F"`` verbatim; mirror that.
        brier = brier_score(mus, sigmas, obs_vals, list(brier_thresholds))

        row: dict = {
            "station": station,
            "stage": stage,
            "n": len(grp),
            "crps": float(np.mean(crps_vals)),
        }
        for t in brier_thresholds:
            brier_key = f"{t}F"
            row[f"brier_{t:g}"] = float(brier.get(brier_key, float("nan")))
        rows.append(row)

    return pd.DataFrame(rows)


def short_lead_stage_summary(short_lead_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ``compute_short_lead_crps`` output to a per-stage summary.

    Returns columns ``stage``, ``n_stations``, ``n``, ``crps`` (mean weighted
    by sample count), plus mean of each Brier column.
    """
    if short_lead_df is None or short_lead_df.empty:
        return pd.DataFrame(columns=["stage", "n_stations", "n", "crps"])
    brier_cols = [c for c in short_lead_df.columns if c.startswith("brier_")]
    rows: list[dict] = []
    for stage, grp in short_lead_df.groupby("stage", sort=True):
        n_total = int(grp["n"].sum())
        weights = grp["n"].to_numpy(dtype=float)
        crps_mean = (
            float((grp["crps"].to_numpy(dtype=float) * weights).sum() / max(n_total, 1))
            if n_total > 0
            else float("nan")
        )
        row: dict = {
            "stage": stage,
            "n_stations": len(grp),
            "n": n_total,
            "crps": crps_mean,
        }
        for col in brier_cols:
            vals = grp[col].to_numpy(dtype=float)
            w_sum = float((vals * weights).sum() / max(n_total, 1)) if n_total > 0 else float("nan")
            row[col] = w_sum
        rows.append(row)
    return pd.DataFrame(rows)


def _render_html_report(
    df: pd.DataFrame,
    all_metrics: dict,
    output_dir: Path,
    short_lead_df: pd.DataFrame | None = None,
    short_lead_summary: pd.DataFrame | None = None,
) -> None:
    """Render HTML report using jinja2 template."""
    try:
        from jinja2 import Environment, FileSystemLoader
    except ImportError:
        logger.warning("jinja2 not available; skipping HTML report.")
        return

    template_dir = Path(__file__).parent
    env = Environment(loader=FileSystemLoader(str(template_dir)))
    try:
        template = env.get_template("report_template.html")
    except Exception:
        logger.warning("report_template.html not found; skipping HTML report.")
        return

    # Build per-station PIT chart b64 strings.
    pit_charts: dict[str, str] = {}
    rel_charts: dict[str, str] = {}
    for station in df["station"].unique():
        for target in df["target"].unique():
            mask = (df["station"] == station) & (df["target"] == target)
            slice_df = df[mask].dropna(subset=["mu_cal", "sigma_cal", "obs"])
            if slice_df.empty:
                continue
            key = f"{station}/{target}"
            pit = pit_values(
                slice_df["mu_cal"].values,
                slice_df["sigma_cal"].values,
                slice_df["obs"].values,
            )
            pit_charts[key] = _plot_pit_histogram(pit, title=f"PIT {key}")
            rel = reliability_diagram_data(
                slice_df["mu_cal"].values,
                slice_df["sigma_cal"].values,
                slice_df["obs"].values,
            )
            rel_charts[key] = _plot_reliability(rel)

    short_lead_rows: list[dict] = []
    short_lead_summary_rows: list[dict] = []
    short_lead_brier_cols: list[str] = []
    if short_lead_df is not None and not short_lead_df.empty:
        short_lead_rows = short_lead_df.to_dict(orient="records")
        short_lead_brier_cols = [
            c for c in short_lead_df.columns if c.startswith("brier_")
        ]
    if short_lead_summary is not None and not short_lead_summary.empty:
        short_lead_summary_rows = short_lead_summary.to_dict(orient="records")

    html = template.render(
        metrics=all_metrics,
        pit_charts=pit_charts,
        rel_charts=rel_charts,
        short_lead_rows=short_lead_rows,
        short_lead_summary_rows=short_lead_summary_rows,
        short_lead_brier_cols=short_lead_brier_cols,
    )

    report_path = output_dir / "report.html"
    report_path.write_text(html)
    logger.info("Saved HTML report to {}", report_path)


def _load_hf_asos_dataset(path: Path) -> pd.DataFrame:
    """Load an HF-ASOS dataset, supporting both a single parquet file and the
    partitioned ``station=X/date=Y`` layout produced by
    ``backfill_hf_asos.py``.
    """
    if path.is_file():
        return pd.read_parquet(path)
    # Partitioned layout — pandas/pyarrow can read it by scanning all files.
    parts = sorted(path.glob("station=*/date=*/data.parquet"))
    if not parts:
        return pd.DataFrame(columns=["station", "timestamp_utc", "air_temp_c"])
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute backtest metrics.")
    parser.add_argument("--input-dir", default="data/backtest/results/stage1")
    parser.add_argument("--output-dir", default="data/backtest/reports/stage1")
    parser.add_argument(
        "--short-lead-predictions",
        default=None,
        help="Optional parquet path with short-lead forecasts "
        "(columns: station, forecast_time_utc, lead_hours, mu, sigma[, stage]).",
    )
    parser.add_argument(
        "--hf-asos-dir",
        default=None,
        help="Optional HF-ASOS dataset path (file or partitioned dir). "
        "Used for the short-lead CRPS section.",
    )
    parser.add_argument("--short-lead-hours", type=int, default=3)
    args = parser.parse_args()

    short_lead_predictions = None
    hf_asos_obs = None
    if args.short_lead_predictions and args.hf_asos_dir:
        short_lead_predictions = pd.read_parquet(args.short_lead_predictions)
        hf_asos_obs = _load_hf_asos_dataset(Path(args.hf_asos_dir))

    compute_metrics_all(
        Path(args.input_dir),
        Path(args.output_dir),
        short_lead_predictions=short_lead_predictions,
        hf_asos_obs=hf_asos_obs,
        short_lead_hours=args.short_lead_hours,
    )


if __name__ == "__main__":
    main()
