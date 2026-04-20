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
    compute_all_metrics,
    pit_values,
    reliability_diagram_data,
)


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
) -> dict:
    """Compute metrics for all station/target combinations.

    Args:
        input_dir: Directory containing ``predictions.parquet``.
        output_dir: Directory where ``metrics.json`` + ``report.html`` are written.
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

    # Write HTML report.
    _render_html_report(df, all_metrics, output_dir)

    return all_metrics


def _render_html_report(
    df: pd.DataFrame,
    all_metrics: dict,
    output_dir: Path,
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

    html = template.render(
        metrics=all_metrics,
        pit_charts=pit_charts,
        rel_charts=rel_charts,
        short_lead_rows=[],
        short_lead_summary_rows=[],
        short_lead_brier_cols=[],
    )

    report_path = output_dir / "report.html"
    report_path.write_text(html)
    logger.info("Saved HTML report to {}", report_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute backtest metrics.")
    parser.add_argument("--input-dir", default="data/backtest/results/stage1")
    parser.add_argument("--output-dir", default="data/backtest/reports/stage1")
    args = parser.parse_args()

    compute_metrics_all(
        Path(args.input_dir),
        Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
