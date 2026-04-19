"""Tests for ``scripts/backtest/compare_to_baseline.py``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.backtest.compare_to_baseline import (
    _extract_scalar_brier,
    compare_metrics,
    main,
    update_baseline,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "backtest" / "compare_to_baseline.py"


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2))


def _baseline(crps: float = 0.80, brier: float = 0.02) -> dict:
    return {
        "baseline_id": "test",
        "overall": {"crps": crps, "brier": brier},
        "by_station_target": {
            "KNYC/max": {"crps": crps, "brier": brier},
        },
        "tolerances": {"crps_fractional": 0.05, "brier_absolute": 0.02},
    }


def _metrics(crps: float = 0.80, brier: float = 0.02) -> dict:
    return {
        "overall": {"crps": crps, "brier": brier},
        "by_station_target": {
            "KNYC/max": {"crps": crps, "brier": brier},
        },
    }


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_pass_within_tolerance(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    metrics_path = tmp_path / "metrics.json"
    _write_json(baseline_path, _baseline(crps=0.80, brier=0.02))
    # +4 % CRPS, +0.01 Brier — both within defaults.
    _write_json(metrics_path, _metrics(crps=0.832, brier=0.03))

    rc = main(
        [
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
            "--tolerance-crps",
            "0.05",
            "--tolerance-brier",
            "0.02",
        ]
    )
    assert rc == 0


def test_fail_exceeds_crps_tolerance(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    baseline_path = tmp_path / "baseline.json"
    metrics_path = tmp_path / "metrics.json"
    _write_json(baseline_path, _baseline(crps=0.80, brier=0.02))
    # +10 % CRPS — exceeds 5 % tolerance.
    _write_json(metrics_path, _metrics(crps=0.88, brier=0.02))

    rc = main(
        [
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
            "--tolerance-crps",
            "0.05",
            "--tolerance-brier",
            "0.02",
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "crps" in err.lower()
    assert "FAIL" in err


def test_fail_exceeds_brier_tolerance(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    baseline_path = tmp_path / "baseline.json"
    metrics_path = tmp_path / "metrics.json"
    _write_json(baseline_path, _baseline(crps=0.80, brier=0.02))
    # +0.05 Brier — exceeds 0.02 tolerance. CRPS unchanged.
    _write_json(metrics_path, _metrics(crps=0.80, brier=0.07))

    rc = main(
        [
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
            "--tolerance-crps",
            "0.05",
            "--tolerance-brier",
            "0.02",
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "brier" in err.lower()
    assert "FAIL" in err


def test_update_flag_writes_baseline(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    metrics_path = tmp_path / "metrics.json"
    original = _baseline(crps=0.80, brier=0.02)
    original["created_utc"] = "2020-01-01T00:00:00Z"
    _write_json(baseline_path, original)
    _write_json(metrics_path, _metrics(crps=0.65, brier=0.05))

    rc = main(
        [
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
            "--update",
        ]
    )
    assert rc == 0

    rewritten = json.loads(baseline_path.read_text())
    # Metric blocks updated.
    assert rewritten["overall"]["crps"] == pytest.approx(0.65)
    assert rewritten["overall"]["brier"] == pytest.approx(0.05)
    assert rewritten["by_station_target"]["KNYC/max"]["crps"] == pytest.approx(0.65)
    # Preserved preamble.
    assert rewritten["baseline_id"] == "test"
    assert rewritten["created_utc"] == "2020-01-01T00:00:00Z"
    assert rewritten["tolerances"] == {
        "crps_fractional": 0.05,
        "brier_absolute": 0.02,
    }
    # Git-friendly: sorted keys, indent=2, trailing newline.
    raw = baseline_path.read_text()
    assert raw.endswith("\n")
    # Top-level keys appear in alphabetical order when sort_keys=True.
    top_keys = [line.split('"')[1] for line in raw.splitlines() if line.startswith('  "')]
    assert top_keys == sorted(top_keys)


def test_missing_baseline_file(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    metrics_path = tmp_path / "metrics.json"
    _write_json(metrics_path, _metrics())
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--metrics",
                str(metrics_path),
                "--baseline",
                str(tmp_path / "does_not_exist.json"),
            ]
        )
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "not found" in err.lower()
    assert "baseline" in err.lower()


def test_by_station_drift(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Per-(station, target) drift is caught when the baseline lists it."""
    baseline_path = tmp_path / "baseline.json"
    metrics_path = tmp_path / "metrics.json"

    baseline = {
        "overall": {"crps": 0.80, "brier": 0.02},
        "by_station_target": {
            "KNYC/max": {"crps": 0.80, "brier": 0.02},
            "KNYC/min": {"crps": 0.70, "brier": 0.02},
        },
    }
    # Overall unchanged but KNYC/min drifts +10 %.
    metrics = {
        "overall": {"crps": 0.80, "brier": 0.02},
        "by_station_target": {
            "KNYC/max": {"crps": 0.80, "brier": 0.02},
            "KNYC/min": {"crps": 0.77, "brier": 0.02},
        },
    }
    _write_json(baseline_path, baseline)
    _write_json(metrics_path, metrics)

    rc = main(
        [
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
            "--tolerance-crps",
            "0.05",
            "--tolerance-brier",
            "0.02",
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "KNYC/min" in err


def test_brier_scores_fallback() -> None:
    """Scalar Brier is derived as mean of ``brier_scores`` when absent."""
    section = {
        "brier_scores": {"70F": 0.01, "80F": 0.03, "90F": 0.02},
    }
    v = _extract_scalar_brier(section)
    assert v is not None
    assert v == pytest.approx(0.02)


def test_compare_metrics_returns_structured_lists() -> None:
    failures, passes = compare_metrics(
        metrics=_metrics(crps=0.80, brier=0.02),
        baseline=_baseline(crps=0.80, brier=0.02),
        tolerance_crps=0.05,
        tolerance_brier=0.02,
    )
    assert failures == []
    # overall.crps + overall.brier + one by_station entry.
    assert len(passes) == 3


def test_update_baseline_helper_preserves_non_metric_fields(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline = _baseline(crps=0.80, brier=0.02)
    baseline["baseline_id"] = "keep-me"
    baseline["source"] = "fixture"
    _write_json(baseline_path, baseline)
    metrics = _metrics(crps=0.55, brier=0.01)
    rewritten = update_baseline(baseline_path, metrics, baseline)
    assert rewritten["baseline_id"] == "keep-me"
    assert rewritten["source"] == "fixture"
    assert rewritten["overall"]["crps"] == pytest.approx(0.55)


# ---------------------------------------------------------------------------
# Subprocess smoke: exits 0/1 at the OS level.
# ---------------------------------------------------------------------------


def test_cli_exit_zero_when_clean(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    metrics_path = tmp_path / "metrics.json"
    _write_json(baseline_path, _baseline(crps=0.80, brier=0.02))
    _write_json(metrics_path, _metrics(crps=0.80, brier=0.02))
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_exit_one_when_drift(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    metrics_path = tmp_path / "metrics.json"
    _write_json(baseline_path, _baseline(crps=0.80, brier=0.02))
    _write_json(metrics_path, _metrics(crps=0.90, brier=0.02))
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 1
    assert "FAIL" in proc.stderr
