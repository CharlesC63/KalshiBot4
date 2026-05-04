"""Tests for ``scripts/calibration/v4_validate_pathb.py``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


def _load_module():
    repo_root = Path(__file__).resolve().parents[3]
    # Ensure parent v4_validate is loadable first (pathb imports it).
    sys.path.insert(0, str(repo_root))
    path = repo_root / "scripts" / "calibration" / "v4_validate_pathb.py"
    spec = importlib.util.spec_from_file_location("v4_validate_pathb", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v4_validate_pathb"] = mod
    spec.loader.exec_module(mod)
    return mod


pathb = _load_module()


def test_bootstrap_ci_v4_strictly_better_passes():
    """When v4 CRPS is strictly lower than prod every day, CI lower > 0."""
    rng = np.random.default_rng(7)
    crps_prod = rng.uniform(1.0, 1.5, size=14)
    # v4 is 20% better, with small per-day noise that doesn't cross zero.
    crps_v4 = crps_prod * 0.80 + rng.normal(0.0, 0.01, size=14)
    mean, lo, hi, med = pathb._bootstrap_improvement_ci(crps_v4, crps_prod, n_boot=1000)
    assert lo > 0.0
    assert mean > 0.0
    assert med > 0.0
    assert hi > lo


def test_bootstrap_ci_v4_equals_prod_fails():
    """When v4 == prod, CI lower must NOT exceed 0."""
    rng = np.random.default_rng(7)
    crps_prod = rng.uniform(1.0, 1.5, size=14)
    crps_v4 = crps_prod.copy()
    mean, lo, _hi, _med = pathb._bootstrap_improvement_ci(crps_v4, crps_prod, n_boot=1000)
    assert abs(mean) < 1e-6
    # CI bounds bracket zero or are at zero.
    assert lo <= 0.0


def test_bootstrap_ci_v4_strictly_worse_fails():
    """When v4 is strictly worse than prod every day, CI lower < 0."""
    rng = np.random.default_rng(7)
    crps_prod = rng.uniform(1.0, 1.5, size=14)
    crps_v4 = crps_prod * 1.20  # 20% worse
    mean, lo, hi, _med = pathb._bootstrap_improvement_ci(crps_v4, crps_prod, n_boot=1000)
    assert mean < 0.0
    assert lo < 0.0
    assert hi < 0.0


def test_bootstrap_ci_handles_empty():
    out = pathb._bootstrap_improvement_ci(np.array([]), np.array([]), n_boot=100)
    assert all(np.isnan(out))


def test_ks_pit_uniform_passes_for_uniform_data():
    rng = np.random.default_rng(0)
    pit = rng.uniform(0.0, 1.0, size=2000)
    _stat, p = pathb._ks_pit_uniform(pit)
    assert p > 0.05  # cannot reject uniformity


def test_ks_pit_uniform_rejects_non_uniform_data():
    rng = np.random.default_rng(0)
    pit = rng.beta(0.3, 0.3, size=2000)  # U-shaped
    _stat, p = pathb._ks_pit_uniform(pit)
    assert p < 0.01


def test_summarise_verdict_pass_at_10():
    pairs = [
        {
            "ship_decision": "PASS",
            "median_improvement_pct": 10.0,
            "gates": {
                "crps_bootstrap_ci_above_zero": True,
                "hit_rate_58pct": True,
                "calibration_ks_pvalue": True,
                "fee_ev_2sigma": None,
            },
        }
    ] * 10 + [
        {
            "ship_decision": "FAIL",
            "median_improvement_pct": -5.0,
            "gates": {
                "crps_bootstrap_ci_above_zero": False,
                "hit_rate_58pct": True,
                "calibration_ks_pvalue": True,
                "fee_ev_2sigma": None,
            },
        }
    ] * 20
    s = pathb._summarise(pairs)
    assert s["all_gates_pass"] == 10
    assert s["verdict"] == "PASS"
    assert s["regressions_vs_prod"] == 20


def test_summarise_verdict_partial_at_5():
    pairs = [
        {
            "ship_decision": "PASS",
            "median_improvement_pct": 8.0,
            "gates": {
                "crps_bootstrap_ci_above_zero": True,
                "hit_rate_58pct": True,
                "calibration_ks_pvalue": True,
                "fee_ev_2sigma": None,
            },
        }
    ] * 5 + [
        {
            "ship_decision": "FAIL",
            "median_improvement_pct": 2.0,
            "gates": {
                "crps_bootstrap_ci_above_zero": False,
                "hit_rate_58pct": True,
                "calibration_ks_pvalue": False,
                "fee_ev_2sigma": None,
            },
        }
    ] * 25
    s = pathb._summarise(pairs)
    assert s["all_gates_pass"] == 5
    assert s["verdict"] == "PARTIAL"


def test_summarise_verdict_fail_at_3():
    pairs = [
        {
            "ship_decision": "PASS",
            "median_improvement_pct": 8.0,
            "gates": {
                "crps_bootstrap_ci_above_zero": True,
                "hit_rate_58pct": True,
                "calibration_ks_pvalue": True,
                "fee_ev_2sigma": None,
            },
        }
    ] * 3 + [
        {
            "ship_decision": "FAIL",
            "median_improvement_pct": -10.0,
            "gates": {
                "crps_bootstrap_ci_above_zero": False,
                "hit_rate_58pct": False,
                "calibration_ks_pvalue": False,
                "fee_ev_2sigma": None,
            },
        }
    ] * 27
    s = pathb._summarise(pairs)
    assert s["all_gates_pass"] == 3
    assert s["verdict"] == "FAIL"


def test_render_md_marks_freeze_when_fail():
    payload = {
        "validated_at": "2026-05-04T00:00:00Z",
        "holdout_end_date": "2026-04-17",
        "holdout_window_days": 14,
        "fill_window_days": 30,
        "n_bootstrap": 1000,
        "pairs": [],
        "summary": {
            "total_pairs": 30, "all_gates_pass": 1,
            "fail_crps_bootstrap": 25, "fail_hit_rate": 12,
            "fail_calibration_ks": 28, "fail_ev": None,
            "regressions_vs_prod": 18,
            "median_of_medians_improvement_pct": -8.4,
            "verdict": "FAIL",
        },
    }
    md = pathb._render_md(payload)
    assert "FREEZE" in md
    assert "Path B" in md
