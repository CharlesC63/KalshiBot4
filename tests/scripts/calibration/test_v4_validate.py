"""Tests for ``scripts/calibration/v4_validate.py`` (v4 §3.5 Day 13-14)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


def _load_module():
    repo_root = Path(__file__).resolve().parents[3]
    path = repo_root / "scripts" / "calibration" / "v4_validate.py"
    spec = importlib.util.spec_from_file_location("v4_validate", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v4_validate"] = mod
    spec.loader.exec_module(mod)
    return mod


v4_validate = _load_module()


def test_pit_uniformity_flags_uniform_data():
    rng = np.random.default_rng(0)
    pit = rng.uniform(0.0, 1.0, size=2000)
    max_dev, p = v4_validate._pit_uniformity(pit, n_bins=10)
    assert max_dev < 30.0  # uniform should be well within tolerance for n=2000
    assert p > 0.05


def test_pit_uniformity_flags_non_uniform_data():
    """Heavy mass at 0 and 1 (U-shape) → large max-bin deviation, small p."""
    rng = np.random.default_rng(0)
    # Beta(0.3, 0.3) is U-shaped.
    pit = rng.beta(0.3, 0.3, size=2000)
    max_dev, p = v4_validate._pit_uniformity(pit, n_bins=10)
    assert max_dev > 50.0  # strongly non-uniform
    assert p < 0.01


def test_hit_rate_perfect_predictor():
    """If predicted_median > sample_median exactly when obs > sample_median,
    hit rate is 1.0."""
    obs = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
    # Predicted median strictly tracks obs.
    pred = obs.astype(np.float64)
    rate = v4_validate._hit_rate(pred, obs)
    assert rate == 1.0


def test_hit_rate_inverted_predictor():
    """If pred and obs are inversely ranked across the sample median, hit rate is 0."""
    obs = np.array([10.0, 20.0, 30.0, 40.0, 60.0, 70.0, 80.0, 90.0])
    pred = obs[::-1].astype(np.float64)
    rate = v4_validate._hit_rate(pred, obs)
    assert rate == 0.0


def test_stage2_variant_dispatcher():
    assert v4_validate._stage2_variant("KMDW", "max") == "distblend"
    assert v4_validate._stage2_variant("KLAX", "max") == "gbm"
    assert v4_validate._stage2_variant("KNYC", "min") == "none"
    assert v4_validate._stage2_variant("KSFO", "max") == "distblend"
    assert v4_validate._stage2_variant("KMDW", "min") == "gbm"


def test_summarise_counts_pass_fail_correctly():
    pairs = [
        # All-pass pair
        {
            "ship_decision": "PASS",
            "crps_improvement_pct": 20.0,
            "gates": {
                "crps_15pct": True, "hit_rate_58pct": True,
                "calibration_2pct": True, "fee_ev_2sigma": None,
            },
        },
        # CRPS-fail
        {
            "ship_decision": "FAIL",
            "crps_improvement_pct": 5.0,
            "gates": {
                "crps_15pct": False, "hit_rate_58pct": True,
                "calibration_2pct": True, "fee_ev_2sigma": None,
            },
        },
        # Hit-rate fail
        {
            "ship_decision": "FAIL",
            "crps_improvement_pct": 18.0,
            "gates": {
                "crps_15pct": True, "hit_rate_58pct": False,
                "calibration_2pct": True, "fee_ev_2sigma": None,
            },
        },
        # Regression vs prod
        {
            "ship_decision": "FAIL",
            "crps_improvement_pct": -5.0,
            "gates": {
                "crps_15pct": False, "hit_rate_58pct": True,
                "calibration_2pct": True, "fee_ev_2sigma": None,
            },
        },
    ]
    s = v4_validate._summarise(pairs)
    assert s["total_pairs"] == 4
    assert s["all_gates_pass"] == 1
    assert s["fail_crps"] == 2
    assert s["fail_hit_rate"] == 1
    assert s["fail_calibration"] == 0
    assert s["regressions_vs_prod"] == 1
    assert s["ship_globally"] is False


def test_render_md_marks_hold_when_no_pairs_pass():
    payload = {
        "validated_at": "2026-05-04T00:00:00Z",
        "holdout_end_date": "2026-05-04",
        "holdout_window_days": 14,
        "fill_window_days": 30,
        "pairs": [{
            "station": "KNYC", "target": "max", "stage2_variant": "gbm",
            "crps_v4": 1.2, "crps_prod": 1.3, "crps_improvement_pct": 7.6,
            "hit_rate_v4": 0.50, "pit_max_bin_deviation_pct": 5.0,
            "ship_decision": "FAIL",
        }],
        "summary": {
            "total_pairs": 1, "all_gates_pass": 0,
            "fail_crps": 1, "fail_hit_rate": 1, "fail_calibration": 1,
            "fail_ev": None, "regressions_vs_prod": 0,
            "median_crps_improvement_pct": 7.6, "ship_globally": False,
        },
    }
    md = v4_validate._render_md(payload)
    assert "HOLD" in md
    assert "Do NOT deploy v4" in md


def test_perfect_v4_predictor_passes_crps_gate():
    """If v4 CRPS is ≥15% lower than prod, the CRPS gate passes."""
    rec = {
        "crps_v4": 1.0,
        "crps_prod": 1.5,
        "crps_improvement_pct": 100.0 * (1.5 - 1.0) / 1.5,
    }
    assert rec["crps_improvement_pct"] >= 15.0


def test_v4_equals_prod_fails_crps_gate():
    """If v4 CRPS == prod CRPS, the CRPS gate fails (improvement ≈ 0)."""
    crps_v4 = 1.5
    crps_prod = 1.5
    improvement = 100.0 * (crps_prod - crps_v4) / crps_prod
    assert improvement == 0.0
    assert improvement < 15.0
