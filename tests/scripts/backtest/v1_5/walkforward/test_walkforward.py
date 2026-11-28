"""Unit + smoke tests for the EMOS v1.5 walk-forward harness.

DOES NOT exercise the production trading bot. Reads only deterministic
synthetic frames built in-test, so the suite is independent of S3 and
of the in-flight 5-yr ingestion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm  # type: ignore[import-not-found]

from scripts.backtest.v1_5.walkforward import compare_v1_v15 as cmp_mod
from scripts.backtest.v1_5.walkforward import run_walkforward as wf


# ---------------------------------------------------------------------------
# Fold loader
# ---------------------------------------------------------------------------


def test_load_folds_real_file_has_five_plus():
    """Production folds.yaml resolves to ≥ 5 mandatory folds."""
    folds_path = (
        Path(__file__).resolve().parents[5]
        / "scripts/backtest/v1_5/walkforward/folds.yaml"
    )
    folds = wf.load_folds(folds_path)
    mandatory = [f for f in folds if not f.optional]
    assert len(mandatory) >= 5, (
        f"folds.yaml must define ≥5 mandatory folds; got {len(mandatory)}"
    )
    # All ids unique.
    assert len({f.id for f in folds}) == len(folds)
    # PNW heat dome fold is present.
    assert any("2021" in f.id for f in mandatory)


def test_load_folds_invalid_missing_keys(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "folds:\n"
        "  - id: f1\n"
        "    train_start: 2020-01-01\n"
        # missing train_end / test_start / test_end / regime_label
    )
    with pytest.raises(ValueError, match="missing keys"):
        wf.load_folds(bad)


def test_load_folds_invalid_date_order(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "folds:\n"
        "  - id: f1\n"
        "    regime_label: x\n"
        "    train_start: 2021-06-01\n"
        "    train_end: 2020-01-01\n"
        "    test_start: 2022-01-01\n"
        "    test_end: 2022-12-31\n"
    )
    with pytest.raises(ValueError, match="train_start >= train_end"):
        wf.load_folds(bad)


def test_load_folds_invalid_test_overlaps_train(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "folds:\n"
        "  - id: f1\n"
        "    regime_label: x\n"
        "    train_start: 2020-01-01\n"
        "    train_end: 2021-06-30\n"
        "    test_start: 2021-06-01\n"  # ← overlaps train_end
        "    test_end: 2021-08-31\n"
    )
    with pytest.raises(ValueError, match="must be after train_end"):
        wf.load_folds(bad)


def test_load_folds_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        wf.load_folds(tmp_path / "does_not_exist.yaml")


# ---------------------------------------------------------------------------
# CRPS — closed-form Gaussian
# ---------------------------------------------------------------------------


def test_crps_closed_form_known_values():
    """CRPS(N(0,1), 0) = 1/sqrt(pi) − 2*phi(0) = (1 − 2*phi(0))/√π only when
    z=0; the full formula evaluates to ≈ 0.23371. Compare against the
    Gneiting & Raftery (2007) closed form by direct evaluation.
    """
    # Vectorise three known-by-hand cases.
    mu = np.array([0.0, 5.0, -3.0])
    sigma = np.array([1.0, 2.0, 0.5])
    obs = np.array([0.0, 5.0, -3.0])  # forecast mass exactly on observation
    crps = wf.crps_gaussian(mu, sigma, obs)
    # CRPS at z=0 reduces to sigma*(2*phi(0) - 1/sqrt(pi)).
    expected = sigma * (2.0 * norm.pdf(0.0) - 1.0 / np.sqrt(np.pi))
    np.testing.assert_allclose(crps, expected, atol=1e-10)


def test_crps_offset_observation():
    """Hand-checked: mu=10, sigma=2, obs=12 → z=1.
    CRPS = 2 * (1 * (2*Phi(1) − 1) + 2*phi(1) − 1/sqrt(pi))
         = 2 * (1 * 0.6826894921... + 2 * 0.241970725 − 0.564189583)
         = 2 * (0.682689492 + 0.483941449 − 0.564189583)
         = 2 * 0.602441358
         ≈ 1.204882716
    """
    crps = wf.crps_gaussian(
        np.array([10.0]), np.array([2.0]), np.array([12.0])
    )
    assert crps[0] == pytest.approx(1.204882716, rel=1e-6)


def test_crps_zero_sigma_floored():
    """sigma <= 0 must not raise; predictor floors to EPSILON."""
    crps = wf.crps_gaussian(
        np.array([10.0]), np.array([0.0]), np.array([10.0])
    )
    assert math.isfinite(float(crps[0]))


# ---------------------------------------------------------------------------
# Brier-by-decile
# ---------------------------------------------------------------------------


def test_brier_by_decile_well_calibrated_low_rms():
    """Synthetic perfectly-calibrated forecasts → low decile RMS."""
    rng = np.random.default_rng(seed=42)
    n = 50_000
    p = rng.uniform(size=n)
    outcome = (rng.uniform(size=n) < p).astype(float)
    df = wf.brier_by_decile(p, outcome)
    rms = wf.brier_decile_rms(df)
    assert rms < 0.01, f"well-calibrated synth → low RMS expected; got {rms:.4f}"
    # Each bin populated.
    assert (df["n"] > 0).all()


def test_brier_by_decile_miscalibrated_high_rms():
    """Constant p=0.1 with outcome rate 0.5 → high RMS in 0-0.1 bin."""
    n = 1000
    p = np.full(n, 0.05)
    outcome = np.zeros(n)
    outcome[: n // 2] = 1.0  # 50% hit rate but we said 5%
    df = wf.brier_by_decile(p, outcome)
    rms = wf.brier_decile_rms(df)
    assert rms > 0.30


def test_decile_0_to_0_1_diagnostic_v1_pattern():
    """Replicate the v1 cold-bias-under-heat pattern: under-predicted
    breaches show up as a positive (empirical − predicted) delta."""
    n = 1000
    p = np.full(n, 0.05)
    outcome = np.zeros(n)
    outcome[: 200] = 1.0  # 20% hits when model said 5%
    diag = wf.decile_0_to_0_1_diagnostic(p, outcome)
    assert diag["n"] == n
    assert diag["mean_p"] == pytest.approx(0.05, abs=1e-6)
    assert diag["empirical_hit_rate"] == pytest.approx(0.20, abs=1e-6)
    assert diag["delta_empirical_minus_predicted"] == pytest.approx(0.15, abs=1e-6)


def test_decile_0_to_0_1_diagnostic_empty_bin():
    """No rows in the 0-0.1 bucket → all-None payload, no crash."""
    p = np.full(100, 0.5)
    outcome = np.zeros(100)
    diag = wf.decile_0_to_0_1_diagnostic(p, outcome)
    assert diag["n"] == 0
    assert diag["mean_p"] is None


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def test_coverage_well_calibrated():
    """Sample obs from the forecast distribution → empirical coverage ≈ nominal."""
    rng = np.random.default_rng(seed=7)
    n = 20_000
    mu = rng.normal(loc=70.0, scale=10.0, size=n)
    sigma = rng.uniform(low=2.0, high=4.0, size=n)
    obs = mu + rng.normal(size=n) * sigma  # exact draws from N(mu, sigma)
    cov = wf.coverage_table(mu, sigma, obs)
    for nominal in (0.50, 0.80, 0.95):
        emp = cov.loc[cov["nominal"] == nominal, "empirical"].iloc[0]
        # Tolerance ~ 1% (Monte Carlo std at n=20k is 0.0035).
        assert abs(emp - nominal) < 0.01, (
            f"nominal {nominal} empirical {emp}"
        )


def test_coverage_undersigma_undercovers():
    rng = np.random.default_rng(seed=3)
    n = 5_000
    mu = np.zeros(n)
    sigma_true = np.full(n, 1.0)
    obs = rng.normal(size=n) * sigma_true
    sigma_reported = sigma_true * 0.5  # too tight
    cov = wf.coverage_table(mu, sigma_reported, obs)
    for nominal in (0.50, 0.80, 0.95):
        emp = cov.loc[cov["nominal"] == nominal, "empirical"].iloc[0]
        assert emp < nominal


# ---------------------------------------------------------------------------
# End-to-end smoke (2 folds, 3 stations, 30 days each)
# ---------------------------------------------------------------------------


def _build_synthetic_corpus(
    stations: list[str],
    targets: list[str],
    start: str,
    end: str,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed=seed)
    dates = pd.date_range(start, end, freq="D")
    rows: list[dict] = []
    for station in stations:
        for target in targets:
            base = 80.0 if target == "max" else 60.0
            for d in dates:
                ens_mean = base + rng.normal(scale=2.0)
                ens_std = 2.0 + rng.uniform(-0.5, 0.5)
                # Truth = ensemble + bias + noise (so EMOS will fit non-trivially)
                obs = ens_mean + rng.normal(scale=2.0) + 0.5
                rows.append({
                    "station": station,
                    "target": target,
                    "date": d,
                    "ensemble_mean": ens_mean,
                    "ensemble_std": ens_std,
                    "obs": obs,
                })
    return pd.DataFrame(rows)


def _write_synthetic_v2_artifact(path: Path, station: str, target: str) -> None:
    """Write a minimal EMOSParamsV2 JSON with v1-equivalent (Gaussian) coefs."""
    payload = {
        "schema_version": "2",
        "coefficients": {
            "intercept": 0.5,
            "mu_slope": 1.0,
            "sin_doy": 0.0,
            "cos_doy": 0.0,
            "sin_doy2": 0.0,
            "cos_doy2": 0.0,
            "var_intercept": 1.0,
            "var_slope": 1.0,
            "var_sin_doy": 0.0,
            "var_cos_doy": 0.0,
        },
        "feature_spec": [
            "intercept", "mu_slope", "sin_doy", "cos_doy",
            "sin_doy2", "cos_doy2", "var_intercept", "var_slope",
            "var_sin_doy", "var_cos_doy",
        ],
        "regime": None,
        "distribution_family": "gaussian",
        "station": station,
        "target": target,
        "fitted_date": "2024-12-31",
        "training_n": 365,
        "crps_score": 1.5,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def test_end_to_end_smoke(tmp_path: Path):
    """Full pipeline on tiny synthetic data: folds → predict → metrics → CSV."""
    stations = ["KATL", "KBOS", "KDCA"]
    targets = ["max", "min"]

    # 1. consolidated parquet covering both folds.
    df = _build_synthetic_corpus(
        stations, targets, "2023-05-01", "2023-08-30", seed=11,
    )
    data_root = tmp_path / "data"
    data_root.mkdir()
    df.to_parquet(data_root / "consolidated.parquet")

    # 2. folds.yaml with two small folds.
    folds_yaml = tmp_path / "folds.yaml"
    folds_yaml.write_text(
        "folds:\n"
        "  - id: smoke_fold_1\n"
        "    regime_label: synthetic_a\n"
        "    train_start: 2023-05-01\n"
        "    train_end: 2023-06-15\n"
        "    test_start: 2023-06-16\n"
        "    test_end: 2023-07-15\n"
        "  - id: smoke_fold_2\n"
        "    regime_label: synthetic_b\n"
        "    train_start: 2023-05-01\n"
        "    train_end: 2023-07-15\n"
        "    test_start: 2023-07-16\n"
        "    test_end: 2023-08-14\n"
    )

    # 3. v1 + v1.5 artifact sets (synthetic).
    v1_root = tmp_path / "v1_models"
    v1_5_root = tmp_path / "v1_5_models"
    for s in stations:
        for t in targets:
            _write_synthetic_v2_artifact(v1_root / s / f"{t}.json", s, t)
            _write_synthetic_v2_artifact(v1_5_root / f"{s}_{t}.json", s, t)

    # 4. Run.
    out_dir = tmp_path / "out"
    config = wf.RunConfig(
        folds_path=folds_yaml,
        output_dir=out_dir,
        v1_models_root=v1_root,
        v1_5_models_root=v1_5_root,
        local_data_root=data_root,
        skip_fit=True,
        skip_v1=False,
        skip_v1_5=False,
        only_fold=None,
    )
    summary = wf.run(config)

    # 5. Assertions.
    assert summary["n_folds"] == 2
    assert summary["n_summary_rows"] == 4  # 2 folds × 2 variants
    summary_csv = out_dir / "summary.csv"
    assert summary_csv.exists()
    df_sum = pd.read_csv(summary_csv)
    assert set(df_sum["fold_id"]) == {"smoke_fold_1", "smoke_fold_2"}
    assert set(df_sum["variant"]) == {"v1", "v1_5"}
    # Per-fold metrics present.
    for fold_id in ("smoke_fold_1", "smoke_fold_2"):
        for variant in ("v1", "v1_5"):
            mfile = out_dir / fold_id / variant / "metrics.json"
            assert mfile.exists()
            data = json.loads(mfile.read_text())
            assert data["fold_id"] == fold_id
            assert data["variant"] == variant
            assert data["n"] > 0
            assert math.isfinite(data["crps_mean"])

    # 6. Comparison report.
    payload = cmp_mod.compare(summary_csv)
    assert "v1_5_dominates" in payload["verdict"]
    md_path = out_dir / "COMPARISON.md"
    json_path = out_dir / "COMPARISON.json"
    assert md_path.exists()
    assert json_path.exists()
    md = md_path.read_text()
    assert "Per-fold CRPS" in md
    assert "Verdict" in md


# ---------------------------------------------------------------------------
# Compare module unit tests (decision rule)
# ---------------------------------------------------------------------------


def _mk_fold_cmp(fid: str, v1: float, v15: float, low_v1: float, low_v15: float):
    return cmp_mod.FoldComparison(
        fold_id=fid,
        fold_regime="x",
        v1_crps=v1,
        v1_5_crps=v15,
        crps_delta=v15 - v1,
        crps_pct_delta=(v15 - v1) / v1,
        v1_decile_rms=0.1,
        v1_5_decile_rms=0.05,
        v1_decile_low_delta=low_v1,
        v1_5_decile_low_delta=low_v15,
        v1_cov80_err=0.0,
        v1_5_cov80_err=0.0,
        optional=False,
    )


def test_decision_rule_v1_5_dominates():
    folds = [
        _mk_fold_cmp(f"fold_{i}", v1=1.0, v15=0.95, low_v1=0.15, low_v15=0.02)
        for i in range(5)
    ]
    verdict = cmp_mod.evaluate_decision(folds)
    assert verdict["v1_5_dominates"] is True
    assert verdict["rule_a_crps_wins"]["wins"] == 5


def test_decision_rule_one_bad_fold_fails_b():
    folds = [
        _mk_fold_cmp(f"f{i}", v1=1.0, v15=0.95, low_v1=0.15, low_v15=0.02)
        for i in range(4)
    ]
    folds.append(
        _mk_fold_cmp("f5", v1=1.0, v15=1.10, low_v1=0.15, low_v15=0.02)
    )  # 10% regression > 5% cap
    verdict = cmp_mod.evaluate_decision(folds)
    assert verdict["v1_5_dominates"] is False
    assert verdict["rule_b_no_large_regression"]["pass"] is False


def test_decision_rule_decile_diag_does_not_improve():
    folds = [
        _mk_fold_cmp(f"f{i}", v1=1.0, v15=0.95, low_v1=0.05, low_v15=0.20)
        for i in range(5)
    ]
    verdict = cmp_mod.evaluate_decision(folds)
    assert verdict["v1_5_dominates"] is False
    assert verdict["rule_c_decile_low_improves"]["pass"] is False


def test_sign_test_p_value_basic():
    # 5 wins out of 5 trials under H0 p=0.5 → p = (1)/32 = 0.03125
    p = cmp_mod._sign_test_p_value(5, 5)
    assert p == pytest.approx(1.0 / 32.0)
    # 0 wins out of 5: p = sum_{k=0..5} C(5,k)/32 = 1.0
    p_all = cmp_mod._sign_test_p_value(0, 5)
    assert p_all == pytest.approx(1.0)
