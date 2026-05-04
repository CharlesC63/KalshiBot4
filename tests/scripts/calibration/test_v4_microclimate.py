"""Tests for ``scripts/calibration/v4_microclimate.py`` (v4 §3 Day 11-12)."""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import boto3
import numpy as np
import pytest
from moto import mock_aws

from kalshibot4.shared.models import TrainingSample
from kalshibot4.shared.s3.client import S3Client


def _load_v4_micro():
    repo_root = Path(__file__).resolve().parents[3]
    path = repo_root / "scripts" / "calibration" / "v4_microclimate.py"
    spec = importlib.util.spec_from_file_location("v4_microclimate", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v4_microclimate"] = mod
    spec.loader.exec_module(mod)
    return mod


v4m = _load_v4_micro()


BUCKET = "kb4-v4-micro-test"


@pytest.fixture
def s3_client() -> Iterator[S3Client]:
    with mock_aws():
        conn = boto3.client("s3", region_name="us-east-1")
        conn.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=conn, bucket=BUCKET)


def _seed_samples(
    s3: S3Client,
    station: str,
    target: str,
    *,
    n: int,
    asof: datetime,
    rng_seed: int = 0,
    inject_microclimate: bool = False,
) -> None:
    rng = np.random.default_rng(rng_seed)
    for i in range(n):
        day = asof.date() - timedelta(days=n - 1 - i)
        ens_mean = 60.0 + 5.0 * np.sin(2.0 * np.pi * day.toordinal() / 30.0)
        ens_std = 2.0
        obs = ens_mean + rng.normal(0.0, 1.5)
        if inject_microclimate:
            doy = day.timetuple().tm_yday
            obs += 3.0 * np.sin(2.0 * np.pi * doy / 365.25)
        sample = TrainingSample(
            station=station,
            target=target,
            valid_date=day.isoformat(),
            ensemble_mean=float(ens_mean),
            ensemble_std=float(ens_std),
            observation=float(obs),
        )
        s3.put_training_sample(sample)


def test_build_features_shape():
    rng = np.random.default_rng(0)
    n = 21
    mu = rng.normal(60, 5, n)
    sigma = np.full(n, 2.0)
    doy = np.arange(1, n + 1, dtype=np.float64)
    feats = v4m._build_features(mu, sigma, doy, residuals_train=None)
    assert feats.shape == (n, 5)
    assert feats[0, 4] == 0.0


def test_build_features_lag1_uses_train_tail_for_holdout():
    train_resid = np.array([0.4, -0.2, 1.0])
    n_hold = 5
    mu = np.zeros(n_hold)
    sigma = np.ones(n_hold)
    doy = np.arange(1, n_hold + 1, dtype=np.float64)
    feats = v4m._build_features(mu, sigma, doy, residuals_train=train_resid)
    assert feats[0, 4] == pytest.approx(1.0)
    assert feats[1, 4] == pytest.approx(0.5)
    assert feats[2, 4] == pytest.approx(0.25)


def test_zero_residuals_gbm_predicts_near_zero():
    rng = np.random.default_rng(0)
    n_train = 21
    mu_t = rng.normal(60, 5, n_train)
    sigma_t = np.full(n_train, 2.0)
    doy_t = np.arange(1, n_train + 1, dtype=np.float64)
    obs_t = mu_t.copy()

    n_hold = 9
    mu_h = rng.normal(60, 5, n_hold)
    sigma_h = np.full(n_hold, 2.0)
    doy_h = np.arange(n_train + 1, n_train + n_hold + 1, dtype=np.float64)

    from sklearn.ensemble import GradientBoostingRegressor

    residuals = obs_t - mu_t
    X_train = v4m._build_features(mu_t, sigma_t, doy_t, residuals)
    X_hold = v4m._build_features(mu_h, sigma_h, doy_h, residuals)
    gbm = GradientBoostingRegressor(**v4m.GBM_HYPERPARAMS)
    gbm.fit(X_train, residuals)
    correction = gbm.predict(X_hold)
    assert np.allclose(correction, 0.0, atol=1e-9)


def test_gbm_recovers_deterministic_doy_structure():
    rng = np.random.default_rng(42)
    n_train = 200
    n_hold = 50
    doy_t = rng.uniform(1, 366, n_train)
    doy_h = rng.uniform(1, 366, n_hold)
    mu_t = np.full(n_train, 60.0)
    sigma_t = np.full(n_train, 2.0)
    mu_h = np.full(n_hold, 60.0)
    sigma_h = np.full(n_hold, 2.0)
    true_resid_t = 5.0 * np.sin(2.0 * np.pi * doy_t / 365.25)
    true_resid_h = 5.0 * np.sin(2.0 * np.pi * doy_h / 365.25)
    obs_t = mu_t + true_resid_t + rng.normal(0, 0.3, n_train)
    obs_h = mu_h + true_resid_h + rng.normal(0, 0.3, n_hold)

    from sklearn.ensemble import GradientBoostingRegressor

    train_resid = obs_t - mu_t
    X_train = v4m._build_features(mu_t, sigma_t, doy_t, train_resid)
    X_hold = v4m._build_features(mu_h, sigma_h, doy_h, train_resid)
    gbm = GradientBoostingRegressor(**v4m.GBM_HYPERPARAMS)
    gbm.fit(X_train, train_resid)
    correction = gbm.predict(X_hold)

    mse_no = float(np.mean((obs_h - mu_h) ** 2))
    mse_yes = float(np.mean((obs_h - (mu_h + correction)) ** 2))
    assert mse_yes < mse_no * 0.6

    fi = dict(zip(v4m._FEATURE_NAMES, gbm.feature_importances_, strict=True))
    seasonal_total = fi["doy_sin"] + fi["doy_cos"]
    assert seasonal_total > 0.5


def test_cmd_fit_end_to_end_mocked_s3(s3_client: S3Client, tmp_path: Path) -> None:
    asof = datetime(2026, 5, 4, tzinfo=UTC)
    for station in ("KMDW", "KLAX"):
        for target in ("max", "min"):
            _seed_samples(
                s3_client, station, target, n=30, asof=asof,
                rng_seed=hash((station, target)) & 0xFFFF,
                inject_microclimate=(station == "KMDW" and target == "max"),
            )

    out_pkl = tmp_path / "models.pkl"
    args = v4m.build_parser().parse_args([
        "fit",
        "--stations", "KMDW,KLAX",
        "--targets", "max,min",
        "--date", asof.date().isoformat(),
        "--output", str(out_pkl),
        "--winners", "/nonexistent/path.json",
    ])

    rc = v4m.cmd_fit(args, s3=s3_client)
    assert rc == 0
    assert out_pkl.exists()
    out_json = out_pkl.with_suffix(".json")
    assert out_json.exists()

    payload = json.loads(out_json.read_text())
    assert payload["schema_version"] == "v4_microclimate.1"
    assert payload["ship_gate_pct"] == v4m.SHIP_GATE_PCT
    assert len(payload["pairs"]) == 4
    for p in payload["pairs"]:
        assert p["station"] in ("KMDW", "KLAX")
        assert p["target"] in ("max", "min")
        assert p["n_train"] == 21
        assert p["n_holdout"] == 9
        assert "ships" in p

    summary = payload["summary"]
    assert summary["n_total"] == 4
    assert summary["n_ok"] + summary["n_errored"] == 4

    with out_pkl.open("rb") as f:
        bundle = pickle.load(f)
    assert bundle["stage1_distribution"] == "student_t"
    assert bundle["stage1_df"] == v4m._STUDENT_T_DF
    assert isinstance(bundle["models"], dict)
    assert all(k.count("/") == 1 for k in bundle["models"])


def test_acceptance_gate_respects_3pct(s3_client: S3Client, tmp_path: Path) -> None:
    asof = datetime(2026, 5, 4, tzinfo=UTC)
    _seed_samples(s3_client, "KLAX", "max", n=30, asof=asof, rng_seed=7,
                  inject_microclimate=False)

    out_pkl = tmp_path / "models.pkl"
    args = v4m.build_parser().parse_args([
        "fit",
        "--stations", "KLAX",
        "--targets", "max",
        "--date", asof.date().isoformat(),
        "--output", str(out_pkl),
        "--winners", "/nonexistent/path.json",
    ])
    rc = v4m.cmd_fit(args, s3=s3_client)
    assert rc == 0

    payload = json.loads(out_pkl.with_suffix(".json").read_text())
    p = payload["pairs"][0]
    if p.get("crps_stage1_plus_gbm") is not None:
        impr = p["improvement_pct"]
        if np.isfinite(impr) and impr < v4m.SHIP_GATE_PCT:
            assert p["ships"] is False
        else:
            assert p["ships"] is True


def test_summarize_writes_md(tmp_path: Path) -> None:
    payload = {
        "schema_version": "v4_microclimate.1",
        "fitted_at": "2026-05-04T00:00:00+00:00",
        "ship_gate_pct": 3.0,
        "feature_names": list(v4m._FEATURE_NAMES),
        "gbm_hyperparams": {},
        "stage1_winner_source": None,
        "pairs": [
            {
                "station": "KMDW", "target": "max",
                "n_train": 21, "n_holdout": 9,
                "crps_stage1_only": 1.0, "crps_stage1_plus_gbm": 0.95,
                "improvement_pct": 5.0, "ships": True,
                "feature_importances": {n: 0.2 for n in v4m._FEATURE_NAMES},
            },
            {
                "station": "KLAX", "target": "max",
                "n_train": 21, "n_holdout": 9,
                "crps_stage1_only": 1.5, "crps_stage1_plus_gbm": 1.5,
                "improvement_pct": 0.0, "ships": False,
                "feature_importances": {n: 0.2 for n in v4m._FEATURE_NAMES},
            },
        ],
        "summary": {
            "n_total": 2, "n_ok": 2, "n_ships": 1, "n_rejected": 1, "n_errored": 0,
            "improvement_pct": {"mean": 2.5, "median": 2.5, "max": 5.0, "min": 0.0},
            "ships_pairs": ["KMDW/max"],
            "rejected_pairs": ["KLAX/max"],
            "errored_pairs": [],
            "feature_importance_mean_passing": {n: 0.2 for n in v4m._FEATURE_NAMES},
        },
    }
    in_json = tmp_path / "in.json"
    in_json.write_text(json.dumps(payload))
    out_md = tmp_path / "out.md"
    args = v4m.build_parser().parse_args([
        "summarize", "--input", str(in_json), "--output", str(out_md),
    ])
    rc = v4m.cmd_summarize(args)
    assert rc == 0
    md = out_md.read_text()
    assert "Microclimate Residual GBM" in md
    assert "KMDW/max" in md
    assert "✅" in md
    assert "❌" in md
