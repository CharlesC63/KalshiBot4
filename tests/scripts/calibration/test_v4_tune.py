"""Tests for ``scripts/calibration/v4_tune.py`` (v4 §3 Day 3-5)."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import boto3
import numpy as np
import pytest
from moto import mock_aws
from scipy.special import betaln
from scipy.stats import t as student_t

from kalshibot4.shared.models import EMOSParamsV2, TrainingSample
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client


def _load_v4_tune():
    """Import ``scripts/calibration/v4_tune.py`` by file path.

    The script lives outside the package tree so we load it via spec to
    keep the test self-contained without adding a fake namespace.
    """
    repo_root = Path(__file__).resolve().parents[3]
    path = repo_root / "scripts" / "calibration" / "v4_tune.py"
    spec = importlib.util.spec_from_file_location("v4_tune", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v4_tune"] = mod
    spec.loader.exec_module(mod)
    return mod


v4_tune = _load_v4_tune()


BUCKET = "kb4-v4-tune-test"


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
    rng: np.random.Generator,
) -> None:
    """Seed `n` consecutive synthetic TrainingSample rows ending today."""
    means = 70.0 + rng.normal(0, 1.5, size=n)
    stds = np.full(n, 2.0)
    obs = means + rng.normal(0.5, 1.2, size=n)
    for i in range(n):
        day = (asof.date() - timedelta(days=n - 1 - i)).isoformat()
        s3.put_training_sample(
            TrainingSample(
                station=station,
                target=target,
                valid_date=day,
                ensemble_mean=float(means[i]),
                ensemble_std=float(stds[i]),
                observation=float(obs[i]),
            )
        )


def _seed_v2_blob(
    s3: S3Client,
    station: str,
    target: str,
    *,
    coefficients: dict[str, float] | None = None,
    crps_holdout: float | None = None,
) -> dict:
    coefs = coefficients or {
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
    }
    payload = {
        "schema_version": "2",
        "coefficients": coefs,
        "feature_spec": list(coefs.keys()),
        "regime": None,
        "distribution_family": "gaussian",
        "station": station,
        "target": target,
        "fitted_date": datetime.now(UTC).date().isoformat(),
        "training_n": 53,
        "crps_score": 1.234,
        "crps_holdout": crps_holdout,
        "fallback_from": None,
        "_provenance": {
            "source": "lambda_refit",
            "fitted_date": datetime.now(UTC).date().isoformat(),
            "forecast_lead_class": "d1",
        },
    }
    s3.conn.put_object(
        Bucket=s3.bucket,
        Key=P.emos_params_v2(station, target),
        Body=json.dumps(payload).encode(),
        ContentType="application/json",
    )
    return payload


# --------------------------------------------------------------------- #
# 1. reproduce — exits 0 when synthetic prod CRPS matches recompute     #
# --------------------------------------------------------------------- #
def test_reproduce_exits_zero_when_within_tolerance(
    s3_client: S3Client,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asof = datetime(2026, 5, 4, tzinfo=UTC)
    rng = np.random.default_rng(0)
    _seed_samples(s3_client, "KNYC", "max", n=30, asof=asof, rng=rng)
    # First, compute what the live path WILL score, then bake that back
    # into the prod payload so the |delta| is 0%.
    from kalshibot4.agents.emos_refit.fit import (
        HOLDOUT_DAYS,
        score_v2_holdout_crps,
    )
    from kalshibot4.agents.emos_refit.historical_fetcher import (
        fetch_training_arrays_v2,
    )
    arrays = fetch_training_arrays_v2(s3_client, "KNYC", "max", window_days=30, now=asof)
    n = len(arrays[3])
    assert n > HOLDOUT_DAYS
    train_n = n - HOLDOUT_DAYS
    coefs = {
        "intercept": 0.0,
        "mu_slope": 1.0,
        "sin_doy": 0.0,
        "cos_doy": 0.0,
        "sin_doy2": 0.0,
        "cos_doy2": 0.0,
        "var_intercept": 2.0,
        "var_slope": 1.0,
        "var_sin_doy": 0.0,
        "var_cos_doy": 0.0,
    }
    expected = score_v2_holdout_crps(
        coefs,
        arrays[0][train_n:],
        arrays[1][train_n:],
        arrays[2][train_n:],
        arrays[3][train_n:],
    )
    _seed_v2_blob(s3_client, "KNYC", "max", coefficients=coefs, crps_holdout=expected)

    args = v4_tune.build_parser().parse_args([
        "reproduce", "--station", "KNYC", "--target", "max", "--date", "2026-05-04",
    ])
    rc = v4_tune.cmd_reproduce(args, s3=s3_client)
    out = capsys.readouterr().out
    assert "repro_crps=" in out and "prod_crps=" in out
    assert rc == 0, f"expected exit 0, got {rc}; output:\n{out}"


def test_reproduce_exits_one_when_delta_exceeds_tolerance(
    s3_client: S3Client,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asof = datetime(2026, 5, 4, tzinfo=UTC)
    _seed_samples(
        s3_client, "KLAX", "max", n=30, asof=asof, rng=np.random.default_rng(1),
    )
    # Bake a wrong crps_holdout so |delta| > 0.5%.
    _seed_v2_blob(s3_client, "KLAX", "max", crps_holdout=0.001)

    args = v4_tune.build_parser().parse_args([
        "reproduce", "--station", "KLAX", "--target", "max", "--date", "2026-05-04",
    ])
    rc = v4_tune.cmd_reproduce(args, s3=s3_client)
    assert rc == 1
    out = capsys.readouterr().out
    assert "repro_crps=" in out


# --------------------------------------------------------------------- #
# 2. grid — produces 72 records per (station, target) pair              #
# --------------------------------------------------------------------- #
def test_grid_produces_72_records_per_pair(
    s3_client: S3Client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asof = datetime(2026, 5, 4, tzinfo=UTC)
    rng = np.random.default_rng(2)
    _seed_samples(s3_client, "KNYC", "max", n=30, asof=asof, rng=rng)

    # Stub fit_seasonal so we don't pay 72 x L-BFGS-B per pair.
    def _fake_fit(*, ensemble_mean, ensemble_std, doy, observations, station, target,
                  fitted_date, config=None, extra_mu_features=None,
                  extra_var_features=None, old_coefs=None):
        return EMOSParamsV2(
            station=station, target=target, fitted_date=fitted_date,
            training_n=len(observations), crps_score=1.0,
        )

    monkeypatch.setattr(v4_tune, "fit_seasonal", _fake_fit)

    out_path = tmp_path / "grid.json"
    args = v4_tune.build_parser().parse_args([
        "grid",
        "--stations", "KNYC",
        "--targets", "max",
        "--date", "2026-05-04",
        "--output", str(out_path),
    ])
    rc = v4_tune.cmd_grid(args, s3=s3_client)
    assert rc == 0
    payload = json.loads(out_path.read_text())
    assert payload["n_records"] == 72
    assert payload["n_pairs"] == 1
    pair_records = [r for r in payload["records"]
                    if r["station"] == "KNYC" and r["target"] == "max"]
    assert len(pair_records) == 72
    # All cells must have crps_holdout populated (default-coefs are
    # well-defined, so even the stubbed fit is scoreable).
    assert all(r.get("crps_holdout") is not None for r in pair_records)
    assert len(payload["winners"]) == 1


# --------------------------------------------------------------------- #
# 3. replay — loads coefs and rejects out-of-schema payloads            #
# --------------------------------------------------------------------- #
def test_replay_loads_v2_payload(
    s3_client: S3Client,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asof = datetime(2026, 5, 4, tzinfo=UTC)
    _seed_samples(s3_client, "KNYC", "max", n=30, asof=asof,
                  rng=np.random.default_rng(3))
    _seed_v2_blob(s3_client, "KNYC", "max")

    key = P.emos_params_v2("KNYC", "max")
    args = v4_tune.build_parser().parse_args([
        "replay", "--coefs-from", key, "--window-days", "30",
    ])
    rc = v4_tune.cmd_replay(args, s3=s3_client)
    out = capsys.readouterr().out
    assert rc == 0, f"expected 0, got {rc}, out={out}"
    body = json.loads(out)
    assert body["station"] == "KNYC"
    assert body["target"] == "max"
    assert body["holdout_n"] == 7
    assert isinstance(body["crps_holdout"], float)


def test_replay_rejects_non_v2_schema(
    s3_client: S3Client,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_key = "emos_params/KNYC/max.json"
    s3_client.conn.put_object(
        Bucket=s3_client.bucket,
        Key=bad_key,
        Body=json.dumps({"a": 1.0, "b": 1.0}).encode(),
        ContentType="application/json",
    )
    args = v4_tune.build_parser().parse_args([
        "replay", "--coefs-from", bad_key,
    ])
    rc = v4_tune.cmd_replay(args, s3=s3_client)
    assert rc == 2
    err = capsys.readouterr().err
    assert "missing v2 keys" in err


# --------------------------------------------------------------------- #
# 4. closed-form Student-t CRPS matches Gneiting/Raftery (2007) eq. 21  #
# --------------------------------------------------------------------- #
def test_closed_form_student_t_crps_matches_analytic_six_decimals() -> None:
    """Cross-check :func:`crps_student_t_closed_form` against a hand-coded
    Gneiting/Raftery eq. 21 implementation.

    The two implementations should be bit-equivalent (same scipy backends),
    so the agreement is trivially better than 6 decimals."""
    from kalshibot4.shared.calibration.v2.distributions import (
        crps_student_t_closed_form,
    )

    rng = np.random.default_rng(42)
    mu = rng.normal(0.0, 5.0, size=20)
    sigma = rng.uniform(0.5, 3.0, size=20)
    nu = np.full(20, 8.0)
    obs = rng.normal(0.0, 5.0, size=20)

    got = crps_student_t_closed_form(mu, sigma, nu, obs)

    # Independent reference computation.
    z = (obs - mu) / sigma
    cdf = student_t.cdf(z, df=nu)
    pdf = student_t.pdf(z, df=nu)
    inv_beta = np.exp(-betaln(0.5, nu / 2.0))
    bracket = (
        z * (2.0 * cdf - 1.0)
        + 2.0 * pdf * (nu + z * z) / (nu - 1.0)
        - inv_beta * 2.0 * np.sqrt(nu) / (nu - 1.0)
    )
    expected = sigma * bracket

    np.testing.assert_array_almost_equal(got, expected, decimal=6)
    # Sanity: Student-t CRPS is non-negative.
    assert np.all(got >= -1e-9)
