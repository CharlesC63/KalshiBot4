"""Unit tests for `kalshibot4.agents.emos_refit.fit` — the L-BFGS-B optimizer.

These tests check that `fit()` actually recovers a known bias on synthetic
data and that the degenerate-input branches behave safely.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalshibot4.agents.emos_refit import main as handler_mod
from kalshibot4.agents.emos_refit.fit import (
    MIN_TRAINING_SAMPLES,
    CalibrationHealth,
    RefitDecision,
    fit,
)
from kalshibot4.shared.calibration.emos import predict
from kalshibot4.shared.models import EMOSParams

# `BoundPegRejected` (FIX-EMOS-2 bound-peg refit guard) was reverted out of src under
# the v1-only decision. Guard the import so this module still COLLECTS and its live
# v1 fit() tests keep running; only the bound-peg tests below are xfailed (see #133).
try:
    from kalshibot4.agents.emos_refit.fit import BoundPegRejected
except ImportError:  # pragma: no cover - v2 symbol shelved pending Phase-2
    BoundPegRejected = None


def test_fit_returns_defaults_when_training_set_too_small():
    n = MIN_TRAINING_SAMPLES - 1
    params = fit(
        ensemble_means=np.full(n, 70.0),
        ensemble_stds=np.full(n, 2.0),
        observations=np.full(n, 70.0),
        station="KNYC",
        target="max",
    )
    assert isinstance(params, EMOSParams)
    # Defaults (a=0, b=1, c=1, d=1) come back when fit is skipped.
    assert params.a == 0.0
    assert params.b == 1.0
    assert params.training_n == n
    assert params.station == "KNYC"
    assert params.target == "max"


def test_fit_recovers_known_positive_bias():
    # Synthetic setup: model forecasts mean=70 but truth is consistently warmer.
    # A well-fit EMOS should produce a ≈ +5 (lift the mean up) or b > 1.
    rng = np.random.default_rng(7)
    n = 200
    ensemble_means = rng.normal(70.0, 3.0, n)
    # FIX-EMOS-2: vary ensemble_std and add BOTH a constant variance
    # component (so c lives well above EPSILON=0.01) AND a stds-tied
    # component (so d lives well above 0.1). Without both, the bound-peg
    # detector legitimately rejects the fit.
    ensemble_stds = rng.uniform(1.0, 3.0, n)
    constant_noise = rng.normal(0.0, 1.5, n)
    hetero_noise = rng.normal(0.0, 1.0, n) * ensemble_stds
    observations = ensemble_means + 5.0 + constant_noise + hetero_noise

    params = fit(ensemble_means, ensemble_stds, observations, station="KNYC")

    # The fitted mean correction (a + b*mu_ens) should land near obs on average.
    corrected_means = params.a + params.b * ensemble_means
    residual = float(np.mean(corrected_means - observations))
    assert abs(residual) < 0.5, f"Residual bias too large: {residual:.3f}"

    # CRPS should be small after calibration
    assert params.crps_score < 2.0
    assert params.training_n == n
    assert params.fitted_date != ""


def test_fit_params_work_through_predict():
    # End-to-end: fit → predict round-trips without crashing and produces
    # a sane calibrated forecast.
    rng = np.random.default_rng(11)
    n = 200
    means = rng.normal(72.0, 2.5, n)
    # FIX-EMOS-2: heteroscedastic stds + constant noise so both c and d
    # are identifiable strictly inside their bounds.
    stds = rng.uniform(1.0, 3.0, n)
    obs = means + rng.normal(0.0, 1.5, n) + rng.normal(0.0, 1.0, n) * stds

    params = fit(means, stds, obs)
    forecast = predict(72.0, 1.8, params)

    assert np.isfinite(forecast.mu_cal)
    assert forecast.sigma_cal > 0
    # prob_above + prob_below at any threshold sum to 1
    assert forecast.prob_above(70.0) + forecast.prob_below(70.0) == 1.0


def test_calibration_health_and_refit_decision_are_plain_dataclasses():
    h = CalibrationHealth(station="KNYC", target="max", status="GREEN")
    assert h.status == "GREEN"
    r = RefitDecision(should_refit=True, reason="initial")
    assert r.should_refit and r.reason == "initial"


# ---------------------------------------------------------------------------
# FIX-EMOS-2: hard-floor (MIN_TRAIN_N) and bound-peg detector tests
# ---------------------------------------------------------------------------


def _seed_pairs(
    s3_client,
    stations,
    targets,
    *,
    days,
    mean=70.0,
    std=2.0,
    obs_offset=2.0,
):
    """Helper to seed S3 training samples for a (stations x targets) cross.

    Mirrors `_seed_window` from test_handler.py but takes a list of stations
    and a list of targets so the floor tests can exercise all 30 combos
    cheaply (we only need 1 station x 1 target for these tests).
    """
    from datetime import UTC, datetime, timedelta

    from kalshibot4.shared.models import TrainingSample

    reference = datetime.now(UTC)
    for station in stations:
        for target in targets:
            for i in range(days):
                day = (reference.date() - timedelta(days=i)).isoformat()
                s3_client.put_training_sample(
                    TrainingSample(
                        station=station,
                        target=target,
                        valid_date=day,
                        ensemble_mean=mean + i * 0.1,
                        ensemble_std=std,
                        observation=mean + i * 0.1 + obs_offset,
                    )
                )


@pytest.fixture
def _emos_handler_env(monkeypatch):
    """Pin the dispatcher to the v1 classical path and supply S3/Redis test
    doubles, so tests in this module exercise `_refit_one_v1` end-to-end."""
    import boto3
    import fakeredis
    from moto import mock_aws

    from kalshibot4.shared.redis.client import RedisClient
    from kalshibot4.shared.s3.client import S3Client

    monkeypatch.setattr(handler_mod, "EMOS_REFIT_TIER", "v1_classical")

    with mock_aws():
        conn = boto3.client("s3", region_name="us-east-1")
        conn.create_bucket(Bucket="kb4-fix-emos-2-test")
        s3 = S3Client(conn=conn, bucket="kb4-fix-emos-2-test")
        redis_client = RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))

        monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: s3))
        monkeypatch.setattr(
            RedisClient, "from_settings", classmethod(lambda cls: redis_client)
        )
        monkeypatch.setattr(
            handler_mod,
            "load_stations",
            lambda: {"KNYC": {"city": "KNYC"}},
        )
        yield s3, redis_client


def _read_counter(metric_name, label_set):
    from prometheus_client import REGISTRY

    return REGISTRY.get_sample_value(metric_name, label_set) or 0.0


@pytest.mark.xfail(
    reason="v2 refit dispatcher (EMOS_REFIT_TIER) shelved pending Phase-2 — see #133",
    strict=False,
)
def test_min_train_n_floor_skips_refit(monkeypatch, _emos_handler_env):
    """FIX-EMOS-2: with KB4_EMOS_MIN_TRAIN_N=30 and only n=8 samples
    seeded, the v1 path must NOT call the optimizer and must NOT persist;
    the `kb4_emos_refit_skipped_total` counter must increment.
    """
    s3, _redis_client = _emos_handler_env
    monkeypatch.setattr(handler_mod, "MIN_TRAIN_N", 30)
    _seed_pairs(s3, ["KNYC"], ["max", "min"], days=8)

    # Spy on fit() to confirm it is never called when n < floor.
    fit_called = []
    monkeypatch.setattr(
        handler_mod,
        "fit",
        lambda *a, **kw: fit_called.append(1) or EMOSParams(),
    )

    skipped_before = _read_counter(
        "kb4_emos_refit_skipped_total", {"station": "KNYC", "target": "max"}
    )
    kept_before = _read_counter(
        "kb4_emos_coef_kept_total",
        {"station": "KNYC", "target": "max", "reason": "undertrained"},
    )

    result = handler_mod.handler({}, None)

    assert fit_called == [], "fit() must not run when n < MIN_TRAIN_N"
    assert result["station_target_refit"] == 0
    assert result["skipped"] == 2  # both targets skipped
    assert result["errors"] == 0
    # Prior coefs untouched (S3 has no v1 blob for this station)
    assert s3.get_emos_params("KNYC", "max") is None

    skipped_after = _read_counter(
        "kb4_emos_refit_skipped_total", {"station": "KNYC", "target": "max"}
    )
    kept_after = _read_counter(
        "kb4_emos_coef_kept_total",
        {"station": "KNYC", "target": "max", "reason": "undertrained"},
    )
    assert skipped_after == skipped_before + 1
    assert kept_after == kept_before + 1


@pytest.mark.xfail(
    reason="v2 refit dispatcher (EMOS_REFIT_TIER) shelved pending Phase-2 — see #133",
    strict=False,
)
def test_min_train_n_floor_overridable_via_env(monkeypatch, _emos_handler_env):
    """FIX-EMOS-2: with MIN_TRAIN_N=5 (overridden from default 30) and
    n=8 samples seeded, the floor MUST permit the fit through. We stub
    `fit()` to return a clean inside-bounds EMOSParams so we don't fight
    the bound-peg detector — the point of this test is the floor logic
    only, not optimizer behavior.
    """
    from datetime import date as _date

    s3, _redis_client = _emos_handler_env
    monkeypatch.setattr(handler_mod, "MIN_TRAIN_N", 5)
    _seed_pairs(s3, ["KNYC"], ["max"], days=8)

    fit_calls: list[int] = []

    def stub_fit(means, stds, obs, station="", target=""):
        fit_calls.append(len(obs))
        return EMOSParams(
            a=0.5,
            b=1.05,
            c=1.0,
            d=1.2,
            fitted_date=_date.today().isoformat(),
            station=station,
            target=target,
            training_n=len(obs),
            crps_score=0.5,
        )

    monkeypatch.setattr(handler_mod, "fit", stub_fit)

    result = handler_mod.handler({}, None)

    assert result["errors"] == 0
    assert fit_calls == [8], (
        f"fit() must be called once with n=8 when floor=5; got {fit_calls}"
    )
    saved = s3.get_emos_params("KNYC", "max")
    assert saved is not None, "v1 blob must be persisted when n>=floor"
    assert saved.training_n == 8


@pytest.mark.xfail(
    reason="v2 refit flow (FIX-EMOS-2 / BoundPegRejected) shelved pending Phase-2 — see #133",
    strict=False,
)
def test_bound_peg_detector_a_upper():
    """FIX-EMOS-2: synthesize a training set whose optimal `a` exceeds the
    upper bound (20.0) so L-BFGS-B parks `a` at the bound. The detector
    must raise BoundPegRejected with param='a' and bound=20.0.
    """
    rng = np.random.default_rng(42)
    n = 60
    means = rng.normal(70.0, 1.0, n)
    # Truth = forecast + 50 °F bias — way beyond what a in [-20, 20] can
    # reach. Optimizer will saturate `a` at 20.0.
    obs = means + 50.0
    stds = np.full(n, 2.0)

    with pytest.raises(BoundPegRejected) as excinfo:
        fit(means, stds, obs, station="KSYN", target="max")

    err = excinfo.value
    assert err.param == "a"
    assert err.bound == 20.0
    assert abs(err.value - 20.0) < 1e-3
    assert err.station == "KSYN"
    assert err.target == "max"


@pytest.mark.xfail(
    reason="v2 refit flow (FIX-EMOS-2 / BoundPegRejected) shelved pending Phase-2 — see #133",
    strict=False,
)
def test_bound_peg_detector_d_lower():
    """FIX-EMOS-2: synthesize data where the optimal `d` is < 0.1 (the
    lower bound) so L-BFGS-B parks `d` at 0.1. Truth has LARGE constant
    residual variance (so c sits comfortably above EPSILON=0.01) and
    near-zero response to ensemble_std (so d_true ≈ 0). With d bounded
    below by 0.1, the optimizer parks d at 0.1; c stays well inside its
    own bounds. Detector flags 'd' first.
    """
    rng = np.random.default_rng(7)
    n = 500  # large n so the sample mean of noise sits near zero
    means = rng.normal(70.0, 3.0, n)
    # Wide stds variation makes d influential. Constant residual variance
    # (sigma=2) means the optimal d_true ≈ 0 — the data says "variance
    # does not scale with stds." The optimizer minimizes CRPS by pushing
    # d to its lower bound (0.1) so the variance model collapses to c + 0.1*stds**2,
    # and c absorbs the constant noise (~4, well inside [0.01, 100]).
    stds = rng.uniform(2.0, 8.0, n)
    obs = means + rng.normal(0.0, 2.0, n)

    with pytest.raises(BoundPegRejected) as excinfo:
        fit(means, stds, obs, station="KSYN", target="min")

    err = excinfo.value
    assert err.param == "d"
    assert err.bound == 0.1
    assert abs(err.value - 0.1) < 1e-3


def test_no_bound_peg_normal_fit():
    """FIX-EMOS-2: well-behaved synthetic data — a small bias, b near 1,
    nontrivial residual variance proportional to ensemble_std — must fit
    cleanly with all four params strictly inside their bounds; no
    BoundPegRejected is raised.
    """
    rng = np.random.default_rng(123)
    n = 200
    means = rng.normal(70.0, 3.0, n)
    stds = np.full(n, 2.5)
    # Truth = 1.0 + 1.0 * mean + heteroscedastic noise tied to stds.
    obs = 1.0 + means + rng.normal(0.0, 1.0, n) * stds

    params = fit(means, stds, obs, station="KSYN", target="max")

    assert isinstance(params, EMOSParams)
    # Strictly inside bounds (well clear of the 1e-3 tolerance).
    assert -20.0 + 1e-3 < params.a < 20.0 - 1e-3
    assert 0.5 + 1e-3 < params.b < 1.5 - 1e-3
    # c is bounded below by EPSILON ~ 1e-6, upper 100 — must be inside.
    from kalshibot4.shared.calibration.emos import EPSILON

    assert EPSILON + 1e-3 < params.c < 100.0 - 1e-3
    assert 0.1 + 1e-3 < params.d < 10.0 - 1e-3
