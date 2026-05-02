"""Agent 3 — EMOS parameter fitting via L-BFGS-B on mean CRPS.

Runs on Lambda every 6 h: pulls the last 30 days of (ensemble_mean,
ensemble_std, observation) triplets from S3, fits (a, b, c, d) per
(station, target), writes params to S3 + publishes to Redis with a
6.5-hour TTL. Only Agent 3 imports this module.

The trading hot path (Agent 2) never sees the optimizer — it only reads
`shared.calibration.predict` with params loaded from Redis.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from loguru import logger
from scipy.optimize import minimize  # type: ignore[import-not-found]

from kalshibot4.shared.calibration.emos import EPSILON, crps_gaussian_batch
from kalshibot4.shared.models import EMOSParams

MIN_TRAINING_SAMPLES = 5

# FIX-EMOS-2: Bounds for the v1 4-param L-BFGS-B fit, kept as a module
# constant so the bound-peg detector and the optimizer reference the
# same values. Order: (a, b, c, d).
_BOUNDS: tuple[tuple[float, float], ...] = (
    (-20.0, 20.0),
    (0.5, 1.5),
    (EPSILON, 100.0),
    (0.1, 10.0),
)
# FIX-EMOS-2: Tolerance for the bound-peg detector. Anything within this
# distance of either bound is considered "pegged" and the fit is rejected.
_BOUND_PEG_TOL: float = 1e-3
# FIX-EMOS-2: Param-name labels matching the order of `_BOUNDS`, used for
# the metric tag on `kb4_emos_coef_bound_pegged_total`.
_PARAM_NAMES: tuple[str, ...] = ("a", "b", "c", "d")


class BoundPegRejected(Exception):  # FIX-EMOS-2
    """Raised by `fit()` when the L-BFGS-B solution pegs a parameter.

    Caller (`_refit_one_v1`) catches this, increments the
    `emos_coef_bound_pegged` counter, and keeps the prior coefficients
    (degrade-safely instead of writing garbage when the training
    window is too uninformative for the optimizer).
    """

    def __init__(self, param: str, value: float, bound: float, station: str, target: str) -> None:
        self.param = param
        self.value = value
        self.bound = bound
        self.station = station
        self.target = target
        super().__init__(
            f"EMOS coef pegged at bound: station={station} target={target} "
            f"param={param} value={value:.6f} bound={bound:.6f}"
        )


def _detect_bound_peg(
    params_arr: np.ndarray, station: str, target: str
) -> tuple[str, float, float] | None:
    """FIX-EMOS-2: Return (param_name, value, bound) if any coef is pegged.

    Checks every (a, b, c, d) against its lower and upper bound with
    tolerance `_BOUND_PEG_TOL`. Returns the FIRST peg encountered (in
    parameter order) so the caller can log a single specific reason.
    Returns None if all params are strictly inside their bounds.
    """
    for name, value, (lo, hi) in zip(_PARAM_NAMES, params_arr, _BOUNDS, strict=True):
        if abs(value - lo) < _BOUND_PEG_TOL:
            return name, float(value), float(lo)
        if abs(value - hi) < _BOUND_PEG_TOL:
            return name, float(value), float(hi)
    return None


def fit(
    ensemble_means: np.ndarray,
    ensemble_stds: np.ndarray,
    observations: np.ndarray,
    station: str = "",
    target: str = "",
) -> EMOSParams:
    """Fit EMOS (a, b, c, d) by minimizing mean CRPS with L-BFGS-B.

    Bounds (ported verbatim from KB3):
        a ∈ [-20, 20]        unconstrained bias correction
        b ∈ [0.5, 1.5]       mean-slope should stay near 1
        c ∈ [eps, 100]       variance floor
        d ∈ [0.1, 10]        variance scaling
    """
    n = len(observations)
    if n < MIN_TRAINING_SAMPLES:
        logger.warning(f"EMOS fit: only {n} samples, returning defaults")
        return EMOSParams(training_n=n, station=station, target=target)

    means = np.asarray(ensemble_means, dtype=np.float64)
    stds = np.asarray(ensemble_stds, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)

    x0 = np.array([0.0, 1.0, 1.0, 1.5])

    def objective(params: np.ndarray) -> float:
        a, b, c, d = params
        mus = a + b * means
        sigmas_sq = np.maximum(EPSILON, c + d * stds**2)
        sigmas = np.sqrt(sigmas_sq)
        return float(np.mean(crps_gaussian_batch(mus, sigmas, obs)))

    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=[
            (-20.0, 20.0),
            (0.5, 1.5),
            (EPSILON, 100.0),
            (0.1, 10.0),
        ],
        options={"maxiter": 500, "ftol": 1e-10},
    )

    if not result.success:
        logger.warning(f"EMOS fit did not converge: {result.message}")

    # FIX-EMOS-2: Bound-peg detector. If L-BFGS-B parked any coefficient
    # against its bound (within 1e-3), the optimizer is telling us the
    # training window is too uninformative to recover that parameter.
    # Persisting the pegged value would silently degrade Stage-1
    # forecasts (the KNYC max n=8 incident on 2026-05-02 produced
    # a=20.0 / d=0.1 — both at bounds — and shipped to Redis). Reject
    # the fit here; the caller catches `BoundPegRejected` and keeps the
    # prior coefficients so the trading hot path keeps using known-good
    # params.
    peg = _detect_bound_peg(result.x, station, target)
    if peg is not None:
        param_name, pegged_value, pegged_bound = peg
        logger.warning(
            "emos_coef_bound_pegged station={} target={} param={} value={:.6f} "
            "bound={:.6f} n={}",
            station,
            target,
            param_name,
            pegged_value,
            pegged_bound,
            n,
        )
        raise BoundPegRejected(
            param=param_name,
            value=pegged_value,
            bound=pegged_bound,
            station=station,
            target=target,
        )

    a, b, c, d = result.x
    params = EMOSParams(
        a=float(a),
        b=float(b),
        c=float(c),
        d=float(d),
        fitted_date=date.today().isoformat(),
        station=station,
        target=target,
        training_n=n,
        crps_score=float(result.fun),
    )
    logger.debug(
        f"EMOS fit[{station}/{target}]: a={params.a:.4f} b={params.b:.4f} "
        f"c={params.c:.4f} d={params.d:.4f} CRPS={params.crps_score:.4f} n={n}"
    )
    return params


# ---------- Online-update / health types (Agent 3-internal) ----------


@dataclass
class CalibrationHealth:
    """Rolling-window health report used by the online updater."""

    station: str = ""
    target: str = ""
    current_crps: float = 0.0
    baseline_crps: float = 0.0
    bias: float = 0.0
    reliability_score: float = 1.0
    status: str = "GREEN"  # GREEN | YELLOW | RED
    reason: str = ""


@dataclass
class RefitDecision:
    """Output of `EMOSOnlineUpdater.add_observation`."""

    should_refit: bool = False
    reason: str = ""
    window_update_pct: float = 0.0
    crps_degradation_pct: float = 0.0
