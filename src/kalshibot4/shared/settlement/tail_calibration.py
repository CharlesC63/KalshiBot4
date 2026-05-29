"""FIX-EMOS-7 — post-hoc tail-calibration wrapper.

Two evaluation-time transforms applied around
:func:`kalshibot4.shared.settlement.intelligence.compute_settlement_probability`:

1. **Variance inflation (H1 fix)** — per (station, target) inflation factor
   ``k_st = max(1.0, σ_resid_30d / σ_pred_30d)`` clipped to
   ``[1.0, TAIL_CAL_INFLATION_CAP]``. Loaded from a JSON cache refreshed
   daily by an offline job; missing entries collapse to ``k_st = 1.0`` so
   the wrapper always degrades to a no-op rather than a hard failure.
2. **Student-t df=5 CDF (H3 fix)** — replaces
   ``scipy.stats.norm.cdf((threshold − μ)/σ)`` with
   ``scipy.stats.t.cdf((threshold − μ)/σ, df=TAIL_CAL_DF)`` everywhere a
   tail probability or PDF is read for evaluation. Identical transform on
   YES and NO sides so probabilities still sum to 1.

The wrapper defaults to DISABLED (``TAIL_CAL_ENABLED=False``). When enabled it
further defaults to SHADOW (``TAIL_CAL_SHADOW=True``): both the Gaussian and
tail-calibrated probabilities are computed and logged side by side, but the
unchanged Gaussian value is returned -- so a 1-day shadow run can compare the
two before flipping ``TAIL_CAL_SHADOW=false`` to take production effect. All
of these gates honour env-var overrides for instant, restart-free changes.

The integration point that actually calls these helpers lives in
:func:`kalshibot4.shared.settlement.intelligence.compute_settlement_probability`
(there is no longer a separate ``apply_tail_calibration`` wrapper).

References
----------
- ``kb4_edge_overconfidence_diagnosis.md`` §3, §6 — H1 + H3 evidence.
- KB3 ``settlement.intelligence`` for the wrapped function's history.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from loguru import logger
from scipy.stats import t as student_t

from kalshibot4.shared.calibration.isotonic_tail import (
    IsotonicTailModel,
    apply_isotonic_correction,
    model_from_bytes,
)
from kalshibot4.shared.calibration.isotonic_tail import (
    s3_key as isotonic_s3_key,
)
from kalshibot4.shared.config.settings import settings
from kalshibot4.shared.models import CalibratedForecast

# Module-level cache of the residual-stats JSON. We only re-read if the
# file's mtime changes — repeated calls on the same forecast tick stay
# fast. Reset by `reset_cache()` (used in tests).
_CACHE_PATH: str | None = None
_CACHE_MTIME: float | None = None
_CACHE_DATA: dict[str, dict] = {}

# Phase E.5: per-(station,target) isotonic model cache. Populated lazily
# on first use and never invalidated within a process — refits are
# expensive and the populator job runs daily, so a stale model for up to
# 24h is acceptable. ``None`` is a NEGATIVE-cache sentinel: we tried to
# load and the S3 key wasn't there, so don't keep banging on S3.
_ISO_CACHE: dict[tuple[str, str], IsotonicTailModel | None] = {}


@dataclass(frozen=True)
class TailCalConfig:
    """Resolved tail-cal configuration for a single call.

    Falls back to env-var → pydantic settings → built-in defaults so the
    wrapper can be flipped without restarting the whole agent. Constructed
    once at the top of :func:`apply_tail_calibration` and threaded through
    all helpers (avoids re-reading env vars in inner loops).
    """

    enabled: bool
    shadow: bool
    df: int
    inflation_cap: float
    residual_stats_path: str
    # Phase E.5: ML isotonic correction. When `isotonic` is True we look
    # up a per-(station,target) `IsotonicTailModel` from S3 (cached in
    # process) and combine its k_iso with the classical scalar.
    isotonic: bool = False
    isotonic_cap: float = 3.0


def _resolve_bool(env_name: str, default: bool) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def resolve_config() -> TailCalConfig:
    # Student-t variance is df/(df-2): undefined for df<=2 (df=1 is Cauchy, df=2
    # is infinite). The integration layer variance-matches the t-scale to sigma,
    # which is only well-defined for df>=3, and feeding df<=0 to scipy yields NaN
    # probabilities that the downstream clamp would silently pin to 0.999. Clamp
    # to the smallest valid df with a loud warning rather than degrade silently.
    raw_df = int(os.environ.get("TAIL_CAL_DF", settings.TAIL_CAL_DF))
    df = raw_df
    if df < 3:
        logger.warning(
            "TAIL_CAL_DF={} is invalid (Student-t variance is undefined for df<=2); "
            "clamping to df=3 so the variance-matched tail stays well-defined.",
            raw_df,
        )
        df = 3
    return TailCalConfig(
        enabled=_resolve_bool("TAIL_CAL_ENABLED", settings.TAIL_CAL_ENABLED),
        shadow=_resolve_bool("TAIL_CAL_SHADOW", settings.TAIL_CAL_SHADOW),
        df=df,
        inflation_cap=float(
            os.environ.get("TAIL_CAL_INFLATION_CAP", settings.TAIL_CAL_INFLATION_CAP),
        ),
        residual_stats_path=os.environ.get(
            "TAIL_CAL_RESIDUAL_STATS_PATH",
            settings.TAIL_CAL_RESIDUAL_STATS_PATH,
        ),
        isotonic=_resolve_bool("TAIL_CAL_ISOTONIC", settings.TAIL_CAL_ISOTONIC),
        isotonic_cap=float(
            os.environ.get("TAIL_CAL_ISOTONIC_CAP", settings.TAIL_CAL_ISOTONIC_CAP),
        ),
    )


def reset_cache() -> None:
    """Forget the in-memory residual-stats + isotonic-model caches. Used by tests."""
    global _CACHE_PATH, _CACHE_MTIME, _CACHE_DATA
    _CACHE_PATH = None
    _CACHE_MTIME = None
    _CACHE_DATA = {}
    _ISO_CACHE.clear()


def _load_isotonic_model(station: str, target: str) -> IsotonicTailModel | None:
    """Pull and cache the per-(station,target) isotonic model from S3.

    Returns ``None`` (and negatively caches) on any failure — missing
    bucket, missing key, deserialise error, etc. Tail-cal must NEVER
    raise from this path: trading agents need a deterministic fallback
    to the classical scalar.
    """
    key = (station.upper(), target.lower())
    if key in _ISO_CACHE:
        return _ISO_CACHE[key]

    # Local import: don't pull boto3 into modules that just want the
    # pure t-prob helpers. The S3 client is built once per process.
    from kalshibot4.shared.s3.client import S3Client

    try:
        s3 = S3Client.from_settings()
        s3_key_str = isotonic_s3_key(station, target)
        blob = s3._get_bytes(s3_key_str)
    except Exception as exc:
        logger.warning(
            "isotonic_tail: S3 fetch failed for {}/{} ({}); falling back to k_classical",
            station,
            target,
            exc,
        )
        _ISO_CACHE[key] = None
        return None

    if blob is None:
        _ISO_CACHE[key] = None
        return None

    model = model_from_bytes(blob)
    _ISO_CACHE[key] = model
    if model is not None:
        logger.info(
            "isotonic_tail loaded {}/{}: training_n={} rmse={:.4f}",
            station,
            target,
            model.training_n,
            model.rmse,
        )
    return model


def _load_residual_stats(path: str) -> dict[str, dict]:
    global _CACHE_PATH, _CACHE_MTIME, _CACHE_DATA
    p = Path(path)
    if not p.exists():
        if _CACHE_PATH != path:
            logger.warning(
                "Tail-cal: residual-stats cache {} not present; k_st=1.0 fallback "
                "for all stations until the daily job populates it.",
                path,
            )
            _CACHE_PATH = path
            _CACHE_DATA = {}
            _CACHE_MTIME = None
        return _CACHE_DATA

    mtime = p.stat().st_mtime
    if _CACHE_PATH == path and _CACHE_MTIME == mtime:
        return _CACHE_DATA

    try:
        with p.open() as f:
            _CACHE_DATA = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Tail-cal: failed to read {} ({}); using empty cache.", path, exc)
        _CACHE_DATA = {}
    _CACHE_PATH = path
    _CACHE_MTIME = mtime
    return _CACHE_DATA


def get_inflation_factor(
    station: str,
    target: str,
    config: TailCalConfig | None = None,
) -> float:
    """Return ``k_st`` clipped to ``[1.0, inflation_cap]``.

    Missing cache, missing station, or non-finite ``k_st`` all collapse to
    1.0 (no-op). This is the fail-safe path: tail-cal must NEVER block
    trading by raising — at worst it reverts to identity.
    """
    cfg = config or resolve_config()
    cache = _load_residual_stats(cfg.residual_stats_path)
    key = f"{station.upper()}/{target.lower()}"
    entry = cache.get(key)
    if not entry:
        return 1.0
    raw = entry.get("k_st")
    if raw is None:
        return 1.0
    try:
        k = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(k):
        return 1.0
    return float(min(max(k, 1.0), cfg.inflation_cap))


# Representative z used to evaluate the isotonic model into a single
# scalar inflation factor. We pick z=2.0 because the diagnosis showed the
# overconfidence kicks in at ~2σ — exactly the regime the wrapper is
# designed to fix. Lower z would dilute the correction; higher z would
# extrapolate aggressively into a region with few training samples.
_ISOTONIC_REPRESENTATIVE_Z = 2.0


def inflate_sigma(
    forecast: CalibratedForecast,
    station: str,
    target: str,
    config: TailCalConfig | None = None,
) -> tuple[CalibratedForecast, float]:
    """Return ``(forecast', k_applied)`` with ``σ' = k · σ_cal``.

    ``forecast'`` is a shallow copy; ``params_used`` and other fields are
    untouched so the EMOS coefficient lineage is preserved for audit.

    Phase E.5: when ``config.isotonic`` is True, the applied factor is
    ``min(isotonic_cap, max(k_classical, k_iso))`` where ``k_iso`` is the
    isotonic estimator evaluated at z=2 (representative tail). The two
    multipliers compose by taking the larger so a strong classical
    inflator is never *under*-cut by a quiet isotonic fit.
    """
    cfg = config or resolve_config()
    k_classical = get_inflation_factor(station, target, cfg)

    k_iso = 1.0
    if cfg.isotonic:
        model = _load_isotonic_model(station, target)
        k_iso = apply_isotonic_correction(
            model,
            _ISOTONIC_REPRESENTATIVE_Z,
            cap=cfg.isotonic_cap,
        )

    k_final = min(cfg.isotonic_cap, max(k_classical, k_iso))
    logger.debug(
        "tail_cal_isotonic station={} target={} k_classical={:.3f} k_iso={:.3f} k_final={:.3f}",
        station,
        target,
        k_classical,
        k_iso,
        k_final,
    )
    if k_final == 1.0 or forecast.sigma_cal <= 0:
        return forecast, 1.0
    new_sigma = float(forecast.sigma_cal * k_final)
    return replace(forecast, sigma_cal=new_sigma), k_final


def t_prob_above(threshold: float, mu: float, sigma: float, df: int) -> float:
    """Student-t replacement for ``CalibratedForecast.prob_above``.

    Uses the SAME location-scale convention as ``norm.cdf((x-μ)/σ)``: this
    helper does NOT renormalise σ to the t-distribution's variance. The
    integration layer decides the variance policy — ``compute_settlement_-
    probability`` passes a variance-matched scale (σ·sqrt((df-2)/df), via
    ``intelligence._t_scale``) so the explicit, capped ``inflate_sigma`` factor
    stays the sole widening channel and the t contributes only fatter tails.
    """
    if sigma <= 0:
        return 1.0 if mu > threshold else 0.0
    z = (threshold - mu) / sigma
    return float(1.0 - student_t.cdf(z, df=df))


def t_prob_below(threshold: float, mu: float, sigma: float, df: int) -> float:
    if sigma <= 0:
        return 1.0 if mu < threshold else 0.0
    z = (threshold - mu) / sigma
    return float(student_t.cdf(z, df=df))


def t_prob_in_range(
    low: float,
    high: float,
    mu: float,
    sigma: float,
    df: int,
) -> float:
    return t_prob_above(low, mu, sigma, df) - t_prob_above(high, mu, sigma, df)


def t_pdf(x: float, mu: float, sigma: float, df: int) -> float:
    """Student-t pdf used by the bias-correction term inside intelligence.py."""
    if sigma <= 0:
        return 0.0
    return float(student_t.pdf((x - mu) / sigma, df=df) / sigma)
