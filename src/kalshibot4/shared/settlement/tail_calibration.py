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

The wrapper is enabled by default (``TAIL_CAL_ENABLED=True``); set the env
var ``TAIL_CAL_ENABLED=false`` (or any falsy pydantic value) for instant
rollback. Setting ``TAIL_CAL_SHADOW=true`` disables the production effect
but emits side-by-side logs so a 1-day shadow run can compare wrapped vs.
unwrapped probabilities before flipping the gate.

References
----------
- ``kb4_edge_overconfidence_diagnosis.md`` §3, §6 — H1 + H3 evidence.
- KB3 ``settlement.intelligence`` for the wrapped function's history.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from kalshibot4.shared.config.settings import settings
from kalshibot4.shared.models import CalibratedForecast

logger = logging.getLogger(__name__)

# Module-level cache of the residual-stats JSON. We only re-read if the
# file's mtime changes — repeated calls on the same forecast tick stay
# fast. Reset by `reset_cache()` (used in tests).
_CACHE_PATH: str | None = None
_CACHE_MTIME: float | None = None
_CACHE_DATA: dict[str, dict] = {}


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


def _resolve_bool(env_name: str, default: bool) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def resolve_config() -> TailCalConfig:
    return TailCalConfig(
        enabled=_resolve_bool("TAIL_CAL_ENABLED", settings.TAIL_CAL_ENABLED),
        shadow=_resolve_bool("TAIL_CAL_SHADOW", settings.TAIL_CAL_SHADOW),
        df=int(os.environ.get("TAIL_CAL_DF", settings.TAIL_CAL_DF)),
        inflation_cap=float(
            os.environ.get("TAIL_CAL_INFLATION_CAP", settings.TAIL_CAL_INFLATION_CAP),
        ),
        residual_stats_path=os.environ.get(
            "TAIL_CAL_RESIDUAL_STATS_PATH",
            settings.TAIL_CAL_RESIDUAL_STATS_PATH,
        ),
    )


def reset_cache() -> None:
    """Forget the in-memory residual-stats cache. Used by tests."""
    global _CACHE_PATH, _CACHE_MTIME, _CACHE_DATA
    _CACHE_PATH = None
    _CACHE_MTIME = None
    _CACHE_DATA = {}


def _load_residual_stats(path: str) -> dict[str, dict]:
    global _CACHE_PATH, _CACHE_MTIME, _CACHE_DATA
    p = Path(path)
    if not p.exists():
        if _CACHE_PATH != path:
            logger.warning(
                "Tail-cal: residual-stats cache %s not present; k_st=1.0 fallback "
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
        logger.warning("Tail-cal: failed to read %s (%s); using empty cache.", path, exc)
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


def inflate_sigma(
    forecast: CalibratedForecast,
    station: str,
    target: str,
    config: TailCalConfig | None = None,
) -> tuple[CalibratedForecast, float]:
    """Return ``(forecast', k_applied)`` with ``σ' = k · σ_cal``.

    ``forecast'`` is a shallow copy; ``params_used`` and other fields are
    untouched so the EMOS coefficient lineage is preserved for audit.
    """
    cfg = config or resolve_config()
    k = get_inflation_factor(station, target, cfg)
    if k == 1.0 or forecast.sigma_cal <= 0:
        return forecast, 1.0
    new_sigma = float(forecast.sigma_cal * k)
    return replace(forecast, sigma_cal=new_sigma), k


def t_prob_above(threshold: float, mu: float, sigma: float, df: int) -> float:
    """Student-t replacement for ``CalibratedForecast.prob_above``.

    Uses the SAME location-scale convention as ``norm.cdf((x-μ)/σ)`` —
    we are NOT renormalising σ to the t-distribution's variance, because
    the diagnosis fits σ to the empirical residual std and we just want
    fatter tails on the same scale.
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
    low: float, high: float, mu: float, sigma: float, df: int,
) -> float:
    return t_prob_above(low, mu, sigma, df) - t_prob_above(high, mu, sigma, df)


def t_pdf(x: float, mu: float, sigma: float, df: int) -> float:
    """Student-t pdf used by the bias-correction term inside intelligence.py."""
    if sigma <= 0:
        return 0.0
    return float(student_t.pdf((x - mu) / sigma, df=df) / sigma)
