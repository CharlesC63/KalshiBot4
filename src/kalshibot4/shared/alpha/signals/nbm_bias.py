"""NBM vs GFS divergence — fade the NWS consensus when GFS disagrees.

Primary path (Track E): compare ``inputs.gfs_forecast_mean`` against
``inputs.nbm_forecast_mean`` (both populated by Track D from Redis
``gfs:*`` / ``nbm:*`` keys).

Fallback path (Track C backtest compat): if either scalar is missing, fall
back to the legacy ``grand_ensemble_pdf`` path (GFS slice vs ``pdf.mean``
as the NBM proxy) so existing backtest fixtures keep working.
"""

from __future__ import annotations

import numpy as np

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

DIVERGENCE_THRESHOLD_F = 1.0
MAX_EDGE = 0.10


def _edge_from_divergence(divergence: float, inputs: SignalInputs) -> float:
    abs_div = abs(divergence)
    if abs_div < DIVERGENCE_THRESHOLD_F:
        return 0.0

    sigma = 3.0
    cf = inputs.calibrated_forecast
    if cf is not None and getattr(cf, "std", 0) > 0:
        sigma = float(cf.std)

    z_score = abs_div / sigma
    edge = min(0.02 + 0.03 * z_score, MAX_EDGE)
    return -edge if divergence < 0 else edge


def _legacy_pdf_divergence(inputs: SignalInputs) -> float | None:
    """Legacy path: GFS slice mean vs ``pdf.mean`` as NBM proxy."""
    pdf = inputs.grand_ensemble_pdf
    if pdf is None:
        return None
    model_slices = getattr(pdf, "model_slices", None)
    if not model_slices or "gfs" not in model_slices:
        return None

    gfs_members = np.asarray(model_slices["gfs"], dtype=np.float64)
    gfs_valid = gfs_members[~np.isnan(gfs_members)]
    if len(gfs_valid) < 5:
        return None

    nbm_proxy = getattr(pdf, "mean", None)
    if nbm_proxy is None:
        return None

    return float(np.mean(gfs_valid) - float(nbm_proxy))


def compute(inputs: SignalInputs) -> float:
    gfs_mean = inputs.gfs_forecast_mean
    nbm_mean = inputs.nbm_forecast_mean

    if gfs_mean is not None and nbm_mean is not None:
        # Primary path: Track D per-model scalars from Redis.
        divergence = float(gfs_mean - nbm_mean)
        return _edge_from_divergence(divergence, inputs)

    # Fallback: legacy GrandEnsemblePDF path (Track C backtest compat).
    legacy_div = _legacy_pdf_divergence(inputs)
    if legacy_div is None:
        return 0.0
    return _edge_from_divergence(legacy_div, inputs)


SIGNAL = AlphaSignal(
    signal_id="nbm_bias",
    family=SignalFamily.MODEL_DIVERGENCE.value,
    description="NBM vs GFS divergence — fade the NWS consensus when GFS disagrees",
    compute=compute,
    weight=0.75,
)
