"""GFS vs ECMWF divergence — fade the NWS blend when model families disagree.

Primary path (Track E): read the per-model scalar means
(``inputs.gfs_forecast_mean``, ``inputs.ecmwf_forecast_mean``) populated by
Track D's per-model fetcher (Redis keys ``gfs:*``, ``ecmwf:*``).

Fallback path (Track C backtest compat): if either scalar is missing, fall
back to the legacy ``grand_ensemble_pdf.model_slices`` / ``member_values``
path so existing backtest fixtures that wire a full ``GrandEnsemblePDF``
keep working.
"""

from __future__ import annotations

import math

import numpy as np

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

DIVERGENCE_THRESHOLD_F = 1.5
SIGMOID_SCALE = 2.5
SIGMOID_OFFSET = 0.7
MAX_EDGE = 0.15


def _edge_from_divergence(divergence: float, inputs: SignalInputs) -> float:
    abs_div = abs(divergence)
    if abs_div < DIVERGENCE_THRESHOLD_F:
        return 0.0

    sigma = 3.0
    cf = inputs.calibrated_forecast
    if cf is not None and getattr(cf, "std", 0) > 0:
        sigma = float(cf.std)

    z_score = abs_div / sigma
    raw_edge = 0.12 / (1.0 + math.exp(-SIGMOID_SCALE * (z_score - SIGMOID_OFFSET)))
    edge = min(raw_edge, MAX_EDGE)
    return -edge if divergence < 0 else edge


def _legacy_pdf_divergence(inputs: SignalInputs) -> float | None:
    """Legacy path: reconstruct GFS vs ECMWF mean from GrandEnsemblePDF.

    Returns None when the PDF path cannot be used (caller should then
    return 0.0). Preserved for backtest fixtures that still wire a full
    ``GrandEnsemblePDF`` with ``model_slices`` / ``member_values``.
    """
    pdf = inputs.grand_ensemble_pdf
    if pdf is None:
        return None

    model_slices = getattr(pdf, "model_slices", None)
    if model_slices and "gfs" in model_slices and ("ifs" in model_slices or "aifs" in model_slices):
        gfs_members = np.asarray(model_slices["gfs"], dtype=np.float64)
        parts = []
        if "ifs" in model_slices:
            parts.append(np.asarray(model_slices["ifs"], dtype=np.float64))
        if "aifs" in model_slices:
            parts.append(np.asarray(model_slices["aifs"], dtype=np.float64))
        ecmwf_members = np.concatenate(parts)
    else:
        members = getattr(pdf, "member_values", None)
        if members is None or len(members) < 82:
            return None
        members = np.asarray(members, dtype=np.float64)
        gfs_members = members[:31]
        ecmwf_members = members[31:82]

    gfs_valid = gfs_members[~np.isnan(gfs_members)]
    ecmwf_valid = ecmwf_members[~np.isnan(ecmwf_members)]
    if len(gfs_valid) < 5 or len(ecmwf_valid) < 5:
        return None

    return float(np.mean(ecmwf_valid) - np.mean(gfs_valid))


def compute(inputs: SignalInputs) -> float:
    gfs_mean = inputs.gfs_forecast_mean
    ecmwf_mean = inputs.ecmwf_forecast_mean

    if gfs_mean is not None and ecmwf_mean is not None:
        # Primary path: Track D per-model scalars from Redis.
        divergence = float(ecmwf_mean - gfs_mean)
        return _edge_from_divergence(divergence, inputs)

    # Fallback: legacy GrandEnsemblePDF path (Track C backtest compat).
    legacy_div = _legacy_pdf_divergence(inputs)
    if legacy_div is None:
        return 0.0
    return _edge_from_divergence(legacy_div, inputs)


SIGNAL = AlphaSignal(
    signal_id="gfs_ecmwf_divergence",
    family=SignalFamily.MODEL_DIVERGENCE.value,
    description="GFS vs ECMWF ensemble mean divergence — fade the NWS blend",
    compute=compute,
    weight=1.0,
)
