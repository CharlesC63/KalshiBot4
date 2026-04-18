"""GFS vs ECMWF divergence — fade the NWS blend when model families disagree."""

from __future__ import annotations

import math

import numpy as np

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

DIVERGENCE_THRESHOLD_F = 1.5
SIGMOID_SCALE = 2.5
SIGMOID_OFFSET = 0.7
MAX_EDGE = 0.15


def compute(inputs: SignalInputs) -> float:
    pdf = inputs.grand_ensemble_pdf
    if pdf is None:
        return 0.0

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
            return 0.0
        members = np.asarray(members, dtype=np.float64)
        gfs_members = members[:31]
        ecmwf_members = members[31:82]

    gfs_valid = gfs_members[~np.isnan(gfs_members)]
    ecmwf_valid = ecmwf_members[~np.isnan(ecmwf_members)]
    if len(gfs_valid) < 5 or len(ecmwf_valid) < 5:
        return 0.0

    divergence = float(np.mean(ecmwf_valid) - np.mean(gfs_valid))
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


SIGNAL = AlphaSignal(
    signal_id="gfs_ecmwf_divergence",
    family=SignalFamily.MODEL_DIVERGENCE.value,
    description="GFS vs ECMWF ensemble mean divergence — fade the NWS blend",
    compute=compute,
    weight=1.0,
)
