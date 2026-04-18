"""NBM vs GFS divergence — fade the NWS consensus when GFS disagrees."""

from __future__ import annotations

import numpy as np

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

DIVERGENCE_THRESHOLD_F = 1.0
MAX_EDGE = 0.10


def compute(inputs: SignalInputs) -> float:
    pdf = inputs.grand_ensemble_pdf
    if pdf is None:
        return 0.0
    model_slices = getattr(pdf, "model_slices", None)
    if not model_slices or "gfs" not in model_slices:
        return 0.0

    gfs_members = np.asarray(model_slices["gfs"], dtype=np.float64)
    gfs_valid = gfs_members[~np.isnan(gfs_members)]
    if len(gfs_valid) < 5:
        return 0.0

    nbm_proxy = getattr(pdf, "mean", None)
    if nbm_proxy is None:
        return 0.0

    divergence = float(np.mean(gfs_valid) - float(nbm_proxy))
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


SIGNAL = AlphaSignal(
    signal_id="nbm_bias",
    family=SignalFamily.MODEL_DIVERGENCE.value,
    description="NBM vs GFS divergence — fade the NWS consensus when GFS disagrees",
    compute=compute,
    weight=0.75,
)
