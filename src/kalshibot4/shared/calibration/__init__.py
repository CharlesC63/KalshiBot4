"""Shared calibration — EMOS `predict`, CRPS helpers, and verification scoring.

The `fit()` optimizer lives in `kalshibot4.agents.emos_refit.fit` because only
Agent 3 runs the L-BFGS-B minimization. Agents 1 and 4 call `predict` +
`score` from here with params loaded out of Redis / S3.
"""

from kalshibot4.shared.calibration.emos import (
    EPSILON,
    crps_gaussian,
    crps_gaussian_batch,
    predict,
    score,
)

__all__ = [
    "EPSILON",
    "crps_gaussian",
    "crps_gaussian_batch",
    "predict",
    "score",
]
