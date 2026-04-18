"""CRPS helpers re-exported from v1 for use in v2 modules.

Importing from the v1 module is acceptable since these are pure
mathematical functions with no side-effects and no dependency on v1
state.

References
----------
Gneiting & Raftery (2007) "Strictly Proper Scoring Rules, Prediction,
    and Estimation." JASA 102(477), 359–378.
"""

from __future__ import annotations

import numpy as np

# Re-export from v1 (pure math, no production state dependency).
from kalshibot4.shared.calibration.emos import (  # noqa: F401
    EPSILON,
    crps_gaussian,
    crps_gaussian_batch,
)


def mean_crps_gaussian(
    mus: np.ndarray,
    sigmas: np.ndarray,
    observations: np.ndarray,
) -> float:
    """Mean CRPS over a batch of Gaussian forecasts.

    Args:
        mus: Calibrated means, shape (N,).
        sigmas: Calibrated standard deviations, shape (N,).
        observations: Verifying observations, shape (N,).

    Returns:
        Scalar mean CRPS (lower is better).
    """
    return float(np.mean(crps_gaussian_batch(
        np.asarray(mus, dtype=np.float64),
        np.asarray(sigmas, dtype=np.float64),
        np.asarray(observations, dtype=np.float64),
    )))
