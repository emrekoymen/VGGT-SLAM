"""Custom GTSAM factors for SL(4) regularisation in VGGT-SLAM."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import gtsam


def _projective_residual(sl4: gtsam.SL4) -> np.ndarray:
    matrix = sl4.matrix()
    return np.array([
        matrix[3, 0],
        matrix[3, 1],
        matrix[3, 2],
        matrix[3, 3] - 1.0,
    ], dtype=float)


def create_projective_regularizer_factor(
    key: int,
    sigma: float,
) -> gtsam.CustomFactor:
    """Create a factor penalising deviation of projective row entries."""

    if sigma <= 0:
        raise ValueError("sigma must be positive for projective regularizer")

    noise = gtsam.noiseModel.Isotropic.Sigma(4, sigma)
    keys = gtsam.KeyVector([key])

    def error_fn(_: gtsam.CustomFactor, values: gtsam.Values, jacobians=None):
        sl4 = values.atSL4(key)
        residual = _projective_residual(sl4)
        if jacobians is not None and len(jacobians) > 0 and jacobians[0] is not None:
            def local_fn(delta: np.ndarray) -> np.ndarray:
                delta_sl4 = gtsam.SL4.Expmap(delta)
                perturbed = sl4.compose(delta_sl4)
                return _projective_residual(perturbed)
            jacobians[0][:] = gtsam.numericalDerivative11(local_fn, np.zeros(15))
        return residual

    return gtsam.CustomFactor(noise, keys, error_fn)
