"""Utilities for working with SL(4) homographies inside VGGT-SLAM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from gtsam import noiseModel


@dataclass
class SL4NoiseConfig:
    """Configuration describing how SL(4) noise models are constructed."""

    base_sigma: float = 0.05
    anchor_sigma: float = 1e-6
    projective_scale: float = 5.0
    projective_indices: Sequence[int] = field(default_factory=lambda: (12, 13, 14))

    def projective_sigma(self) -> float:
        scale = max(self.projective_scale, 1e-6)
        return self.base_sigma / scale


def make_sl4_noise(
    base_sigma: float,
    projective_sigma: float,
    projective_indices: Iterable[int],
) -> noiseModel.Diagonal:
    """Construct a diagonal noise model for SL(4) that boosts projective penalties."""

    sigmas = np.full(15, base_sigma, dtype=float)
    for idx in projective_indices:
        if not 0 <= idx < 15:
            raise ValueError(f"Projective index {idx} outside SL4 tangent dimensionality")
        sigmas[idx] = projective_sigma
    return noiseModel.Diagonal.Sigmas(sigmas)


def project_sl4_to_sim3(matrix: np.ndarray) -> np.ndarray:
    """Project a 4x4 SL(4) matrix to its closest Sim(3) approximation."""

    if matrix.shape != (4, 4):
        raise ValueError("Expected a 4x4 homography matrix")

    linear = matrix[:3, :3]
    det = np.linalg.det(linear)
    if det == 0:
        det = 1e-9
    scale = np.cbrt(abs(det))
    u, _, vh = np.linalg.svd(linear)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vh
    sim_block = scale * rotation
    w = matrix[3, 3]
    if abs(w) < 1e-9:
        w = np.sign(w) * 1e-9 if w != 0 else 1.0
    translation = matrix[:3, 3] / w
    sim3 = np.eye(4)
    sim3[:3, :3] = sim_block
    sim3[:3, 3] = translation
    return sim3
