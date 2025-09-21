"""Robust SL(4) homography estimation utilities for VGGT-SLAM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.optimize import least_squares

PLANAR_THRESHOLD = 5e-2
PARALLAX_THRESHOLD = 1e-2
PROJECTIVE_ROW_NORM_THRESHOLD = 5e-2
PROJECTIVE_W_DEVIATION = 5e-2
CONDITION_NUMBER_THRESHOLD = 20.0
MIN_INLIERS = 12


@dataclass
class HomographyEstimationResult:
    matrix: np.ndarray
    inlier_mask: np.ndarray
    inlier_ratio: float
    rms_error: float
    degeneracy: Dict[str, bool]
    quality: Dict[str, float]
    fallback_reason: Optional[str] = None


def to_homogeneous(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.ones((X.shape[0], 1))])


def apply_homography(H: np.ndarray, X: np.ndarray) -> np.ndarray:
    X_h = to_homogeneous(X)
    X_trans = (H @ X_h.T).T
    w = X_trans[:, 3]
    eps = np.where(np.abs(w) < 1e-9, np.sign(w) * 1e-9 + (w == 0) * 1e-9, w)
    return X_trans[:, :3] / eps[:, None]


def is_planar(X: np.ndarray, threshold: float = PLANAR_THRESHOLD) -> bool:
    X_centered = X - X.mean(axis=0)
    _, S, _ = np.linalg.svd(X_centered)
    if S[0] == 0:
        return True
    normal_strength = S[-1] / S[0]
    return normal_strength < threshold


def scale(X: np.ndarray):
    centroid = X.mean(axis=0)
    X_centered = X - centroid
    avg_norm = np.linalg.norm(X_centered, axis=1).mean()
    desired_avg_norm = np.sqrt(3)
    scale_factor = desired_avg_norm / max(avg_norm, 1e-9)
    T = np.eye(4)
    T[:3, :3] *= scale_factor
    T[:3, 3] = -scale_factor * centroid
    X_h = np.hstack([X, np.ones((X.shape[0], 1))])
    X_transformed_h = (T @ X_h.T).T
    X_transformed = X_transformed_h[:, :3]
    return T, X_transformed


def _construct_dlt_matrix(X_src: np.ndarray, X_dst: np.ndarray) -> np.ndarray:
    N = X_src.shape[0]
    x, y, z = X_src[:, 0], X_src[:, 1], X_src[:, 2]
    xp, yp, zp = X_dst[:, 0], X_dst[:, 1], X_dst[:, 2]
    ones = np.ones(N)
    stacked_X = np.stack([x, y, z, ones], axis=1)

    A = np.zeros((3 * N, 16))
    A[0::3, 0:4] = -stacked_X
    A[0::3, 12:16] = np.stack([x * xp, y * xp, z * xp, xp], axis=1)

    A[1::3, 4:8] = -stacked_X
    A[1::3, 12:16] = np.stack([x * yp, y * yp, z * yp, yp], axis=1)

    A[2::3, 8:12] = -stacked_X
    A[2::3, 12:16] = np.stack([x * zp, y * zp, z * zp, zp], axis=1)

    return A


def estimate_3D_homography(X_src: np.ndarray, X_dst: np.ndarray, weights: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    if X_src.shape[0] < 5:
        return None

    A = _construct_dlt_matrix(X_src, X_dst)
    if weights is not None:
        weights = np.clip(weights, 1e-6, None)
        row_weights = np.repeat(np.sqrt(weights), 3)
        A = A * row_weights[:, None]

    try:
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    H = Vt[-1].reshape(4, 4)
    if np.abs(H[3, 3]) < 1e-9:
        return None
    H = H / H[3, 3]

    det = np.linalg.det(H)
    if not np.isfinite(det) or np.abs(det) < 1e-12:
        return None
    scale = np.sign(det) * (np.abs(det) ** 0.25)
    if np.abs(scale) < 1e-12:
        return None
    H = H / scale
    H = H / H[3, 3]
    return H


def _pack_matrix(H: np.ndarray) -> np.ndarray:
    params = H.flatten()
    return params[:-1]


def _unpack_matrix(params: np.ndarray) -> np.ndarray:
    full = np.empty(16)
    full[:-1] = params
    full[-1] = 1.0
    return full.reshape(4, 4)


def refine_homography(H_init: np.ndarray, X_src: np.ndarray, X_dst: np.ndarray, weights: Optional[np.ndarray] = None):
    if weights is None:
        weights = np.ones(X_src.shape[0])
    weights = np.clip(weights, 1e-6, None)
    sqrt_weights = np.sqrt(weights)

    x0 = _pack_matrix(H_init)

    def residual(params: np.ndarray) -> np.ndarray:
        H = _unpack_matrix(params)
        projected = apply_homography(H, X_src)
        diff = (projected - X_dst) * sqrt_weights[:, None]
        return diff.reshape(-1)

    try:
        result = least_squares(residual, x0, max_nfev=50, verbose=0)
        H_opt = _unpack_matrix(result.x)
    except Exception:
        H_opt = H_init.copy()

    if np.abs(H_opt[3, 3]) < 1e-9:
        H_opt = H_init.copy()
    H_opt = H_opt / H_opt[3, 3]

    det = np.linalg.det(H_opt)
    if np.isfinite(det) and np.abs(det) >= 1e-12:
        scale = np.sign(det) * (np.abs(det) ** 0.25)
        if np.abs(scale) >= 1e-12:
            H_opt = H_opt / scale
            H_opt = H_opt / H_opt[3, 3]

    refined = apply_homography(H_opt, X_src)
    errors = np.linalg.norm(refined - X_dst, axis=1)
    rms_error = float(np.sqrt(np.mean(errors ** 2)))
    return H_opt, rms_error, errors


def _compute_quality_metrics(H: np.ndarray) -> Dict[str, float]:
    linear_block = H[:3, :3]
    singular_values = np.linalg.svd(linear_block, compute_uv=False)
    proj_row = H[3, :]
    return {
        "sigma_max": float(singular_values.max()),
        "sigma_min": float(max(singular_values.min(), 1e-12)),
        "condition_number": float(singular_values.max() / max(singular_values.min(), 1e-12)),
        "proj_row_norm": float(np.linalg.norm(proj_row[:3])),
        "proj_row_w": float(proj_row[3]),
    }


def ransac_projective(
    X1_np: np.ndarray,
    X2_np: np.ndarray,
    weights: Optional[np.ndarray] = None,
    threshold: float = 0.01,
    max_iter: int = 300,
    sample_size: int = 5,
) -> HomographyEstimationResult:
    X1 = np.asarray(X1_np, dtype=np.float64)
    X2 = np.asarray(X2_np, dtype=np.float64)
    N = X1.shape[0]

    if N < sample_size:
        return HomographyEstimationResult(
            matrix=np.eye(4),
            inlier_mask=np.zeros(N, dtype=bool),
            inlier_ratio=0.0,
            rms_error=float("inf"),
            degeneracy={"planar": True, "low_parallax": True, "insufficient_inliers": True},
            quality={"sigma_max": 1.0, "sigma_min": 1.0, "condition_number": 1.0, "proj_row_norm": 0.0, "proj_row_w": 1.0},
            fallback_reason="insufficient_points",
        )

    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64).flatten()
        weights = np.clip(weights, 0.0, None)
        if np.sum(weights) <= 0:
            weights = None
    sample_probs = None
    if weights is not None:
        sample_probs = weights / weights.sum()

    best_score = -np.inf
    best_inliers = np.zeros(N, dtype=bool)
    best_H = None

    for _ in range(max_iter):
        if sample_probs is None:
            indices = np.random.choice(N, size=sample_size, replace=False)
        else:
            try:
                indices = np.random.choice(N, size=sample_size, replace=False, p=sample_probs)
            except ValueError:
                indices = np.random.choice(N, size=sample_size, replace=True, p=sample_probs)

        subset_src = X1[indices]
        subset_dst = X2[indices]

        if is_planar(subset_src) or is_planar(subset_dst):
            continue
        baseline = np.linalg.norm(subset_src - subset_dst, axis=1).mean()
        if baseline < PARALLAX_THRESHOLD:
            continue

        H_candidate = estimate_3D_homography(subset_src, subset_dst)
        if H_candidate is None:
            continue

        projected = apply_homography(H_candidate, X1)
        errors = np.linalg.norm(projected - X2, axis=1)
        inliers = errors < threshold
        if inliers.sum() < sample_size:
            continue

        if weights is not None:
            score = weights[inliers].sum()
        else:
            score = inliers.sum()

        if score > best_score:
            best_score = score
            best_inliers = inliers
            best_H = H_candidate

    if best_H is None:
        return HomographyEstimationResult(
            matrix=np.eye(4),
            inlier_mask=np.zeros(N, dtype=bool),
            inlier_ratio=0.0,
            rms_error=float("inf"),
            degeneracy={"planar": True, "low_parallax": True, "insufficient_inliers": True},
            quality={"sigma_max": 1.0, "sigma_min": 1.0, "condition_number": 1.0, "proj_row_norm": 0.0, "proj_row_w": 1.0},
            fallback_reason="ransac_failed",
        )

    inlier_count = best_inliers.sum()
    inlier_ratio = float(inlier_count) / float(N)
    inlier_weights = weights[best_inliers] if weights is not None else None

    degeneracy_flags = {
        "planar": bool(is_planar(X1[best_inliers]) or is_planar(X2[best_inliers])),
        "low_parallax": bool(np.linalg.norm(X1[best_inliers] - X2[best_inliers], axis=1).mean() < PARALLAX_THRESHOLD) if inlier_count > 0 else True,
        "insufficient_inliers": bool(inlier_count < MIN_INLIERS),
    }

    refined_H = estimate_3D_homography(X1[best_inliers], X2[best_inliers], inlier_weights)
    if refined_H is None:
        refined_H = best_H
    refined_H, rms_error, refined_errors = refine_homography(refined_H, X1[best_inliers], X2[best_inliers], inlier_weights)

    quality_metrics = _compute_quality_metrics(refined_H)

    fallback_reason = None
    if degeneracy_flags["insufficient_inliers"]:
        fallback_reason = "insufficient_inliers"
    elif degeneracy_flags["planar"]:
        fallback_reason = "planar_configuration"
    elif degeneracy_flags["low_parallax"]:
        fallback_reason = "low_parallax"
    elif quality_metrics["proj_row_norm"] > PROJECTIVE_ROW_NORM_THRESHOLD:
        fallback_reason = "projective_row_drift"
    elif abs(quality_metrics["proj_row_w"] - 1.0) > PROJECTIVE_W_DEVIATION:
        fallback_reason = "projective_bias"
    elif quality_metrics["condition_number"] > CONDITION_NUMBER_THRESHOLD:
        fallback_reason = "ill_conditioned_linear_block"

    full_inlier_mask = np.zeros(N, dtype=bool)
    full_inlier_mask[best_inliers] = True

    return HomographyEstimationResult(
        matrix=refined_H,
        inlier_mask=full_inlier_mask,
        inlier_ratio=inlier_ratio,
        rms_error=rms_error,
        degeneracy=degeneracy_flags,
        quality=quality_metrics,
        fallback_reason=fallback_reason,
    )
