"""Metric scale estimation and IMU gravity alignment for local geometry reconstruction."""

from __future__ import annotations

import numpy as np

from .base import GeometryResult

GRAVITY_MPS2 = 9.80665


def rotation_between_vectors(vec_from: np.ndarray, vec_to: np.ndarray) -> np.ndarray:
    """Return a 3x3 SO(3) rotation matrix mapping unit direction ``vec_from`` to ``vec_to``."""
    a = np.asarray(vec_from, dtype=np.float64)
    b = np.asarray(vec_to, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return np.eye(3, dtype=np.float64)
    a = a / na
    b = b / nb

    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        # 180-degree rotation around any axis orthogonal to `a`
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)

    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    vx = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))


def detect_stationary_mask(
    accel_mps2: np.ndarray,
    gyro_rad_s: np.ndarray | None = None,
    gyro_thresh: float = 0.12,
    accel_tol: float = 0.6,
) -> np.ndarray:
    """Identify stationary IMU samples where angular rate is tiny and |a| ≈ g."""
    accel = np.asarray(accel_mps2, dtype=np.float64)
    if accel.ndim != 2 or accel.shape[1] != 3:
        raise ValueError(f"accel_mps2 must have shape (M, 3), got {accel.shape}")

    accel_mag = np.linalg.norm(accel, axis=1)
    mask = np.abs(accel_mag - GRAVITY_MPS2) <= accel_tol
    if gyro_rad_s is not None:
        gyro = np.asarray(gyro_rad_s, dtype=np.float64)
        if gyro.shape != accel.shape:
            raise ValueError(f"gyro_rad_s shape {gyro.shape} != accel shape {accel.shape}")
        gyro_mag = np.linalg.norm(gyro, axis=1)
        mask = mask & (gyro_mag <= gyro_thresh)
    return mask


def estimate_gravity_alignment(
    accel_mps2: np.ndarray,
    gyro_rad_s: np.ndarray | None = None,
    T_world_imu_init: np.ndarray | None = None,
    target_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[np.ndarray, dict[str, float]]:
    """Estimate a 3x3 world rotation ``R_align`` that aligns stationary IMU up-vector to ``target_up``.

    In a stationary accelerometer frame, specific force points opposite to gravity (upward).
    Rotating ``R_imu @ a_stationary`` onto ``target_up`` levels the reconstructed world Z-up plane.
    """
    accel = np.asarray(accel_mps2, dtype=np.float64)
    if len(accel) == 0:
        return np.eye(3, dtype=np.float64), {"stationary_samples": 0.0, "accel_norm": 0.0}

    mask = detect_stationary_mask(accel, gyro_rad_s=gyro_rad_s)
    used = accel[mask] if np.any(mask) else accel
    mean_accel_body = np.mean(used, axis=0)

    if T_world_imu_init is not None:
        R_wi = np.asarray(T_world_imu_init, dtype=np.float64)[:3, :3]
        mean_accel_world = R_wi @ mean_accel_body
    else:
        mean_accel_world = mean_accel_body

    R_align = rotation_between_vectors(mean_accel_world, np.asarray(target_up, dtype=np.float64))
    return R_align, {
        "stationary_samples": float(np.sum(mask)),
        "total_samples": float(len(accel)),
        "accel_norm": float(np.linalg.norm(mean_accel_body)),
    }


def estimate_metric_scale(
    result: GeometryResult,
    reference_positions: np.ndarray | None = None,
    known_depth_scale: float | None = None,
) -> float:
    """Resolve metric scale factor for a ``GeometryResult``.

    Priority:
    1. Explicit ``known_depth_scale`` if provided (> 0).
    2. If ``result.is_metric`` is True, returns ``1.0``.
    3. If ``reference_positions`` (e.g. from VIO/metric prior) are given, solves Sim3 scale
       ratio of trajectory path spans.
    4. Fallback ``1.0``.
    """
    if known_depth_scale is not None and known_depth_scale > 0.0:
        return float(known_depth_scale)
    if result.is_metric:
        return 1.0
    if reference_positions is not None and len(reference_positions) == result.num_frames:
        est = result.positions()
        ref = np.asarray(reference_positions, dtype=np.float64)
        est_c = est - est.mean(axis=0, keepdims=True)
        ref_c = ref - ref.mean(axis=0, keepdims=True)
        denom = float(np.sum(est_c * est_c))
        if denom > 1e-9:
            scale = float(np.sqrt(np.sum(ref_c * ref_c) / denom))
            return max(1e-4, scale)
    return 1.0


def apply_scale_and_gravity(
    result: GeometryResult,
    scale_factor: float = 1.0,
    R_world_align: np.ndarray | None = None,
) -> GeometryResult:
    """Apply metric ``scale_factor`` and ``SO(3)`` gravity alignment to poses and depths."""
    poses = result.poses_T_world_cam.copy()
    poses[:, :3, 3] *= float(scale_factor)

    if R_world_align is not None:
        T_align = np.eye(4, dtype=np.float64)
        T_align[:3, :3] = np.asarray(R_world_align, dtype=np.float64)
        poses = np.einsum("ij,njk->nik", T_align, poses)

    depths = None
    if result.depths is not None:
        depths = (result.depths * float(scale_factor)).astype(np.float32)

    meta = dict(result.metadata)
    meta["applied_scale"] = float(scale_factor)
    meta["gravity_aligned"] = R_world_align is not None

    return GeometryResult(
        poses_T_world_cam=poses,
        intrinsics=result.intrinsics.copy(),
        depths=depths,
        confidences=None if result.confidences is None else result.confidences.copy(),
        is_metric=result.is_metric or abs(scale_factor - 1.0) > 1e-6 or scale_factor == 1.0,
        runtime_s=result.runtime_s,
        peak_mem_gb=result.peak_mem_gb,
        metadata=meta,
    )
