"""Lightweight and perception-marked unit tests for apps/local-mps geometry & bench."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LOCAL_MPS_DIR = Path(__file__).resolve().parents[1]
if str(LOCAL_MPS_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_MPS_DIR))

from bench.metrics import compute_ate, compute_rpe, rank_candidates, umeyama_align
from bench.run_bakeoff import run_bakeoff
from bench.tum import load_tum_sequence, make_synthetic_tum_sequence
from geometry.base import GeometryResult, select_torch_device
from geometry.colmap_baseline import ColmapSiftBackend
from geometry.points import Point3DSample, geometry_to_semidense_points
from geometry.scale import (
    GRAVITY_MPS2,
    apply_scale_and_gravity,
    detect_stationary_mask,
    estimate_gravity_alignment,
    estimate_metric_scale,
)


def _make_rot_y(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def test_geometry_result_validation_and_device() -> None:
    poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 3, axis=0)
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    res = GeometryResult(
        poses_T_world_cam=poses,
        intrinsics=K,
        depths=np.ones((3, 24, 32), dtype=np.float32),
        confidences=np.ones((3, 24, 32), dtype=np.float32),
        is_metric=True,
    )
    res.validate()
    assert res.num_frames == 3
    assert res.positions().shape == (3, 3)
    assert select_torch_device(prefer_mps=False) in ("cpu", "cuda")


def test_umeyama_sim3_ate_and_rpe() -> None:
    seq = make_synthetic_tum_sequence(num_frames=10)
    gt = seq.gt_poses_T_world_cam

    # Apply known scale=2.5, rotation, and translation to estimated positions
    est = gt.copy()
    R_true = _make_rot_y(0.4)
    est[:, :3, 3] = (gt[:, :3, 3] @ R_true.T) / 2.5 + np.array([1.2, -0.5, 0.3])

    scale, _, _, aligned = umeyama_align(est[:, :3, 3], gt[:, :3, 3], with_scale=True)
    assert abs(scale - 2.5) < 1e-4
    assert np.allclose(aligned, gt[:, :3, 3], atol=1e-4)

    ate = compute_ate(est, gt, with_scale=True)
    assert ate.rmse_m < 1e-4
    assert abs(ate.scale_error - 1.5) < 1e-4

    rpe_exact = compute_rpe(gt, gt, delta=1)
    assert rpe_exact.trans_rmse_m < 1e-6
    assert rpe_exact.rot_rmse_deg < 1e-6


def test_imu_gravity_alignment_and_metric_scale() -> None:
    # Tilted IMU stationary segment: gravity reaction along tilted axis
    tilt = _make_rot_y(np.radians(25.0))
    up_body = tilt @ np.array([0.0, 0.0, GRAVITY_MPS2])
    accel = np.vstack(
        [
            np.tile(up_body, (10, 1)),
            np.tile(up_body + np.array([3.0, 0.0, 0.0]), (5, 1)),  # moving burst
        ]
    )
    gyro = np.vstack([np.zeros((10, 3)), np.full((5, 3), 0.8)])

    mask = detect_stationary_mask(accel, gyro)
    assert int(np.sum(mask)) == 10

    R_align, stats = estimate_gravity_alignment(accel, gyro_rad_s=gyro)
    assert stats["stationary_samples"] == 10.0
    aligned_up = R_align @ up_body
    assert np.allclose(aligned_up / np.linalg.norm(aligned_up), [0.0, 0.0, 1.0], atol=1e-5)

    poses = np.repeat(np.eye(4)[None, :, :], 4, axis=0)
    poses[:, :3, 3] = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    K = np.eye(3)
    res = GeometryResult(
        poses_T_world_cam=poses,
        intrinsics=K,
        depths=np.full((4, 8, 8), 2.0, dtype=np.float32),
        is_metric=False,
    )
    scale = estimate_metric_scale(res, reference_positions=poses[:, :3, 3] * 2.0)
    assert abs(scale - 2.0) < 1e-5
    scaled = apply_scale_and_gravity(res, scale_factor=scale, R_world_align=R_align)
    assert np.allclose(scaled.depths, 4.0)


def test_points_backprojection_multiview_and_voxel_fusion() -> None:
    # Two cameras looking along +Z at a planar wall at world Z = 3.0
    h, w = 48, 64
    K = np.array([[60.0, 0.0, w / 2.0], [0.0, 60.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pose0 = np.eye(4, dtype=np.float64)
    pose1 = np.eye(4, dtype=np.float64)
    pose1[:3, 3] = [0.2, 0.0, 0.0]

    depths = np.full((2, h, w), 3.0, dtype=np.float32)
    # Inject a single-frame outlier spike that fails multi-view consistency
    depths[0, 24, 32] = 0.5
    confs = np.full((2, h, w), 0.9, dtype=np.float32)

    res = GeometryResult(
        poses_T_world_cam=np.stack([pose0, pose1], axis=0),
        intrinsics=K,
        depths=depths,
        confidences=confs,
        is_metric=True,
    )
    pts = geometry_to_semidense_points(
        res,
        pixel_stride=4,
        voxel_size=0.05,
        check_consistency=True,
        max_points=500,
    )
    assert len(pts) > 10
    assert isinstance(pts[0], Point3DSample)
    assert pts[0].uid == 1
    z_vals = [p.position_world[2] for p in pts]
    assert all(abs(z - 3.0) < 0.05 for z in z_vals)
    assert all(p.dist_std > 0.0 and p.inv_dist_std > 0.0 for p in pts)


def test_bakeoff_scoring_and_dry_run() -> None:
    report = run_bakeoff(["synthetic"], dry_run=True)
    assert report["rankings"][0]["backend"] == "dry_run_oracle"
    assert report["rankings"][0]["ate_sim3_rmse_m"] == 0.0

    ranked = rank_candidates(
        [
            {
                "backend": "da3",
                "available": True,
                "ate_sim3_rmse_m": 0.06,
                "scale_error": 0.1,
                "runtime_s": 4.0,
                "peak_mem_gb": 3.5,
                "disk_gb": 0.5,
                "commercial_ok": True,
                "is_metric": False,
                "license_name": "Apache-2.0",
            },
            {
                "backend": "pi3",
                "available": True,
                "ate_sim3_rmse_m": 0.05,
                "scale_error": 0.1,
                "runtime_s": 8.0,
                "peak_mem_gb": 6.0,
                "disk_gb": 1.2,
                "commercial_ok": False,
                "is_metric": False,
                "license_name": "CC-BY-NC-4.0",
            },
            {
                "backend": "too_heavy",
                "available": True,
                "ate_sim3_rmse_m": 0.01,
                "scale_error": 0.01,
                "runtime_s": 1.0,
                "peak_mem_gb": 24.0,  # exceeds 20 GB gate
                "disk_gb": 5.0,
                "commercial_ok": True,
                "is_metric": True,
                "license_name": "Apache-2.0",
            },
        ]
    )
    assert ranked[0].backend == "da3"
    heavy = next(r for r in ranked if r.backend == "too_heavy")
    assert not heavy.passed_gates
    assert heavy.composite_score == 0.0


@pytest.mark.perception
def test_perception_tum_and_colmap_smoke() -> None:
    seq = load_tum_sequence("freiburg1_desk", stride=20, max_frames=8)
    assert len(seq.frames) == 8
    ok, reason = ColmapSiftBackend.is_available()
    if not ok:
        pytest.skip(reason)
    res = ColmapSiftBackend().run(seq.frames, intrinsics_hint=seq.intrinsics)
    assert res.num_frames == 8


@pytest.mark.perception
def test_perception_da3_base_and_points_smoke() -> None:
    from geometry.da3 import DepthAnything3Backend

    ok, reason = DepthAnything3Backend.is_available()
    if not ok:
        pytest.skip(reason)
    seq = load_tum_sequence("freiburg1_desk", stride=10, max_frames=8)
    res = DepthAnything3Backend().run(seq.frames, intrinsics_hint=seq.intrinsics)
    assert res.num_frames == 8
    assert res.depths is not None
    pts = geometry_to_semidense_points(res, pixel_stride=6, voxel_size=0.05, max_points=500)
    assert len(pts) > 20
