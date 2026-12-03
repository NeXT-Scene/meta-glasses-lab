"""Semi-dense 3D point cloud backprojection, multi-view consistency filtering, and voxel fusion.

Produces points matching ``apps/aria-bridge/vrs_mps_bridge.py:Point3DSample``
(``uid, position_world, inv_dist_std, dist_std``) for direct Aria MPS export.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import GeometryResult


@dataclass(frozen=True)
class Point3DSample:
    """3D world point compatible with Aria MPS ``semidense_points.csv.gz``."""

    uid: int
    position_world: tuple[float, float, float]
    inv_dist_std: float = 0.015
    dist_std: float = 0.04


def backproject_depth_map(
    depth: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    confidence: np.ndarray | None = None,
    stride: int = 4,
    depth_min: float = 0.15,
    depth_max: float = 12.0,
    conf_thresh: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backproject a single depth map into world coordinates.

    Returns ``(pts_world (M, 3), depths_m (M,), confs (M,))``.
    """
    h, w = depth.shape
    ys = np.arange(0, h, max(1, stride))
    xs = np.arange(0, w, max(1, stride))
    grid_x, grid_y = np.meshgrid(xs, ys)

    d = depth[grid_y, grid_x].astype(np.float64)
    if confidence is not None:
        c = confidence[grid_y, grid_x].astype(np.float64)
    else:
        c = np.ones_like(d, dtype=np.float64)

    valid = np.isfinite(d) & (d >= depth_min) & (d <= depth_max) & (c >= conf_thresh)
    if not np.any(valid):
        return np.zeros((0, 3)), np.zeros((0,)), np.zeros((0,))

    u = grid_x[valid].astype(np.float64)
    v = grid_y[valid].astype(np.float64)
    dv = d[valid]
    cv = np.clip(c[valid], 0.05, 1.0)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x_cam = (u - cx) * dv / fx
    y_cam = (v - cy) * dv / fy
    z_cam = dv

    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
    R = T_world_cam[:3, :3]
    t = T_world_cam[:3, 3]
    pts_world = (pts_cam @ R.T) + t
    return pts_world, dv, cv


def filter_multiview_consistency(
    pts_world: np.ndarray,
    source_frame_idx: int,
    poses_T_world_cam: np.ndarray,
    intrinsics: np.ndarray,
    depths: np.ndarray,
    rel_depth_tol: float = 0.12,
    min_support_views: int = 1,
) -> np.ndarray:
    """Keep points whose depth agrees with reprojected depth in neighboring keyframes."""
    if len(pts_world) == 0 or len(poses_T_world_cam) < 2:
        return np.ones(len(pts_world), dtype=bool)

    n, h, w = depths.shape
    neighbors = [j for j in (source_frame_idx - 1, source_frame_idx + 1) if 0 <= j < n]
    if not neighbors:
        return np.ones(len(pts_world), dtype=bool)

    support_counts = np.zeros(len(pts_world), dtype=np.int32)
    for j in neighbors:
        T_cw = np.linalg.inv(poses_T_world_cam[j])
        K_j = intrinsics if intrinsics.ndim == 2 else intrinsics[j]
        pts_c = (pts_world @ T_cw[:3, :3].T) + T_cw[:3, 3]
        z = pts_c[:, 2]
        in_front = z > 0.1
        if not np.any(in_front):
            continue

        u = np.round(K_j[0, 0] * (pts_c[:, 0] / np.maximum(z, 1e-6)) + K_j[0, 2]).astype(np.int32)
        v = np.round(K_j[1, 1] * (pts_c[:, 1] / np.maximum(z, 1e-6)) + K_j[1, 2]).astype(np.int32)
        in_img = in_front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not np.any(in_img):
            continue

        d_ref = depths[j, v[in_img], u[in_img]].astype(np.float64)
        z_proj = z[in_img]
        valid_ref = np.isfinite(d_ref) & (d_ref > 0.1)
        rel_err = np.abs(z_proj - d_ref) / np.maximum(np.maximum(z_proj, d_ref), 1e-3)
        ok = valid_ref & (rel_err <= rel_depth_tol)

        idx_img = np.flatnonzero(in_img)
        support_counts[idx_img[ok]] += 1

    return support_counts >= min_support_views


def voxel_downsample_points(
    pts_world: np.ndarray,
    dist_stds: np.ndarray,
    inv_dist_stds: np.ndarray,
    voxel_size: float = 0.03,
    max_points: int | None = 50000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voxel-grid downsample world points, averaging positions and uncertainties per voxel."""
    if len(pts_world) == 0:
        return pts_world, dist_stds, inv_dist_stds

    vs = max(1e-4, float(voxel_size))
    keys = np.floor(pts_world / vs).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    num_vox = len(counts)

    sum_pts = np.zeros((num_vox, 3), dtype=np.float64)
    np.add.at(sum_pts, inverse, pts_world)
    out_pts = sum_pts / counts[:, None]

    sum_dist = np.zeros(num_vox, dtype=np.float64)
    np.add.at(sum_dist, inverse, dist_stds)
    out_dist = sum_dist / counts

    sum_inv = np.zeros(num_vox, dtype=np.float64)
    np.add.at(sum_inv, inverse, inv_dist_stds)
    out_inv = sum_inv / counts

    if max_points is not None and num_vox > max_points:
        step = max(1, num_vox // max_points)
        out_pts = out_pts[::step][:max_points]
        out_dist = out_dist[::step][:max_points]
        out_inv = out_inv[::step][:max_points]

    return out_pts, out_dist, out_inv


def geometry_to_semidense_points(
    result: GeometryResult,
    pixel_stride: int = 8,
    voxel_size: float = 0.03,
    conf_thresh: float = 0.25,
    depth_min: float = 0.15,
    depth_max: float = 12.0,
    check_consistency: bool = True,
    rel_depth_tol: float = 0.15,
    base_rel_std: float = 0.02,
    max_points: int = 25000,
) -> list[Point3DSample]:
    """Backproject depth maps, enforce multi-view consistency, voxel-downsample, and emit ``Point3DSample``."""
    if result.depths is None:
        return []

    all_pts: list[np.ndarray] = []
    all_dist_std: list[np.ndarray] = []
    all_inv_std: list[np.ndarray] = []

    for i in range(result.num_frames):
        conf_i = None if result.confidences is None else result.confidences[i]
        pts_i, d_i, c_i = backproject_depth_map(
            depth=result.depths[i],
            K=result.intrinsics_for(i),
            T_world_cam=result.poses_T_world_cam[i],
            confidence=conf_i,
            stride=pixel_stride,
            depth_min=depth_min,
            depth_max=depth_max,
            conf_thresh=conf_thresh,
        )
        if len(pts_i) == 0:
            continue

        if check_consistency and result.num_frames >= 2:
            keep = filter_multiview_consistency(
                pts_i,
                source_frame_idx=i,
                poses_T_world_cam=result.poses_T_world_cam,
                intrinsics=result.intrinsics,
                depths=result.depths,
                rel_depth_tol=rel_depth_tol,
                min_support_views=1,
            )
            if np.any(keep):
                pts_i, d_i, c_i = pts_i[keep], d_i[keep], c_i[keep]
            else:
                continue

        # First-order uncertainty propagation: sigma_d ~ base_rel_std * d / conf, sigma_(1/d) = sigma_d / d^2
        dist_std = np.maximum(0.005, base_rel_std * d_i / np.maximum(c_i, 0.2))
        inv_dist_std = dist_std / np.maximum(d_i * d_i, 1e-4)
        all_pts.append(pts_i)
        all_dist_std.append(dist_std)
        all_inv_std.append(inv_dist_std)

    if not all_pts:
        return []

    pts_cat = np.concatenate(all_pts, axis=0)
    dist_cat = np.concatenate(all_dist_std, axis=0)
    inv_cat = np.concatenate(all_inv_std, axis=0)

    vox_pts, vox_dist, vox_inv = voxel_downsample_points(
        pts_cat,
        dist_cat,
        inv_cat,
        voxel_size=voxel_size,
        max_points=max_points,
    )

    return [
        Point3DSample(
            uid=idx + 1,
            position_world=(round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5)),
            inv_dist_std=round(float(inv_s), 6),
            dist_std=round(float(d_s), 5),
        )
        for idx, (p, d_s, inv_s) in enumerate(zip(vox_pts, vox_dist, vox_inv, strict=True))
    ]
