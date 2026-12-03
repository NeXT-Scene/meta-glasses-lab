"""Trajectory evaluation metrics (Umeyama Sim3/SE3 ATE, RPE, evo cross-check) and bake-off scorer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ATEResult:
    rmse_m: float
    mean_m: float
    median_m: float
    max_m: float
    scale: float
    scale_error: float
    aligned_positions: np.ndarray


@dataclass(frozen=True)
class RPEResult:
    trans_rmse_m: float
    rot_rmse_deg: float


@dataclass(frozen=True)
class BakeoffScore:
    backend: str
    available: bool
    passed_gates: bool
    composite_score: float
    ate_sim3_rmse_m: float
    scale_error: float
    runtime_s: float
    peak_mem_gb: float
    disk_gb: float
    commercial_ok: bool
    license_name: str
    notes: str = ""


def umeyama_align(
    est_positions: np.ndarray,
    gt_positions: np.ndarray,
    with_scale: bool = True,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Umeyama alignment solving ``s * R @ est + t ≈ gt``.

    Returns ``(scale, R, t, aligned_est_positions)``.
    """
    est = np.asarray(est_positions, dtype=np.float64)
    gt = np.asarray(gt_positions, dtype=np.float64)
    if est.shape != gt.shape or est.ndim != 2 or est.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {est.shape} vs {gt.shape}")
    if len(est) < 2:
        return 1.0, np.eye(3), gt[0] - est[0] if len(est) == 1 else np.zeros(3), gt.copy()

    mu_est = est.mean(axis=0)
    mu_gt = gt.mean(axis=0)
    x = est - mu_est
    y = gt - mu_gt

    var_x = float(np.mean(np.sum(x * x, axis=1)))
    if var_x < 1e-12:
        return 1.0, np.eye(3), mu_gt - mu_est, est + (mu_gt - mu_est)

    cov = (y.T @ x) / float(len(est))
    u, d, vt = np.linalg.svd(cov)
    s_mat = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        s_mat[2, 2] = -1.0

    R = u @ s_mat @ vt
    if with_scale:
        scale = float(np.trace(np.diag(d) @ s_mat) / var_x)
    else:
        scale = 1.0
    t = mu_gt - scale * (R @ mu_est)
    aligned = (scale * (est @ R.T)) + t
    return scale, R, t, aligned


def compute_ate(
    est_poses: np.ndarray,
    gt_poses: np.ndarray,
    with_scale: bool = True,
) -> ATEResult:
    """Compute Absolute Trajectory Error (ATE) after Umeyama Sim3 (or SE3) alignment."""
    est_pos = np.asarray(est_poses, dtype=np.float64)[:, :3, 3]
    gt_pos = np.asarray(gt_poses, dtype=np.float64)[:, :3, 3]

    scale, _, _, aligned = umeyama_align(est_pos, gt_pos, with_scale=with_scale)
    errs = np.linalg.norm(aligned - gt_pos, axis=1)
    return ATEResult(
        rmse_m=float(np.sqrt(np.mean(errs * errs))),
        mean_m=float(np.mean(errs)),
        median_m=float(np.median(errs)),
        max_m=float(np.max(errs)),
        scale=float(scale),
        scale_error=float(abs(scale - 1.0)),
        aligned_positions=aligned,
    )


def compute_rpe(
    est_poses: np.ndarray,
    gt_poses: np.ndarray,
    delta: int = 1,
    align_scale: float = 1.0,
) -> RPEResult:
    """Compute Relative Pose Error (RPE) translation (m) and rotation (deg) RMSE."""
    est = np.asarray(est_poses, dtype=np.float64).copy()
    gt = np.asarray(gt_poses, dtype=np.float64)
    if len(est) <= delta:
        return RPEResult(trans_rmse_m=0.0, rot_rmse_deg=0.0)

    est[:, :3, 3] *= float(align_scale)
    trans_sq: list[float] = []
    rot_sq: list[float] = []
    for i in range(len(est) - delta):
        rel_est = np.linalg.inv(est[i]) @ est[i + delta]
        rel_gt = np.linalg.inv(gt[i]) @ gt[i + delta]
        err = np.linalg.inv(rel_gt) @ rel_est
        t_err = float(np.linalg.norm(err[:3, 3]))
        cos_theta = float(np.clip((np.trace(err[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
        r_err_deg = math.degrees(math.acos(cos_theta))
        trans_sq.append(t_err * t_err)
        rot_sq.append(r_err_deg * r_err_deg)

    return RPEResult(
        trans_rmse_m=float(math.sqrt(sum(trans_sq) / len(trans_sq))),
        rot_rmse_deg=float(math.sqrt(sum(rot_sq) / len(rot_sq))),
    )


def cross_check_with_evo(
    est_poses: np.ndarray,
    gt_poses: np.ndarray,
    timestamps_s: np.ndarray,
) -> dict[str, float] | None:
    """Cross-verify Sim3 ATE & RPE using the ``evo`` package when installed."""
    try:
        from evo.core import metrics, trajectory
    except ImportError:
        return None

    traj_ref = trajectory.PoseTrajectory3D(
        poses_se3=[p for p in gt_poses],
        timestamps=np.asarray(timestamps_s, dtype=np.float64),
    )
    traj_est = trajectory.PoseTrajectory3D(
        poses_se3=[p for p in est_poses],
        timestamps=np.asarray(timestamps_s, dtype=np.float64),
    )
    traj_est.align(traj_ref, correct_scale=True)

    ape_metric = metrics.APE(metrics.PoseRelation.translation_part)
    ape_metric.process_data((traj_ref, traj_est))
    ape_stats = ape_metric.get_all_statistics()

    rpe_metric = metrics.RPE(metrics.PoseRelation.translation_part, delta=1.0)
    rpe_metric.process_data((traj_ref, traj_est))
    rpe_stats = rpe_metric.get_all_statistics()

    return {
        "evo_ate_rmse_m": float(ape_stats["rmse"]),
        "evo_rpe_trans_rmse_m": float(rpe_stats["rmse"]),
    }


def rank_candidates(records: list[dict[str, Any]], max_mem_gb: float = 20.0) -> list[BakeoffScore]:
    """Score and rank geometry bake-off candidates using the Mnesis weighted rubric.

    Weights:
        ATE (40%), scale_error (15%), speed (15%), commercial license (20%), disk footprint (10%).
    Hard gates:
        available == True and peak_mem_gb <= max_mem_gb (20.0 GB).
    """
    valid_ates = [float(r["ate_sim3_rmse_m"]) for r in records if r.get("available") and np.isfinite(r.get("ate_sim3_rmse_m", np.inf))]
    valid_times = [float(r["runtime_s"]) for r in records if r.get("available") and float(r.get("runtime_s", 0.0)) > 0]
    valid_disks = [float(r["disk_gb"]) for r in records if r.get("available")]

    min_ate = min(valid_ates) if valid_ates else 0.1
    min_time = min(valid_times) if valid_times else 1.0
    max_disk = max(valid_disks + [1.0])

    scored: list[BakeoffScore] = []
    for r in records:
        avail = bool(r.get("available", False))
        mem = float(r.get("peak_mem_gb", 0.0))
        passed_gates = avail and (mem <= max_mem_gb)

        ate = float(r.get("ate_sim3_rmse_m", 999.0))
        scale_err = float(r.get("scale_error", 1.0))
        runtime_s = float(r.get("runtime_s", 999.0))
        disk_gb = float(r.get("disk_gb", 0.0))
        commercial_ok = bool(r.get("commercial_ok", False))
        is_metric = bool(r.get("is_metric", False))

        if not passed_gates or not np.isfinite(ate):
            comp = 0.0
        else:
            ate_score = min(1.0, min_ate / max(ate, 1e-4))
            scale_score = max(0.0, 1.0 - min(1.0, scale_err)) if is_metric else 0.25
            speed_score = min(1.0, min_time / max(runtime_s, 1e-3))
            license_score = 1.0 if commercial_ok else 0.0
            disk_score = max(0.0, 1.0 - (disk_gb / max(max_disk, 1.0)) * 0.8)
            comp = (
                0.40 * ate_score
                + 0.15 * scale_score
                + 0.15 * speed_score
                + 0.20 * license_score
                + 0.10 * disk_score
            ) * 100.0

        scored.append(
            BakeoffScore(
                backend=str(r["backend"]),
                available=avail,
                passed_gates=passed_gates,
                composite_score=round(comp, 2),
                ate_sim3_rmse_m=round(ate, 4) if np.isfinite(ate) else float("inf"),
                scale_error=round(scale_err, 4) if np.isfinite(scale_err) else float("inf"),
                runtime_s=round(runtime_s, 2),
                peak_mem_gb=round(mem, 2),
                disk_gb=round(disk_gb, 3),
                commercial_ok=commercial_ok,
                license_name=str(r.get("license_name", "unknown")),
                notes=str(r.get("notes", "")),
            )
        )

    scored.sort(key=lambda s: (s.passed_gates, s.composite_score), reverse=True)
    return scored
