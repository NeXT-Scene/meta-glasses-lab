"""Evaluation harness for monocular 3D hand tracking, depth anchoring & Neural Band fusion.

Supports:
1. Real TUM RGB-D sequences (`rgb.txt` + `depth.txt` + `groundtruth.txt`) or local
   `.mp4` videos / frame folders evaluated with ``MediaPipeHandBackend``.
2. Controllable synthetic 3D hand + camera-motion + short/long occlusion + Neural
   Band benchmark (deterministic ground truth for exact jitter, depth, SLERP,
   and <30 ms gesture alignment verification).
3. WiLoR + MANO graceful-skip and license / MPS compatibility audit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Allow running both as `python apps/local-mps/hands/eval_hands.py` and as a module
_LOCAL_MPS_DIR = Path(__file__).resolve().parents[1]
if str(_LOCAL_MPS_DIR) not in sys.path:
    sys.path.insert(0, str(_LOCAL_MPS_DIR))

from hands.band_fusion import (
    BandGestureEvent,
    BandMotionSample,
    fuse_band_with_hands,
)
from hands.base import (
    WRIST_IDX,
    HandCameraIntrinsics,
    HandFrameResult,
    HandObservation,
    HandSequenceResult,
    apply_world_transform_to_frame,
    compute_wrist_palm_pose_from_keypoints,
    make_canonical_hand_template,
    quaternion_angular_distance_deg,
    quaternion_xyzw_to_rotation_matrix,
    rotation_matrix_to_quaternion_xyzw,
)
from hands.mediapipe_backend import (
    MediaPipeConfig,
    MediaPipeHandBackend,
    anchor_hand_to_metric_depth,
    interpolate_short_occlusions,
    smooth_hand_sequence,
)
from hands.wilor_backend import WiLoRConfig, WiLoRHandBackend, check_wilor_availability

# TUM Freiburg1 RGB-D nominal intrinsics (640x480)
TUM_FR1_INTRINSICS = HandCameraIntrinsics(
    width=640,
    height=480,
    fx=517.3,
    fy=516.5,
    cx=318.6,
    cy=255.3,
)
TUM_FR2_INTRINSICS = HandCameraIntrinsics(
    width=640,
    height=480,
    fx=520.9,
    fy=521.0,
    cx=325.1,
    cy=249.7,
)


# --- Evaluation Metrics ---


def compute_temporal_jitter_mps2(
    frames: Sequence[HandFrameResult],
    *,
    handedness: str = "right",
    use_world: bool = False,
    max_step_s: float = 0.25,
) -> dict[str, float | int]:
    """Compute frame-to-frame acceleration norm (m/s^2) as a temporal jitter metric."""
    pts: list[np.ndarray] = []
    times_s: list[float] = []
    for fr in frames:
        obs = fr.get_hand(handedness)
        if obs is None or obs.occluded_visual:
            continue
        kp = obs.keypoints_3d_world if (use_world and obs.keypoints_3d_world is not None) else obs.keypoints_3d_cam
        pts.append(kp)
        times_s.append(fr.timestamp_us / 1e6)

    if len(pts) < 3:
        return {
            "sample_count": 0,
            "mean_accel_mps2": 0.0,
            "median_accel_mps2": 0.0,
            "p95_accel_mps2": 0.0,
            "wrist_mean_accel_mps2": 0.0,
        }

    all_accels: list[float] = []
    wrist_accels: list[float] = []
    for i in range(1, len(pts) - 1):
        dt1 = times_s[i] - times_s[i - 1]
        dt2 = times_s[i + 1] - times_s[i]
        if dt1 <= 1e-4 or dt2 <= 1e-4 or dt1 > max_step_s or dt2 > max_step_s:
            continue
        v1 = (pts[i] - pts[i - 1]) / dt1
        v2 = (pts[i + 1] - pts[i]) / dt2
        dt_mid = 0.5 * (dt1 + dt2)
        acc = (v2 - v1) / dt_mid  # (21, 3)
        norms = np.linalg.norm(acc, axis=1)  # (21,)
        all_accels.append(float(np.mean(norms)))
        wrist_accels.append(float(norms[WRIST_IDX]))

    if not all_accels:
        return {
            "sample_count": 0,
            "mean_accel_mps2": 0.0,
            "median_accel_mps2": 0.0,
            "p95_accel_mps2": 0.0,
            "wrist_mean_accel_mps2": 0.0,
        }

    arr = np.asarray(all_accels, dtype=np.float64)
    w_arr = np.asarray(wrist_accels, dtype=np.float64)
    return {
        "sample_count": int(arr.size),
        "mean_accel_mps2": round(float(np.mean(arr)), 4),
        "median_accel_mps2": round(float(np.median(arr)), 4),
        "p95_accel_mps2": round(float(np.percentile(arr, 95)), 4),
        "wrist_mean_accel_mps2": round(float(np.mean(w_arr)), 4),
    }


def compute_wrist_depth_stats(
    frames: Sequence[HandFrameResult],
    *,
    handedness: str | None = None,
    plausible_min_m: float = 0.15,
    plausible_max_m: float = 1.50,
) -> dict[str, Any]:
    """Summarize wrist depth reasonableness and depth-source distribution."""
    depths: list[float] = []
    by_source: dict[str, int] = {}
    sides = ("left", "right") if handedness is None else (handedness.lower(),)
    for fr in frames:
        for side in sides:
            obs = fr.get_hand(side)
            if obs is None:
                continue
            depths.append(float(obs.wrist_depth_m))
            by_source[obs.depth_source] = by_source.get(obs.depth_source, 0) + 1

    if not depths:
        return {
            "count": 0,
            "min_m": None,
            "median_m": None,
            "mean_m": None,
            "max_m": None,
            "plausible_ratio": None,
            "by_source": by_source,
        }
    arr = np.asarray(depths, dtype=np.float64)
    plausible = np.sum((arr >= plausible_min_m) & (arr <= plausible_max_m))
    return {
        "count": int(arr.size),
        "min_m": round(float(np.min(arr)), 4),
        "median_m": round(float(np.median(arr)), 4),
        "mean_m": round(float(np.mean(arr)), 4),
        "max_m": round(float(np.max(arr)), 4),
        "plausible_ratio": round(float(plausible / arr.size), 4),
        "by_source": by_source,
    }


# --- Controllable Synthetic 3D Hand + Occlusion + Band Benchmark ---


def _rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return mz @ my @ mx


def run_synthetic_hand_benchmark(
    *,
    num_frames: int = 90,
    fps: float = 30.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run deterministic controllable 3D hand + occlusion + Neural Band benchmark.

    Clearly labeled as synthetic ground-truth verification (complements real-video
    MediaPipe speed & detection tests when desk SLAM datasets contain no hands).
    """
    rng = np.random.default_rng(seed)
    intrinsics = HandCameraIntrinsics(width=1280, height=720, fx=900.0, fy=900.0, cx=640.0, cy=360.0)
    template = make_canonical_hand_template("right")

    num_frames = max(60, int(num_frames))
    dt_us = round(1_000_000.0 / fps)
    timestamps_us = [i * dt_us for i in range(num_frames)]

    # Inject a short occlusion (~0.33 s <= 0.5 s) and a long out-of-FOV span (~0.80 s > 0.5 s)
    short_len = max(4, min(round(0.33 * fps), num_frames // 6))
    long_len = max(round(0.75 * fps), min(24, num_frames // 3))
    short_start = max(6, round(num_frames * 0.25))
    long_start = max(short_start + short_len + 6, round(num_frames * 0.52))
    long_end = min(num_frames - 4, long_start + long_len)
    short_occ = set(range(short_start, short_start + short_len))
    long_occ = set(range(long_start, long_end))

    gt_kp_world: list[np.ndarray] = []
    gt_kp_cam: list[np.ndarray] = []
    gt_quat_world: list[tuple[float, float, float, float]] = []
    gt_quat_cam: list[tuple[float, float, float, float]] = []
    gt_wrist_depth: list[float] = []
    poses_t_wc: list[np.ndarray] = []

    raw_frames: list[HandFrameResult] = []
    depth_err_metric_cm: list[float] = []
    depth_err_prior_cm: list[float] = []

    # Fixed mounting rotation between wrist frame and Neural Band IMU frame
    r_band_mount = _rot_xyz(0.35, -0.52, 0.28)

    for i in range(num_frames):
        t = timestamps_us[i] / 1e6
        # Smooth camera head motion in world frame
        r_wc = _rot_xyz(0.06 * math.sin(0.8 * t), 0.18 * math.sin(0.5 * t), 0.04 * math.cos(0.7 * t))
        p_wc = np.array([0.08 * math.sin(0.4 * t), 0.03 * math.cos(0.6 * t), 1.50], dtype=np.float64)
        t_wc = np.eye(4, dtype=np.float64)
        t_wc[:3, :3] = r_wc
        t_wc[:3, 3] = p_wc
        poses_t_wc.append(t_wc)

        # Ground-truth hand motion in camera frame (depth 0.38..0.62 m)
        wrist_cam_gt = np.array(
            [
                0.10 + 0.08 * math.sin(1.4 * t),
                0.04 + 0.05 * math.cos(1.1 * t),
                0.48 + 0.10 * math.sin(0.9 * t),
            ],
            dtype=np.float64,
        )
        r_cam_hand_gt = _rot_xyz(0.25 * math.sin(1.2 * t), 0.30 * math.cos(0.9 * t), 0.20 * math.sin(0.7 * t))
        kp_cam_gt = (template @ r_cam_hand_gt.T) + wrist_cam_gt[None, :]
        kp_world_gt = (kp_cam_gt @ r_wc.T) + p_wc[None, :]
        pose_cam_gt = compute_wrist_palm_pose_from_keypoints(kp_cam_gt, handedness="right")
        pose_world_gt = compute_wrist_palm_pose_from_keypoints(kp_world_gt, handedness="right")

        gt_kp_cam.append(kp_cam_gt)
        gt_kp_world.append(kp_world_gt)
        gt_quat_cam.append(pose_cam_gt.wrist_orientation_xyzw)
        gt_quat_world.append(pose_world_gt.wrist_orientation_xyzw)
        gt_wrist_depth.append(float(wrist_cam_gt[2]))

        # Project to 2D pixels + simulate realistic monocular noise
        u = intrinsics.fx * (kp_cam_gt[:, 0] / kp_cam_gt[:, 2]) + intrinsics.cx + rng.normal(0.0, 1.5, size=21)
        v = intrinsics.fy * (kp_cam_gt[:, 1] / kp_cam_gt[:, 2]) + intrinsics.cy + rng.normal(0.0, 1.5, size=21)
        kp2_noisy = np.column_stack([u, v])
        kp3_rel_noisy = (kp_cam_gt - kp_cam_gt[0:1]) + rng.normal(0.0, 0.006, size=(21, 3))

        # Build a metric depth map patch around wrist (sigma = 1.0 cm)
        depth_val_noisy = float(wrist_cam_gt[2] + rng.normal(0.0, 0.010))
        dm = np.full((intrinsics.height, intrinsics.width), np.nan, dtype=np.float32)
        uw, vw = round(u[0]), round(v[0])
        dm[max(0, vw - 12) : min(intrinsics.height, vw + 13), max(0, uw - 12) : min(intrinsics.width, uw + 13)] = (
            depth_val_noisy + rng.normal(0.0, 0.005, size=(1,))
        )

        # Evaluate both metric depth anchoring and palm-width prior fallback
        kp_metric, z_metric, src_metric = anchor_hand_to_metric_depth(
            kp2_noisy, kp3_rel_noisy, intrinsics, depth_map=dm
        )
        _, z_prior, _ = anchor_hand_to_metric_depth(kp2_noisy, kp3_rel_noisy, intrinsics, depth_map=None)
        depth_err_metric_cm.append(abs(z_metric - float(wrist_cam_gt[2])) * 100.0)
        depth_err_prior_cm.append(abs(z_prior - float(wrist_cam_gt[2])) * 100.0)

        fr = HandFrameResult(frame_index=i, timestamp_us=timestamps_us[i])
        if i not in short_occ and i not in long_occ:
            # Add realistic per-frame 3D detection jitter
            kp_noisy = kp_metric + rng.normal(0.0, 0.007, size=(21, 3))
            wp_cam = compute_wrist_palm_pose_from_keypoints(kp_noisy, handedness="right")
            obs = HandObservation(
                handedness="right",
                confidence=float(np.clip(0.91 + rng.normal(0.0, 0.03), 0.70, 0.99)),
                keypoints_3d_cam=kp_noisy,
                wrist_palm_cam=wp_cam,
                keypoints_2d_px=kp2_noisy,
                wrist_depth_m=float(kp_noisy[WRIST_IDX, 2]),
                depth_source=src_metric,
                pose_source="mediapipe",
            )
            fr.right = obs
        apply_world_transform_to_frame(fr, t_wc)
        raw_frames.append(fr)

    # Measure jitter BEFORE smoothing vs One-Euro vs Savitzky-Golay
    jitter_raw = compute_temporal_jitter_mps2(raw_frames, handedness="right", use_world=True)

    interp_frames = interpolate_short_occlusions(raw_frames, max_gap_s=0.5)
    smoothed_oe = smooth_hand_sequence(interp_frames, method="one_euro", min_cutoff=1.5, beta=0.05)
    smoothed_sg = smooth_hand_sequence(interp_frames, method="savgol", savgol_window=7, savgol_polyorder=2)

    jitter_oe = compute_temporal_jitter_mps2(smoothed_oe, handedness="right", use_world=True)
    jitter_sg = compute_temporal_jitter_mps2(smoothed_sg, handedness="right", use_world=True)

    # Short occlusion interpolation accuracy (frames 25..34)
    occ_pos_errs_mm: list[float] = []
    occ_ori_errs_deg: list[float] = []
    for idx in sorted(short_occ):
        obs = interp_frames[idx].right
        assert obs is not None and obs.interpolated
        assert obs.keypoints_3d_world is not None and obs.wrist_palm_world is not None
        pos_err_mm = float(np.linalg.norm(obs.keypoints_3d_world[WRIST_IDX] - gt_kp_world[idx][WRIST_IDX])) * 1000.0
        ori_err_deg = quaternion_angular_distance_deg(obs.wrist_palm_world.wrist_orientation_xyzw, gt_quat_world[idx])
        occ_pos_errs_mm.append(pos_err_mm)
        occ_ori_errs_deg.append(ori_err_deg)

    # Verify long occlusion (>0.5s) was NOT visually interpolated before Band fusion
    long_occ_unfilled_before_band = sum(1 for idx in long_occ if interp_frames[idx].right is None)

    # Generate 100 Hz Neural Band motion stream + 8 pinch/swipe gestures (with known +12ms clock offset)
    clock_offset_us = 12_000
    band_motion: list[BandMotionSample] = []
    for k in range(int(num_frames / fps * 100.0) + 1):
        t_world_us = k * 10_000  # 100 Hz
        # Interpolate nearest frame GT world rotation for band IMU simulation
        f_float = min(num_frames - 1, max(0.0, t_world_us / dt_us))
        i0 = math.floor(f_float)
        i1 = min(num_frames - 1, i0 + 1)
        alpha = f_float - i0
        r0 = quaternion_xyzw_to_rotation_matrix(gt_quat_world[i0])
        r1 = quaternion_xyzw_to_rotation_matrix(gt_quat_world[i1])
        q_w = rotation_matrix_to_quaternion_xyzw(r0 if alpha < 0.5 else r1)
        r_w = quaternion_xyzw_to_rotation_matrix(q_w)
        # IMU measures R_band = R_band_mount^T @ R_world_hand + small 1.5 deg sensor noise
        noise_r = _rot_xyz(*rng.normal(0.0, math.radians(1.5), size=3))
        r_band = r_band_mount.T @ r_w @ noise_r
        q_band = rotation_matrix_to_quaternion_xyzw(r_band)
        band_motion.append(
            BandMotionSample(
                timestamp_us=t_world_us - clock_offset_us,
                orientation_xyzw=q_band,
                handedness="right",
            )
        )

    # 8 discrete gestures arriving with +-9 ms jitter relative to frames
    gesture_frames = sorted(
        {
            min(num_frames - 2, max(2, round(frac * (num_frames - 1))))
            for frac in (0.06, 0.16, 0.24, 0.42, 0.50, 0.65, 0.78, 0.93)
        }
    )
    band_gestures: list[BandGestureEvent] = []
    for j, f_idx in enumerate(gesture_frames):
        jitter_us = round(rng.uniform(-9_000, 9_000))
        band_gestures.append(
            BandGestureEvent(
                timestamp_us=timestamps_us[f_idx] - clock_offset_us + jitter_us,
                gesture="pinch" if j % 2 == 0 else "double_pinch",
                handedness="right",
                finger="index",
                derived=f"checkpoint_{j + 1}",
            )
        )

    base_seq = HandSequenceResult(backend_name="synthetic_mediapipe_sim", frames=smoothed_oe)
    fused_seq, band_summary = fuse_band_with_hands(
        base_seq,
        band_motion=band_motion,
        band_gestures=band_gestures,
        handedness="right",
        clock_offset_us=clock_offset_us,
    )

    # Measure out-of-FOV Band IMU wrist orientation error over long occlusion (frames 55..78)
    band_ori_errs_deg: list[float] = []
    for idx in sorted(long_occ):
        obs = fused_seq.frames[idx].right
        assert obs is not None and obs.pose_source == "neural_band_imu"
        assert obs.wrist_palm_world is not None
        band_ori_errs_deg.append(
            quaternion_angular_distance_deg(obs.wrist_palm_world.wrist_orientation_xyzw, gt_quat_world[idx])
        )

    raw_acc = float(jitter_raw["mean_accel_mps2"])
    oe_acc = float(jitter_oe["mean_accel_mps2"])
    sg_acc = float(jitter_sg["mean_accel_mps2"])

    return {
        "source_type": "synthetic_controllable_ground_truth",
        "num_frames": num_frames,
        "fps": fps,
        "depth_anchoring": {
            "metric_depth_map_mae_cm": round(float(np.mean(depth_err_metric_cm)), 3),
            "metric_depth_map_p95_cm": round(float(np.percentile(depth_err_metric_cm, 95)), 3),
            "palm_width_prior_mae_cm": round(float(np.mean(depth_err_prior_cm)), 3),
            "palm_width_prior_p95_cm": round(float(np.percentile(depth_err_prior_cm, 95)), 3),
        },
        "temporal_smoothing": {
            "raw_jitter": jitter_raw,
            "one_euro_jitter": jitter_oe,
            "savgol_jitter": jitter_sg,
            "one_euro_reduction_pct": round(100.0 * (1.0 - oe_acc / max(raw_acc, 1e-9)), 2),
            "savgol_reduction_pct": round(100.0 * (1.0 - sg_acc / max(raw_acc, 1e-9)), 2),
        },
        "short_occlusion_interp": {
            "gap_frames": len(short_occ),
            "gap_duration_s": round(len(short_occ) / fps, 3),
            "wrist_pos_mae_mm": round(float(np.mean(occ_pos_errs_mm)), 2),
            "wrist_pos_max_mm": round(float(np.max(occ_pos_errs_mm)), 2),
            "wrist_ori_mae_deg": round(float(np.mean(occ_ori_errs_deg)), 2),
        },
        "long_occlusion_band_fallback": {
            "gap_frames": len(long_occ),
            "gap_duration_s": round(len(long_occ) / fps, 3),
            "unfilled_by_visual_interp": long_occ_unfilled_before_band,
            "filled_by_band_imu": band_summary.band_filled_frames,
            "calibrated_space": band_summary.calibration_space,
            "orientation_mae_deg": round(float(np.mean(band_ori_errs_deg)), 2),
            "orientation_max_deg": round(float(np.max(band_ori_errs_deg)), 2),
            "mean_filled_confidence": round(band_summary.mean_filled_confidence, 4),
        },
        "band_gesture_alignment": band_summary.gesture_alignment.to_dict(),
    }


# --- Real TUM RGB-D / Video MediaPipe Evaluation ---


def _parse_tum_index(path: Path) -> list[tuple[float, list[str]]]:
    rows: list[tuple[float, list[str]]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            rows.append((float(parts[0]), parts[1:]))
    return rows


def _nearest_tum_entry(
    entries: Sequence[tuple[float, list[str]]],
    target_t: float,
    max_diff_s: float = 0.05,
) -> list[str] | None:
    if not entries:
        return None
    best = min(entries, key=lambda e: abs(e[0] - target_t))
    if abs(best[0] - target_t) > max_diff_s:
        return None
    return best[1]


def load_tum_sequence(
    tum_dir: str | Path,
    *,
    stride: int = 5,
    max_frames: int = 120,
) -> tuple[list[np.ndarray], list[int], list[np.ndarray | None], list[np.ndarray | None], HandCameraIntrinsics]:
    """Load RGB, metric depth (meters), and GT poses from a TUM RGB-D sequence."""
    from PIL import Image

    root = Path(tum_dir).expanduser()
    rgb_rows = _parse_tum_index(root / "rgb.txt")
    depth_rows = _parse_tum_index(root / "depth.txt")
    gt_rows = _parse_tum_index(root / "groundtruth.txt")
    if not rgb_rows:
        raise FileNotFoundError(f"No rgb.txt found in TUM directory: {root}")

    selected = rgb_rows[:: max(1, stride)][:max_frames]
    t0 = selected[0][0]
    frames: list[np.ndarray] = []
    timestamps_us: list[int] = []
    depths: list[np.ndarray | None] = []
    poses: list[np.ndarray | None] = []

    for ts_s, cols in selected:
        img = Image.open(root / cols[0]).convert("RGB")
        frames.append(np.asarray(img, dtype=np.uint8))
        timestamps_us.append(round((ts_s - t0) * 1_000_000.0))

        d_cols = _nearest_tum_entry(depth_rows, ts_s, max_diff_s=0.05)
        if d_cols is not None and (root / d_cols[0]).exists():
            d_raw = np.asarray(Image.open(root / d_cols[0]), dtype=np.float32)
            # TUM depth factor is 5000 -> meters; 0 means invalid
            d_m = d_raw / 5000.0
            d_m[d_m <= 0.0] = np.nan
            depths.append(d_m)
        else:
            depths.append(None)

        gt_cols = _nearest_tum_entry(gt_rows, ts_s, max_diff_s=0.05)
        if gt_cols is not None and len(gt_cols) >= 7:
            tx, ty, tz, qx, qy, qz, qw = (float(v) for v in gt_cols[:7])
            t_wc = np.eye(4, dtype=np.float64)
            t_wc[:3, :3] = quaternion_xyzw_to_rotation_matrix((qx, qy, qz, qw))
            t_wc[:3, 3] = np.array([tx, ty, tz], dtype=np.float64)
            poses.append(t_wc)
        else:
            poses.append(None)

    intrinsics = TUM_FR2_INTRINSICS if "freiburg2" in root.name else TUM_FR1_INTRINSICS
    return frames, timestamps_us, depths, poses, intrinsics


def load_video_frames(
    video_path: str | Path,
    *,
    stride: int = 1,
    max_frames: int = 120,
) -> tuple[list[np.ndarray], list[int], HandCameraIntrinsics]:
    """Decode RGB frames from an `.mp4` / `.mov` file via OpenCV."""
    import cv2  # type: ignore[import-not-found]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    timestamps_us: list[int] = []
    idx = 0
    try:
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % max(1, stride) == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
                timestamps_us.append(round((idx / max(fps, 1.0)) * 1_000_000.0))
            idx += 1
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Video yielded 0 frames: {video_path}")
    h, w, _ = frames[0].shape
    return frames, timestamps_us, HandCameraIntrinsics.from_any(None, image_width=w, image_height=h)


def evaluate_real_hand_image_sequence(
    image_path: str | Path,
    *,
    num_frames: int = 60,
    fps: float = 30.0,
    target_size: tuple[int, int] = (1280, 720),
    running_mode: str = "IMAGE",
    seed: int = 42,
) -> dict[str, Any]:
    """Create a smooth pan/zoom sequence from a real human-hand photo and run MediaPipe.

    Explicitly labeled as a real-hand-photo camera-pan sequence (real hand appearance,
    real MediaPipe 21-keypoint detector + regressor, paired with synthetic metric depth
    and camera trajectory).
    """
    from PIL import Image

    p = Path(image_path).expanduser()
    base_img = Image.open(p).convert("RGB")
    bw, bh = base_img.size
    out_w, out_h = target_size
    rng = np.random.default_rng(seed)

    # Crop a 88% window and pan/zoom smoothly across the real hand photo
    frames: list[np.ndarray] = []
    timestamps_us: list[int] = []
    depths_metric: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    dt_us = round(1_000_000.0 / fps)

    for i in range(num_frames):
        t = i / fps
        zoom = 0.88 + 0.04 * math.sin(1.2 * t)
        cw = max(64, round(bw * zoom))
        ch = max(64, round(bh * zoom))
        max_dx = max(0, bw - cw)
        max_dy = max(0, bh - ch)
        x0 = round(0.5 * max_dx * (1.0 + math.sin(1.5 * t)))
        y0 = round(0.5 * max_dy * (1.0 + math.cos(1.1 * t)))
        crop = base_img.crop((x0, y0, x0 + cw, y0 + ch)).resize((out_w, out_h), Image.Resampling.BILINEAR)
        arr = np.asarray(crop, dtype=np.int16)
        # Mild realistic sensor shot noise (sigma=2.5 luma levels)
        noise = rng.normal(0.0, 2.5, size=arr.shape)
        rgb = np.clip(arr + noise, 0, 255).astype(np.uint8)
        frames.append(rgb)
        timestamps_us.append(i * dt_us)

        # Simulated metric depth map corresponding to zoom (0.50m..0.58m)
        z_m = 0.54 / (zoom / 0.88)
        depths_metric.append(np.full((out_h, out_w), z_m, dtype=np.float32))

        t_wc = np.eye(4, dtype=np.float64)
        t_wc[:3, :3] = _rot_xyz(0.02 * math.sin(t), 0.08 * math.sin(0.8 * t), 0.0)
        t_wc[:3, 3] = np.array([0.04 * math.sin(t), 0.0, 1.50], dtype=np.float64)
        poses.append(t_wc)

    intr = HandCameraIntrinsics.from_any(None, image_width=out_w, image_height=out_h)

    # Evaluate WITH metric depth map
    res_metric = evaluate_mediapipe_on_frames(
        frames,
        timestamps_us,
        depths=depths_metric,
        poses_T_world_cam=poses,
        intrinsics=intr,
        source_label=f"real_hand_photo_pan:{p.name}@{out_w}x{out_h}:metric_depth:{running_mode}",
        running_mode=running_mode,
    )
    # Also evaluate WITHOUT depth map (palm-width prior ~0.085 m)
    res_prior = evaluate_mediapipe_on_frames(
        frames,
        timestamps_us,
        depths=None,
        poses_T_world_cam=poses,
        intrinsics=intr,
        source_label=f"real_hand_photo_pan:{p.name}@{out_w}x{out_h}:palm_prior:{running_mode}",
        running_mode=running_mode,
    )
    return {
        "with_metric_depth": res_metric,
        "with_palm_width_prior": res_prior,
    }


def evaluate_mediapipe_on_frames(
    frames: Sequence[np.ndarray],
    timestamps_us: Sequence[int],
    *,
    depths: Sequence[np.ndarray | None] | None = None,
    poses_T_world_cam: Sequence[np.ndarray | None] | None = None,
    intrinsics: HandCameraIntrinsics | None = None,
    source_label: str = "real_video",
    running_mode: str = "IMAGE",
) -> dict[str, Any]:
    """Benchmark MediaPipe HandLandmarker speed, detection rate, jitter, and depth."""
    backend_raw = MediaPipeHandBackend(
        MediaPipeConfig(
            running_mode=running_mode,
            smoothing_method="none",
            max_occlusion_gap_s=0.0,
        )
    )
    if not backend_raw.is_available():
        return {
            "source_label": source_label,
            "skipped": True,
            "reason": backend_raw.availability_reason(),
        }

    # Warmup on first frame so model load time is separated from per-frame throughput
    _ = backend_raw.predict_sequence([frames[0]], timestamps_us=[timestamps_us[0]], intrinsics=intrinsics)

    t0 = time.perf_counter()
    seq_raw = backend_raw.predict_sequence(
        frames,
        timestamps_us=timestamps_us,
        depths=depths,
        poses_T_world_cam=poses_T_world_cam,
        intrinsics=intrinsics,
    )
    wall_s = time.perf_counter() - t0

    seq_interp = interpolate_short_occlusions(seq_raw.frames, max_gap_s=0.5)
    seq_oe = smooth_hand_sequence(seq_interp, method="one_euro")
    seq_sg = smooth_hand_sequence(seq_interp, method="savgol")

    jitter_before_r = compute_temporal_jitter_mps2(seq_raw.frames, handedness="right")
    jitter_after_oe_r = compute_temporal_jitter_mps2(seq_oe, handedness="right")
    jitter_after_sg_r = compute_temporal_jitter_mps2(seq_sg, handedness="right")

    jitter_before_l = compute_temporal_jitter_mps2(seq_raw.frames, handedness="left")
    jitter_after_oe_l = compute_temporal_jitter_mps2(seq_oe, handedness="left")

    return {
        "source_label": source_label,
        "skipped": False,
        "num_frames": len(frames),
        "resolution": f"{frames[0].shape[1]}x{frames[0].shape[0]}",
        "runtime_s": round(wall_s, 4),
        "ms_per_frame": round(1000.0 * wall_s / max(1, len(frames)), 2),
        "fps": round(len(frames) / max(wall_s, 1e-6), 2),
        "detection_rate_raw": round(seq_raw.detection_rate(), 4),
        "detection_rate_after_interp": round(
            HandSequenceResult(backend_name="mediapipe", frames=seq_oe).detection_rate(), 4
        ),
        "left_detections_raw": sum(1 for f in seq_raw.frames if f.left is not None),
        "right_detections_raw": sum(1 for f in seq_raw.frames if f.right is not None),
        "wrist_depth_stats": compute_wrist_depth_stats(seq_oe),
        "jitter_right_before": jitter_before_r,
        "jitter_right_after_one_euro": jitter_after_oe_r,
        "jitter_right_after_savgol": jitter_after_sg_r,
        "jitter_left_before": jitter_before_l,
        "jitter_left_after_one_euro": jitter_after_oe_l,
        "model_path": seq_raw.metadata.get("model_path"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Mnesis Local MPS hand tracking & Band fusion.")
    parser.add_argument("--tum-dir", type=str, action="append", default=[], help="TUM RGB-D sequence directory")
    parser.add_argument("--video", type=str, action="append", default=[], help="Local video file (.mp4/.mov)")
    parser.add_argument("--hand-photo", type=str, default=None, help="Real human-hand photo for pan/zoom benchmark")
    parser.add_argument("--stride", type=int, default=5, help="Frame sampling stride")
    parser.add_argument("--max-frames", type=int, default=120, help="Max frames per sequence")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON report path")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report: dict[str, Any] = {
        "synthetic_benchmark": run_synthetic_hand_benchmark(),
        "wilor_audit": check_wilor_availability().to_dict(),
        "real_evaluations": [],
    }

    # Verify WiLoR graceful skip does not raise
    wilor = WiLoRHandBackend(WiLoRConfig(allow_skip=True))
    wilor_probe = wilor.predict_sequence([np.zeros((64, 64, 3), dtype=np.uint8)], timestamps_us=[0])
    report["wilor_skip_verified"] = bool(wilor_probe.metadata.get("skipped", False))

    for tum_path in args.tum_dir:
        p = Path(tum_path).expanduser()
        if p.is_dir():
            frames, ts, depths, poses, intr = load_tum_sequence(p, stride=args.stride, max_frames=args.max_frames)
            res = evaluate_mediapipe_on_frames(
                frames,
                ts,
                depths=depths,
                poses_T_world_cam=poses,
                intrinsics=intr,
                source_label=f"tum:{p.name}",
            )
            report["real_evaluations"].append(res)

    for vid_path in args.video:
        p = Path(vid_path).expanduser()
        if p.is_file():
            frames, ts, intr = load_video_frames(p, stride=args.stride, max_frames=args.max_frames)
            res = evaluate_mediapipe_on_frames(
                frames,
                ts,
                intrinsics=intr,
                source_label=f"video:{p.name}",
            )
            report["real_evaluations"].append(res)

    if args.hand_photo:
        hp = Path(args.hand_photo).expanduser()
        if hp.is_file():
            report["real_hand_photo_720p_image_mode"] = evaluate_real_hand_image_sequence(
                hp, num_frames=60, fps=30.0, target_size=(1280, 720), running_mode="IMAGE"
            )
            report["real_hand_photo_720p_video_mode"] = evaluate_real_hand_image_sequence(
                hp, num_frames=60, fps=30.0, target_size=(1280, 720), running_mode="VIDEO"
            )
            report["real_hand_photo_1080p_video_mode"] = evaluate_real_hand_image_sequence(
                hp, num_frames=30, fps=30.0, target_size=(1920, 1080), running_mode="VIDEO"
            )

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
