"""Zero-license MediaPipe HandLandmarker backend with metric depth anchoring,
world-frame transformation, One-Euro / Savitzky-Golay smoothing, and short-occlusion
interpolation (<= 0.5 s).

Model asset (Apache 2.0, ~7.8 MB):
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
Automatically cached at ``~/.cache/mnesis-models/mediapipe/hand_landmarker.task``.
"""

from __future__ import annotations

import importlib.util
import math
import shutil
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .base import (
    DEFAULT_PALM_LENGTH_M,
    DEFAULT_PALM_WIDTH_M,
    INDEX_MCP_IDX,
    MIDDLE_MCP_IDX,
    PINKY_MCP_IDX,
    WRIST_IDX,
    HandBackend,
    HandCameraIntrinsics,
    HandFrameResult,
    HandObservation,
    HandSequenceResult,
    WristPalmPose,
    apply_world_transform_to_frame,
    apply_world_transform_to_observation,
    compute_wrist_palm_pose_from_keypoints,
    get_model_cache_dir,
    quaternion_xyzw_to_rotation_matrix,
    slerp_quaternion_xyzw,
    transform_keypoints_to_world,
)

MEDIAPIPE_HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MEDIAPIPE_MODEL_FILENAME = "hand_landmarker.task"
MIN_FREE_DISK_GB = 10.0

# Plausible egocentric hand depth range (meters from camera)
MIN_HAND_DEPTH_M = 0.12
MAX_HAND_DEPTH_M = 2.50


def default_mediapipe_model_path() -> Path:
    """Return `~/.cache/mnesis-models/mediapipe/hand_landmarker.task`."""
    return get_model_cache_dir() / "mediapipe" / MEDIAPIPE_MODEL_FILENAME


def ensure_mediapipe_model(
    model_path: str | Path | None = None,
    *,
    url: str = MEDIAPIPE_HAND_LANDMARKER_URL,
    timeout_s: float = 60.0,
) -> Path:
    """Ensure the official MediaPipe `.task` model exists in `~/.cache/mnesis-models/mediapipe/`."""
    target = Path(model_path).expanduser() if model_path is not None else default_mediapipe_model_path()
    if target.exists() and target.stat().st_size > 100_000:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target.parent)
    free_gb = usage.free / (1024.0**3)
    if free_gb < MIN_FREE_DISK_GB:
        raise RuntimeError(
            f"Refusing to download MediaPipe model: only {free_gb:.2f} GiB free on disk "
            f"(minimum required: {MIN_FREE_DISK_GB:.1f} GiB)."
        )

    tmp_path = target.with_suffix(".task.tmp")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "mnesis-local-mps/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        if tmp_path.stat().st_size < 100_000:
            raise RuntimeError(f"Downloaded MediaPipe task model looks truncated ({tmp_path.stat().st_size} bytes).")
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


# --- Metric Depth Anchoring & Palm-Width Fallback ---


def _sample_robust_depth(
    depth_map: np.ndarray,
    u_px: float,
    v_px: float,
    image_width: int,
    image_height: int,
    patch_radius: int = 5,
    min_depth_m: float = MIN_HAND_DEPTH_M,
    max_depth_m: float = MAX_HAND_DEPTH_M,
) -> float | None:
    """Sample a robust median metric depth around pixel `(u_px, v_px)`."""
    dm = np.asarray(depth_map, dtype=np.float64)
    if dm.ndim != 2 or dm.size == 0:
        return None
    dh, dw = dm.shape
    scale_x = dw / max(1.0, float(image_width))
    scale_y = dh / max(1.0, float(image_height))
    cx = round(u_px * scale_x)
    cy = round(v_px * scale_y)
    if cx < 0 or cx >= dw or cy < 0 or cy >= dh:
        return None

    r = max(1, round(patch_radius * min(scale_x, scale_y)))
    x0, x1 = max(0, cx - r), min(dw, cx + r + 1)
    y0, y1 = max(0, cy - r), min(dh, cy + r + 1)
    patch = dm[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
    if valid.size == 0:
        return None

    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    if mad > 1e-6:
        inliers = valid[np.abs(valid - med) <= max(0.05, 2.5 * mad)]
        if inliers.size > 0:
            return float(np.median(inliers))
    return med


def estimate_wrist_depth_from_palm_prior(
    keypoints_2d_px: np.ndarray,
    keypoints_3d_rel: np.ndarray | None,
    intrinsics: HandCameraIntrinsics,
    *,
    palm_width_m: float = DEFAULT_PALM_WIDTH_M,
    palm_length_m: float = DEFAULT_PALM_LENGTH_M,
) -> float:
    """Estimate metric wrist depth (meters) from projected palm width (~0.085 m).

    Uses both Index-MCP-to-Pinky-MCP width (`palm_width_m`) and Wrist-to-Middle-MCP
    length (`palm_length_m`) so edge-on palm poses remain well-conditioned.
    """
    kp2 = np.asarray(keypoints_2d_px, dtype=np.float64).reshape(21, 2)
    f_avg = 0.5 * (intrinsics.fx + intrinsics.fy)

    d_width_px = float(np.linalg.norm(kp2[INDEX_MCP_IDX] - kp2[PINKY_MCP_IDX]))
    d_len_px = float(np.linalg.norm(kp2[MIDDLE_MCP_IDX] - kp2[WRIST_IDX]))

    # Account for 3D foreshortening when metric relative landmarks are provided
    ref_width_m = palm_width_m
    ref_len_m = palm_length_m
    if keypoints_3d_rel is not None:
        kp3 = np.asarray(keypoints_3d_rel, dtype=np.float64).reshape(21, 3)
        w_3d = float(np.linalg.norm(kp3[INDEX_MCP_IDX] - kp3[PINKY_MCP_IDX]))
        w_xy = float(np.linalg.norm(kp3[INDEX_MCP_IDX, :2] - kp3[PINKY_MCP_IDX, :2]))
        if w_3d > 0.02:
            foreshort_w = np.clip(w_xy / w_3d, 0.35, 1.0)
            ref_width_m = palm_width_m * float(foreshort_w)

        l_3d = float(np.linalg.norm(kp3[MIDDLE_MCP_IDX] - kp3[WRIST_IDX]))
        l_xy = float(np.linalg.norm(kp3[MIDDLE_MCP_IDX, :2] - kp3[WRIST_IDX, :2]))
        if l_3d > 0.02:
            foreshort_l = np.clip(l_xy / l_3d, 0.35, 1.0)
            ref_len_m = palm_length_m * float(foreshort_l)

    estimates: list[tuple[float, float]] = []
    if d_width_px >= 6.0:
        z_w = f_avg * ref_width_m / d_width_px
        estimates.append((z_w, d_width_px))
    if d_len_px >= 6.0:
        z_l = f_avg * ref_len_m / d_len_px
        estimates.append((z_l, d_len_px * 0.85))

    if not estimates:
        z_est = 0.55  # conservative egocentric default
    else:
        total_w = sum(w for _, w in estimates)
        z_est = sum(z * w for z, w in estimates) / total_w

    return float(np.clip(z_est, MIN_HAND_DEPTH_M, MAX_HAND_DEPTH_M))


def anchor_hand_to_metric_depth(
    keypoints_2d_px: np.ndarray,
    keypoints_3d_rel: np.ndarray,
    intrinsics: HandCameraIntrinsics,
    *,
    depth_map: np.ndarray | None = None,
    palm_width_m: float = DEFAULT_PALM_WIDTH_M,
) -> tuple[np.ndarray, float, str]:
    """Lift 21 relative 3D hand landmarks into absolute camera-frame meters.

    1. Attempts to sample metric depth at the wrist (and falls back to palm center
       if wrist pixel is invalid) from ``depth_map``.
    2. If ``depth_map`` is absent or invalid, falls back to the palm-width prior
       (``~0.085 m``).
    3. Back-projects the wrist pixel at ``Z_wrist`` and offsets the metric-scaled
       relative 3D landmarks from the wrist origin.

    Returns ``(keypoints_3d_cam (21,3), wrist_depth_m, depth_source)``.
    """
    kp2 = np.asarray(keypoints_2d_px, dtype=np.float64).reshape(21, 2)
    kp3_rel = np.asarray(keypoints_3d_rel, dtype=np.float64).reshape(21, 3)

    u_w, v_w = float(kp2[WRIST_IDX, 0]), float(kp2[WRIST_IDX, 1])
    z_wrist: float | None = None
    depth_source = "palm_width_prior"

    if depth_map is not None:
        z_wrist = _sample_robust_depth(
            depth_map,
            u_w,
            v_w,
            intrinsics.width,
            intrinsics.height,
        )
        if z_wrist is None:
            # Try palm center pixel and adjust by relative z difference
            palm_uv = np.mean(kp2[[WRIST_IDX, INDEX_MCP_IDX, MIDDLE_MCP_IDX, PINKY_MCP_IDX]], axis=0)
            z_palm = _sample_robust_depth(
                depth_map,
                float(palm_uv[0]),
                float(palm_uv[1]),
                intrinsics.width,
                intrinsics.height,
            )
            if z_palm is not None:
                palm_rel_z = float(
                    np.mean(kp3_rel[[WRIST_IDX, INDEX_MCP_IDX, MIDDLE_MCP_IDX, PINKY_MCP_IDX], 2])
                    - kp3_rel[WRIST_IDX, 2]
                )
                z_wrist = float(np.clip(z_palm - palm_rel_z, MIN_HAND_DEPTH_M, MAX_HAND_DEPTH_M))
        if z_wrist is not None:
            depth_source = "metric_depth_map"

    if z_wrist is None:
        z_wrist = estimate_wrist_depth_from_palm_prior(
            kp2,
            kp3_rel,
            intrinsics,
            palm_width_m=palm_width_m,
        )
        depth_source = "palm_width_prior"

    # Back-project wrist pixel into OpenCV camera frame (+X right, +Y down, +Z forward)
    x_w = (u_w - intrinsics.cx) * z_wrist / max(1e-6, intrinsics.fx)
    y_w = (v_w - intrinsics.cy) * z_wrist / max(1e-6, intrinsics.fy)
    wrist_cam = np.array([x_w, y_w, z_wrist], dtype=np.float64)

    # Rescale relative landmarks gently if their palm width is grossly non-metric
    rel_centered = kp3_rel - kp3_rel[WRIST_IDX : WRIST_IDX + 1]
    rel_palm_w = float(np.linalg.norm(rel_centered[INDEX_MCP_IDX] - rel_centered[PINKY_MCP_IDX]))
    if rel_palm_w > 1e-6 and (rel_palm_w < 0.03 or rel_palm_w > 0.16):
        rel_centered = rel_centered * (palm_width_m / rel_palm_w)

    kp3_cam = wrist_cam[None, :] + rel_centered
    return kp3_cam, float(z_wrist), depth_source


# --- Temporal Smoothing: One-Euro & Pure-NumPy Savitzky-Golay ---


class OneEuroFilter:
    """One-Euro Filter (Casiez et al., CHI 2012) for vector / tensor signals.

    Adapts cutoff frequency to signal speed: heavy smoothing when stationary
    (suppressing jitter) and minimal lag during fast hand motion.
    """

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff_hz: float | np.ndarray, dt: float) -> float | np.ndarray:
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff_hz, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(self, value: np.ndarray, timestamp_s: float) -> np.ndarray:
        x = np.asarray(value, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = float(timestamp_s)
            return x.copy()

        dt = max(1e-4, float(timestamp_s) - self._t_prev)
        self._t_prev = float(timestamp_s)

        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat.copy()
        self._dx_prev = dx_hat.copy()
        return x_hat


def _savgol_coefficients(window_length: int, polyorder: int) -> np.ndarray:
    """Compute centered Savitzky-Golay FIR filter coefficients using pure NumPy."""
    half = window_length // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    vander = np.vander(x, N=polyorder + 1, increasing=True)  # (W, P+1)
    pinv = np.linalg.pinv(vander)  # (P+1, W)
    return pinv[0]  # row 0 evaluates polynomial at x=0


def savgol_smooth_sequence(
    values: np.ndarray,
    window_length: int = 7,
    polyorder: int = 2,
) -> np.ndarray:
    """Pure-NumPy Savitzky-Golay smoothing along axis 0 of an `(N, ...)` array."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n < 3:
        return arr.copy()
    w = min(window_length, n if n % 2 == 1 else n - 1)
    if w < 3:
        return arr.copy()
    if w % 2 == 0:
        w -= 1
    p = min(polyorder, w - 1)
    coeffs = _savgol_coefficients(w, p)
    half = w // 2

    flat = arr.reshape(n, -1)
    padded = np.pad(flat, ((half, half), (0, 0)), mode="edge")
    out = np.empty_like(flat)
    for i in range(n):
        out[i] = coeffs @ padded[i : i + w]
    return out.reshape(arr.shape)


def smooth_hand_sequence(
    frames: Sequence[HandFrameResult],
    *,
    method: str = "one_euro",
    min_cutoff: float = 1.5,
    beta: float = 0.05,
    d_cutoff: float = 1.0,
    savgol_window: int = 7,
    savgol_polyorder: int = 2,
    max_segment_gap_s: float = 0.55,
) -> list[HandFrameResult]:
    """Apply temporal smoothing to 3D keypoints across contiguous tracks per hand.

    Recomputes camera-frame and world-frame ``WristPalmPose`` from smoothed 21-keypoint
    coordinates so poses and keypoints stay geometrically consistent.
    """
    method_norm = method.lower()
    if method_norm not in ("one_euro", "savgol", "none"):
        raise ValueError(f"Unsupported smoothing method: {method!r}")

    out_frames: list[HandFrameResult] = [
        HandFrameResult(
            frame_index=fr.frame_index,
            timestamp_us=fr.timestamp_us,
            left=None if fr.left is None else fr.left.copy(),
            right=None if fr.right is None else fr.right.copy(),
            T_world_cam=None if fr.T_world_cam is None else fr.T_world_cam.copy(),
        )
        for fr in frames
    ]
    if method_norm == "none" or len(out_frames) < 2:
        return out_frames

    max_gap_us = round(max_segment_gap_s * 1e6)

    for side in ("left", "right"):
        # Partition present observations into contiguous temporal segments
        segments: list[list[int]] = []
        current: list[int] = []
        for idx, fr in enumerate(out_frames):
            obs = fr.get_hand(side)
            if obs is None or obs.occluded_visual:
                if current:
                    segments.append(current)
                    current = []
                continue
            if current and (fr.timestamp_us - out_frames[current[-1]].timestamp_us) > max_gap_us:
                segments.append(current)
                current = [idx]
            else:
                current.append(idx)
        if current:
            segments.append(current)

        for seg in segments:
            if len(seg) < 2:
                continue
            kp_stack = np.stack([out_frames[i].get_hand(side).keypoints_3d_cam for i in seg], axis=0)  # type: ignore[union-attr]
            if method_norm == "one_euro":
                filt = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
                smoothed = np.empty_like(kp_stack)
                for k, frame_idx in enumerate(seg):
                    t_s = out_frames[frame_idx].timestamp_us / 1e6
                    smoothed[k] = filt.filter(kp_stack[k], t_s)
            else:
                smoothed = savgol_smooth_sequence(
                    kp_stack,
                    window_length=savgol_window,
                    polyorder=savgol_polyorder,
                )

            for k, frame_idx in enumerate(seg):
                fr = out_frames[frame_idx]
                obs = fr.get_hand(side)
                assert obs is not None
                obs.keypoints_3d_cam = smoothed[k]
                obs.wrist_depth_m = float(smoothed[k][WRIST_IDX, 2])
                obs.wrist_palm_cam = compute_wrist_palm_pose_from_keypoints(smoothed[k], handedness=side)
                obs.metadata["temporal_smoothing"] = method_norm
                if fr.T_world_cam is not None:
                    apply_world_transform_to_observation(obs, fr.T_world_cam)

    return out_frames


# --- Short-Occlusion Interpolation (<= 0.5 s) ---


def interpolate_short_occlusions(
    frames: Sequence[HandFrameResult],
    *,
    max_gap_s: float = 0.5,
) -> list[HandFrameResult]:
    """Fill missing visual hand observations for short occlusions (`<= max_gap_s`).

    - Linearly interpolates 21 3D keypoints (in world space if `T_world_cam` is
      available across the gap, then transforms back into each missing frame's
      camera space; otherwise linearly in camera space).
    - Uses quaternion SLERP for wrist orientation and linear interpolation for
      wrist/palm positions and normals.
    - Marks filled entries with ``interpolated=True``, ``depth_source="interpolated"``,
      ``pose_source="interpolated"``, and decayed confidence.
    """
    out_frames: list[HandFrameResult] = [
        HandFrameResult(
            frame_index=fr.frame_index,
            timestamp_us=fr.timestamp_us,
            left=None if fr.left is None else fr.left.copy(),
            right=None if fr.right is None else fr.right.copy(),
            T_world_cam=None if fr.T_world_cam is None else fr.T_world_cam.copy(),
        )
        for fr in frames
    ]
    n = len(out_frames)
    if n < 3 or max_gap_s <= 0.0:
        return out_frames

    max_gap_us = round(max_gap_s * 1e6)

    for side in ("left", "right"):
        valid_indices = [
            i
            for i, fr in enumerate(out_frames)
            if fr.get_hand(side) is not None and not fr.get_hand(side).occluded_visual  # type: ignore[union-attr]
        ]
        for k in range(len(valid_indices) - 1):
            i0 = valid_indices[k]
            i1 = valid_indices[k + 1]
            if i1 - i0 <= 1:
                continue
            t0 = out_frames[i0].timestamp_us
            t1 = out_frames[i1].timestamp_us
            gap_us = t1 - t0
            if gap_us <= 0 or gap_us > max_gap_us:
                continue

            obs0 = out_frames[i0].get_hand(side)
            obs1 = out_frames[i1].get_hand(side)
            assert obs0 is not None and obs1 is not None

            use_world = (
                obs0.keypoints_3d_world is not None
                and obs1.keypoints_3d_world is not None
                and obs0.wrist_palm_world is not None
                and obs1.wrist_palm_world is not None
                and all(out_frames[m].T_world_cam is not None for m in range(i0 + 1, i1))
            )

            for m in range(i0 + 1, i1):
                fr_m = out_frames[m]
                if fr_m.get_hand(side) is not None:
                    continue
                alpha = float(np.clip((fr_m.timestamp_us - t0) / gap_us, 0.0, 1.0))

                if use_world:
                    assert obs0.keypoints_3d_world is not None and obs1.keypoints_3d_world is not None
                    assert obs0.wrist_palm_world is not None and obs1.wrist_palm_world is not None
                    assert fr_m.T_world_cam is not None

                    kp_world = (1.0 - alpha) * obs0.keypoints_3d_world + alpha * obs1.keypoints_3d_world
                    t_cam_world = np.linalg.inv(fr_m.T_world_cam)
                    kp_cam = transform_keypoints_to_world(kp_world, t_cam_world)

                    q_world = slerp_quaternion_xyzw(
                        obs0.wrist_palm_world.wrist_orientation_xyzw,
                        obs1.wrist_palm_world.wrist_orientation_xyzw,
                        alpha,
                    )
                    r_world = quaternion_xyzw_to_rotation_matrix(q_world)
                    r_cam = t_cam_world[:3, :3] @ r_world
                    wrist_cam = kp_cam[WRIST_IDX]
                    palm_world = (1.0 - alpha) * obs0.wrist_palm_world.palm_position + alpha * obs1.wrist_palm_world.palm_position
                    palm_cam = (t_cam_world[:3, :3] @ palm_world) + t_cam_world[:3, 3]
                else:
                    kp_cam = (1.0 - alpha) * obs0.keypoints_3d_cam + alpha * obs1.keypoints_3d_cam
                    q_cam = slerp_quaternion_xyzw(
                        obs0.wrist_palm_cam.wrist_orientation_xyzw,
                        obs1.wrist_palm_cam.wrist_orientation_xyzw,
                        alpha,
                    )
                    r_cam = quaternion_xyzw_to_rotation_matrix(q_cam)
                    wrist_cam = kp_cam[WRIST_IDX]
                    palm_cam = (1.0 - alpha) * obs0.wrist_palm_cam.palm_position + alpha * obs1.wrist_palm_cam.palm_position

                # Build SLERP-consistent 6DoF WristPalmPose in camera space
                t_cam_wrist = np.eye(4, dtype=np.float64)
                t_cam_wrist[:3, :3] = r_cam
                t_cam_wrist[:3, 3] = wrist_cam
                from .base import rotation_matrix_to_quaternion_xyzw

                q_cam_final = rotation_matrix_to_quaternion_xyzw(r_cam)
                wrist_pose_cam = WristPalmPose(
                    wrist_position=wrist_cam,
                    palm_position=palm_cam,
                    wrist_orientation_xyzw=q_cam_final,
                    palm_normal=r_cam[:, 2],
                    wrist_normal=r_cam[:, 1],
                    transform_4x4=t_cam_wrist,
                )

                kp2_interp = None
                if obs0.keypoints_2d_px is not None and obs1.keypoints_2d_px is not None:
                    kp2_interp = (1.0 - alpha) * obs0.keypoints_2d_px + alpha * obs1.keypoints_2d_px

                # Smooth confidence decay peaking at gap midpoint
                base_conf = min(obs0.confidence, obs1.confidence)
                conf = max(0.20, base_conf * (1.0 - 0.35 * math.sin(math.pi * alpha)))

                interp_obs = HandObservation(
                    handedness=side,
                    confidence=conf,
                    keypoints_3d_cam=kp_cam,
                    wrist_palm_cam=wrist_pose_cam,
                    keypoints_2d_px=kp2_interp,
                    wrist_depth_m=float(wrist_cam[2]),
                    depth_source="interpolated",
                    pose_source="interpolated",
                    interpolated=True,
                    occluded_visual=False,
                    metadata={
                        "interpolation_alpha": round(alpha, 4),
                        "gap_duration_ms": round(gap_us / 1000.0, 2),
                        "interpolated_in_world": use_world,
                    },
                )
                if fr_m.T_world_cam is not None:
                    apply_world_transform_to_observation(interp_obs, fr_m.T_world_cam)
                fr_m.set_hand(side, interp_obs)

    return out_frames


# --- MediaPipe HandLandmarker Backend ---


@dataclass
class MediaPipeConfig:
    """Configuration for MediaPipe HandLandmarker inference & post-processing."""

    model_path: str | Path | None = None
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    running_mode: str = "VIDEO"  # "VIDEO" (higher recall on sequences) or "IMAGE"
    palm_width_m: float = DEFAULT_PALM_WIDTH_M
    smoothing_method: str = "one_euro"  # "one_euro" | "savgol" | "none"
    one_euro_min_cutoff: float = 1.5
    one_euro_beta: float = 0.05
    one_euro_d_cutoff: float = 1.0
    savgol_window: int = 7
    savgol_polyorder: int = 2
    max_occlusion_gap_s: float = 0.5
    flip_handedness: bool = False  # True if camera frames are horizontally mirrored


class MediaPipeHandBackend(HandBackend):
    """Default zero-license (Apache 2.0) monocular 3D hand tracking backend."""

    name = "mediapipe"
    license_name = "Apache-2.0"
    requires_external_license = False

    def __init__(self, config: MediaPipeConfig | None = None) -> None:
        self.config = config or MediaPipeConfig()

    def is_available(self) -> bool:
        return importlib.util.find_spec("mediapipe") is not None

    def availability_reason(self) -> str:
        if not self.is_available():
            return "mediapipe is not installed in the active Python environment (use .venv-perception)."
        model_path = (
            Path(self.config.model_path).expanduser()
            if self.config.model_path is not None
            else default_mediapipe_model_path()
        )
        if model_path.exists():
            return f"ready (model cached at {model_path})"
        return f"ready (model will auto-download to {model_path} on first run)"

    def _build_landmarker(self, model_path: Path) -> Any:
        import mediapipe as mp  # type: ignore[import-not-found]
        from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
        from mediapipe.tasks.python import vision  # type: ignore[import-not-found]

        mode = (
            vision.RunningMode.VIDEO
            if self.config.running_mode.upper() == "VIDEO"
            else vision.RunningMode.IMAGE
        )
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mode,
            num_hands=self.config.num_hands,
            min_hand_detection_confidence=self.config.min_hand_detection_confidence,
            min_hand_presence_confidence=self.config.min_hand_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        return mp, vision.HandLandmarker.create_from_options(options), mode

    def _parse_hand_result(
        self,
        mp_result: Any,
        *,
        image_width: int,
        image_height: int,
        intrinsics: HandCameraIntrinsics,
        depth_map: np.ndarray | None,
    ) -> dict[str, HandObservation]:
        hands: dict[str, HandObservation] = {}
        landmarks_list = getattr(mp_result, "hand_landmarks", None) or []
        world_list = getattr(mp_result, "hand_world_landmarks", None) or []
        handedness_list = getattr(mp_result, "handedness", None) or []

        for idx, lm_2d in enumerate(landmarks_list):
            if len(lm_2d) != 21:
                continue
            kp2 = np.array(
                [[pt.x * image_width, pt.y * image_height] for pt in lm_2d],
                dtype=np.float64,
            )
            if idx < len(world_list) and len(world_list[idx]) == 21:
                kp3_rel = np.array(
                    [[pt.x, pt.y, pt.z] for pt in world_list[idx]],
                    dtype=np.float64,
                )
            else:
                # Fallback to normalized landmarks scaled approximately to palm meters
                kp3_rel = np.array(
                    [[pt.x * 0.25, pt.y * 0.25, pt.z * 0.25] for pt in lm_2d],
                    dtype=np.float64,
                )

            side = "right"
            conf = 0.75
            if idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                raw_name = str(getattr(cat, "category_name", "Right")).lower()
                if raw_name in ("left", "right"):
                    side = raw_name
                conf = float(getattr(cat, "score", 0.75))

            if self.config.flip_handedness:
                side = "left" if side == "right" else "right"

            kp3_cam, z_wrist, depth_source = anchor_hand_to_metric_depth(
                kp2,
                kp3_rel,
                intrinsics,
                depth_map=depth_map,
                palm_width_m=self.config.palm_width_m,
            )
            wrist_pose_cam = compute_wrist_palm_pose_from_keypoints(kp3_cam, handedness=side)
            obs = HandObservation(
                handedness=side,
                confidence=conf,
                keypoints_3d_cam=kp3_cam,
                wrist_palm_cam=wrist_pose_cam,
                keypoints_2d_px=kp2,
                wrist_depth_m=z_wrist,
                depth_source=depth_source,
                pose_source="mediapipe",
                metadata={"mediapipe_raw_index": idx},
            )
            # Keep higher-confidence observation if MediaPipe emits duplicate side
            if side not in hands or obs.confidence > hands[side].confidence:
                hands[side] = obs
        return hands

    def predict_sequence(
        self,
        frames: Sequence[np.ndarray],
        *,
        timestamps_us: Sequence[int] | None = None,
        depths: Sequence[np.ndarray | None] | None = None,
        poses_T_world_cam: np.ndarray | Sequence[np.ndarray | None] | None = None,
        intrinsics: HandCameraIntrinsics | dict[str, Any] | Any | None = None,
    ) -> HandSequenceResult:
        if not self.is_available():
            raise RuntimeError(self.availability_reason())

        n = len(frames)
        if n == 0:
            return HandSequenceResult(backend_name=self.name, frames=[], runtime_s=0.0)

        if timestamps_us is None:
            ts_list = [round(i * (1_000_000.0 / 30.0)) for i in range(n)]
        else:
            if len(timestamps_us) != n:
                raise ValueError(f"timestamps_us length ({len(timestamps_us)}) != frames length ({n})")
            ts_list = [int(t) for t in timestamps_us]

        model_path = ensure_mediapipe_model(self.config.model_path)
        mp, landmarker, mode = self._build_landmarker(model_path)
        from mediapipe.tasks.python import vision  # type: ignore[import-not-found]

        t_start = time.perf_counter()
        raw_results: list[HandFrameResult] = []
        last_ts_ms = -1
        try:
            for i, frame in enumerate(frames):
                rgb = np.ascontiguousarray(frame, dtype=np.uint8)
                if rgb.ndim != 3 or rgb.shape[2] != 3:
                    raise ValueError(f"Frame {i} must be (H, W, 3) uint8 RGB, got {rgb.shape}")
                h, w, _ = rgb.shape
                cam = HandCameraIntrinsics.from_any(intrinsics, image_width=w, image_height=h)
                depth_map = depths[i] if (depths is not None and i < len(depths)) else None
                t_wc = (
                    poses_T_world_cam[i]
                    if (poses_T_world_cam is not None and i < len(poses_T_world_cam))
                    else None
                )

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                if mode == vision.RunningMode.VIDEO:
                    ts_ms = max(last_ts_ms + 1, round(ts_list[i] / 1000.0))
                    last_ts_ms = ts_ms
                    mp_res = landmarker.detect_for_video(mp_image, ts_ms)
                else:
                    mp_res = landmarker.detect(mp_image)

                parsed = self._parse_hand_result(
                    mp_res,
                    image_width=w,
                    image_height=h,
                    intrinsics=cam,
                    depth_map=depth_map,
                )
                fr = HandFrameResult(
                    frame_index=i,
                    timestamp_us=ts_list[i],
                    left=parsed.get("left"),
                    right=parsed.get("right"),
                )
                if t_wc is not None:
                    apply_world_transform_to_frame(fr, np.asarray(t_wc, dtype=np.float64))
                raw_results.append(fr)
        finally:
            landmarker.close()

        # Post-processing: short-occlusion interpolation (<=0.5s) then temporal smoothing
        post = interpolate_short_occlusions(
            raw_results,
            max_gap_s=self.config.max_occlusion_gap_s,
        )
        post = smooth_hand_sequence(
            post,
            method=self.config.smoothing_method,
            min_cutoff=self.config.one_euro_min_cutoff,
            beta=self.config.one_euro_beta,
            d_cutoff=self.config.one_euro_d_cutoff,
            savgol_window=self.config.savgol_window,
            savgol_polyorder=self.config.savgol_polyorder,
        )

        runtime_s = time.perf_counter() - t_start
        return HandSequenceResult(
            backend_name=self.name,
            frames=post,
            runtime_s=runtime_s,
            metadata={
                "model_path": str(model_path),
                "license": self.license_name,
                "running_mode": self.config.running_mode,
                "smoothing_method": self.config.smoothing_method,
                "max_occlusion_gap_s": self.config.max_occlusion_gap_s,
                "used_metric_depth": depths is not None and any(d is not None for d in depths),
                "used_world_poses": poses_T_world_cam is not None,
            },
        )
