"""Base interfaces, data models, and 3D geometry helpers for monocular hand tracking.

All 3D coordinates are expressed in meters using the standard OpenCV camera frame
(+X right, +Y down, +Z forward) for camera-space outputs, and the geometry module's
world frame (transformed via ``T_world_cam``) for world-space outputs.

Wrist/palm outputs map directly to Project Aria MPS v2.4.1
``mps/hand_tracking/wrist_and_palm_poses.csv`` (27 columns).
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Standard 21-keypoint hand landmark ordering (MediaPipe / OpenPose / MANO-mapped)
HAND_LANDMARK_NAMES: tuple[str, ...] = (
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_FINGER_MCP",
    "INDEX_FINGER_PIP",
    "INDEX_FINGER_DIP",
    "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP",
    "MIDDLE_FINGER_PIP",
    "MIDDLE_FINGER_DIP",
    "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP",
    "RING_FINGER_PIP",
    "RING_FINGER_DIP",
    "RING_FINGER_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
)

WRIST_IDX = 0
THUMB_TIP_IDX = 4
INDEX_MCP_IDX = 5
INDEX_TIP_IDX = 8
MIDDLE_MCP_IDX = 9
RING_MCP_IDX = 13
PINKY_MCP_IDX = 17
PALM_KEYPOINT_INDICES: tuple[int, ...] = (
    WRIST_IDX,
    INDEX_MCP_IDX,
    MIDDLE_MCP_IDX,
    RING_MCP_IDX,
    PINKY_MCP_IDX,
)

# Anthropometric adult palm width prior (Index MCP #5 to Pinky MCP #17) in meters.
DEFAULT_PALM_WIDTH_M = 0.085
# Anthropometric wrist (#0) to middle MCP (#9) length prior in meters.
DEFAULT_PALM_LENGTH_M = 0.095


def get_model_cache_dir() -> Path:
    """Return the unified local model cache directory (`~/.cache/mnesis-models`)."""
    override = os.environ.get("MNESIS_MODELS_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "mnesis-models"


@dataclass(frozen=True)
class HandCameraIntrinsics:
    """Pinhole camera intrinsics used to lift 2D hand landmarks into 3D meters."""

    width: int = 1920
    height: int = 1080
    fx: float = 1240.0
    fy: float = 1240.0
    cx: float = 960.0
    cy: float = 540.0

    @classmethod
    def from_any(
        cls,
        obj: HandCameraIntrinsics | dict[str, Any] | Any | None,
        *,
        image_width: int = 1920,
        image_height: int = 1080,
    ) -> HandCameraIntrinsics:
        """Coerce a dict, geometry/aria-bridge intrinsics object, or None."""
        if obj is None:
            # Nominal ~65 deg horizontal FOV pinhole prior
            f = 0.8 * float(max(image_width, image_height))
            return cls(
                width=image_width,
                height=image_height,
                fx=f,
                fy=f,
                cx=image_width * 0.5,
                cy=image_height * 0.5,
            )
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, np.ndarray):
            k = np.asarray(obj, dtype=np.float64)
            if k.ndim == 3:
                k = k[0]
            if k.shape == (3, 3):
                return cls(
                    width=image_width,
                    height=image_height,
                    fx=float(k[0, 0]),
                    fy=float(k[1, 1]),
                    cx=float(k[0, 2]),
                    cy=float(k[1, 2]),
                )
        if isinstance(obj, dict):
            w = int(obj.get("width", obj.get("w", image_width)))
            h = int(obj.get("height", obj.get("h", image_height)))
            if "K" in obj and obj["K"] is not None:
                k = np.asarray(obj["K"], dtype=np.float64)
                return cls(
                    width=w,
                    height=h,
                    fx=float(k[0, 0]),
                    fy=float(k[1, 1]),
                    cx=float(k[0, 2]),
                    cy=float(k[1, 2]),
                )
            fx = float(obj.get("fx", obj.get("fl_x", 0.8 * max(w, h))))
            fy = float(obj.get("fy", obj.get("fl_y", fx)))
            cx = float(obj.get("cx", w * 0.5))
            cy = float(obj.get("cy", h * 0.5))
            return cls(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy)
        # Duck-typed object (e.g. aria-bridge CameraIntrinsics or geometry intrinsics)
        w = int(getattr(obj, "width", image_width))
        h = int(getattr(obj, "height", image_height))
        if hasattr(obj, "K") and obj.K is not None:
            k = np.asarray(obj.K, dtype=np.float64)
            return cls(
                width=w,
                height=h,
                fx=float(k[0, 0]),
                fy=float(k[1, 1]),
                cx=float(k[0, 2]),
                cy=float(k[1, 2]),
            )
        fx = float(getattr(obj, "fx", 0.8 * max(w, h)))
        fy = float(getattr(obj, "fy", fx))
        cx = float(getattr(obj, "cx", w * 0.5))
        cy = float(getattr(obj, "cy", h * 0.5))
        return cls(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy)


# --- Quaternion & SE(3) Geometry Helpers ---


def normalize_quaternion_xyzw(
    xyzw: Sequence[float] | np.ndarray,
) -> tuple[float, float, float, float]:
    """Return unit quaternion `(qx, qy, qz, qw)` with non-negative `qw` convention."""
    q = np.asarray(xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    q = q / norm
    if q[3] < 0.0:
        q = -q
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def rotation_matrix_to_quaternion_xyzw(
    rot: np.ndarray,
) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix into unit quaternion `(qx, qy, qz, qw)`."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    return normalize_quaternion_xyzw((qx, qy, qz, qw))


def quaternion_xyzw_to_rotation_matrix(
    xyzw: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Convert unit quaternion `(qx, qy, qz, qw)` into a 3x3 rotation matrix."""
    x, y, z, w = normalize_quaternion_xyzw(xyzw)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def slerp_quaternion_xyzw(
    q0: Sequence[float] | np.ndarray,
    q1: Sequence[float] | np.ndarray,
    alpha: float,
) -> tuple[float, float, float, float]:
    """Spherical linear interpolation between two `(qx, qy, qz, qw)` quaternions."""
    a = np.asarray(normalize_quaternion_xyzw(q0), dtype=np.float64)
    b = np.asarray(normalize_quaternion_xyzw(q1), dtype=np.float64)
    t = float(np.clip(alpha, 0.0, 1.0))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        return normalize_quaternion_xyzw(out)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return normalize_quaternion_xyzw(s0 * a + s1 * b)


def quaternion_angular_distance_deg(
    q0: Sequence[float] | np.ndarray,
    q1: Sequence[float] | np.ndarray,
) -> float:
    """Return geodesic rotation angle between two quaternions in degrees."""
    a = np.asarray(normalize_quaternion_xyzw(q0), dtype=np.float64)
    b = np.asarray(normalize_quaternion_xyzw(q1), dtype=np.float64)
    dot = min(1.0, abs(float(np.dot(a, b))))
    return math.degrees(2.0 * math.acos(dot))


def average_quaternions_xyzw(
    quats: Sequence[Sequence[float]],
    weights: Sequence[float] | None = None,
) -> tuple[float, float, float, float]:
    """Markley (2007) eigenvector average of unit quaternions `(qx, qy, qz, qw)`."""
    if not quats:
        return (0.0, 0.0, 0.0, 1.0)
    q_arr = np.asarray([normalize_quaternion_xyzw(q) for q in quats], dtype=np.float64)
    if weights is None:
        w = np.ones(len(quats), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.maximum(w, 0.0)
        if float(np.sum(w)) <= 1e-12:
            w = np.ones(len(quats), dtype=np.float64)
    w = w / float(np.sum(w))
    m = np.zeros((4, 4), dtype=np.float64)
    for qi, wi in zip(q_arr, w, strict=True):
        m += wi * np.outer(qi, qi)
    eigvals, eigvecs = np.linalg.eigh(m)
    best = eigvecs[:, int(np.argmax(eigvals))]
    return normalize_quaternion_xyzw(best)


def _safe_normalize(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-9:
        return np.asarray(fallback, dtype=np.float64).copy()
    return v / n


# --- Core Data Structures ---


@dataclass
class WristPalmPose:
    """6DoF wrist & palm pose in a given reference frame (camera or world).

    - ``wrist_position``: 3D wrist joint center in meters, shape ``(3,)``.
    - ``palm_position``: 3D palm center in meters, shape ``(3,)``.
    - ``wrist_orientation_xyzw``: unit quaternion ``(qx, qy, qz, qw)``.
    - ``palm_normal``: unit normal pointing outward from the palmar surface.
    - ``wrist_normal``: unit normal along the wrist dorsal/radial axis.
    - ``transform_4x4``: 4x4 SE(3) pose matrix of the wrist frame in the parent frame.
    """

    wrist_position: np.ndarray
    palm_position: np.ndarray
    wrist_orientation_xyzw: tuple[float, float, float, float]
    palm_normal: np.ndarray
    wrist_normal: np.ndarray
    transform_4x4: np.ndarray

    def __post_init__(self) -> None:
        self.wrist_position = np.asarray(self.wrist_position, dtype=np.float64).reshape(3)
        self.palm_position = np.asarray(self.palm_position, dtype=np.float64).reshape(3)
        self.wrist_orientation_xyzw = normalize_quaternion_xyzw(self.wrist_orientation_xyzw)
        self.palm_normal = _safe_normalize(self.palm_normal, np.array([0.0, 0.0, 1.0]))
        self.wrist_normal = _safe_normalize(self.wrist_normal, np.array([0.0, 1.0, 0.0]))
        self.transform_4x4 = np.asarray(self.transform_4x4, dtype=np.float64).reshape(4, 4)

    def copy(self) -> WristPalmPose:
        return WristPalmPose(
            wrist_position=self.wrist_position.copy(),
            palm_position=self.palm_position.copy(),
            wrist_orientation_xyzw=tuple(self.wrist_orientation_xyzw),
            palm_normal=self.palm_normal.copy(),
            wrist_normal=self.wrist_normal.copy(),
            transform_4x4=self.transform_4x4.copy(),
        )


@dataclass
class HandObservation:
    """Single-hand 3D observation (21 keypoints + 6DoF wrist/palm pose + provenance)."""

    handedness: str  # "left" or "right"
    confidence: float
    keypoints_3d_cam: np.ndarray  # (21, 3) meters in camera frame
    wrist_palm_cam: WristPalmPose
    keypoints_2d_px: np.ndarray | None = None  # (21, 2) pixel coordinates
    keypoints_3d_world: np.ndarray | None = None  # (21, 3) meters in world frame
    wrist_palm_world: WristPalmPose | None = None
    wrist_depth_m: float = 0.0
    depth_source: str = "palm_width_prior"  # metric_depth_map | palm_width_prior | band_prior | interpolated | wilor_mano
    pose_source: str = "mediapipe"  # mediapipe | wilor | interpolated | neural_band_imu | mediapipe+band
    interpolated: bool = False
    occluded_visual: bool = False
    band_gesture: str | None = None
    band_finger: str | None = None
    band_derived: str | None = None
    band_alignment_error_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.handedness = self.handedness.lower()
        if self.handedness not in ("left", "right"):
            raise ValueError(f"handedness must be 'left' or 'right', got {self.handedness!r}")
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))
        self.keypoints_3d_cam = np.asarray(self.keypoints_3d_cam, dtype=np.float64).reshape(21, 3)
        if self.keypoints_2d_px is not None:
            self.keypoints_2d_px = np.asarray(self.keypoints_2d_px, dtype=np.float64).reshape(21, 2)
        if self.keypoints_3d_world is not None:
            self.keypoints_3d_world = np.asarray(self.keypoints_3d_world, dtype=np.float64).reshape(21, 3)
        if self.wrist_depth_m <= 0.0:
            self.wrist_depth_m = float(self.wrist_palm_cam.wrist_position[2])

    def copy(self) -> HandObservation:
        return HandObservation(
            handedness=self.handedness,
            confidence=self.confidence,
            keypoints_3d_cam=self.keypoints_3d_cam.copy(),
            wrist_palm_cam=self.wrist_palm_cam.copy(),
            keypoints_2d_px=None if self.keypoints_2d_px is None else self.keypoints_2d_px.copy(),
            keypoints_3d_world=None if self.keypoints_3d_world is None else self.keypoints_3d_world.copy(),
            wrist_palm_world=None if self.wrist_palm_world is None else self.wrist_palm_world.copy(),
            wrist_depth_m=self.wrist_depth_m,
            depth_source=self.depth_source,
            pose_source=self.pose_source,
            interpolated=self.interpolated,
            occluded_visual=self.occluded_visual,
            band_gesture=self.band_gesture,
            band_finger=self.band_finger,
            band_derived=self.band_derived,
            band_alignment_error_ms=self.band_alignment_error_ms,
            metadata=dict(self.metadata),
        )


@dataclass
class HandFrameResult:
    """Per-frame bilateral hand tracking result (camera + world coordinates)."""

    frame_index: int
    timestamp_us: int
    left: HandObservation | None = None
    right: HandObservation | None = None
    T_world_cam: np.ndarray | None = None

    def get_hand(self, handedness: str) -> HandObservation | None:
        side = handedness.lower()
        if side == "left":
            return self.left
        if side == "right":
            return self.right
        raise ValueError(f"Unknown handedness: {handedness!r}")

    def set_hand(self, handedness: str, obs: HandObservation | None) -> None:
        side = handedness.lower()
        if side == "left":
            self.left = obs
        elif side == "right":
            self.right = obs
        else:
            raise ValueError(f"Unknown handedness: {handedness!r}")

    def to_aria_mps_wrist_palm_row(self) -> dict[str, float | int]:
        """Convert to a 27-column Project Aria MPS `wrist_and_palm_poses.csv` row dict.

        Uses camera/device-frame wrist & palm positions and normals, matching
        ``apps/aria-bridge/vrs_mps_bridge.py::WRIST_AND_PALM_POSES_COLUMNS``.
        Absent hands receive ``confidence = -1.0`` and zero vectors.
        """

        def _extract(
            obs: HandObservation | None,
        ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            if obs is None:
                z = np.zeros(3, dtype=np.float64)
                return (-1.0, z, z, z, z)
            p = obs.wrist_palm_cam
            return (
                float(obs.confidence),
                p.wrist_position,
                p.palm_position,
                p.palm_normal,
                p.wrist_normal,
            )

        l_conf, lw, lp, lpn, lwn = _extract(self.left)
        r_conf, rw, rp, rpn, rwn = _extract(self.right)
        return {
            "tracking_timestamp_us": int(self.timestamp_us),
            "left_tracking_confidence": round(l_conf, 4),
            "tx_left_wrist_device": float(lw[0]),
            "ty_left_wrist_device": float(lw[1]),
            "tz_left_wrist_device": float(lw[2]),
            "tx_left_palm_device": float(lp[0]),
            "ty_left_palm_device": float(lp[1]),
            "tz_left_palm_device": float(lp[2]),
            "right_tracking_confidence": round(r_conf, 4),
            "tx_right_wrist_device": float(rw[0]),
            "ty_right_wrist_device": float(rw[1]),
            "tz_right_wrist_device": float(rw[2]),
            "tx_right_palm_device": float(rp[0]),
            "ty_right_palm_device": float(rp[1]),
            "tz_right_palm_device": float(rp[2]),
            "nx_left_palm_device": float(lpn[0]),
            "ny_left_palm_device": float(lpn[1]),
            "nz_left_palm_device": float(lpn[2]),
            "nx_left_wrist_device": float(lwn[0]),
            "ny_left_wrist_device": float(lwn[1]),
            "nz_left_wrist_device": float(lwn[2]),
            "nx_right_palm_device": float(rpn[0]),
            "ny_right_palm_device": float(rpn[1]),
            "nz_right_palm_device": float(rpn[2]),
            "nx_right_wrist_device": float(rwn[0]),
            "ny_right_wrist_device": float(rwn[1]),
            "nz_right_wrist_device": float(rwn[2]),
        }


@dataclass
class HandSequenceResult:
    """Sequence-level output returned by any ``HandBackend``."""

    backend_name: str
    frames: list[HandFrameResult]
    runtime_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def fps(self) -> float:
        if self.runtime_s <= 1e-9 or not self.frames:
            return 0.0
        return len(self.frames) / self.runtime_s

    def detection_rate(self, handedness: str | None = None, *, include_band_fallback: bool = True) -> float:
        """Fraction of frames containing a detected hand."""
        if not self.frames:
            return 0.0
        hits = 0
        for fr in self.frames:
            if handedness is None:
                cands = [fr.left, fr.right]
            else:
                cands = [fr.get_hand(handedness)]
            present = any(
                c is not None and (include_band_fallback or not c.occluded_visual)
                for c in cands
            )
            if present:
                hits += 1
        return hits / len(self.frames)

    def to_aria_mps_rows(self) -> list[dict[str, float | int]]:
        """Export all frames with at least one hand observation into Aria MPS CSV rows."""
        return [
            fr.to_aria_mps_wrist_palm_row()
            for fr in self.frames
            if fr.left is not None or fr.right is not None
        ]

    def summary(self) -> dict[str, Any]:
        left_count = sum(1 for f in self.frames if f.left is not None)
        right_count = sum(1 for f in self.frames if f.right is not None)
        interp_count = sum(
            int(f.left is not None and f.left.interpolated)
            + int(f.right is not None and f.right.interpolated)
            for f in self.frames
        )
        band_filled = sum(
            int(f.left is not None and f.left.pose_source == "neural_band_imu")
            + int(f.right is not None and f.right.pose_source == "neural_band_imu")
            for f in self.frames
        )
        return {
            "backend_name": self.backend_name,
            "num_frames": len(self.frames),
            "runtime_s": round(self.runtime_s, 4),
            "fps": round(self.fps, 2),
            "detection_rate_any": round(self.detection_rate(), 4),
            "detection_rate_visual_only": round(self.detection_rate(include_band_fallback=False), 4),
            "left_observations": left_count,
            "right_observations": right_count,
            "interpolated_observations": interp_count,
            "band_imu_filled_observations": band_filled,
            "metadata": dict(self.metadata),
        }


# --- Hand Pose & World-Frame Conversion ---


def compute_wrist_palm_pose_from_keypoints(
    keypoints_3d: np.ndarray,
    handedness: str = "right",
) -> WristPalmPose:
    """Derive a consistent 6DoF wrist/palm pose from 21 3D keypoints.

    Coordinate frame of the wrist:
    - Origin at ``keypoints_3d[0]`` (WRIST).
    - ``+Y`` points distally from WRIST (#0) toward MIDDLE_FINGER_MCP (#9).
    - ``+Z`` is the palm normal pointing outward from the palmar surface.
    - ``+X`` completes a right-handed basis ``X = Y x Z`` (pointing radial/ulnar
      depending on handedness so ``det(R) == +1``).
    - ``wrist_normal`` is set to the unit ``+Y`` distal wrist axis (forearm->palm).
    """
    kp = np.asarray(keypoints_3d, dtype=np.float64).reshape(21, 3)
    wrist_pos = kp[WRIST_IDX].copy()
    palm_pos = np.mean(kp[list(PALM_KEYPOINT_INDICES)], axis=0)

    y_axis = _safe_normalize(kp[MIDDLE_MCP_IDX] - wrist_pos, np.array([0.0, 1.0, 0.0]))
    across = kp[INDEX_MCP_IDX] - kp[PINKY_MCP_IDX]

    # Right hand: (index - pinky) x (middle - wrist) points outward from palm in right-handed frame
    if handedness.lower() == "left":
        z_raw = np.cross(y_axis, across)
    else:
        z_raw = np.cross(across, y_axis)
    fallback_z = np.array([0.0, 0.0, 1.0]) if abs(y_axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    z_axis = _safe_normalize(z_raw, fallback_z)
    x_axis = _safe_normalize(np.cross(y_axis, z_axis), np.array([1.0, 0.0, 0.0]))
    # Re-orthogonalize z_axis to eliminate numerical drift
    z_axis = _safe_normalize(np.cross(x_axis, y_axis), z_axis)

    rot = np.column_stack([x_axis, y_axis, z_axis])
    # Ensure proper rotation (det = +1)
    if float(np.linalg.det(rot)) < 0.0:
        rot[:, 0] = -rot[:, 0]

    quat = rotation_matrix_to_quaternion_xyzw(rot)
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = rot
    t_mat[:3, 3] = wrist_pos

    return WristPalmPose(
        wrist_position=wrist_pos,
        palm_position=palm_pos,
        wrist_orientation_xyzw=quat,
        palm_normal=z_axis,
        wrist_normal=y_axis,
        transform_4x4=t_mat,
    )


def transform_keypoints_to_world(
    keypoints_cam: np.ndarray,
    T_world_cam: np.ndarray,
) -> np.ndarray:
    """Transform `(21, 3)` camera-frame keypoints to world frame via `T_world_cam` `(4, 4)`."""
    kp = np.asarray(keypoints_cam, dtype=np.float64).reshape(-1, 3)
    t_wc = np.asarray(T_world_cam, dtype=np.float64).reshape(4, 4)
    rot = t_wc[:3, :3]
    trans = t_wc[:3, 3]
    return (kp @ rot.T) + trans[None, :]


def transform_wrist_palm_to_world(
    pose_cam: WristPalmPose,
    T_world_cam: np.ndarray,
) -> WristPalmPose:
    """Transform a camera-frame ``WristPalmPose`` into the world coordinate frame."""
    t_wc = np.asarray(T_world_cam, dtype=np.float64).reshape(4, 4)
    rot_wc = t_wc[:3, :3]
    trans_wc = t_wc[:3, 3]

    wrist_world = rot_wc @ pose_cam.wrist_position + trans_wc
    palm_world = rot_wc @ pose_cam.palm_position + trans_wc
    palm_normal_world = _safe_normalize(rot_wc @ pose_cam.palm_normal, np.array([0.0, 0.0, 1.0]))
    wrist_normal_world = _safe_normalize(rot_wc @ pose_cam.wrist_normal, np.array([0.0, 1.0, 0.0]))
    t_world_wrist = t_wc @ pose_cam.transform_4x4
    quat_world = rotation_matrix_to_quaternion_xyzw(t_world_wrist[:3, :3])

    return WristPalmPose(
        wrist_position=wrist_world,
        palm_position=palm_world,
        wrist_orientation_xyzw=quat_world,
        palm_normal=palm_normal_world,
        wrist_normal=wrist_normal_world,
        transform_4x4=t_world_wrist,
    )


def apply_world_transform_to_observation(
    obs: HandObservation,
    T_world_cam: np.ndarray | None,
) -> HandObservation:
    """Populate `keypoints_3d_world` and `wrist_palm_world` on a `HandObservation`."""
    if T_world_cam is None:
        return obs
    obs.keypoints_3d_world = transform_keypoints_to_world(obs.keypoints_3d_cam, T_world_cam)
    obs.wrist_palm_world = transform_wrist_palm_to_world(obs.wrist_palm_cam, T_world_cam)
    return obs


def apply_world_transform_to_frame(
    frame_result: HandFrameResult,
    T_world_cam: np.ndarray | None,
) -> HandFrameResult:
    """Attach `T_world_cam` and compute world-space hand coordinates for a frame."""
    if T_world_cam is None:
        return frame_result
    t_wc = np.asarray(T_world_cam, dtype=np.float64).reshape(4, 4)
    frame_result.T_world_cam = t_wc.copy()
    if frame_result.left is not None:
        apply_world_transform_to_observation(frame_result.left, t_wc)
    if frame_result.right is not None:
        apply_world_transform_to_observation(frame_result.right, t_wc)
    return frame_result


def make_canonical_hand_template(handedness: str = "right") -> np.ndarray:
    """Return an anatomically plausible 21-keypoint hand template in wrist-local meters.

    Wrist is at origin ``(0, 0, 0)``, fingers extend along ``+Y`` (~0.18m to middle tip),
    palm spans ``X`` (~0.085m between index MCP and pinky MCP), palm normal along ``+Z``.
    """
    sign = 1.0 if handedness.lower() == "right" else -1.0
    # Wrist at origin, MCP row at y ~ 0.085-0.095m
    pts = np.array(
        [
            [0.000, 0.000, 0.000],  # 0 WRIST
            [sign * 0.028, 0.025, 0.008],  # 1 THUMB_CMC
            [sign * 0.048, 0.052, 0.012],  # 2 THUMB_MCP
            [sign * 0.062, 0.078, 0.015],  # 3 THUMB_IP
            [sign * 0.072, 0.102, 0.018],  # 4 THUMB_TIP
            [sign * 0.042, 0.090, 0.000],  # 5 INDEX_MCP
            [sign * 0.044, 0.125, 0.002],  # 6 INDEX_PIP
            [sign * 0.045, 0.150, 0.003],  # 7 INDEX_DIP
            [sign * 0.046, 0.172, 0.004],  # 8 INDEX_TIP
            [sign * 0.014, 0.095, 0.000],  # 9 MIDDLE_MCP
            [sign * 0.014, 0.135, 0.002],  # 10 MIDDLE_PIP
            [sign * 0.014, 0.162, 0.003],  # 11 MIDDLE_DIP
            [sign * 0.014, 0.185, 0.004],  # 12 MIDDLE_TIP
            [-sign * 0.014, 0.092, 0.000],  # 13 RING_MCP
            [-sign * 0.015, 0.128, 0.002],  # 14 RING_PIP
            [-sign * 0.016, 0.154, 0.003],  # 15 RING_DIP
            [-sign * 0.016, 0.174, 0.004],  # 16 RING_TIP
            [-sign * 0.043, 0.084, 0.000],  # 17 PINKY_MCP
            [-sign * 0.045, 0.112, 0.002],  # 18 PINKY_PIP
            [-sign * 0.046, 0.132, 0.003],  # 19 PINKY_DIP
            [-sign * 0.047, 0.150, 0.004],  # 20 PINKY_TIP
        ],
        dtype=np.float64,
    )
    return pts


# --- Abstract Backend Interface ---


class HandBackend(ABC):
    """Unified interface for monocular 3D hand tracking backends."""

    name: str = "base"
    license_name: str = "Unknown"
    requires_external_license: bool = False

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if runtime dependencies and required model weights are usable."""

    def availability_reason(self) -> str:
        """Human-readable explanation of backend readiness or why it is unavailable."""
        return "available" if self.is_available() else "unavailable"

    @abstractmethod
    def predict_sequence(
        self,
        frames: Sequence[np.ndarray],
        *,
        timestamps_us: Sequence[int] | None = None,
        depths: Sequence[np.ndarray | None] | None = None,
        poses_T_world_cam: np.ndarray | Sequence[np.ndarray | None] | None = None,
        intrinsics: HandCameraIntrinsics | dict[str, Any] | Any | None = None,
    ) -> HandSequenceResult:
        """Run 3D hand tracking on a sequence of RGB frames (`H, W, 3` uint8)."""
