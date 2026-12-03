"""Project Aria MPS Schema Compatibility Bridge for Meta Ray-Ban Display.

Converts Meta Ray-Ban Display (`greatwhite` + Neural Band) captures — either
Visor/VDK live sessions (`camera.live` / `glasses.motion` / `band.motion` /
`band.gestures`) or `apps/gsplat-scanner/` exported directories
(`transforms.json` + `frame_quality_manifest.json`) — into a standard
Project Aria MPS-compatible directory tree:

    <output_dir>/
    ├── ego_manifest.json
    ├── aria_gen2_field_diff.json
    ├── rerun_ingest_manifest.json
    └── mps/
        ├── slam/
        │   ├── closed_loop_trajectory.csv      (20 cols, exact PAT parity)
        │   ├── open_loop_trajectory.csv        (20 cols, exact PAT parity)
        │   ├── online_calibration.jsonl        (PAT OnlineCalibrationsReader keys)
        │   ├── semidense_points.csv.gz         (7 cols, exact PAT parity)
        │   └── summary.json
        ├── hand_tracking/
        │   ├── wrist_and_palm_poses.csv        (27 cols, exact PAT v2 parity)
        │   └── summary.json
        └── neural_band/
            └── band_events.jsonl               (Mnesis extension -> Aria Gen2 emg 241-1)

All column schemas are verified against `facebookresearch/projectaria_tools` v2.4.1
(`core/mps/TrajectoryReaders.cpp`, `HandTrackingReader.cpp`,
`OnlineCalibrationsReader.cpp`, `GlobalPointCloudReader.cpp`).
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# --- Exact Project Aria Tools v2.4.1 MPS CSV Column Schemas ---

CLOSED_LOOP_TRAJECTORY_COLUMNS: tuple[str, ...] = (
    "graph_uid",
    "tracking_timestamp_us",
    "utc_timestamp_ns",
    "tx_world_device",
    "ty_world_device",
    "tz_world_device",
    "qx_world_device",
    "qy_world_device",
    "qz_world_device",
    "qw_world_device",
    "device_linear_velocity_x_device",
    "device_linear_velocity_y_device",
    "device_linear_velocity_z_device",
    "angular_velocity_x_device",
    "angular_velocity_y_device",
    "angular_velocity_z_device",
    "gravity_x_world",
    "gravity_y_world",
    "gravity_z_world",
    "quality_score",
)

OPEN_LOOP_TRAJECTORY_COLUMNS: tuple[str, ...] = (
    "tracking_timestamp_us",
    "utc_timestamp_ns",
    "session_uid",
    "tx_odometry_device",
    "ty_odometry_device",
    "tz_odometry_device",
    "qx_odometry_device",
    "qy_odometry_device",
    "qz_odometry_device",
    "qw_odometry_device",
    "device_linear_velocity_x_odometry",
    "device_linear_velocity_y_odometry",
    "device_linear_velocity_z_odometry",
    "angular_velocity_x_device",
    "angular_velocity_y_device",
    "angular_velocity_z_device",
    "gravity_x_odometry",
    "gravity_y_odometry",
    "gravity_z_odometry",
    "quality_score",
)

WRIST_AND_PALM_POSES_COLUMNS: tuple[str, ...] = (
    "tracking_timestamp_us",
    "left_tracking_confidence",
    "tx_left_wrist_device",
    "ty_left_wrist_device",
    "tz_left_wrist_device",
    "tx_left_palm_device",
    "ty_left_palm_device",
    "tz_left_palm_device",
    "right_tracking_confidence",
    "tx_right_wrist_device",
    "ty_right_wrist_device",
    "tz_right_wrist_device",
    "tx_right_palm_device",
    "ty_right_palm_device",
    "tz_right_palm_device",
    "nx_left_palm_device",
    "ny_left_palm_device",
    "nz_left_palm_device",
    "nx_left_wrist_device",
    "ny_left_wrist_device",
    "nz_left_wrist_device",
    "nx_right_palm_device",
    "ny_right_palm_device",
    "nz_right_palm_device",
    "nx_right_wrist_device",
    "ny_right_wrist_device",
    "nz_right_wrist_device",
)

SEMIDENSE_POINTS_COLUMNS: tuple[str, ...] = (
    "uid",
    "graph_uid",
    "px_world",
    "py_world",
    "pz_world",
    "inv_dist_std",
    "dist_std",
)

HAND_TRACKING_RESULTS_COLUMNS: tuple[str, ...] = (
    "tracking_timestamp_us",
    "left_tracking_confidence",
    *[f"{axis}_left_landmark_{i}_device" for i in range(21) for axis in ("tx", "ty", "tz")],
    "right_tracking_confidence",
    *[f"{axis}_right_landmark_{i}_device" for i in range(21) for axis in ("tx", "ty", "tz")],
    "tx_left_device_wrist",
    "ty_left_device_wrist",
    "tz_left_device_wrist",
    "qx_left_device_wrist",
    "qy_left_device_wrist",
    "qz_left_device_wrist",
    "qw_left_device_wrist",
    "tx_right_device_wrist",
    "ty_right_device_wrist",
    "tz_right_device_wrist",
    "qx_right_device_wrist",
    "qy_right_device_wrist",
    "qz_right_device_wrist",
    "qw_right_device_wrist",
    "nx_left_palm_device",
    "ny_left_palm_device",
    "nz_left_palm_device",
    "nx_left_wrist_device",
    "ny_left_wrist_device",
    "nz_left_wrist_device",
    "nx_right_palm_device",
    "ny_right_palm_device",
    "nz_right_palm_device",
    "nx_right_wrist_device",
    "ny_right_wrist_device",
    "nz_right_wrist_device",
)

ARIA_TOOLS_REFERENCE_VERSION = "2.4.1"
GRAVITY_WORLD_Z_UP: tuple[float, float, float] = (0.0, 0.0, -9.80665)

QUALITY_TIER_LOCAL_MPS = "tier2_display_local_mps"
QUALITY_TIER_LEGACY_SFM_DEPTHCRAFTER = "tier2_display_sfm_depthcrafter"
QUALITY_TIER_VDK_PRIOR = "tier3_display_vdk_prior"
QUALITY_TIER_ALIASES: dict[str, str] = {
    QUALITY_TIER_LEGACY_SFM_DEPTHCRAFTER: QUALITY_TIER_LOCAL_MPS,
}


def canonical_quality_tier(tier: str) -> str:
    """Resolve legacy tier aliases (e.g. `tier2_display_sfm_depthcrafter`) to canonical names."""
    return QUALITY_TIER_ALIASES.get(tier, tier)


def is_tier2_quality(tier: str) -> bool:
    """Return True if `tier` is Tier-2 (either `tier2_display_local_mps` or legacy alias)."""
    return canonical_quality_tier(tier) == QUALITY_TIER_LOCAL_MPS


# --- Data Models ---


@dataclass(frozen=True)
class CameraIntrinsics:
    """RGB camera intrinsics & metadata for Meta Ray-Ban Display (`camera-rgb`)."""

    label: str = "camera-rgb"
    serial_number: str = "greatwhite-rgb-01"
    width: int = 1920
    height: int = 1080
    fx: float = 1240.0
    fy: float = 1240.0
    cx: float = 960.0
    cy: float = 540.0
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    readout_time_sec: float = 0.016
    time_offset_sec_device_camera: float = 0.0
    calibration_source: str = "factory_nominal_estimate"


@dataclass(frozen=True)
class DisplayFrameSample:
    """Single camera frame & associated 6DoF pose estimate."""

    tracking_timestamp_us: int
    utc_timestamp_ns: int
    file_path: str
    position_world: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    linear_velocity_device: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity_device: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quality_score: float = 0.85
    sharpness_var: float = 0.0
    mean_luma: float = 128.0
    sector_id: int | None = None


@dataclass(frozen=True)
class ImuSample:
    """Glasses IMU sample from VDK `glasses.motion` (typically 5-60 Hz)."""

    tracking_timestamp_us: int
    utc_timestamp_ns: int
    accel_mps2: tuple[float, float, float]
    gyro_rads: tuple[float, float, float]
    mag_ut: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class BandSample:
    """Meta Neural Band sample from VDK `band.motion` + `band.gestures`."""

    tracking_timestamp_us: int
    utc_timestamp_ns: int
    handedness: str = "right"  # "left" or "right"
    wrist_position_device: tuple[float, float, float] = (0.18, -0.22, 0.35)
    palm_position_device: tuple[float, float, float] = (0.17, -0.18, 0.42)
    palm_normal_device: tuple[float, float, float] = (-0.7071, 0.0, 0.7071)
    wrist_normal_device: tuple[float, float, float] = (0.0, 1.0, 0.0)
    confidence: float = 0.65
    accel_mps2: tuple[float, float, float] = (0.0, 0.0, 9.81)
    gyro_rads: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    finger: str | None = None
    gesture: str | None = None
    derived: str | None = None


@dataclass(frozen=True)
class Point3DSample:
    """3D world point compatible with Aria MPS `semidense_points.csv.gz`."""

    uid: int
    position_world: tuple[float, float, float]
    inv_dist_std: float = 0.015
    dist_std: float = 0.04


@dataclass(frozen=True)
class HandSideSample:
    """One-side 3D hand tracking observation in device frame (wrist, palm, normals, optional 21 landmarks)."""

    confidence: float = -1.0
    wrist_position_device: tuple[float, float, float] = (0.0, 0.0, 0.0)
    palm_position_device: tuple[float, float, float] = (0.0, 0.0, 0.0)
    palm_normal_device: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_normal_device: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    landmarks_21_device: tuple[tuple[float, float, float], ...] | None = None


@dataclass(frozen=True)
class HandPoseFrame:
    """Bilateral hand tracking sample aligned on `tracking_timestamp_us`."""

    tracking_timestamp_us: int
    left: HandSideSample | None = None
    right: HandSideSample | None = None


@dataclass
class DisplaySessionInput:
    """Normalized multi-modal Meta Ray-Ban Display capture session."""

    session_id: str
    source_type: str  # "gsplat_scanner" | "visor_vdk" | "local_mps" | "synthetic_demo"
    quality_tier: str  # "tier2_display_local_mps" | "tier2_display_sfm_depthcrafter" | "tier3_display_vdk_prior"
    pose_source: str
    device_model: str = "meta_rayban_display_greatwhite"
    neural_band_paired: bool = True
    graph_uid: str = field(default_factory=lambda: str(uuid.uuid4()))
    camera: CameraIntrinsics = field(default_factory=CameraIntrinsics)
    frames: list[DisplayFrameSample] = field(default_factory=list)
    glasses_imu: list[ImuSample] = field(default_factory=list)
    band_samples: list[BandSample] = field(default_factory=list)
    hand_poses: list[HandPoseFrame] = field(default_factory=list)
    points_3d: list[Point3DSample] = field(default_factory=list)
    source_path: str | None = None


@dataclass(frozen=True)
class ExportReport:
    """Structured summary of an Aria MPS-compatible export bundle."""

    session_id: str
    graph_uid: str
    source_type: str
    quality_tier: str
    output_dir: str
    frame_count: int
    imu_count: int
    band_event_count: int
    point_count: int
    duration_sec: float
    files: dict[str, str]
    aria_gen2_gap_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating an exported Aria MPS-compatible directory."""

    ok: bool
    checks_passed: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- Geometry & Quaternion Helpers ---


def normalize_quaternion(xyzw: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Return unit quaternion `(qx, qy, qz, qw)` with positive `qw` convention."""
    q = np.asarray(xyzw, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    q = q / norm
    if q[3] < 0.0:
        q = -q
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def rotation_matrix_to_quaternion_xyzw(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix into unit quaternion `(qx, qy, qz, qw)`."""
    r = np.asarray(rot, dtype=np.float64)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    return normalize_quaternion((qx, qy, qz, qw))


def euler_zyx_to_quaternion_xyzw(
    yaw_rad: float,
    pitch_rad: float,
    roll_rad: float = 0.0,
) -> tuple[float, float, float, float]:
    """Convert ZYX Euler angles (radians) into unit quaternion `(qx, qy, qz, qw)`."""
    cy, sy = math.cos(yaw_rad * 0.5), math.sin(yaw_rad * 0.5)
    cp, sp = math.cos(pitch_rad * 0.5), math.sin(pitch_rad * 0.5)
    cr, sr = math.cos(roll_rad * 0.5), math.sin(roll_rad * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return normalize_quaternion((qx, qy, qz, qw))


def _estimate_velocities(
    positions: list[tuple[float, float, float]],
    quats: list[tuple[float, float, float, float]],
    timestamps_us: list[int],
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Finite-difference linear & angular velocities from a pose sequence."""
    n = len(positions)
    lin_vels: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * n
    ang_vels: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * n
    for i in range(1, n):
        dt = max(1e-6, (timestamps_us[i] - timestamps_us[i - 1]) / 1e6)
        dp = np.asarray(positions[i]) - np.asarray(positions[i - 1])
        v = dp / dt
        lin_vels[i] = (float(v[0]), float(v[1]), float(v[2]))

        # Relative quaternion delta q_rel = q_{i-1}^{-1} * q_i
        x1, y1, z1, w1 = quats[i - 1]
        x2, y2, z2, w2 = quats[i]
        # Conjugate of q1 times q2
        rx = w1 * x2 - x1 * w2 - y1 * z2 + z1 * y2
        ry = w1 * y2 + x1 * z2 - y1 * w2 - z1 * x2
        rz = w1 * z2 - x1 * y2 + y1 * x2 - z1 * w2
        rw = w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2
        if rw < 0.0:
            rx, ry, rz, rw = -rx, -ry, -rz, -rw
        sin_half = math.sqrt(rx * rx + ry * ry + rz * rz)
        if sin_half > 1e-9:
            angle = 2.0 * math.atan2(sin_half, max(1e-9, rw))
            scale = angle / (sin_half * dt)
            ang_vels[i] = (float(rx * scale), float(ry * scale), float(rz * scale))
    if n > 1:
        lin_vels[0] = lin_vels[1]
        ang_vels[0] = ang_vels[1]
    return lin_vels, ang_vels


# --- Aria Gen 2 Field Gap Knowledge Table ---


def build_aria_gen2_field_diff(session: DisplaySessionInput) -> dict[str, Any]:
    """Produce an explicit, honest field-by-field diff vs Project Aria Gen 2 MPS/VRS."""
    return {
        "reference_aria_tools_version": ARIA_TOOLS_REFERENCE_VERSION,
        "source_device": session.device_model,
        "source_type": session.source_type,
        "quality_tier": session.quality_tier,
        "pose_source": session.pose_source,
        "can_submit_to_meta_cloud_mps": False,
        "cloud_mps_block_reason": (
            "Meta Ray-Ban Display lacks Aria Gen 2 multi-camera global-shutter HDR CV sensors, "
            "hardware-synchronized 800Hz dual IMUs, factory multi-sensor VRS calibration, and ARK signing."
        ),
        "field_comparisons": [
            {
                "artifact": "mps/slam/closed_loop_trajectory.csv",
                "aria_gen2_spec": "1000Hz metric closed-loop SLAM from 4× global-shutter HDR CV cameras + 2× 800Hz IMUs",
                "display_bridge_spec": (
                    f"Frame-rate pose export ({session.pose_source}); monocular scale requires "
                    "DepthCrafter / COLMAP / VGGT or known scene scale anchor."
                ),
                "schema_parity": "exact_20_columns",
                "fidelity_status": "degraded_monocular_proxy",
            },
            {
                "artifact": "mps/slam/open_loop_trajectory.csv",
                "aria_gen2_spec": "800Hz on-device coprocessor VIO (`vio_high_frequency`) or 1kHz cloud open-loop VIO",
                "display_bridge_spec": (
                    "Derived from VDK `glasses.motion` (5–60Hz async IMU) or scanner prior; "
                    "not hardware-synchronized to camera shutter."
                ),
                "schema_parity": "exact_20_columns",
                "fidelity_status": "degraded_low_rate_imu",
            },
            {
                "artifact": "mps/slam/online_calibration.jsonl",
                "aria_gen2_spec": "Per-session online-calibrated 4× CV + 1× 12MP RGB + 2× IMU intrinsics/extrinsics",
                "display_bridge_spec": (
                    f"Single 1080p RGB camera (`camera-rgb`) + single IMU (`imu-glasses`), "
                    f"calibration_source={session.camera.calibration_source}."
                ),
                "schema_parity": "compatible_pat_json_keys",
                "fidelity_status": "partial_single_camera",
            },
            {
                "artifact": "mps/slam/semidense_points.csv.gz",
                "aria_gen2_spec": "Multi-view triangulated semi-dense metric point cloud from 4× CV cameras",
                "display_bridge_spec": (
                    "Sparse proxy / COLMAP / DepthCrafter back-projected points; "
                    "inv_dist_std and dist_std reflect monocular uncertainty."
                ),
                "schema_parity": "exact_7_columns_gzip",
                "fidelity_status": "degraded_monocular_depth",
            },
            {
                "artifact": "mps/hand_tracking/wrist_and_palm_poses.csv",
                "aria_gen2_spec": "30Hz bilateral 21-keypoint + wrist/palm 6DoF from 4× wide-FOV CV cameras",
                "display_bridge_spec": (
                    "Single-wrist proxy from Meta Neural Band (`band.motion` + `band.gestures`); "
                    "unpaired side confidence set to -1.0. Run HaMeR/WiLoR offline for 21 keypoints."
                ),
                "schema_parity": "exact_27_columns_v2",
                "fidelity_status": "degraded_neural_band_proxy",
            },
            {
                "artifact": "mps/eye_gaze/general_eye_gaze.csv",
                "aria_gen2_spec": "90Hz binocular 400×400 IR eye-tracking cameras (8 IR LEDs/eye, vergence, pupil, IPD)",
                "display_bridge_spec": "OMITTED — Meta Ray-Ban Display has no inward-facing IR eye-tracking cameras.",
                "schema_parity": "intentionally_omitted",
                "fidelity_status": "hardware_absent",
            },
            {
                "artifact": "mps/neural_band/band_events.jsonl",
                "aria_gen2_spec": "Aria Gen 2 `emg` VRS stream (StreamId 241-1, PAT v2.4.1 Tutorial 9 raw sEMG + IMU)",
                "display_bridge_spec": (
                    "Mnesis extension recording VDK `band.gestures` (pinch/swipe) + `band.motion` "
                    "on monotonic `tracking_timestamp_us` clock (raw electrode waveform unavailable on consumer VDK)."
                ),
                "schema_parity": "mnesis_extension_aligned",
                "fidelity_status": "display_native_advantage_plus_haptics",
            },
        ],
        "display_exclusive_capabilities": [
            "right_eye_600x600_additive_waveguide_hud",
            "native_neural_band_haptics_band_buzz",
            "live_single_glance_operator_feedback_loop",
        ],
        "missing_aria_gen2_sensors": [
            "4x_global_shutter_hdr_cv_slam_cameras",
            "2x_ir_eye_tracking_cameras_400x400",
            "hardware_synced_800hz_dual_imu",
            "7ch_spatial_mic_array_and_nosepad_contact_mic",
            "ppg_heart_rate_barometer_als_uv_subghz_time_sync",
        ],
    }


# --- Importers ---


def load_gsplat_scanner_session(
    scanner_dir: str | Path,
    *,
    session_id: str | None = None,
    fps: float = 10.0,
) -> DisplaySessionInput:
    """Import an `apps/gsplat-scanner/` exported dataset directory.

    Reads `transforms.json` and `frame_quality_manifest.json` (plus optional
    `imu_log.jsonl` / `band_log.jsonl` if captured alongside the scan).
    """
    root = Path(scanner_dir)
    transforms_path = root / "transforms.json"
    if not transforms_path.exists():
        raise FileNotFoundError(f"Expected transforms.json in gsplat-scanner dir: {root}")

    transforms = json.loads(transforms_path.read_text(encoding="utf-8"))
    manifest_path = root / "frame_quality_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    camera = CameraIntrinsics(
        width=int(transforms.get("w", 1920)),
        height=int(transforms.get("h", 1080)),
        fx=float(transforms.get("fl_x", 1240.0)),
        fy=float(transforms.get("fl_y", 1240.0)),
        cx=float(transforms.get("cx", 960.0)),
        cy=float(transforms.get("cy", 540.0)),
        k1=float(transforms.get("k1", 0.0)),
        k2=float(transforms.get("k2", 0.0)),
        p1=float(transforms.get("p1", 0.0)),
        p2=float(transforms.get("p2", 0.0)),
        calibration_source="gsplat_scanner_transforms_json",
    )

    raw_frames = transforms.get("frames", [])
    dt_us = max(1, round(1_000_000.0 / max(fps, 1.0)))
    base_utc_ns = int(time.time() * 1e9)

    positions: list[tuple[float, float, float]] = []
    quats: list[tuple[float, float, float, float]] = []
    timestamps_us: list[int] = []
    parsed_meta: list[dict[str, Any]] = []

    for idx, frame in enumerate(raw_frames):
        mat = np.asarray(frame.get("transform_matrix", np.eye(4)), dtype=np.float64)
        if mat.shape != (4, 4):
            mat = np.eye(4, dtype=np.float64)
        pos = (float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3]))
        quat = rotation_matrix_to_quaternion_xyzw(mat[:3, :3])
        ts_us = int(frame.get("tracking_timestamp_us", (idx + 1) * dt_us))
        positions.append(pos)
        quats.append(quat)
        timestamps_us.append(ts_us)
        parsed_meta.append(frame)

    lin_vels, ang_vels = _estimate_velocities(positions, quats, timestamps_us)

    frames: list[DisplayFrameSample] = []
    points_3d: list[Point3DSample] = []
    for idx, meta in enumerate(parsed_meta):
        sharpness = float(meta.get("sharpness", 180.0))
        quality_score = min(1.0, max(0.2, sharpness / 400.0))
        ts_us = timestamps_us[idx]
        frames.append(
            DisplayFrameSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=base_utc_ns + ts_us * 1000,
                file_path=str(meta.get("file_path", f"images/frame_{idx + 1:04d}.png")),
                position_world=positions[idx],
                quaternion_xyzw=quats[idx],
                linear_velocity_device=lin_vels[idx],
                angular_velocity_device=ang_vels[idx],
                quality_score=round(quality_score, 4),
                sharpness_var=sharpness,
                mean_luma=float(meta.get("mean_luma", 130.0)),
                sector_id=meta.get("sector_id"),
            )
        )
        # Generate a sparse object-surface proxy point along each camera ray toward origin
        p = np.asarray(positions[idx], dtype=np.float64)
        norm = float(np.linalg.norm(p))
        surface_pt = (0.25 * p / max(norm, 1e-6)) if norm > 1e-3 else np.array([0.0, 0.0, 0.0])
        points_3d.append(
            Point3DSample(
                uid=idx + 1,
                position_world=(float(surface_pt[0]), float(surface_pt[1]), float(surface_pt[2])),
                inv_dist_std=0.02,
                dist_std=0.05,
            )
        )

    glasses_imu = _load_optional_imu_jsonl(root / "imu_log.jsonl", base_utc_ns)
    band_samples = _load_optional_band_jsonl(root / "band_log.jsonl", base_utc_ns)

    has_sfm = (root / "colmap" / "sparse" / "0" / "images.txt").exists()
    tier = "tier2_display_sfm_depthcrafter" if has_sfm else "tier3_display_vdk_prior"
    sid = session_id or f"gsplat-{root.name}"
    if manifest.get("accepted_frames") and not frames:
        raise ValueError("transforms.json contains 0 frames while manifest reports accepted frames.")

    return DisplaySessionInput(
        session_id=sid,
        source_type="gsplat_scanner",
        quality_tier=tier,
        pose_source="gsplat_spherical_prior_and_colmap_contract",
        neural_band_paired=bool(band_samples),
        camera=camera,
        frames=frames,
        glasses_imu=glasses_imu,
        band_samples=band_samples,
        points_3d=points_3d,
        source_path=str(root),
    )


def _load_optional_imu_jsonl(path: Path, base_utc_ns: int) -> list[ImuSample]:
    if not path.exists():
        return []
    samples: list[ImuSample] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        ts_us = int(rec.get("tracking_timestamp_us", (idx + 1) * 20_000))
        accel = rec.get("accelerometer", rec.get("accel", [0.0, 0.0, 9.80665]))
        gyro = rec.get("gyroscope", rec.get("gyro", [0.0, 0.0, 0.0]))
        mag = rec.get("magnetometer", rec.get("mag", [0.0, 0.0, 0.0]))
        ori = rec.get("orientation", [0.0, 0.0, 0.0, 1.0])
        samples.append(
            ImuSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=int(rec.get("utc_timestamp_ns", base_utc_ns + ts_us * 1000)),
                accel_mps2=(float(accel[0]), float(accel[1]), float(accel[2])),
                gyro_rads=(float(gyro[0]), float(gyro[1]), float(gyro[2])),
                mag_ut=(float(mag[0]), float(mag[1]), float(mag[2])),
                orientation_xyzw=normalize_quaternion((float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3]))),
            )
        )
    return samples


def _load_optional_band_jsonl(path: Path, base_utc_ns: int) -> list[BandSample]:
    if not path.exists():
        return []
    samples: list[BandSample] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        ts_us = int(rec.get("tracking_timestamp_us", (idx + 1) * 33_333))
        ori = rec.get("orientation", [0.0, 0.0, 0.0, 1.0])
        accel = rec.get("accelerometer", [0.0, 0.0, 9.80665])
        gyro = rec.get("gyroscope", [0.0, 0.0, 0.0])
        samples.append(
            BandSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=int(rec.get("utc_timestamp_ns", base_utc_ns + ts_us * 1000)),
                handedness=str(rec.get("handedness", "right")),
                confidence=float(rec.get("confidence", 0.65)),
                accel_mps2=(float(accel[0]), float(accel[1]), float(accel[2])),
                gyro_rads=(float(gyro[0]), float(gyro[1]), float(gyro[2])),
                orientation_xyzw=normalize_quaternion((float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3]))),
                finger=rec.get("finger"),
                gesture=rec.get("action") or rec.get("gesture"),
                derived=rec.get("derived"),
            )
        )
    return samples


def load_vdk_session(session_json_path: str | Path) -> DisplaySessionInput:
    """Import a recorded Visor/VDK JSON session (`camera.live`, `glasses.motion`, `band.*`)."""
    path = Path(session_json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    base_utc_ns = int(payload.get("start_utc_ns", time.time() * 1e9))

    cam_cfg = payload.get("camera", {})
    camera = CameraIntrinsics(
        width=int(cam_cfg.get("width", 1920)),
        height=int(cam_cfg.get("height", 1080)),
        fx=float(cam_cfg.get("fx", 1240.0)),
        fy=float(cam_cfg.get("fy", 1240.0)),
        cx=float(cam_cfg.get("cx", cam_cfg.get("width", 1920) / 2.0)),
        cy=float(cam_cfg.get("cy", cam_cfg.get("height", 1080) / 2.0)),
        calibration_source=str(cam_cfg.get("calibration_source", "vdk_nominal_1080p")),
    )

    glasses_imu: list[ImuSample] = []
    for idx, rec in enumerate(payload.get("glasses_motion", [])):
        ts_us = int(rec.get("tracking_timestamp_us", (idx + 1) * 20_000))
        accel = rec.get("accelerometer", [0.0, 0.0, 9.80665])
        gyro = rec.get("gyroscope", [0.0, 0.0, 0.0])
        mag = rec.get("magnetometer", [0.0, 0.0, 0.0])
        ori = rec.get("orientation", [0.0, 0.0, 0.0, 1.0])
        glasses_imu.append(
            ImuSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=int(rec.get("utc_timestamp_ns", base_utc_ns + ts_us * 1000)),
                accel_mps2=(float(accel[0]), float(accel[1]), float(accel[2])),
                gyro_rads=(float(gyro[0]), float(gyro[1]), float(gyro[2])),
                mag_ut=(float(mag[0]), float(mag[1]), float(mag[2])),
                orientation_xyzw=normalize_quaternion((float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3]))),
            )
        )

    # Integrate coarse translation if explicit positions are absent
    frames: list[DisplayFrameSample] = []
    raw_frames = payload.get("frames", [])
    pos = np.array([0.0, 0.0, 1.55], dtype=np.float64)
    vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    prev_ts_us = 0
    for idx, rec in enumerate(raw_frames):
        ts_us = int(rec.get("tracking_timestamp_us", (idx + 1) * 100_000))
        dt = max(1e-3, (ts_us - prev_ts_us) / 1e6) if idx > 0 else 0.1
        prev_ts_us = ts_us

        imu = _nearest_imu(glasses_imu, ts_us)
        if "position_world" in rec:
            p_world = tuple(float(v) for v in rec["position_world"])
            cur_vel = tuple(float(v) for v in rec.get("linear_velocity_device", (0.0, 0.0, 0.0)))
        else:
            if imu is not None:
                # Subtract nominal gravity on Z and damp velocity to bound drift in coarse proxy
                a_dyn = np.array([imu.accel_mps2[0], imu.accel_mps2[1], imu.accel_mps2[2] - 9.80665])
                vel = 0.85 * vel + a_dyn * dt
                pos = pos + vel * dt
            p_world = (float(pos[0]), float(pos[1]), float(pos[2]))
            cur_vel = (float(vel[0]), float(vel[1]), float(vel[2]))

        ori_raw = rec.get("quaternion_xyzw") or (imu.orientation_xyzw if imu else (0.0, 0.0, 0.0, 1.0))
        gyro_raw = rec.get("angular_velocity_device") or (imu.gyro_rads if imu else (0.0, 0.0, 0.0))
        frames.append(
            DisplayFrameSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=int(rec.get("utc_timestamp_ns", base_utc_ns + ts_us * 1000)),
                file_path=str(rec.get("file_path", f"frames/frame_{idx + 1:04d}.jpg")),
                position_world=(p_world[0], p_world[1], p_world[2]),
                quaternion_xyzw=normalize_quaternion(
                    (float(ori_raw[0]), float(ori_raw[1]), float(ori_raw[2]), float(ori_raw[3]))
                ),
                linear_velocity_device=(cur_vel[0], cur_vel[1], cur_vel[2]),
                angular_velocity_device=(float(gyro_raw[0]), float(gyro_raw[1]), float(gyro_raw[2])),
                quality_score=float(rec.get("quality_score", 0.72)),
            )
        )

    band_samples: list[BandSample] = []
    for idx, rec in enumerate(payload.get("band_events", [])):
        ts_us = int(rec.get("tracking_timestamp_us", (idx + 1) * 50_000))
        ori = rec.get("orientation", [0.0, 0.0, 0.0, 1.0])
        accel = rec.get("accelerometer", [0.0, 0.0, 9.80665])
        gyro = rec.get("gyroscope", [0.0, 0.0, 0.0])
        wrist = rec.get("wrist_position_device", [0.18, -0.22, 0.35])
        palm = rec.get("palm_position_device", [0.17, -0.18, 0.42])
        band_samples.append(
            BandSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=int(rec.get("utc_timestamp_ns", base_utc_ns + ts_us * 1000)),
                handedness=str(rec.get("handedness", "right")),
                wrist_position_device=(float(wrist[0]), float(wrist[1]), float(wrist[2])),
                palm_position_device=(float(palm[0]), float(palm[1]), float(palm[2])),
                confidence=float(rec.get("confidence", 0.65)),
                accel_mps2=(float(accel[0]), float(accel[1]), float(accel[2])),
                gyro_rads=(float(gyro[0]), float(gyro[1]), float(gyro[2])),
                orientation_xyzw=normalize_quaternion((float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3]))),
                finger=rec.get("finger"),
                gesture=rec.get("gesture") or rec.get("action"),
                derived=rec.get("derived"),
            )
        )

    return DisplaySessionInput(
        session_id=str(payload.get("session_id", path.stem)),
        source_type="visor_vdk",
        quality_tier="tier3_display_vdk_prior",
        pose_source="vdk_glasses_motion_dead_reckoning",
        neural_band_paired=bool(band_samples),
        camera=camera,
        frames=frames,
        glasses_imu=glasses_imu,
        band_samples=band_samples,
        points_3d=[],
        source_path=str(path),
    )


def _nearest_imu(samples: list[ImuSample], target_us: int) -> ImuSample | None:
    if not samples:
        return None
    return min(samples, key=lambda s: abs(s.tracking_timestamp_us - target_us))


def build_local_mps_session(
    *,
    session_id: str,
    timestamps_us: list[int],
    poses_t_world_cam: np.ndarray,
    frame_paths: list[str],
    camera: CameraIntrinsics | None = None,
    utc_timestamps_ns: list[int] | None = None,
    quality_scores: list[float] | None = None,
    sharpness_vars: list[float] | None = None,
    mean_lumas: list[float] | None = None,
    glasses_imu: list[ImuSample] | None = None,
    band_samples: list[BandSample] | None = None,
    hand_poses: list[HandPoseFrame] | None = None,
    points_3d: list[Point3DSample] | None = None,
    pose_source: str = "local_mps_geometry_backend",
    quality_tier: str = QUALITY_TIER_LOCAL_MPS,
    device_model: str = "meta_rayban_display_greatwhite",
    source_path: str | None = None,
) -> DisplaySessionInput:
    """Construct a `DisplaySessionInput` directly from Mnesis Local MPS pipeline outputs."""
    poses = np.asarray(poses_t_world_cam, dtype=np.float64)
    n = len(timestamps_us)
    if n == 0 or poses.shape != (n, 4, 4):
        raise ValueError(f"Expected poses shape ({n}, 4, 4) with n>0, got {poses.shape}")
    if len(frame_paths) != n:
        raise ValueError(f"frame_paths length {len(frame_paths)} != timestamps_us length {n}")

    base_utc_ns = int(time.time() * 1e9)
    positions: list[tuple[float, float, float]] = []
    quats: list[tuple[float, float, float, float]] = []
    for i in range(n):
        t = poses[i, :3, 3]
        positions.append((float(t[0]), float(t[1]), float(t[2])))
        quats.append(rotation_matrix_to_quaternion_xyzw(poses[i, :3, :3]))

    lin_vels, ang_vels = _estimate_velocities(positions, quats, timestamps_us)
    frames: list[DisplayFrameSample] = []
    for i in range(n):
        ts_us = int(timestamps_us[i])
        utc_ns = int(utc_timestamps_ns[i]) if utc_timestamps_ns is not None else (base_utc_ns + ts_us * 1000)
        q_score = float(quality_scores[i]) if quality_scores is not None else 0.9
        sharp = float(sharpness_vars[i]) if sharpness_vars is not None else 200.0
        luma = float(mean_lumas[i]) if mean_lumas is not None else 128.0
        frames.append(
            DisplayFrameSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=utc_ns,
                file_path=str(frame_paths[i]),
                position_world=positions[i],
                quaternion_xyzw=quats[i],
                linear_velocity_device=lin_vels[i],
                angular_velocity_device=ang_vels[i],
                quality_score=round(min(1.0, max(0.0, q_score)), 4),
                sharpness_var=round(sharp, 2),
                mean_luma=round(luma, 2),
            )
        )

    return DisplaySessionInput(
        session_id=session_id,
        source_type="local_mps",
        quality_tier=quality_tier,
        pose_source=pose_source,
        device_model=device_model,
        neural_band_paired=bool(band_samples),
        camera=camera or CameraIntrinsics(calibration_source="local_mps_calib"),
        frames=frames,
        glasses_imu=list(glasses_imu or []),
        band_samples=list(band_samples or []),
        hand_poses=list(hand_poses or []),
        points_3d=list(points_3d or []),
        source_path=source_path,
    )


def build_demo_session(
    *,
    session_id: str = "greatwhite-demo-001",
    num_frames: int = 12,
    fps: float = 10.0,
    radius_m: float = 1.2,
) -> DisplaySessionInput:
    """Create a realistic synthetic Meta Ray-Ban Display + Neural Band session."""
    num_frames = max(2, int(num_frames))
    dt_us = round(1_000_000.0 / max(fps, 1.0))
    base_utc_ns = 1_796_280_000_000_000_000  # deterministic UTC epoch (2026-12)

    positions: list[tuple[float, float, float]] = []
    quats: list[tuple[float, float, float, float]] = []
    timestamps_us: list[int] = []

    for i in range(num_frames):
        theta = (2.0 * math.pi * i) / max(num_frames, 1) * 0.5  # 180-deg tabletop arc
        x = radius_m * math.cos(theta)
        y = radius_m * math.sin(theta)
        z = 1.55 + 0.04 * math.sin(2.0 * theta)
        yaw = theta + math.pi
        pitch = -0.18 + 0.05 * math.cos(theta)
        positions.append((round(x, 6), round(y, 6), round(z, 6)))
        quats.append(euler_zyx_to_quaternion_xyzw(yaw, pitch, 0.0))
        timestamps_us.append((i + 1) * dt_us)

    lin_vels, ang_vels = _estimate_velocities(positions, quats, timestamps_us)

    frames = [
        DisplayFrameSample(
            tracking_timestamp_us=timestamps_us[i],
            utc_timestamp_ns=base_utc_ns + timestamps_us[i] * 1000,
            file_path=f"images/frame_{i + 1:04d}.png",
            position_world=positions[i],
            quaternion_xyzw=quats[i],
            linear_velocity_device=lin_vels[i],
            angular_velocity_device=ang_vels[i],
            quality_score=round(0.84 + 0.08 * math.sin(i * 0.5), 4),
            sharpness_var=round(240.0 + 30.0 * math.cos(i * 0.7), 2),
            mean_luma=134.0,
            sector_id=12 + (i % 12),
        )
        for i in range(num_frames)
    ]

    # 60Hz glasses.motion IMU samples across session span
    total_us = timestamps_us[-1]
    imu_step_us = 16_667  # ~60Hz
    glasses_imu: list[ImuSample] = []
    t_us = imu_step_us
    while t_us <= total_us:
        phase = t_us / 1e6
        glasses_imu.append(
            ImuSample(
                tracking_timestamp_us=t_us,
                utc_timestamp_ns=base_utc_ns + t_us * 1000,
                accel_mps2=(0.12 * math.sin(phase), -0.08 * math.cos(phase), 9.80665),
                gyro_rads=(0.02, -0.01, 0.25),
                mag_ut=(22.4, -5.1, 41.8),
                orientation_xyzw=euler_zyx_to_quaternion_xyzw(0.25 * phase, -0.15, 0.0),
            )
        )
        t_us += imu_step_us

    # Neural Band wrist motion + discrete sEMG gestures aligned on timestamps
    gestures = [
        ("index", "pinch", "start_recording"),
        ("thumb", "swipe_right", "mark_keyframe"),
        ("index", "pinch", "confirm_checkpoint"),
        ("thumb", "swipe_left", "review_session"),
    ]
    band_samples: list[BandSample] = []
    for i, frame in enumerate(frames):
        finger, gesture, derived = gestures[i % len(gestures)] if i % 3 == 0 else (None, None, None)
        phase = i / max(1, num_frames - 1)
        band_samples.append(
            BandSample(
                tracking_timestamp_us=frame.tracking_timestamp_us,
                utc_timestamp_ns=frame.utc_timestamp_ns,
                handedness="right",
                wrist_position_device=(round(0.18 + 0.03 * math.sin(phase * 3.0), 5), -0.22, 0.34),
                palm_position_device=(round(0.17 + 0.03 * math.sin(phase * 3.0), 5), -0.17, 0.41),
                palm_normal_device=(-0.707107, 0.0, 0.707107),
                wrist_normal_device=(0.0, 1.0, 0.0),
                confidence=0.68 if gesture else 0.58,
                accel_mps2=(0.25, -0.15, 9.75),
                gyro_rads=(0.08, -0.04, 0.12),
                orientation_xyzw=euler_zyx_to_quaternion_xyzw(0.3 * phase, 0.1, -0.05),
                finger=finger,
                gesture=gesture,
                derived=derived,
            )
        )

    # Sparse tabletop proxy points around origin
    points_3d = [
        Point3DSample(
            uid=k + 1,
            position_world=(
                round(0.25 * math.cos(2.0 * math.pi * k / 24.0), 5),
                round(0.25 * math.sin(2.0 * math.pi * k / 24.0), 5),
                round(0.85 + 0.05 * (k % 3), 5),
            ),
            inv_dist_std=0.018,
            dist_std=0.045,
        )
        for k in range(24)
    ]

    return DisplaySessionInput(
        session_id=session_id,
        source_type="synthetic_demo",
        quality_tier="tier3_display_vdk_prior",
        pose_source="synthetic_greatwhite_tabletop_arc",
        neural_band_paired=True,
        frames=frames,
        glasses_imu=glasses_imu,
        band_samples=band_samples,
        points_3d=points_3d,
    )


# --- Exporter ---


def _build_online_calibration_record(
    session: DisplaySessionInput,
    tracking_timestamp_us: int,
    utc_timestamp_ns: int,
) -> dict[str, Any]:
    """Build one JSON object matching `OnlineCalibrationsReader.cpp` & `SensorCalibrationJson.cpp`."""
    cam = session.camera
    # KannalaBrandtK3 or Fisheye624 are parsed by PAT; we include OpenCV distortion & explicit metadata.
    # For PAT SensorCalibrationJson compatibility, UnitQuaternion is [w, [x, y, z]].
    return {
        "tracking_timestamp_us": tracking_timestamp_us,
        "utc_timestamp_ns": utc_timestamp_ns,
        "CameraCalibrations": [
            {
                "Label": cam.label,
                "SerialNumber": cam.serial_number,
                "T_Device_Camera": {
                    "Translation": [0.0, 0.0, 0.0],
                    "UnitQuaternion": [1.0, [0.0, 0.0, 0.0]],
                },
                "TimeOffsetSec_Device_Camera": cam.time_offset_sec_device_camera,
                "Projection": {
                    "Name": "KannalaBrandtK3",
                    "Params": [cam.fx, cam.cx, cam.cy, cam.k1, cam.k2, 0.0, 0.0],
                    "MnesisOpenCVParams": {
                        "fx": cam.fx,
                        "fy": cam.fy,
                        "cx": cam.cx,
                        "cy": cam.cy,
                        "k1": cam.k1,
                        "k2": cam.k2,
                        "p1": cam.p1,
                        "p2": cam.p2,
                    },
                },
                "ConfigData": {
                    "ImageWidth": cam.width,
                    "ImageHeight": cam.height,
                    "MaxSolidAngle": 1.45,
                    "ValidRadius": float(max(cam.width, cam.height)),
                },
            }
        ],
        "ImuCalibrations": [
            {
                "Label": "imu-glasses",
                "T_Device_Imu": {
                    "Translation": [0.015, 0.0, -0.008],
                    "UnitQuaternion": [1.0, [0.0, 0.0, 0.0]],
                },
                "Accelerometer": {
                    "Model": {"RectificationMatrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
                    "Bias": {"Offset": [0.0, 0.0, 0.0]},
                    "TimeOffsetSec_Device_Accel": 0.0,
                },
                "Gyroscope": {
                    "Model": {"RectificationMatrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
                    "Bias": {"Offset": [0.0, 0.0, 0.0]},
                    "TimeOffsetSec_Device_Gyro": 0.0,
                },
            }
        ],
        "ImageSizes": [[cam.width, cam.height]],
        "ReadoutTimesSec": [[0, cam.readout_time_sec]],
        "MnesisProvenance": {
            "device_model": session.device_model,
            "calibration_source": cam.calibration_source,
            "slam_cv_cameras_present": 0,
            "note": "Single RGB nominal/COLMAP calibration; NOT Aria 4-CV online-optimized calibration.",
        },
    }


def export_aria_mps_bundle(
    session: DisplaySessionInput,
    output_dir: str | Path,
) -> ExportReport:
    """Export a Meta Ray-Ban Display session to an Aria MPS-compatible directory tree."""
    if not session.frames:
        raise ValueError("Cannot export Aria MPS bundle with 0 frames.")

    frames = sorted(session.frames, key=lambda f: f.tracking_timestamp_us)
    # Guarantee strictly monotonic tracking_timestamp_us
    normalized_frames: list[DisplayFrameSample] = []
    last_ts = -1
    for f in frames:
        ts = f.tracking_timestamp_us if f.tracking_timestamp_us > last_ts else last_ts + 1
        last_ts = ts
        normalized_frames.append(
            DisplayFrameSample(
                tracking_timestamp_us=ts,
                utc_timestamp_ns=f.utc_timestamp_ns,
                file_path=f.file_path,
                position_world=f.position_world,
                quaternion_xyzw=normalize_quaternion(f.quaternion_xyzw),
                linear_velocity_device=f.linear_velocity_device,
                angular_velocity_device=f.angular_velocity_device,
                quality_score=f.quality_score,
                sharpness_var=f.sharpness_var,
                mean_luma=f.mean_luma,
                sector_id=f.sector_id,
            )
        )

    out = Path(output_dir)
    slam_dir = out / "mps" / "slam"
    hand_dir = out / "mps" / "hand_tracking"
    band_dir = out / "mps" / "neural_band"
    for d in (slam_dir, hand_dir, band_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. mps/slam/closed_loop_trajectory.csv
    closed_loop_path = slam_dir / "closed_loop_trajectory.csv"
    with closed_loop_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CLOSED_LOOP_TRAJECTORY_COLUMNS)
        for f in normalized_frames:
            writer.writerow(
                [
                    session.graph_uid,
                    f.tracking_timestamp_us,
                    f.utc_timestamp_ns,
                    f"{f.position_world[0]:.6f}",
                    f"{f.position_world[1]:.6f}",
                    f"{f.position_world[2]:.6f}",
                    f"{f.quaternion_xyzw[0]:.6f}",
                    f"{f.quaternion_xyzw[1]:.6f}",
                    f"{f.quaternion_xyzw[2]:.6f}",
                    f"{f.quaternion_xyzw[3]:.6f}",
                    f"{f.linear_velocity_device[0]:.6f}",
                    f"{f.linear_velocity_device[1]:.6f}",
                    f"{f.linear_velocity_device[2]:.6f}",
                    f"{f.angular_velocity_device[0]:.6f}",
                    f"{f.angular_velocity_device[1]:.6f}",
                    f"{f.angular_velocity_device[2]:.6f}",
                    f"{GRAVITY_WORLD_Z_UP[0]:.5f}",
                    f"{GRAVITY_WORLD_Z_UP[1]:.5f}",
                    f"{GRAVITY_WORLD_Z_UP[2]:.5f}",
                    f"{f.quality_score:.4f}",
                ]
            )

    # 2. mps/slam/open_loop_trajectory.csv
    open_loop_path = slam_dir / "open_loop_trajectory.csv"
    with open_loop_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(OPEN_LOOP_TRAJECTORY_COLUMNS)
        origin = np.asarray(normalized_frames[0].position_world, dtype=np.float64)
        for f in normalized_frames:
            rel = np.asarray(f.position_world, dtype=np.float64) - origin
            writer.writerow(
                [
                    f.tracking_timestamp_us,
                    f.utc_timestamp_ns,
                    session.session_id,
                    f"{rel[0]:.6f}",
                    f"{rel[1]:.6f}",
                    f"{rel[2]:.6f}",
                    f"{f.quaternion_xyzw[0]:.6f}",
                    f"{f.quaternion_xyzw[1]:.6f}",
                    f"{f.quaternion_xyzw[2]:.6f}",
                    f"{f.quaternion_xyzw[3]:.6f}",
                    f"{f.linear_velocity_device[0]:.6f}",
                    f"{f.linear_velocity_device[1]:.6f}",
                    f"{f.linear_velocity_device[2]:.6f}",
                    f"{f.angular_velocity_device[0]:.6f}",
                    f"{f.angular_velocity_device[1]:.6f}",
                    f"{f.angular_velocity_device[2]:.6f}",
                    f"{GRAVITY_WORLD_Z_UP[0]:.5f}",
                    f"{GRAVITY_WORLD_Z_UP[1]:.5f}",
                    f"{GRAVITY_WORLD_Z_UP[2]:.5f}",
                    f"{f.quality_score:.4f}",
                ]
            )

    # 3. mps/slam/online_calibration.jsonl (1Hz or per-keyframe updates)
    online_calib_path = slam_dir / "online_calibration.jsonl"
    calib_indices = sorted({0, len(normalized_frames) // 2, len(normalized_frames) - 1})
    with online_calib_path.open("w", encoding="utf-8") as fh:
        for idx in calib_indices:
            f = normalized_frames[idx]
            rec = _build_online_calibration_record(session, f.tracking_timestamp_us, f.utc_timestamp_ns)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 4. mps/slam/semidense_points.csv.gz
    points_path = slam_dir / "semidense_points.csv.gz"
    with gzip.open(points_path, "wt", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(SEMIDENSE_POINTS_COLUMNS)
        for pt in session.points_3d:
            writer.writerow(
                [
                    pt.uid,
                    session.graph_uid,
                    f"{pt.position_world[0]:.6f}",
                    f"{pt.position_world[1]:.6f}",
                    f"{pt.position_world[2]:.6f}",
                    f"{pt.inv_dist_std:.6f}",
                    f"{pt.dist_std:.6f}",
                ]
            )

    # 5. mps/slam/summary.json
    duration_sec = round(
        max(0.0, (normalized_frames[-1].tracking_timestamp_us - normalized_frames[0].tracking_timestamp_us) / 1e6),
        4,
    )
    mean_quality = round(
        sum(f.quality_score for f in normalized_frames) / len(normalized_frames),
        4,
    )
    slam_summary_path = slam_dir / "summary.json"
    slam_summary = {
        "status": "SUCCESS_COMPATIBILITY_EXPORT",
        "graph_uid": session.graph_uid,
        "session_id": session.session_id,
        "pose_count": len(normalized_frames),
        "semidense_point_count": len(session.points_3d),
        "duration_sec": duration_sec,
        "mean_quality_score": mean_quality,
        "quality_tier": session.quality_tier,
        "pose_source": session.pose_source,
        "aria_tools_reference_version": ARIA_TOOLS_REFERENCE_VERSION,
    }
    slam_summary_path.write_text(json.dumps(slam_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. mps/hand_tracking/wrist_and_palm_poses.csv (+ optional hand_tracking_results.csv)
    wrist_path = hand_dir / "wrist_and_palm_poses.csv"
    hand_results_path = hand_dir / "hand_tracking_results.csv"
    band_sorted = sorted(session.band_samples, key=lambda b: b.tracking_timestamp_us)
    hands_sorted = sorted(session.hand_poses, key=lambda h: h.tracking_timestamp_us)
    has_21_landmarks = any(
        (h.left is not None and h.left.landmarks_21_device is not None)
        or (h.right is not None and h.right.landmarks_21_device is not None)
        for h in hands_sorted
    )

    with wrist_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(WRIST_AND_PALM_POSES_COLUMNS)
        if hands_sorted:
            for h in hands_sorted:
                left = h.left or HandSideSample()
                right = h.right or HandSideSample()
                writer.writerow(
                    [
                        h.tracking_timestamp_us,
                        f"{left.confidence:.4f}",
                        f"{left.wrist_position_device[0]:.6f}",
                        f"{left.wrist_position_device[1]:.6f}",
                        f"{left.wrist_position_device[2]:.6f}",
                        f"{left.palm_position_device[0]:.6f}",
                        f"{left.palm_position_device[1]:.6f}",
                        f"{left.palm_position_device[2]:.6f}",
                        f"{right.confidence:.4f}",
                        f"{right.wrist_position_device[0]:.6f}",
                        f"{right.wrist_position_device[1]:.6f}",
                        f"{right.wrist_position_device[2]:.6f}",
                        f"{right.palm_position_device[0]:.6f}",
                        f"{right.palm_position_device[1]:.6f}",
                        f"{right.palm_position_device[2]:.6f}",
                        f"{left.palm_normal_device[0]:.6f}",
                        f"{left.palm_normal_device[1]:.6f}",
                        f"{left.palm_normal_device[2]:.6f}",
                        f"{left.wrist_normal_device[0]:.6f}",
                        f"{left.wrist_normal_device[1]:.6f}",
                        f"{left.wrist_normal_device[2]:.6f}",
                        f"{right.palm_normal_device[0]:.6f}",
                        f"{right.palm_normal_device[1]:.6f}",
                        f"{right.palm_normal_device[2]:.6f}",
                        f"{right.wrist_normal_device[0]:.6f}",
                        f"{right.wrist_normal_device[1]:.6f}",
                        f"{right.wrist_normal_device[2]:.6f}",
                    ]
                )
        else:
            for b in band_sorted:
                is_left = b.handedness.lower() == "left"
                l_conf = b.confidence if is_left else -1.0
                r_conf = b.confidence if not is_left else -1.0
                lw = b.wrist_position_device if is_left else (0.0, 0.0, 0.0)
                lp = b.palm_position_device if is_left else (0.0, 0.0, 0.0)
                rw = b.wrist_position_device if not is_left else (0.0, 0.0, 0.0)
                rp = b.palm_position_device if not is_left else (0.0, 0.0, 0.0)
                lpn = b.palm_normal_device if is_left else (0.0, 0.0, 0.0)
                lwn = b.wrist_normal_device if is_left else (0.0, 0.0, 0.0)
                rpn = b.palm_normal_device if not is_left else (0.0, 0.0, 0.0)
                rwn = b.wrist_normal_device if not is_left else (0.0, 0.0, 0.0)
                writer.writerow(
                    [
                        b.tracking_timestamp_us,
                        f"{l_conf:.4f}",
                        f"{lw[0]:.6f}",
                        f"{lw[1]:.6f}",
                        f"{lw[2]:.6f}",
                        f"{lp[0]:.6f}",
                        f"{lp[1]:.6f}",
                        f"{lp[2]:.6f}",
                        f"{r_conf:.4f}",
                        f"{rw[0]:.6f}",
                        f"{rw[1]:.6f}",
                        f"{rw[2]:.6f}",
                        f"{rp[0]:.6f}",
                        f"{rp[1]:.6f}",
                        f"{rp[2]:.6f}",
                        f"{lpn[0]:.6f}",
                        f"{lpn[1]:.6f}",
                        f"{lpn[2]:.6f}",
                        f"{lwn[0]:.6f}",
                        f"{lwn[1]:.6f}",
                        f"{lwn[2]:.6f}",
                        f"{rpn[0]:.6f}",
                        f"{rpn[1]:.6f}",
                        f"{rpn[2]:.6f}",
                        f"{rwn[0]:.6f}",
                        f"{rwn[1]:.6f}",
                        f"{rwn[2]:.6f}",
                    ]
                )

    if has_21_landmarks:
        zero_21 = tuple((0.0, 0.0, 0.0) for _ in range(21))
        with hand_results_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(HAND_TRACKING_RESULTS_COLUMNS)
            for h in hands_sorted:
                left = h.left or HandSideSample()
                right = h.right or HandSideSample()
                l_lms = left.landmarks_21_device or zero_21
                r_lms = right.landmarks_21_device or zero_21
                lq = normalize_quaternion(left.wrist_quaternion_xyzw)
                rq = normalize_quaternion(right.wrist_quaternion_xyzw)
                row: list[Any] = [h.tracking_timestamp_us, f"{left.confidence:.4f}"]
                for pt in l_lms:
                    row.extend([f"{pt[0]:.6f}", f"{pt[1]:.6f}", f"{pt[2]:.6f}"])
                row.append(f"{right.confidence:.4f}")
                for pt in r_lms:
                    row.extend([f"{pt[0]:.6f}", f"{pt[1]:.6f}", f"{pt[2]:.6f}"])
                row.extend(
                    [
                        f"{left.wrist_position_device[0]:.6f}",
                        f"{left.wrist_position_device[1]:.6f}",
                        f"{left.wrist_position_device[2]:.6f}",
                        f"{lq[0]:.6f}",
                        f"{lq[1]:.6f}",
                        f"{lq[2]:.6f}",
                        f"{lq[3]:.6f}",
                        f"{right.wrist_position_device[0]:.6f}",
                        f"{right.wrist_position_device[1]:.6f}",
                        f"{right.wrist_position_device[2]:.6f}",
                        f"{rq[0]:.6f}",
                        f"{rq[1]:.6f}",
                        f"{rq[2]:.6f}",
                        f"{rq[3]:.6f}",
                        f"{left.palm_normal_device[0]:.6f}",
                        f"{left.palm_normal_device[1]:.6f}",
                        f"{left.palm_normal_device[2]:.6f}",
                        f"{left.wrist_normal_device[0]:.6f}",
                        f"{left.wrist_normal_device[1]:.6f}",
                        f"{left.wrist_normal_device[2]:.6f}",
                        f"{right.palm_normal_device[0]:.6f}",
                        f"{right.palm_normal_device[1]:.6f}",
                        f"{right.palm_normal_device[2]:.6f}",
                        f"{right.wrist_normal_device[0]:.6f}",
                        f"{right.wrist_normal_device[1]:.6f}",
                        f"{right.wrist_normal_device[2]:.6f}",
                    ]
                )
                writer.writerow(row)

    hand_record_count = len(hands_sorted) if hands_sorted else len(band_sorted)
    hand_summary_path = hand_dir / "summary.json"
    hand_summary = {
        "status": (
            "LOCAL_MPS_HAND_TRACKING_EXPORT"
            if hands_sorted
            else ("PROXY_NEURAL_BAND_EXPORT" if band_sorted else "NO_HAND_DATA")
        ),
        "record_count": hand_record_count,
        "schema_version": "v4_155_columns_and_v2_27_columns" if has_21_landmarks else "v2_27_columns_with_normals",
        "source": "local_mps_hand_tracking_with_band_fusion" if hands_sorted else "meta_neural_band_vdk_proxy",
        "full_21_keypoints_present": has_21_landmarks,
        "recommended_upgrade": (
            "Calibrated against Aria Gen 2 bilateral CV hand tracking for evaluation."
            if has_21_landmarks
            else "Run Mnesis Local MPS hand tracking (MediaPipe/WiLoR + depth anchoring)."
        ),
    }
    hand_summary_path.write_text(json.dumps(hand_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 7. mps/neural_band/band_events.jsonl (aligned toward Aria Gen2 emg 241-1)
    band_events_path = band_dir / "band_events.jsonl"
    with band_events_path.open("w", encoding="utf-8") as fh:
        for b in band_sorted:
            fh.write(
                json.dumps(
                    {
                        "tracking_timestamp_us": b.tracking_timestamp_us,
                        "utc_timestamp_ns": b.utc_timestamp_ns,
                        "aria_gen2_aligned_stream": "emg (241-1)",
                        "handedness": b.handedness,
                        "accelerometer": list(b.accel_mps2),
                        "gyroscope": list(b.gyro_rads),
                        "orientation_xyzw": list(b.orientation_xyzw),
                        "finger": b.finger,
                        "gesture": b.gesture,
                        "derived": b.derived,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # 8. Field diff report vs Aria Gen 2
    field_diff = build_aria_gen2_field_diff(session)
    field_diff_path = out / "aria_gen2_field_diff.json"
    field_diff_path.write_text(json.dumps(field_diff, indent=2, ensure_ascii=False), encoding="utf-8")

    # 9. Rerun & downstream embodied ingestion manifest
    rerun_manifest_path = out / "rerun_ingest_manifest.json"
    rerun_manifest = {
        "schema": "mnesis.rerun.aria_compatible.v1",
        "session_id": session.session_id,
        "recording_entity_root": f"mnesis/{session.session_id}",
        "timelines": {
            "primary": "tracking_timestamp_us",
            "wall_clock": "utc_timestamp_ns",
        },
        "streams": {
            "closed_loop_trajectory": "mps/slam/closed_loop_trajectory.csv",
            "open_loop_trajectory": "mps/slam/open_loop_trajectory.csv",
            "online_calibration": "mps/slam/online_calibration.jsonl",
            "semidense_points": "mps/slam/semidense_points.csv.gz",
            "wrist_and_palm_poses": "mps/hand_tracking/wrist_and_palm_poses.csv",
            "neural_band_events": "mps/neural_band/band_events.jsonl",
        },
        "frame_index": [
            {
                "tracking_timestamp_us": f.tracking_timestamp_us,
                "file_path": f.file_path,
                "quality_score": f.quality_score,
            }
            for f in normalized_frames
        ],
        "downstream_targets": [
            "rerun_3d_viewer",
            "mnesis_daedalus_lerobot",
            "depthcrafter_spatialforge_4dgs",
            "mnesis_ambrosia_themis",
        ],
    }
    rerun_manifest_path.write_text(json.dumps(rerun_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # 10. Unified Mnesis ego_manifest.json
    ego_manifest_path = out / "ego_manifest.json"
    ego_manifest = {
        "schema_version": "mnesis.ego_manifest.v1",
        "aria_mps_compat_version": ARIA_TOOLS_REFERENCE_VERSION,
        "session_id": session.session_id,
        "graph_uid": session.graph_uid,
        "device_model": session.device_model,
        "source_type": session.source_type,
        "source_path": session.source_path,
        "quality_tier": session.quality_tier,
        "canonical_quality_tier": canonical_quality_tier(session.quality_tier),
        "pose_source": session.pose_source,
        "coordinate_frame": {
            "world": "right_handed_z_up_gravity_aligned",
            "gravity_world_mps2": list(GRAVITY_WORLD_Z_UP),
            "quaternion_order": "xyzw",
        },
        "sensor_availability": {
            "rgb_camera": f"{session.camera.width}x{session.camera.height}",
            "slam_cv_cameras": 0,
            "eye_gaze": "hardware_absent",
            "glasses_imu_samples": len(session.glasses_imu),
            "neural_band_paired": session.neural_band_paired,
            "neural_band_events": len(band_sorted),
            "hud_display": "600x600_right_eye_additive_waveguide",
        },
        "statistics": {
            "frame_count": len(normalized_frames),
            "point_count": len(session.points_3d),
            "duration_sec": duration_sec,
            "mean_quality_score": mean_quality,
        },
        "files": {
            "closed_loop_trajectory": "mps/slam/closed_loop_trajectory.csv",
            "open_loop_trajectory": "mps/slam/open_loop_trajectory.csv",
            "online_calibration": "mps/slam/online_calibration.jsonl",
            "semidense_points": "mps/slam/semidense_points.csv.gz",
            "slam_summary": "mps/slam/summary.json",
            "wrist_and_palm_poses": "mps/hand_tracking/wrist_and_palm_poses.csv",
            "hand_summary": "mps/hand_tracking/summary.json",
            "neural_band_events": "mps/neural_band/band_events.jsonl",
            "aria_gen2_field_diff": "aria_gen2_field_diff.json",
            "rerun_ingest_manifest": "rerun_ingest_manifest.json",
        },
        "field_gaps_vs_aria_gen2": [c["artifact"] for c in field_diff["field_comparisons"]],
    }
    ego_manifest_path.write_text(json.dumps(ego_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    files_abs = {
        "ego_manifest": str(ego_manifest_path),
        "aria_gen2_field_diff": str(field_diff_path),
        "rerun_ingest_manifest": str(rerun_manifest_path),
        "closed_loop_trajectory": str(closed_loop_path),
        "open_loop_trajectory": str(open_loop_path),
        "online_calibration": str(online_calib_path),
        "semidense_points": str(points_path),
        "wrist_and_palm_poses": str(wrist_path),
        "neural_band_events": str(band_events_path),
    }
    if has_21_landmarks:
        files_abs["hand_tracking_results"] = str(hand_results_path)
    return ExportReport(
        session_id=session.session_id,
        graph_uid=session.graph_uid,
        source_type=session.source_type,
        quality_tier=session.quality_tier,
        output_dir=str(out),
        frame_count=len(normalized_frames),
        imu_count=len(session.glasses_imu),
        band_event_count=len(band_sorted),
        point_count=len(session.points_3d),
        duration_sec=duration_sec,
        files=files_abs,
        aria_gen2_gap_count=len(field_diff["field_comparisons"]),
    )


# --- Schema Validator ---


def validate_aria_mps_bundle(output_dir: str | Path) -> ValidationReport:
    """Validate an exported directory against Project Aria MPS v2.4.1 schema invariants."""
    root = Path(output_dir)
    errors: list[str] = []
    warnings: list[str] = []
    checks = 0

    def _check_csv(rel_path: str, expected_cols: tuple[str, ...], *, gzipped: bool = False) -> list[dict[str, str]]:
        nonlocal checks
        fp = root / rel_path
        if not fp.exists():
            errors.append(f"Missing required file: {rel_path}")
            return []
        opener = gzip.open if gzipped else open
        with opener(fp, "rt", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            actual = tuple(reader.fieldnames or ())
            if actual != expected_cols:
                errors.append(f"{rel_path}: header mismatch (got {len(actual)} cols, expected {len(expected_cols)})")
                return []
            rows = list(reader)
        checks += 1
        return rows

    cl_rows = _check_csv("mps/slam/closed_loop_trajectory.csv", CLOSED_LOOP_TRAJECTORY_COLUMNS)
    ol_rows = _check_csv("mps/slam/open_loop_trajectory.csv", OPEN_LOOP_TRAJECTORY_COLUMNS)
    _check_csv("mps/hand_tracking/wrist_and_palm_poses.csv", WRIST_AND_PALM_POSES_COLUMNS)
    if (root / "mps" / "hand_tracking" / "hand_tracking_results.csv").exists():
        _check_csv("mps/hand_tracking/hand_tracking_results.csv", HAND_TRACKING_RESULTS_COLUMNS)
    _check_csv("mps/slam/semidense_points.csv.gz", SEMIDENSE_POINTS_COLUMNS, gzipped=True)

    # Check monotonic timestamps & unit quaternions on closed_loop_trajectory
    if cl_rows:
        prev_ts = -1
        for idx, row in enumerate(cl_rows):
            ts = int(row["tracking_timestamp_us"])
            if ts <= prev_ts:
                errors.append(f"closed_loop_trajectory row {idx}: non-monotonic timestamp {ts} <= {prev_ts}")
                break
            prev_ts = ts
            q = np.array(
                [
                    float(row["qx_world_device"]),
                    float(row["qy_world_device"]),
                    float(row["qz_world_device"]),
                    float(row["qw_world_device"]),
                ]
            )
            if abs(float(np.linalg.norm(q)) - 1.0) > 1e-3:
                errors.append(f"closed_loop_trajectory row {idx}: non-unit quaternion norm={np.linalg.norm(q):.4f}")
                break
        checks += 1
    else:
        errors.append("closed_loop_trajectory.csv contains 0 rows")

    if len(cl_rows) != len(ol_rows):
        errors.append(f"Row count mismatch: closed_loop={len(cl_rows)} vs open_loop={len(ol_rows)}")
    else:
        checks += 1

    # Validate online_calibration.jsonl
    calib_path = root / "mps" / "slam" / "online_calibration.jsonl"
    if not calib_path.exists():
        errors.append("Missing mps/slam/online_calibration.jsonl")
    else:
        lines = [ln for ln in calib_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            errors.append("online_calibration.jsonl is empty")
        for idx, ln in enumerate(lines):
            rec = json.loads(ln)
            for req in ("tracking_timestamp_us", "utc_timestamp_ns", "CameraCalibrations", "ImuCalibrations"):
                if req not in rec:
                    errors.append(f"online_calibration.jsonl line {idx}: missing key {req}")
        checks += 1

    # Validate manifests
    for rel in ("ego_manifest.json", "aria_gen2_field_diff.json", "rerun_ingest_manifest.json"):
        fp = root / rel
        if not fp.exists():
            errors.append(f"Missing manifest: {rel}")
        else:
            json.loads(fp.read_text(encoding="utf-8"))
            checks += 1

    if not (root / "mps" / "eye_gaze").exists():
        warnings.append("mps/eye_gaze absent as expected for Meta Ray-Ban Display (no IR eye-tracking hardware)")

    return ValidationReport(ok=not errors, checks_passed=checks, errors=errors, warnings=warnings)
