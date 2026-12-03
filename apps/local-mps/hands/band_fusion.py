"""Meta Neural Band (`band.gestures` + `band.motion`) fusion with visual hand tracking.

Two primary capabilities:
1. **Gesture-to-Frame Timestamp Alignment**:
   Aligns discrete sEMG ``band.gestures`` events (especially pinch / double-pinch)
   to camera frame timestamps (with optional clock-offset compensation) and reports
   mean / p95 / max alignment error against the ``< 30 ms`` target.
2. **Out-of-FOV Wrist Orientation Fallback**:
   When a hand leaves the monocular camera field of view, estimates the wrist
   orientation from ``band.motion`` SLERP-interpolated quaternions — calibrated
   against visual wrist orientations during overlapping visible frames (in world
   frame when ``T_world_cam`` is available, otherwise in camera frame) — and tags
   explicit source confidence & provenance (``pose_source="neural_band_imu"``).
"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .base import (
    HandFrameResult,
    HandObservation,
    HandSequenceResult,
    WristPalmPose,
    apply_world_transform_to_observation,
    average_quaternions_xyzw,
    make_canonical_hand_template,
    normalize_quaternion_xyzw,
    quaternion_xyzw_to_rotation_matrix,
    rotation_matrix_to_quaternion_xyzw,
    slerp_quaternion_xyzw,
)

TARGET_GESTURE_ALIGNMENT_MS = 30.0
# Default resting wrist position in camera frame (+X right, +Y down, +Z forward)
DEFAULT_RESTING_WRIST_CAM: dict[str, tuple[float, float, float]] = {
    "right": (0.22, 0.34, 0.36),
    "left": (-0.22, 0.34, 0.36),
}


@dataclass(frozen=True)
class BandGestureEvent:
    """Normalized `band.gestures` discrete sEMG event."""

    timestamp_us: int
    gesture: str
    handedness: str = "right"
    finger: str | None = None
    derived: str | None = None
    confidence: float = 0.90
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_pinch(self) -> bool:
        g = self.gesture.lower()
        return "pinch" in g or "tap" in g


@dataclass(frozen=True)
class BandMotionSample:
    """Normalized `band.motion` wrist IMU sample."""

    timestamp_us: int
    orientation_xyzw: tuple[float, float, float, float]
    handedness: str = "right"
    accel_mps2: tuple[float, float, float] = (0.0, 0.0, 9.80665)
    gyro_rads: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class GestureFrameMatch:
    """Alignment result between a single `band.gestures` event and a video frame."""

    event_index: int
    event_timestamp_us: int
    aligned_timestamp_us: int
    frame_index: int
    frame_timestamp_us: int
    signed_error_ms: float
    abs_error_ms: float
    handedness: str
    gesture: str
    finger: str | None
    derived: str | None
    within_target_30ms: bool


@dataclass
class GestureAlignmentReport:
    """Aggregate statistics for `band.gestures` -> video frame timestamp alignment."""

    total_events: int
    pinch_events: int
    matched_count: int
    unmatched_count: int
    clock_offset_us: int
    max_match_window_ms: float
    mean_abs_error_ms: float
    median_abs_error_ms: float
    p95_abs_error_ms: float
    max_abs_error_ms: float
    within_30ms_count: int
    within_30ms_ratio: float
    target_30ms_met: bool
    matches: list[GestureFrameMatch] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_events": self.total_events,
            "pinch_events": self.pinch_events,
            "matched_count": self.matched_count,
            "unmatched_count": self.unmatched_count,
            "clock_offset_us": self.clock_offset_us,
            "max_match_window_ms": self.max_match_window_ms,
            "mean_abs_error_ms": round(self.mean_abs_error_ms, 3),
            "median_abs_error_ms": round(self.median_abs_error_ms, 3),
            "p95_abs_error_ms": round(self.p95_abs_error_ms, 3),
            "max_abs_error_ms": round(self.max_abs_error_ms, 3),
            "within_30ms_count": self.within_30ms_count,
            "within_30ms_ratio": round(self.within_30ms_ratio, 4),
            "target_30ms_met": self.target_30ms_met,
            "matches": [asdict(m) for m in self.matches],
        }


@dataclass
class BandFusionSummary:
    """Summary metrics produced by ``fuse_band_with_hands``."""

    handedness: str
    total_frames: int
    visual_frames_before: int
    band_filled_frames: int
    calibrated_rotation: bool
    calibration_frame_count: int
    calibration_space: str  # "world" | "camera" | "uncalibrated"
    mean_filled_confidence: float
    gesture_alignment: GestureAlignmentReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "handedness": self.handedness,
            "total_frames": self.total_frames,
            "visual_frames_before": self.visual_frames_before,
            "band_filled_frames": self.band_filled_frames,
            "calibrated_rotation": self.calibrated_rotation,
            "calibration_frame_count": self.calibration_frame_count,
            "calibration_space": self.calibration_space,
            "mean_filled_confidence": round(self.mean_filled_confidence, 4),
            "gesture_alignment": self.gesture_alignment.to_dict(),
        }


# --- Flexible Record Loaders (ego-capture / aria-bridge / VDK JSONL) ---


def _extract_timestamp_us(rec: dict[str, Any], default_us: int = 0) -> int:
    for key in ("tracking_timestamp_us", "timestamp_us", "pts_us", "ptsUs", "ts_us", "t_us"):
        if key in rec and rec[key] is not None:
            return int(rec[key])
    if "timestamp_ms" in rec and rec["timestamp_ms"] is not None:
        return round(float(rec["timestamp_ms"]) * 1000.0)
    if "timestamp_s" in rec and rec["timestamp_s"] is not None:
        return round(float(rec["timestamp_s"]) * 1_000_000.0)
    if "t_sec" in rec and rec["t_sec"] is not None:
        return round(float(rec["t_sec"]) * 1_000_000.0)
    return default_us


def parse_band_gestures(
    records: Sequence[BandGestureEvent | dict[str, Any] | Any],
    *,
    default_handedness: str = "right",
) -> list[BandGestureEvent]:
    """Normalize heterogeneous `band.gestures` entries into sorted ``BandGestureEvent`` list."""
    out: list[BandGestureEvent] = []
    for rec in records:
        if isinstance(rec, BandGestureEvent):
            out.append(rec)
            continue
        if isinstance(rec, dict):
            gesture = rec.get("gesture") or rec.get("action") or rec.get("type")
            if not gesture:
                continue
            ts_us = _extract_timestamp_us(rec)
            out.append(
                BandGestureEvent(
                    timestamp_us=ts_us,
                    gesture=str(gesture),
                    handedness=str(rec.get("handedness", default_handedness)).lower(),
                    finger=None if rec.get("finger") is None else str(rec["finger"]),
                    derived=None if rec.get("derived") is None else str(rec["derived"]),
                    confidence=float(rec.get("confidence", 0.90)),
                    raw=dict(rec),
                )
            )
            continue
        # Duck-typed object (e.g. aria-bridge BandSample)
        gesture = getattr(rec, "gesture", None) or getattr(rec, "action", None)
        if not gesture:
            continue
        ts_us = int(getattr(rec, "tracking_timestamp_us", getattr(rec, "timestamp_us", 0)))
        out.append(
            BandGestureEvent(
                timestamp_us=ts_us,
                gesture=str(gesture),
                handedness=str(getattr(rec, "handedness", default_handedness)).lower(),
                finger=getattr(rec, "finger", None),
                derived=getattr(rec, "derived", None),
                confidence=float(getattr(rec, "confidence", 0.90)),
            )
        )
    out.sort(key=lambda e: e.timestamp_us)
    return out


def parse_band_motion(
    records: Sequence[BandMotionSample | dict[str, Any] | Any],
    *,
    default_handedness: str = "right",
) -> list[BandMotionSample]:
    """Normalize heterogeneous `band.motion` entries into sorted ``BandMotionSample`` list."""
    out: list[BandMotionSample] = []
    for rec in records:
        if isinstance(rec, BandMotionSample):
            out.append(rec)
            continue
        if isinstance(rec, dict):
            ts_us = _extract_timestamp_us(rec)
            ori_raw = (
                rec.get("orientation_xyzw")
                or rec.get("orientation")
                or rec.get("quaternion_xyzw")
                or rec.get("quat_xyzw")
                or (0.0, 0.0, 0.0, 1.0)
            )
            if isinstance(ori_raw, dict):
                ori = normalize_quaternion_xyzw(
                    (
                        float(ori_raw.get("x", 0.0)),
                        float(ori_raw.get("y", 0.0)),
                        float(ori_raw.get("z", 0.0)),
                        float(ori_raw.get("w", 1.0)),
                    )
                )
            else:
                ori = normalize_quaternion_xyzw(ori_raw)
            accel = rec.get("accelerometer") or rec.get("accel_mps2") or rec.get("accel") or (0.0, 0.0, 9.80665)
            gyro = rec.get("gyroscope") or rec.get("gyro_rads") or rec.get("gyro") or (0.0, 0.0, 0.0)
            out.append(
                BandMotionSample(
                    timestamp_us=ts_us,
                    orientation_xyzw=ori,
                    handedness=str(rec.get("handedness", default_handedness)).lower(),
                    accel_mps2=(float(accel[0]), float(accel[1]), float(accel[2])),
                    gyro_rads=(float(gyro[0]), float(gyro[1]), float(gyro[2])),
                )
            )
            continue
        ts_us = int(getattr(rec, "tracking_timestamp_us", getattr(rec, "timestamp_us", 0)))
        ori = normalize_quaternion_xyzw(getattr(rec, "orientation_xyzw", (0.0, 0.0, 0.0, 1.0)))
        accel = getattr(rec, "accel_mps2", (0.0, 0.0, 9.80665))
        gyro = getattr(rec, "gyro_rads", (0.0, 0.0, 0.0))
        out.append(
            BandMotionSample(
                timestamp_us=ts_us,
                orientation_xyzw=ori,
                handedness=str(getattr(rec, "handedness", default_handedness)).lower(),
                accel_mps2=(float(accel[0]), float(accel[1]), float(accel[2])),
                gyro_rads=(float(gyro[0]), float(gyro[1]), float(gyro[2])),
            )
        )
    out.sort(key=lambda s: s.timestamp_us)
    return out


def load_band_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file produced by `ego-capture` (`band_motion.jsonl` / `band_gestures.jsonl`)."""
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


# --- Gesture-to-Frame Timestamp Alignment ---


def align_band_gestures_to_frames(
    frame_timestamps_us: Sequence[int],
    gestures: Sequence[BandGestureEvent | dict[str, Any] | Any],
    *,
    clock_offset_us: int = 0,
    max_match_window_ms: float = 50.0,
    default_handedness: str = "right",
) -> GestureAlignmentReport:
    """Align `band.gestures` events to the nearest camera frame timestamp.

    Parameters
    ----------
    frame_timestamps_us:
        Monotonic sequence of video frame timestamps in microseconds.
    gestures:
        Raw or normalized `band.gestures` events.
    clock_offset_us:
        Optional offset added to Band timestamps (`aligned_ts = event_ts + clock_offset_us`).
    max_match_window_ms:
        Maximum absolute delta (ms) to consider an event matched to a frame.
    """
    events = parse_band_gestures(gestures, default_handedness=default_handedness)
    pinch_events = sum(1 for e in events if e.is_pinch)

    if not events or not frame_timestamps_us:
        return GestureAlignmentReport(
            total_events=len(events),
            pinch_events=pinch_events,
            matched_count=0,
            unmatched_count=len(events),
            clock_offset_us=int(clock_offset_us),
            max_match_window_ms=float(max_match_window_ms),
            mean_abs_error_ms=0.0,
            median_abs_error_ms=0.0,
            p95_abs_error_ms=0.0,
            max_abs_error_ms=0.0,
            within_30ms_count=0,
            within_30ms_ratio=1.0 if not events else 0.0,
            target_30ms_met=not events,
            matches=[],
        )

    # Sort frame indices by timestamp for safe binary search
    indexed_ts = sorted((int(t), idx) for idx, t in enumerate(frame_timestamps_us))
    sorted_ts = [t for t, _ in indexed_ts]

    matches: list[GestureFrameMatch] = []
    unmatched = 0
    for ev_idx, ev in enumerate(events):
        aligned_ts = ev.timestamp_us + int(clock_offset_us)
        pos = bisect.bisect_left(sorted_ts, aligned_ts)
        cand_positions: list[int] = []
        if pos < len(sorted_ts):
            cand_positions.append(pos)
        if pos > 0:
            cand_positions.append(pos - 1)
        best_pos = min(cand_positions, key=lambda p: abs(sorted_ts[p] - aligned_ts))
        frame_ts, orig_frame_idx = indexed_ts[best_pos]
        signed_err_ms = (aligned_ts - frame_ts) / 1000.0
        abs_err_ms = abs(signed_err_ms)

        if abs_err_ms <= max_match_window_ms:
            matches.append(
                GestureFrameMatch(
                    event_index=ev_idx,
                    event_timestamp_us=ev.timestamp_us,
                    aligned_timestamp_us=aligned_ts,
                    frame_index=orig_frame_idx,
                    frame_timestamp_us=frame_ts,
                    signed_error_ms=signed_err_ms,
                    abs_error_ms=abs_err_ms,
                    handedness=ev.handedness,
                    gesture=ev.gesture,
                    finger=ev.finger,
                    derived=ev.derived,
                    within_target_30ms=abs_err_ms < TARGET_GESTURE_ALIGNMENT_MS,
                )
            )
        else:
            unmatched += 1

    if matches:
        errs = np.array([m.abs_error_ms for m in matches], dtype=np.float64)
        mean_err = float(np.mean(errs))
        med_err = float(np.median(errs))
        p95_err = float(np.percentile(errs, 95))
        max_err = float(np.max(errs))
        within_30 = sum(1 for m in matches if m.within_target_30ms)
        within_ratio = within_30 / len(matches)
        target_met = max_err < TARGET_GESTURE_ALIGNMENT_MS and unmatched == 0
    else:
        mean_err = med_err = p95_err = max_err = 0.0
        within_30 = 0
        within_ratio = 0.0
        target_met = False

    return GestureAlignmentReport(
        total_events=len(events),
        pinch_events=pinch_events,
        matched_count=len(matches),
        unmatched_count=unmatched,
        clock_offset_us=int(clock_offset_us),
        max_match_window_ms=float(max_match_window_ms),
        mean_abs_error_ms=mean_err,
        median_abs_error_ms=med_err,
        p95_abs_error_ms=p95_err,
        max_abs_error_ms=max_err,
        within_30ms_count=within_30,
        within_30ms_ratio=within_ratio,
        target_30ms_met=target_met,
        matches=matches,
    )


# --- Band Motion SLERP & Out-of-FOV Wrist Orientation Fusion ---


def interpolate_band_orientation_xyzw(
    motion_samples: Sequence[BandMotionSample],
    target_timestamp_us: int,
    *,
    max_gap_ms: float = 200.0,
) -> tuple[tuple[float, float, float, float] | None, float | None]:
    """SLERP-interpolate `band.motion` quaternion at `target_timestamp_us`.

    Returns ``(quat_xyzw, nearest_delta_ms)`` or ``(None, None)`` if the nearest
    sample exceeds ``max_gap_ms``.
    """
    if not motion_samples:
        return None, None
    timestamps = [s.timestamp_us for s in motion_samples]
    pos = bisect.bisect_left(timestamps, target_timestamp_us)

    if pos == 0:
        dt_ms = abs(timestamps[0] - target_timestamp_us) / 1000.0
        if dt_ms <= max_gap_ms:
            return motion_samples[0].orientation_xyzw, dt_ms
        return None, None
    if pos >= len(timestamps):
        dt_ms = abs(target_timestamp_us - timestamps[-1]) / 1000.0
        if dt_ms <= max_gap_ms:
            return motion_samples[-1].orientation_xyzw, dt_ms
        return None, None

    s0 = motion_samples[pos - 1]
    s1 = motion_samples[pos]
    dt0_ms = abs(target_timestamp_us - s0.timestamp_us) / 1000.0
    dt1_ms = abs(s1.timestamp_us - target_timestamp_us) / 1000.0
    nearest_ms = min(dt0_ms, dt1_ms)
    span_us = s1.timestamp_us - s0.timestamp_us

    if span_us <= 0:
        return (s0.orientation_xyzw, nearest_ms) if nearest_ms <= max_gap_ms else (None, None)
    if (span_us / 1000.0) <= max_gap_ms:
        alpha = (target_timestamp_us - s0.timestamp_us) / span_us
        return slerp_quaternion_xyzw(s0.orientation_xyzw, s1.orientation_xyzw, alpha), nearest_ms
    if nearest_ms <= max_gap_ms:
        best = s0 if dt0_ms <= dt1_ms else s1
        return best.orientation_xyzw, nearest_ms
    return None, None


def _estimate_band_rotation_offset(
    frames: Sequence[HandFrameResult],
    motion_samples: Sequence[BandMotionSample],
    *,
    handedness: str,
    clock_offset_us: int,
    max_gap_ms: float,
) -> tuple[np.ndarray, bool, int, str]:
    """Calibrate rigid rotation `R_ref_band` from overlapping visual + Band frames.

    Prefers world-frame calibration (`R_world_band = R_visual_world @ R_band.T`)
    when `T_world_cam` is available so camera head motion does not corrupt the offset.
    Falls back to camera-frame calibration (`R_cam_band = R_visual_cam @ R_band.T`)
    when world poses are unavailable.
    """
    world_offset_quats: list[tuple[float, float, float, float]] = []
    world_weights: list[float] = []
    cam_offset_quats: list[tuple[float, float, float, float]] = []
    cam_weights: list[float] = []

    for fr in frames:
        obs = fr.get_hand(handedness)
        if obs is None or obs.occluded_visual or obs.interpolated:
            continue
        q_band, _ = interpolate_band_orientation_xyzw(
            motion_samples,
            fr.timestamp_us - clock_offset_us,
            max_gap_ms=max_gap_ms,
        )
        if q_band is None:
            continue
        r_band = quaternion_xyzw_to_rotation_matrix(q_band)

        if obs.wrist_palm_world is not None and fr.T_world_cam is not None:
            r_vis_w = quaternion_xyzw_to_rotation_matrix(obs.wrist_palm_world.wrist_orientation_xyzw)
            r_off_w = r_vis_w @ r_band.T
            world_offset_quats.append(rotation_matrix_to_quaternion_xyzw(r_off_w))
            world_weights.append(obs.confidence)

        r_vis_c = quaternion_xyzw_to_rotation_matrix(obs.wrist_palm_cam.wrist_orientation_xyzw)
        r_off_c = r_vis_c @ r_band.T
        cam_offset_quats.append(rotation_matrix_to_quaternion_xyzw(r_off_c))
        cam_weights.append(obs.confidence)

    if world_offset_quats:
        q_avg = average_quaternions_xyzw(world_offset_quats, world_weights)
        return quaternion_xyzw_to_rotation_matrix(q_avg), True, len(world_offset_quats), "world"
    if cam_offset_quats:
        q_avg = average_quaternions_xyzw(cam_offset_quats, cam_weights)
        return quaternion_xyzw_to_rotation_matrix(q_avg), True, len(cam_offset_quats), "camera"
    return np.eye(3, dtype=np.float64), False, 0, "uncalibrated"


def fuse_band_with_hands(
    sequence: HandSequenceResult,
    *,
    band_motion: Sequence[BandMotionSample | dict[str, Any] | Any] = (),
    band_gestures: Sequence[BandGestureEvent | dict[str, Any] | Any] = (),
    handedness: str = "right",
    clock_offset_us: int = 0,
    max_motion_gap_ms: float = 200.0,
    max_gesture_window_ms: float = 50.0,
) -> tuple[HandSequenceResult, BandFusionSummary]:
    """Fuse Meta Neural Band motion + gesture streams into a visual `HandSequenceResult`.

    1. Aligns ``band.gestures`` events to frame timestamps and attaches gesture tags.
    2. For frames where the Band-wearing hand is out of camera FOV, fills wrist/palm
       orientation from ``band.motion`` SLERP quaternions with calibrated alignment
       and explicit source confidence (``pose_source="neural_band_imu"``).
    """
    side = handedness.lower()
    if side not in ("left", "right"):
        raise ValueError(f"handedness must be 'left' or 'right', got {handedness!r}")

    motion = [
        m for m in parse_band_motion(band_motion, default_handedness=side) if m.handedness == side
    ]
    gestures = parse_band_gestures(band_gestures, default_handedness=side)

    fused_frames: list[HandFrameResult] = [
        HandFrameResult(
            frame_index=fr.frame_index,
            timestamp_us=fr.timestamp_us,
            left=None if fr.left is None else fr.left.copy(),
            right=None if fr.right is None else fr.right.copy(),
            T_world_cam=None if fr.T_world_cam is None else fr.T_world_cam.copy(),
        )
        for fr in sequence.frames
    ]

    visual_before = sum(1 for fr in fused_frames if fr.get_hand(side) is not None)

    # 1. Calibrate visual-to-Band rotation offset
    r_offset, is_calibrated, calib_count, calib_space = _estimate_band_rotation_offset(
        fused_frames,
        motion,
        handedness=side,
        clock_offset_us=clock_offset_us,
        max_gap_ms=max_motion_gap_ms,
    )

    # 2. Fill out-of-FOV frames with Neural Band IMU orientation
    template_local = make_canonical_hand_template(side)
    resting_cam = np.array(DEFAULT_RESTING_WRIST_CAM[side], dtype=np.float64)

    last_visual_pos_cam: np.ndarray | None = None
    last_visual_ts_us: int | None = None
    filled_count = 0
    filled_confidences: list[float] = []

    for fr in fused_frames:
        existing = fr.get_hand(side)
        if existing is not None:
            last_visual_pos_cam = existing.wrist_palm_cam.wrist_position.copy()
            last_visual_ts_us = fr.timestamp_us
            continue

        if not motion:
            continue

        q_band, dt_ms = interpolate_band_orientation_xyzw(
            motion,
            fr.timestamp_us - clock_offset_us,
            max_gap_ms=max_motion_gap_ms,
        )
        if q_band is None:
            continue

        r_band = quaternion_xyzw_to_rotation_matrix(q_band)
        if calib_space == "world" and fr.T_world_cam is not None:
            r_world_wrist = r_offset @ r_band
            r_cam_wrist = fr.T_world_cam[:3, :3].T @ r_world_wrist
        else:
            r_cam_wrist = r_offset @ r_band

        # Smoothly damp last-seen wrist position toward resting side-of-body prior
        if last_visual_pos_cam is not None and last_visual_ts_us is not None:
            elapsed_s = max(0.0, (fr.timestamp_us - last_visual_ts_us) / 1e6)
            blend = 1.0 - math.exp(-elapsed_s / 3.0)
            wrist_pos_cam = (1.0 - blend) * last_visual_pos_cam + blend * resting_cam
        else:
            elapsed_s = 10.0
            wrist_pos_cam = resting_cam.copy()

        kp_cam = (template_local @ r_cam_wrist.T) + wrist_pos_cam[None, :]
        palm_pos_cam = wrist_pos_cam + (r_cam_wrist @ np.array([0.0, 0.082, 0.0], dtype=np.float64))
        t_cam_wrist = np.eye(4, dtype=np.float64)
        t_cam_wrist[:3, :3] = r_cam_wrist
        t_cam_wrist[:3, 3] = wrist_pos_cam

        wrist_pose_cam = WristPalmPose(
            wrist_position=wrist_pos_cam,
            palm_position=palm_pos_cam,
            wrist_orientation_xyzw=rotation_matrix_to_quaternion_xyzw(r_cam_wrist),
            palm_normal=r_cam_wrist[:, 2],
            wrist_normal=r_cam_wrist[:, 1],
            transform_4x4=t_cam_wrist,
        )

        # Source-tagged confidence: lower than visual tracking, decays over long out-of-FOV spans
        if is_calibrated:
            conf = max(0.25, 0.48 * math.exp(-elapsed_s / 8.0))
            conf_source = f"neural_band_imu_calibrated_{calib_space}"
        else:
            conf = 0.28
            conf_source = "neural_band_imu_uncalibrated"

        filled_obs = HandObservation(
            handedness=side,
            confidence=conf,
            keypoints_3d_cam=kp_cam,
            wrist_palm_cam=wrist_pose_cam,
            keypoints_2d_px=None,
            wrist_depth_m=float(wrist_pos_cam[2]),
            depth_source="band_prior",
            pose_source="neural_band_imu",
            interpolated=False,
            occluded_visual=True,
            metadata={
                "confidence_source": conf_source,
                "band_motion_dt_ms": round(float(dt_ms or 0.0), 3),
                "out_of_fov_elapsed_s": round(elapsed_s, 3),
                "position_is_prior_estimate": True,
                "orientation_source": "band.motion_slerp",
            },
        )
        if fr.T_world_cam is not None:
            apply_world_transform_to_observation(filled_obs, fr.T_world_cam)

        fr.set_hand(side, filled_obs)
        filled_count += 1
        filled_confidences.append(conf)

    # 3. Align band.gestures events onto frames
    frame_timestamps = [fr.timestamp_us for fr in fused_frames]
    align_report = align_band_gestures_to_frames(
        frame_timestamps,
        gestures,
        clock_offset_us=clock_offset_us,
        max_match_window_ms=max_gesture_window_ms,
        default_handedness=side,
    )

    for m in align_report.matches:
        fr = fused_frames[m.frame_index]
        obs = fr.get_hand(m.handedness)
        if obs is not None:
            obs.band_gesture = m.gesture
            obs.band_finger = m.finger
            obs.band_derived = m.derived
            obs.band_alignment_error_ms = round(m.abs_error_ms, 3)
            if obs.pose_source == "mediapipe":
                obs.pose_source = "mediapipe+band"
            obs.metadata["band_gesture_signed_error_ms"] = round(m.signed_error_ms, 3)

    summary = BandFusionSummary(
        handedness=side,
        total_frames=len(fused_frames),
        visual_frames_before=visual_before,
        band_filled_frames=filled_count,
        calibrated_rotation=is_calibrated,
        calibration_frame_count=calib_count,
        calibration_space=calib_space,
        mean_filled_confidence=float(np.mean(filled_confidences)) if filled_confidences else 0.0,
        gesture_alignment=align_report,
    )

    fused_seq = HandSequenceResult(
        backend_name=f"{sequence.backend_name}+band",
        frames=fused_frames,
        runtime_s=sequence.runtime_s,
        metadata={
            **sequence.metadata,
            "band_fusion": summary.to_dict(),
        },
    )
    return fused_seq, summary
