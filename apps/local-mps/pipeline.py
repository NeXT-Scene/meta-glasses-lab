"""End-to-end Mnesis Local MPS orchestrator with per-stage disk caching.

Pipeline stages (each cached under ``<output_dir>/cache/`` and individually re-runnable
via ``rerun_from``):
    1. ``ingest``         — Decode video/TUM/ego-capture + quality_gate keyframe filtering
    2. ``calib``          — Resolve camera intrinsics (ChArUco JSON / TUM / estimated prior)
    3. ``geometry``       — Run selected geometry backend (DA3 / Pi3 / MapAnything / COLMAP / Hybrid)
    4. ``scale_gravity``  — Metric depth scaling + stationary IMU gravity Z-up alignment
    5. ``points``         — Multi-view consistent semi-dense point cloud backprojection
    6. ``sync``           — Visual-gyro cross-correlation time offset estimation
    7. ``hands``          — Monocular 3D hand tracking + Neural Band fusion (optional)
    8. ``privacy``        — EgoBlur face & license plate anonymization (optional)
    9. ``export_aria``    — Export Project Aria MPS v2.4.1 schema via ``aria-bridge``
   10. ``pat_verify``     — Cross-check exported CSV/JSONL with official ``projectaria_tools`` readers
   11. ``rerun_rrd``      — Write interactive 3D Rerun ``.rrd`` recording
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
ARIA_BRIDGE_DIR = ROOT_DIR / "apps" / "aria-bridge"
LOCAL_MPS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT_DIR), str(ARIA_BRIDGE_DIR), str(LOCAL_MPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geometry.base import GeometryBackend, GeometryResult
from geometry.points import geometry_to_semidense_points
from geometry.scale import (
    apply_scale_and_gravity,
    estimate_gravity_alignment,
    estimate_metric_scale,
)
from ingest import (
    IngestedSession,
    ingest_ego_capture,
    ingest_image_dir,
    ingest_tum,
    ingest_video,
)
from vrs_mps_bridge import (
    QUALITY_TIER_LOCAL_MPS,
    BandSample,
    CameraIntrinsics,
    HandPoseFrame,
    HandSideSample,
    ImuSample,
    Point3DSample,
    build_local_mps_session,
    export_aria_mps_bundle,
    rotation_matrix_to_quaternion_xyzw,
    validate_aria_mps_bundle,
)

PIPELINE_STAGES: tuple[str, ...] = (
    "ingest",
    "calib",
    "geometry",
    "scale_gravity",
    "points",
    "sync",
    "hands",
    "privacy",
    "export_aria",
    "pat_verify",
    "rerun_rrd",
)


@dataclass
class PipelineConfig:
    """Configuration for a Local MPS pipeline run."""

    output_dir: Path
    session_dir: Path | None = None
    video_path: Path | None = None
    imu_path: Path | None = None
    tum_sequence: str | None = None
    tum_root: Path | None = None
    image_dir: Path | None = None
    calibration_path: Path | None = None
    backend: str = "auto"  # "auto" | "da3" | "pi3" | "mapanything" | "colmap" | "hybrid"
    stride: int = 8
    max_frames: int = 120
    min_sharpness: float = 35.0
    run_hands: bool = True
    hands_backend: str = "auto"  # "auto" | "mediapipe" | "wilor"
    run_blur: bool = True
    rerun_from: str | None = None
    pixel_stride_points: int = 6
    max_points: int = 25_000
    voxel_size: float = 0.03


@dataclass
class PipelineSummary:
    """Structured summary returned after running Local MPS end-to-end."""

    session_id: str
    output_dir: str
    backend_used: str
    quality_tier: str
    frame_count: int
    point_count: int
    hand_frame_count: int
    privacy_stats: dict[str, Any]
    sync_offset_s: float
    validation_ok: bool
    pat_reader_check: dict[str, Any]
    rrd_path: str | None
    tum_ate_rmse_m: float | None
    stage_timings_s: dict[str, float] = field(default_factory=dict)
    stage_cache_hits: list[str] = field(default_factory=list)
    export_files: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _should_use_cache(stage: str, rerun_from: str | None, cache_file: Path) -> bool:
    if not cache_file.exists():
        return False
    if rerun_from is None:
        return True
    if rerun_from not in PIPELINE_STAGES:
        raise ValueError(f"Unknown rerun_from stage {rerun_from!r}; expected one of {PIPELINE_STAGES}")
    return PIPELINE_STAGES.index(stage) < PIPELINE_STAGES.index(rerun_from)


def resolve_geometry_backend(name: str) -> GeometryBackend:
    """Instantiate a geometry backend by name (``auto`` picks the best available)."""
    from geometry import (
        ColmapSiftBackend,
        DepthAnything3Backend,
        HybridLearnedBaBackend,
        MapAnythingBackend,
        Pi3Backend,
    )

    key = name.strip().lower()
    registry: dict[str, type[GeometryBackend]] = {
        "hybrid": HybridLearnedBaBackend,
        "da3-base+pycolmap_ba": HybridLearnedBaBackend,
        "da3_ba": HybridLearnedBaBackend,
        "da3": DepthAnything3Backend,
        "pi3": Pi3Backend,
        "mapanything": MapAnythingBackend,
        "colmap": ColmapSiftBackend,
    }
    if key != "auto":
        if key not in registry:
            raise ValueError(f"Unknown geometry backend {name!r}; choose from auto, {sorted(registry)}")
        return registry[key]()

    # Auto preference order (per docs/research/geometry-bakeoff.md):
    # 1. da3-base+pycolmap_ba (bake-off winner: 0.0288m desk / 0.00381m xyz, Apache-2.0 + BSD-3)
    # 2. da3 (DA3-BASE fast preview) -> mapanything -> colmap -> pi3
    for cand_key in ("hybrid", "da3", "mapanything", "colmap", "pi3"):
        cls = registry[cand_key]
        ok, _reason = cls.is_available()
        if ok:
            return cls()
    return ColmapSiftBackend()


def _resolve_camera_calibration(
    ingested: IngestedSession,
    calibration_path: Path | None,
) -> tuple[CameraIntrinsics, np.ndarray]:
    """Load camera intrinsics from explicit JSON, calib.py, TUM hint, or nominal prior."""
    h, w = ingested.frames[0].shape[:2]

    # 1. Explicit calibration JSON (compatible with calib.py output)
    if calibration_path is not None and calibration_path.exists():
        data = json.loads(calibration_path.read_text(encoding="utf-8"))
        k = np.asarray(data["K"], dtype=np.float64)
        dist = data.get("dist", [0.0, 0.0, 0.0, 0.0])
        if isinstance(dist, list) and dist and isinstance(dist[0], list):
            dist = dist[0]
        dist_pad = [float(dist[i]) if i < len(dist) else 0.0 for i in range(4)]
        cam = CameraIntrinsics(
            width=int(data.get("width", w)),
            height=int(data.get("height", h)),
            fx=float(k[0, 0]),
            fy=float(k[1, 1]),
            cx=float(k[0, 2]),
            cy=float(k[1, 2]),
            k1=dist_pad[0],
            k2=dist_pad[1],
            p1=dist_pad[2],
            p2=dist_pad[3],
            calibration_source=str(data.get("source", "charuco")),
        )
        return cam, k

    # 2. TUM or ingested hint
    if ingested.intrinsics_hint is not None:
        k = np.asarray(ingested.intrinsics_hint, dtype=np.float64)
        cam = CameraIntrinsics(
            width=w,
            height=h,
            fx=float(k[0, 0]),
            fy=float(k[1, 1]),
            cx=float(k[0, 2]),
            cy=float(k[1, 2]),
            calibration_source="tum_factory_calibration" if ingested.source_type == "tum" else "ingested_hint",
        )
        return cam, k

    # 3. Try peer calib.py estimated prior if available
    try:
        import calib as calib_mod

        if hasattr(calib_mod, "estimate_prior_intrinsics"):
            est = calib_mod.estimate_prior_intrinsics(w, h)
            k = np.asarray(est.K if hasattr(est, "K") else est["K"], dtype=np.float64)
            cam = CameraIntrinsics(
                width=w,
                height=h,
                fx=float(k[0, 0]),
                fy=float(k[1, 1]),
                cx=float(k[0, 2]),
                cy=float(k[1, 2]),
                calibration_source=str(getattr(est, "source", "estimated_prior")),
            )
            return cam, k
    except ImportError:
        pass

    # 4. Nominal pinhole prior (~65 deg HFOV)
    f = 0.8 * float(max(w, h))
    k = np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (
        CameraIntrinsics(
            width=w,
            height=h,
            fx=f,
            fy=f,
            cx=w * 0.5,
            cy=h * 0.5,
            calibration_source="estimated_prior",
        ),
        k,
    )


def _compute_visual_angular_velocity(
    poses: np.ndarray,
    timestamps_s: np.ndarray,
) -> np.ndarray:
    """Compute per-frame angular velocity vector (rad/s) from consecutive SE(3) poses."""
    n = len(poses)
    ang = np.zeros((n, 3), dtype=np.float64)
    for i in range(1, n):
        dt = max(1e-5, float(timestamps_s[i] - timestamps_s[i - 1]))
        r_rel = poses[i - 1, :3, :3].T @ poses[i, :3, :3]
        q = rotation_matrix_to_quaternion_xyzw(r_rel)
        sin_half = float(np.linalg.norm(q[:3]))
        if sin_half > 1e-9:
            angle = 2.0 * float(np.arctan2(sin_half, max(1e-9, q[3])))
            ang[i] = np.asarray(q[:3], dtype=np.float64) * (angle / (sin_half * dt))
    if n > 1:
        ang[0] = ang[1]
    return ang


def _parse_imu_records(records: list[dict[str, Any]]) -> list[ImuSample]:
    samples: list[ImuSample] = []
    for idx, rec in enumerate(records):
        ts_val = rec.get("tracking_timestamp_us", rec.get("pts_us", rec.get("ptsUs", rec.get("timestamp_us"))))
        ts_us = int(ts_val) if ts_val is not None else (idx + 1) * 20_000
        utc_ns = int(rec.get("utc_timestamp_ns", rec.get("recv_wall_ns", ts_us * 1000)))
        acc = rec.get("accelerometer", rec.get("accel", [0.0, 0.0, 9.80665]))
        gyr = rec.get("gyroscope", rec.get("gyro", [0.0, 0.0, 0.0]))
        mag = rec.get("magnetometer", rec.get("mag", [0.0, 0.0, 0.0]))
        ori = rec.get("orientation", [0.0, 0.0, 0.0, 1.0])
        samples.append(
            ImuSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=utc_ns,
                accel_mps2=(float(acc[0]), float(acc[1]), float(acc[2])),
                gyro_rads=(float(gyr[0]), float(gyr[1]), float(gyr[2])),
                mag_ut=(float(mag[0]), float(mag[1]), float(mag[2])),
                orientation_xyzw=(float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3])),
            )
        )
    return samples


def _parse_band_records(
    motion_records: list[dict[str, Any]],
    gesture_records: list[dict[str, Any]],
) -> list[BandSample]:
    samples: list[BandSample] = []
    for idx, rec in enumerate(motion_records):
        ts_val = rec.get("tracking_timestamp_us", rec.get("pts_us", rec.get("ptsUs", rec.get("timestamp_us"))))
        ts_us = int(ts_val) if ts_val is not None else (idx + 1) * 33_333
        utc_ns = int(rec.get("utc_timestamp_ns", rec.get("recv_wall_ns", ts_us * 1000)))
        acc = rec.get("accelerometer", rec.get("accel", [0.0, 0.0, 9.80665]))
        gyr = rec.get("gyroscope", rec.get("gyro", [0.0, 0.0, 0.0]))
        ori = rec.get("orientation", [0.0, 0.0, 0.0, 1.0])
        samples.append(
            BandSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=utc_ns,
                handedness=str(rec.get("handedness", "right")),
                accel_mps2=(float(acc[0]), float(acc[1]), float(acc[2])),
                gyro_rads=(float(gyr[0]), float(gyr[1]), float(gyr[2])),
                orientation_xyzw=(float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3])),
            )
        )
    for idx, rec in enumerate(gesture_records):
        ts_val = rec.get("tracking_timestamp_us", rec.get("pts_us", rec.get("ptsUs", rec.get("timestamp_us"))))
        ts_us = int(ts_val) if ts_val is not None else (idx + 1) * 50_000
        utc_ns = int(rec.get("utc_timestamp_ns", rec.get("recv_wall_ns", ts_us * 1000)))
        samples.append(
            BandSample(
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=utc_ns,
                handedness=str(rec.get("handedness", "right")),
                finger=rec.get("finger"),
                gesture=rec.get("gesture") or rec.get("action"),
                derived=rec.get("derived"),
            )
        )
    samples.sort(key=lambda s: s.tracking_timestamp_us)
    return samples


def _run_hands_stage(
    ingested: IngestedSession,
    geom: GeometryResult,
    cam: CameraIntrinsics,
    band_samples: list[BandSample],
    hands_backend_name: str,
    custom_hand_runner: Callable[..., list[HandPoseFrame]] | None = None,
) -> list[HandPoseFrame]:
    """Run hand tracking + optional Neural Band fusion and return `HandPoseFrame` list."""
    if custom_hand_runner is not None:
        return custom_hand_runner(ingested, geom, cam, band_samples)

    try:
        from hands import (
            HandCameraIntrinsics,
            MediaPipeHandBackend,
            WiLoRHandBackend,
            fuse_band_with_hands,
        )

        backend = None
        if hands_backend_name in ("auto", "wilor"):
            cand = WiLoRHandBackend()
            if cand.is_available():
                backend = cand
        if backend is None and hands_backend_name in ("auto", "mediapipe"):
            cand = MediaPipeHandBackend()
            if cand.is_available():
                backend = cand
        if backend is None:
            return []

        hand_intrinsics = HandCameraIntrinsics.from_any(
            {"width": cam.width, "height": cam.height, "fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy}
        )
        timestamps_us = [m.tracking_timestamp_us for m in ingested.frame_meta]
        depths_seq = [geom.depths[i] for i in range(geom.num_frames)] if geom.depths is not None else None
        seq = backend.predict_sequence(
            ingested.frames,
            timestamps_us=timestamps_us,
            depths=depths_seq,
            poses_T_world_cam=geom.poses_T_world_cam,
            intrinsics=hand_intrinsics,
        )
        if ingested.band_motion or ingested.band_gestures:
            seq, _fusion_summary = fuse_band_with_hands(
                seq,
                band_motion=ingested.band_motion,
                band_gestures=ingested.band_gestures,
            )

        results: list[HandPoseFrame] = []
        for fr in seq.frames:
            left_side = _coerce_hand_side(fr.left)
            right_side = _coerce_hand_side(fr.right)
            if left_side is not None or right_side is not None:
                results.append(HandPoseFrame(tracking_timestamp_us=int(fr.timestamp_us), left=left_side, right=right_side))
        return results
    except (ImportError, RuntimeError, ValueError, OSError):
        return []


def _coerce_hand_side(side: Any) -> HandSideSample | None:
    if side is None:
        return None
    conf = float(getattr(side, "confidence", -1.0))
    if conf < 0.0:
        return None
    wp = getattr(side, "wrist_palm_cam", None)
    if wp is not None:
        wrist = tuple(float(x) for x in wp.wrist_position)
        palm = tuple(float(x) for x in wp.palm_position)
        p_norm = tuple(float(x) for x in wp.palm_normal)
        w_norm = tuple(float(x) for x in wp.wrist_normal)
        w_quat = tuple(float(x) for x in wp.wrist_orientation_xyzw)
    else:
        wrist = tuple(float(x) for x in getattr(side, "wrist_position_device", (0, 0, 0)))
        palm = tuple(float(x) for x in getattr(side, "palm_position_device", (0, 0, 0)))
        p_norm = tuple(float(x) for x in getattr(side, "palm_normal_device", (0, 0, 1)))
        w_norm = tuple(float(x) for x in getattr(side, "wrist_normal_device", (0, 1, 0)))
        w_quat = tuple(float(x) for x in getattr(side, "wrist_quaternion_xyzw", (0, 0, 0, 1)))

    lms_raw = getattr(side, "keypoints_3d_cam", getattr(side, "landmarks_21_device", None))
    lms = None
    if lms_raw is not None:
        arr = np.asarray(lms_raw, dtype=np.float64)
        if arr.shape == (21, 3):
            lms = tuple((float(p[0]), float(p[1]), float(p[2])) for p in arr)
    return HandSideSample(
        confidence=conf,
        wrist_position_device=(wrist[0], wrist[1], wrist[2]),
        palm_position_device=(palm[0], palm[1], palm[2]),
        palm_normal_device=(p_norm[0], p_norm[1], p_norm[2]),
        wrist_normal_device=(w_norm[0], w_norm[1], w_norm[2]),
        wrist_quaternion_xyzw=(w_quat[0], w_quat[1], w_quat[2], w_quat[3]),
        landmarks_21_device=lms,
    )


def _run_privacy_stage(
    ingested: IngestedSession,
    output_frames_dir: Path,
    custom_blur_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run EgoBlur anonymization over selected keyframes if available."""
    if custom_blur_runner is not None:
        return custom_blur_runner(ingested.frames, output_frames_dir)

    try:
        from privacy import egoblur

        if hasattr(egoblur, "blur_frames"):
            res = egoblur.blur_frames(ingested.frames, output_dir=output_frames_dir)
            if isinstance(res, dict):
                return res
            if hasattr(res, "stats"):
                stats = res.stats
                return asdict(stats) if hasattr(stats, "__dataclass_fields__") else dict(stats)
            if hasattr(res, "__dataclass_fields__"):
                return asdict(res)
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        return {"status": "skipped", "reason": str(exc), "frames_processed": 0}
    return {"status": "skipped", "reason": "egoblur_module_unavailable", "frames_processed": 0}


def verify_with_official_projectaria_tools(mps_root: Path) -> dict[str, Any]:
    """Verify exported MPS bundle using official `projectaria_tools.core.mps` C++ readers."""
    try:
        from projectaria_tools.core import mps as pat_mps
    except ImportError:
        return {"available": False, "ok": True, "reason": "projectaria_tools_not_installed_in_this_venv"}

    out: dict[str, Any] = {"available": True, "ok": True, "readers": {}}
    slam_dir = mps_root / "mps" / "slam"
    hand_dir = mps_root / "mps" / "hand_tracking"

    try:
        cl = pat_mps.read_closed_loop_trajectory(str(slam_dir / "closed_loop_trajectory.csv"))
        ol = pat_mps.read_open_loop_trajectory(str(slam_dir / "open_loop_trajectory.csv"))
        oc = pat_mps.read_online_calibration(str(slam_dir / "online_calibration.jsonl"))
        pts = pat_mps.read_global_point_cloud(str(slam_dir / "semidense_points.csv.gz"))
        out["readers"]["closed_loop_trajectory"] = len(cl)
        out["readers"]["open_loop_trajectory"] = len(ol)
        out["readers"]["online_calibration"] = len(oc)
        out["readers"]["semidense_points"] = len(pts)

        wrist_csv = hand_dir / "wrist_and_palm_poses.csv"
        if wrist_csv.exists():
            wrists = pat_mps.hand_tracking.read_wrist_and_palm_poses(str(wrist_csv))
            out["readers"]["wrist_and_palm_poses"] = len(wrists)

        ht_csv = hand_dir / "hand_tracking_results.csv"
        if ht_csv.exists():
            ht = pat_mps.hand_tracking.read_hand_tracking_results(str(ht_csv))
            out["readers"]["hand_tracking_results"] = len(ht)

        if len(cl) == 0 or len(ol) == 0:
            out["ok"] = False
            out["error"] = "Official PAT reader returned 0 trajectory poses."
    except (RuntimeError, ValueError, OSError) as exc:
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def export_rerun_rrd(
    output_rrd_path: Path,
    *,
    session_id: str,
    ingested: IngestedSession,
    geom: GeometryResult,
    cam: CameraIntrinsics,
    points_3d: list[Point3DSample],
    hand_poses: list[HandPoseFrame],
) -> str | None:
    """Export trajectory, camera frustums, RGB frames, point cloud, and hands to a Rerun `.rrd` file."""
    try:
        import rerun as rr
    except ImportError:
        return None

    output_rrd_path.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream(f"mnesis_local_mps_{session_id}")
    rec.save(str(output_rrd_path))

    # Static world axis & semi-dense point cloud
    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    if points_3d:
        pts_arr = np.array([p.position_world for p in points_3d], dtype=np.float32)
        rec.log(
            "world/semidense_points",
            rr.Points3D(pts_arr, radii=0.008),
            static=True,
        )

    # Full trajectory polyline
    positions = geom.poses_T_world_cam[:, :3, 3].astype(np.float32)
    if len(positions) >= 2:
        rec.log(
            "world/trajectory_path",
            rr.LineStrips3D([positions], colors=[[216, 121, 79]]),
            static=True,
        )

    hand_by_ts = {h.tracking_timestamp_us: h for h in hand_poses}
    for idx, meta in enumerate(ingested.frame_meta):
        ts_sec = meta.tracking_timestamp_us / 1e6
        if hasattr(rec, "set_time"):
            rec.set_time("tracking_time", duration=ts_sec)
        elif hasattr(rec, "set_time_seconds"):
            rec.set_time_seconds("tracking_time", ts_sec)

        T = geom.poses_T_world_cam[idx]
        q = rotation_matrix_to_quaternion_xyzw(T[:3, :3])
        rec.log(
            "world/device",
            rr.Transform3D(
                translation=T[:3, 3].tolist(),
                rotation=rr.Quaternion(xyzw=list(q)),
            ),
        )
        rec.log(
            "world/device/camera_rgb",
            rr.Pinhole(
                focal_length=[cam.fx, cam.fy],
                principal_point=[cam.cx, cam.cy],
                resolution=[cam.width, cam.height],
            ),
        )
        if idx < len(ingested.frames):
            # Downscale RGB slightly for compact .rrd files on disk
            img = ingested.frames[idx]
            rec.log("world/device/camera_rgb", rr.Image(img[::2, ::2]))

        hp = hand_by_ts.get(meta.tracking_timestamp_us)
        if hp is not None:
            for side_name, side in (("left", hp.left), ("right", hp.right)):
                if side is not None and side.confidence >= 0.0:
                    pts = (
                        np.array(side.landmarks_21_device, dtype=np.float32)
                        if side.landmarks_21_device is not None
                        else np.array([side.wrist_position_device, side.palm_position_device], dtype=np.float32)
                    )
                    rec.log(f"world/device/hands/{side_name}", rr.Points3D(pts, radii=0.01))

    if hasattr(rec, "flush"):
        rec.flush()
    return str(output_rrd_path)


def run_local_mps_pipeline(
    config: PipelineConfig,
    *,
    geometry_backend: GeometryBackend | None = None,
    custom_hand_runner: Callable[..., list[HandPoseFrame]] | None = None,
    custom_blur_runner: Callable[..., dict[str, Any]] | None = None,
    progress_callback: Callable[[str, float, str], None] | None = None,
) -> PipelineSummary:
    """Execute the end-to-end Mnesis Local MPS pipeline with per-stage caching."""
    out = Path(config.output_dir)
    cache_dir = out / "cache"
    frames_dir = out / "frames"
    cache_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    cache_hits: list[str] = []

    def _notify(stage: str, frac: float, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, frac, msg)

    # --- Stage 1: ingest ---
    t0 = time.perf_counter()
    _notify("ingest", 0.08, "解码并筛选关键帧")
    if config.tum_sequence is not None:
        ingested = ingest_tum(
            config.tum_sequence,
            tum_root=config.tum_root,
            stride=config.stride,
            max_frames=config.max_frames,
        )
    elif config.session_dir is not None:
        ingested = ingest_ego_capture(
            config.session_dir,
            stride=config.stride,
            max_frames=config.max_frames,
            min_sharpness=config.min_sharpness,
            save_frames_dir=frames_dir,
        )
    elif config.video_path is not None:
        ingested = ingest_video(
            config.video_path,
            imu_path=config.imu_path,
            stride=config.stride,
            max_frames=config.max_frames,
            min_sharpness=config.min_sharpness,
            save_frames_dir=frames_dir,
        )
    elif config.image_dir is not None:
        ingested = ingest_image_dir(
            config.image_dir,
            stride=config.stride,
            max_frames=config.max_frames,
            min_sharpness=config.min_sharpness,
        )
    else:
        raise ValueError("Must specify one of tum_sequence, session_dir, video_path, or image_dir.")

    (cache_dir / "ingest.json").write_text(
        json.dumps(ingested.to_cache_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    timings["ingest"] = round(time.perf_counter() - t0, 4)

    # --- Stage 2: calib ---
    t0 = time.perf_counter()
    _notify("calib", 0.16, "加载相机内参标定")
    cam, k_hint = _resolve_camera_calibration(ingested, config.calibration_path)
    (cache_dir / "calib.json").write_text(json.dumps(asdict(cam), indent=2, ensure_ascii=False), encoding="utf-8")
    timings["calib"] = round(time.perf_counter() - t0, 4)

    # --- Stage 3: geometry ---
    t0 = time.perf_counter()
    _notify("geometry", 0.32, f"重建 6DoF 位姿 ({config.backend})")
    geom_cache = cache_dir / "geometry.npz"
    geom_meta_cache = cache_dir / "geometry_meta.json"
    if _should_use_cache("geometry", config.rerun_from, geom_cache) and geom_meta_cache.exists():
        npz = np.load(geom_cache)
        gmeta = json.loads(geom_meta_cache.read_text(encoding="utf-8"))
        geom = GeometryResult(
            poses_T_world_cam=npz["poses"],
            intrinsics=npz["intrinsics"],
            depths=npz["depths"] if "depths" in npz.files else None,
            confidences=npz["confidences"] if "confidences" in npz.files else None,
            is_metric=bool(gmeta.get("is_metric", False)),
            runtime_s=float(gmeta.get("runtime_s", 0.0)),
            peak_mem_gb=float(gmeta.get("peak_mem_gb", 0.0)),
            metadata=gmeta.get("metadata", {}),
        )
        backend_used = str(gmeta.get("backend_used", config.backend))
        cache_hits.append("geometry")
    else:
        backend_obj = geometry_backend or resolve_geometry_backend(config.backend)
        backend_used = getattr(backend_obj, "name", config.backend)
        geom = backend_obj.run(ingested.frames, intrinsics_hint=k_hint)
        geom.validate()
        arrays: dict[str, np.ndarray] = {
            "poses": geom.poses_T_world_cam,
            "intrinsics": geom.intrinsics,
        }
        if geom.depths is not None:
            arrays["depths"] = geom.depths
        if geom.confidences is not None:
            arrays["confidences"] = geom.confidences
        np.savez_compressed(geom_cache, **arrays)
        geom_meta_cache.write_text(
            json.dumps(
                {
                    "backend_used": backend_used,
                    "is_metric": geom.is_metric,
                    "runtime_s": geom.runtime_s,
                    "peak_mem_gb": geom.peak_mem_gb,
                    "metadata": geom.metadata,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    timings["geometry"] = round(time.perf_counter() - t0, 4)

    # --- Stage 4: scale & gravity alignment ---
    t0 = time.perf_counter()
    _notify("scale_gravity", 0.48, "度量尺度与重力对齐")
    imu_samples = _parse_imu_records(ingested.glasses_imu)
    band_samples = _parse_band_records(ingested.band_motion, ingested.band_gestures)

    r_align: np.ndarray | None = None
    gravity_info: dict[str, float] = {}
    if imu_samples:
        acc_arr = np.array([s.accel_mps2 for s in imu_samples], dtype=np.float64)
        gyr_arr = np.array([s.gyro_rads for s in imu_samples], dtype=np.float64)
        r_align, gravity_info = estimate_gravity_alignment(
            acc_arr,
            gyro_rad_s=gyr_arr,
            T_world_imu_init=geom.poses_T_world_cam[0],
        )

    scale_factor = estimate_metric_scale(geom)
    geom_aligned = apply_scale_and_gravity(geom, scale_factor=scale_factor, R_world_align=r_align)
    (cache_dir / "scale_gravity.json").write_text(
        json.dumps(
            {"scale_factor": scale_factor, "gravity_aligned": r_align is not None, "gravity_info": gravity_info},
            indent=2,
        ),
        encoding="utf-8",
    )
    timings["scale_gravity"] = round(time.perf_counter() - t0, 4)

    # --- Stage 5: semi-dense point cloud ---
    t0 = time.perf_counter()
    _notify("points", 0.58, "融合半稠密 3D 点云")
    raw_pts = geometry_to_semidense_points(
        geom_aligned,
        pixel_stride=config.pixel_stride_points,
        voxel_size=config.voxel_size,
        max_points=config.max_points,
    )
    points_3d = [
        Point3DSample(
            uid=p.uid,
            position_world=p.position_world,
            inv_dist_std=p.inv_dist_std,
            dist_std=p.dist_std,
        )
        for p in raw_pts
    ]
    (cache_dir / "points_summary.json").write_text(
        json.dumps({"point_count": len(points_3d)}, indent=2), encoding="utf-8"
    )
    timings["points"] = round(time.perf_counter() - t0, 4)

    # --- Stage 6: visual-IMU time sync ---
    t0 = time.perf_counter()
    _notify("sync", 0.66, "视觉-IMU 时间同步")
    sync_offset_s = 0.0
    if imu_samples and len(ingested.frame_meta) >= 4:
        try:
            import sync as sync_mod

            if hasattr(sync_mod, "estimate_time_offset"):
                vis_ts = np.array([m.tracking_timestamp_us / 1e6 for m in ingested.frame_meta], dtype=np.float64)
                vis_ang = _compute_visual_angular_velocity(geom_aligned.poses_T_world_cam, vis_ts)
                imu_ts = np.array([s.tracking_timestamp_us / 1e6 for s in imu_samples], dtype=np.float64)
                imu_gyr = np.array([s.gyro_rads for s in imu_samples], dtype=np.float64)
                sync_res = sync_mod.estimate_time_offset(vis_ts, vis_ang, imu_ts, imu_gyr)
                if isinstance(sync_res, dict):
                    sync_offset_s = float(sync_res.get("offset_s", 0.0))
                elif hasattr(sync_res, "offset_s"):
                    sync_offset_s = float(sync_res.offset_s)
                else:
                    sync_offset_s = float(sync_res)
        except (ImportError, RuntimeError, ValueError, OSError):
            sync_offset_s = 0.0
    (cache_dir / "sync.json").write_text(json.dumps({"offset_s": sync_offset_s}, indent=2), encoding="utf-8")
    timings["sync"] = round(time.perf_counter() - t0, 4)

    # --- Stage 7: hands (+ Neural Band fusion) ---
    t0 = time.perf_counter()
    _notify("hands", 0.74, "3D 手部关键点追踪")
    hand_poses: list[HandPoseFrame] = []
    if config.run_hands:
        hand_poses = _run_hands_stage(
            ingested,
            geom_aligned,
            cam,
            band_samples,
            config.hands_backend,
            custom_hand_runner=custom_hand_runner,
        )
    (cache_dir / "hands_summary.json").write_text(
        json.dumps({"enabled": config.run_hands, "hand_frame_count": len(hand_poses)}, indent=2), encoding="utf-8"
    )
    timings["hands"] = round(time.perf_counter() - t0, 4)

    # --- Stage 8: privacy (EgoBlur) ---
    t0 = time.perf_counter()
    _notify("privacy", 0.82, "EgoBlur 隐私脱敏")
    if config.run_blur:
        privacy_stats = _run_privacy_stage(
            ingested,
            out / "anonymized_frames",
            custom_blur_runner=custom_blur_runner,
        )
    else:
        privacy_stats = {"status": "disabled", "frames_processed": 0}
    (cache_dir / "privacy.json").write_text(
        json.dumps(privacy_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    timings["privacy"] = round(time.perf_counter() - t0, 4)

    # --- Stage 9: export Aria MPS v2.4.1 bundle ---
    t0 = time.perf_counter()
    _notify("export_aria", 0.90, "导出 Aria MPS 标准目录")
    k_final = geom_aligned.intrinsics_for(0).copy()
    if geom_aligned.depths is not None:
        dh, dw = geom_aligned.depths.shape[1], geom_aligned.depths.shape[2]
        if dw > 0 and dh > 0 and (dw != cam.width or dh != cam.height):
            sx = float(cam.width) / float(dw)
            sy = float(cam.height) / float(dh)
            k_final[0, 0] *= sx
            k_final[0, 2] *= sx
            k_final[1, 1] *= sy
            k_final[1, 2] *= sy
    cam_final = CameraIntrinsics(
        width=cam.width,
        height=cam.height,
        fx=float(k_final[0, 0]),
        fy=float(k_final[1, 1]),
        cx=float(k_final[0, 2]),
        cy=float(k_final[1, 2]),
        k1=cam.k1,
        k2=cam.k2,
        p1=cam.p1,
        p2=cam.p2,
        calibration_source=cam.calibration_source,
    )
    session = build_local_mps_session(
        session_id=ingested.session_id,
        timestamps_us=[m.tracking_timestamp_us for m in ingested.frame_meta],
        utc_timestamps_ns=[m.utc_timestamp_ns for m in ingested.frame_meta],
        poses_t_world_cam=geom_aligned.poses_T_world_cam,
        frame_paths=[m.file_path for m in ingested.frame_meta],
        camera=cam_final,
        quality_scores=[m.quality_score for m in ingested.frame_meta],
        sharpness_vars=[m.sharpness_var for m in ingested.frame_meta],
        mean_lumas=[m.mean_luma for m in ingested.frame_meta],
        glasses_imu=imu_samples,
        band_samples=band_samples,
        hand_poses=hand_poses,
        points_3d=points_3d,
        pose_source=f"local_mps_{backend_used}",
        quality_tier=QUALITY_TIER_LOCAL_MPS,
        source_path=ingested.source_path,
    )
    export_report = export_aria_mps_bundle(session, out)
    validation = validate_aria_mps_bundle(out)
    timings["export_aria"] = round(time.perf_counter() - t0, 4)

    # --- Stage 10: official projectaria_tools reader verification ---
    t0 = time.perf_counter()
    _notify("pat_verify", 0.95, "官方 projectaria_tools 校验")
    pat_check = verify_with_official_projectaria_tools(out)
    (cache_dir / "pat_verify.json").write_text(
        json.dumps(pat_check, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    timings["pat_verify"] = round(time.perf_counter() - t0, 4)

    # --- Stage 11: Rerun .rrd export ---
    t0 = time.perf_counter()
    _notify("rerun_rrd", 0.99, "写出 Rerun .rrd")
    rrd_path = export_rerun_rrd(
        out / "local_mps.rrd",
        session_id=ingested.session_id,
        ingested=ingested,
        geom=geom_aligned,
        cam=cam_final,
        points_3d=points_3d,
        hand_poses=hand_poses,
    )
    timings["rerun_rrd"] = round(time.perf_counter() - t0, 4)

    # Optional TUM ATE evaluation when GT poses are available
    tum_ate_rmse: float | None = None
    if ingested.gt_poses_T_world_cam is not None and len(ingested.gt_poses_T_world_cam) == geom_aligned.num_frames:
        try:
            from bench.metrics import compute_ate

            ate = compute_ate(geom_aligned.poses_T_world_cam, ingested.gt_poses_T_world_cam, with_scale=True)
            tum_ate_rmse = round(float(ate.rmse_m), 5)
        except (ImportError, RuntimeError, ValueError):
            tum_ate_rmse = None

    privacy_summary = {k: v for k, v in privacy_stats.items() if k != "per_frame_detections"}
    summary = PipelineSummary(
        session_id=ingested.session_id,
        output_dir=str(out),
        backend_used=backend_used,
        quality_tier=QUALITY_TIER_LOCAL_MPS,
        frame_count=export_report.frame_count,
        point_count=export_report.point_count,
        hand_frame_count=len(hand_poses),
        privacy_stats=privacy_summary,
        sync_offset_s=round(sync_offset_s, 6),
        validation_ok=bool(validation.ok and pat_check.get("ok", True)),
        pat_reader_check=pat_check,
        rrd_path=rrd_path,
        tum_ate_rmse_m=tum_ate_rmse,
        stage_timings_s=timings,
        stage_cache_hits=cache_hits,
        export_files=export_report.files,
    )
    (out / "local_mps_summary.json").write_text(
        json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
