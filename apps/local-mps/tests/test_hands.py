"""Unit and perception tests for `apps/local-mps/hands`.

- Lightweight tests run in the main `.venv/bin/python` (NumPy + stdlib only).
- Heavy tests decorated with `@pytest.mark.perception` run in `.venv-perception/bin/python`
  with real MediaPipe HandLandmarker inference on downloaded `.task` weights.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LOCAL_MPS_DIR = Path(__file__).resolve().parents[1]
if str(LOCAL_MPS_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_MPS_DIR))

from hands.band_fusion import (
    BandGestureEvent,
    BandMotionSample,
    align_band_gestures_to_frames,
    fuse_band_with_hands,
    interpolate_band_orientation_xyzw,
)
from hands.base import (
    DEFAULT_PALM_WIDTH_M,
    HAND_LANDMARK_NAMES,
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
    slerp_quaternion_xyzw,
    transform_keypoints_to_world,
)
from hands.eval_hands import (
    compute_temporal_jitter_mps2,
    compute_wrist_depth_stats,
    run_synthetic_hand_benchmark,
)
from hands.mediapipe_backend import (
    MediaPipeConfig,
    MediaPipeHandBackend,
    OneEuroFilter,
    anchor_hand_to_metric_depth,
    ensure_mediapipe_model,
    estimate_wrist_depth_from_palm_prior,
    interpolate_short_occlusions,
    savgol_smooth_sequence,
    smooth_hand_sequence,
)
from hands.wilor_backend import (
    WiLoRConfig,
    WiLoRHandBackend,
    WiLoRUnavailableError,
    check_wilor_availability,
)


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


# --- Lightweight Core Geometry, Anchoring, Smoothing, Interpolation & Band Tests ---


def test_wrist_palm_pose_and_world_transform_roundtrip() -> None:
    assert len(HAND_LANDMARK_NAMES) == 21
    k_mat = np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]], dtype=np.float64)
    intr_from_k = HandCameraIntrinsics.from_any(k_mat, image_width=640, image_height=480)
    assert intr_from_k.fx == pytest.approx(517.3) and intr_from_k.cy == pytest.approx(255.3)
    kp_local = make_canonical_hand_template("right")
    wrist_cam = np.array([0.12, -0.05, 0.55], dtype=np.float64)
    r_hand = _rot_z(0.4) @ _rot_y(-0.2)
    kp_cam = (kp_local @ r_hand.T) + wrist_cam[None, :]

    pose_cam = compute_wrist_palm_pose_from_keypoints(kp_cam, handedness="right")
    assert np.allclose(pose_cam.wrist_position, wrist_cam, atol=1e-9)
    assert np.isclose(np.linalg.norm(pose_cam.palm_normal), 1.0, atol=1e-9)
    assert np.isclose(np.linalg.norm(pose_cam.wrist_normal), 1.0, atol=1e-9)
    assert np.isclose(np.linalg.det(pose_cam.transform_4x4[:3, :3]), 1.0, atol=1e-9)

    obs = HandObservation(
        handedness="right",
        confidence=0.92,
        keypoints_3d_cam=kp_cam,
        wrist_palm_cam=pose_cam,
    )
    frame = HandFrameResult(frame_index=0, timestamp_us=100_000, right=obs)

    t_wc = np.eye(4, dtype=np.float64)
    t_wc[:3, :3] = _rot_y(0.75)
    t_wc[:3, 3] = np.array([1.2, -0.4, 1.6], dtype=np.float64)
    apply_world_transform_to_frame(frame, t_wc)

    assert frame.right is not None
    assert frame.right.keypoints_3d_world is not None
    assert frame.right.wrist_palm_world is not None
    expected_world = transform_keypoints_to_world(kp_cam, t_wc)
    assert np.allclose(frame.right.keypoints_3d_world, expected_world, atol=1e-9)
    assert np.allclose(
        frame.right.wrist_palm_world.wrist_position,
        t_wc[:3, :3] @ wrist_cam + t_wc[:3, 3],
        atol=1e-9,
    )

    row = frame.to_aria_mps_wrist_palm_row()
    assert len(row) == 27
    assert row["left_tracking_confidence"] == -1.0
    assert row["right_tracking_confidence"] == pytest.approx(0.92, abs=1e-4)


def test_metric_depth_anchoring_and_palm_width_fallback() -> None:
    intr = HandCameraIntrinsics(width=1280, height=720, fx=900.0, fy=900.0, cx=640.0, cy=360.0)
    template = make_canonical_hand_template("right")
    true_wrist = np.array([0.08, 0.04, 0.52], dtype=np.float64)
    kp_gt = template + true_wrist[None, :]
    kp2 = np.column_stack(
        [
            intr.fx * (kp_gt[:, 0] / kp_gt[:, 2]) + intr.cx,
            intr.fy * (kp_gt[:, 1] / kp_gt[:, 2]) + intr.cy,
        ]
    )

    # 1. With metric depth map (including outlier pixels in patch to test robust median)
    depth_map = np.full((intr.height, intr.width), 0.52, dtype=np.float32)
    u_w, v_w = round(kp2[0, 0]), round(kp2[0, 1])
    depth_map[v_w, u_w] = 9.99  # single corrupted depth outlier
    kp_cam_m, z_m, src_m = anchor_hand_to_metric_depth(kp2, template, intr, depth_map=depth_map)
    assert src_m == "metric_depth_map"
    assert abs(z_m - 0.52) < 0.005
    assert np.allclose(kp_cam_m[WRIST_IDX], true_wrist, atol=0.005)

    # 2. Without depth map -> palm width prior (~0.085 m)
    z_prior_only = estimate_wrist_depth_from_palm_prior(kp2, template, intr, palm_width_m=DEFAULT_PALM_WIDTH_M)
    kp_cam_p, z_p, src_p = anchor_hand_to_metric_depth(kp2, template, intr, depth_map=None)
    assert src_p == "palm_width_prior"
    assert abs(z_p - z_prior_only) < 1e-9
    assert abs(z_p - 0.52) < 0.03
    assert np.linalg.norm(kp_cam_p[WRIST_IDX] - true_wrist) < 0.035


def test_one_euro_and_savgol_reduce_temporal_jitter() -> None:
    rng = np.random.default_rng(7)
    template = make_canonical_hand_template("right")
    n = 45
    frames: list[HandFrameResult] = []
    for i in range(n):
        t = i / 30.0
        clean_wrist = np.array([0.1 * math.sin(1.2 * t), 0.05 * math.cos(t), 0.50], dtype=np.float64)
        noisy = template + clean_wrist[None, :] + rng.normal(0.0, 0.010, size=(21, 3))
        obs = HandObservation(
            handedness="right",
            confidence=0.9,
            keypoints_3d_cam=noisy,
            wrist_palm_cam=compute_wrist_palm_pose_from_keypoints(noisy, handedness="right"),
        )
        frames.append(HandFrameResult(frame_index=i, timestamp_us=round(t * 1e6), right=obs))

    raw_j = compute_temporal_jitter_mps2(frames, handedness="right")["mean_accel_mps2"]
    oe_frames = smooth_hand_sequence(frames, method="one_euro", min_cutoff=1.2, beta=0.04)
    sg_frames = smooth_hand_sequence(frames, method="savgol", savgol_window=7, savgol_polyorder=2)
    oe_j = compute_temporal_jitter_mps2(oe_frames, handedness="right")["mean_accel_mps2"]
    sg_j = compute_temporal_jitter_mps2(sg_frames, handedness="right")["mean_accel_mps2"]

    assert raw_j > 1.0
    assert oe_j < raw_j * 0.45
    assert sg_j < raw_j * 0.45

    # Direct OneEuroFilter & savgol_smooth_sequence sanity
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    y0 = filt.filter(np.array([1.0, 2.0, 3.0]), 0.0)
    y1 = filt.filter(np.array([1.5, 2.0, 3.0]), 0.033)
    assert np.allclose(y0, [1.0, 2.0, 3.0])
    assert 1.0 < y1[0] < 1.5
    sg_1d = savgol_smooth_sequence(np.linspace(0.0, 10.0, 11))
    assert np.allclose(sg_1d[3:-3], np.linspace(0.0, 10.0, 11)[3:-3], atol=1e-9)


def test_short_occlusion_interpolation_respects_half_second_threshold() -> None:
    template = make_canonical_hand_template("right")
    fps = 30.0
    dt_us = round(1e6 / fps)
    frames: list[HandFrameResult] = []
    # 50 frames: short gap at 10..17 (8 frames = 0.267s <= 0.5s), long gap at 25..44 (20 frames = 0.667s > 0.5s)
    short_gap = set(range(10, 18))
    long_gap = set(range(25, 45))

    for i in range(50):
        t = i / fps
        wrist = np.array([0.05 * t, 0.0, 0.50], dtype=np.float64)
        rot = _rot_z(0.5 * t)
        kp = (template @ rot.T) + wrist[None, :]
        fr = HandFrameResult(frame_index=i, timestamp_us=i * dt_us)
        if i not in short_gap and i not in long_gap:
            fr.right = HandObservation(
                handedness="right",
                confidence=0.90,
                keypoints_3d_cam=kp,
                wrist_palm_cam=compute_wrist_palm_pose_from_keypoints(kp, handedness="right"),
            )
        frames.append(fr)

    interp = interpolate_short_occlusions(frames, max_gap_s=0.5)
    # Every frame in <=0.5s gap must be filled via interpolation
    for idx in short_gap:
        obs = interp[idx].right
        assert obs is not None
        assert obs.interpolated is True
        assert obs.pose_source == "interpolated"
        assert obs.depth_source == "interpolated"
        assert 0.20 <= obs.confidence < 0.90
        expected_x = 0.05 * (idx / fps)
        assert abs(obs.wrist_palm_cam.wrist_position[0] - expected_x) < 1e-4

    # Every frame in >0.5s gap must remain None (not blindly interpolated)
    for idx in long_gap:
        assert interp[idx].right is None


def test_band_gesture_alignment_under_30ms_and_out_of_fov_imu_fallback() -> None:
    template = make_canonical_hand_template("right")
    dt_us = 33_333  # ~30 Hz
    frames: list[HandFrameResult] = []
    r_mount = _rot_z(0.6) @ _rot_y(-0.3)

    # 30 frames: visible on 0..14, hand leaves FOV on 15..29
    gt_quats_world: list[tuple[float, float, float, float]] = []
    for i in range(30):
        t = i / 30.0
        t_wc = np.eye(4, dtype=np.float64)
        t_wc[:3, :3] = _rot_y(0.25 * math.sin(t))
        t_wc[:3, 3] = np.array([0.0, 0.0, 1.5], dtype=np.float64)

        r_hand_cam = _rot_z(0.4 * t)
        wrist_cam = np.array([0.14, 0.02, 0.45], dtype=np.float64)
        kp_cam = (template @ r_hand_cam.T) + wrist_cam[None, :]
        pose_cam = compute_wrist_palm_pose_from_keypoints(kp_cam, handedness="right")
        pose_world_rot = t_wc[:3, :3] @ pose_cam.transform_4x4[:3, :3]
        gt_quats_world.append(rotation_matrix_to_quaternion_xyzw(pose_world_rot))

        fr = HandFrameResult(frame_index=i, timestamp_us=i * dt_us)
        if i < 15:
            fr.right = HandObservation(
                handedness="right",
                confidence=0.93,
                keypoints_3d_cam=kp_cam,
                wrist_palm_cam=pose_cam,
            )
        apply_world_transform_to_frame(fr, t_wc)
        frames.append(fr)

    # 60 Hz band.motion samples
    motion: list[BandMotionSample] = []
    for i in range(30):
        r_w = quaternion_xyzw_to_rotation_matrix(gt_quats_world[i])
        q_band = rotation_matrix_to_quaternion_xyzw(r_mount.T @ r_w)
        motion.append(BandMotionSample(timestamp_us=i * dt_us, orientation_xyzw=q_band, handedness="right"))

    # Pinch events with small async offset (+6 ms, -8 ms, +11 ms)
    gestures = [
        BandGestureEvent(timestamp_us=5 * dt_us + 6_000, gesture="pinch", finger="index", derived="select"),
        BandGestureEvent(timestamp_us=18 * dt_us - 8_000, gesture="pinch", finger="index", derived="confirm"),
        BandGestureEvent(timestamp_us=25 * dt_us + 11_000, gesture="double_pinch", finger="index", derived="stop"),
    ]

    seq = HandSequenceResult(backend_name="mediapipe", frames=frames)
    fused, summary = fuse_band_with_hands(seq, band_motion=motion, band_gestures=gestures, handedness="right")

    assert summary.calibrated_rotation is True
    assert summary.calibration_space == "world"
    assert summary.band_filled_frames == 15
    assert summary.gesture_alignment.matched_count == 3
    assert summary.gesture_alignment.target_30ms_met is True
    assert summary.gesture_alignment.max_abs_error_ms < 15.0

    # Check out-of-FOV frames received calibrated orientation & explicit source confidence
    for i in range(15, 30):
        obs = fused.frames[i].right
        assert obs is not None
        assert obs.occluded_visual is True
        assert obs.pose_source == "neural_band_imu"
        assert obs.depth_source == "band_prior"
        assert 0.20 <= obs.confidence <= 0.50
        assert obs.wrist_palm_world is not None
        ang_err = quaternion_angular_distance_deg(obs.wrist_palm_world.wrist_orientation_xyzw, gt_quats_world[i])
        assert ang_err < 1.0

    # Check pinch gestures landed on expected frames
    assert fused.frames[5].right is not None and fused.frames[5].right.band_gesture == "pinch"
    assert fused.frames[18].right is not None and fused.frames[18].right.band_gesture == "pinch"
    assert fused.frames[25].right is not None and fused.frames[25].right.band_gesture == "double_pinch"

    # Also test direct gesture aligner and SLERP interpolator
    q_mid, dt_mid = interpolate_band_orientation_xyzw(motion, int(0.5 * dt_us))
    assert q_mid is not None and dt_mid is not None
    assert quaternion_angular_distance_deg(slerp_quaternion_xyzw((0, 0, 0, 1), (0, 0, 0, 1), 0.5), (0, 0, 0, 1)) < 1e-6
    rep = align_band_gestures_to_frames([f.timestamp_us for f in frames], gestures)
    assert rep.target_30ms_met is True


def test_wilor_gracefully_skips_when_mano_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_mano = tmp_path / "empty_mano"
    empty_mano.mkdir()
    monkeypatch.setenv("MANO_MODEL_DIR", str(empty_mano))

    st = check_wilor_availability()
    assert st.available is False
    assert "MANO_RIGHT.pkl" in st.missing_mano_files
    assert "mano.is.tue.mpg.de" in st.setup_instructions

    backend = WiLoRHandBackend(WiLoRConfig(allow_skip=True))
    assert backend.is_available() is False
    res = backend.predict_sequence([np.zeros((64, 64, 3), dtype=np.uint8)], timestamps_us=[0])
    assert res.metadata["skipped"] is True
    assert res.num_frames == 1
    assert res.frames[0].left is None and res.frames[0].right is None

    strict_backend = WiLoRHandBackend(WiLoRConfig(allow_skip=False))
    with pytest.raises(WiLoRUnavailableError):
        strict_backend.predict_sequence([np.zeros((64, 64, 3), dtype=np.uint8)], timestamps_us=[0])


def test_synthetic_eval_benchmark_meets_all_targets() -> None:
    metrics = run_synthetic_hand_benchmark(num_frames=90, fps=30.0, seed=123)
    assert metrics["depth_anchoring"]["metric_depth_map_mae_cm"] < 2.0
    assert metrics["depth_anchoring"]["palm_width_prior_mae_cm"] < 5.0
    assert metrics["temporal_smoothing"]["one_euro_reduction_pct"] > 50.0
    assert metrics["temporal_smoothing"]["savgol_reduction_pct"] > 50.0
    assert metrics["short_occlusion_interp"]["wrist_pos_mae_mm"] < 25.0
    assert metrics["long_occlusion_band_fallback"]["unfilled_by_visual_interp"] == metrics["long_occlusion_band_fallback"]["gap_frames"]
    assert metrics["long_occlusion_band_fallback"]["filled_by_band_imu"] == metrics["long_occlusion_band_fallback"]["gap_frames"]
    assert metrics["long_occlusion_band_fallback"]["orientation_mae_deg"] < 5.0
    assert metrics["band_gesture_alignment"]["target_30ms_met"] is True
    assert metrics["band_gesture_alignment"]["max_abs_error_ms"] < 30.0

    depth_stats = compute_wrist_depth_stats([])
    assert depth_stats["count"] == 0


# --- Heavy Perception Tests (`.venv-perception/bin/pytest -m perception`) ---


@pytest.mark.perception
def test_mediapipe_real_model_download_and_inference() -> None:
    backend = MediaPipeHandBackend(MediaPipeConfig(running_mode="IMAGE"))
    if not backend.is_available():
        pytest.skip(backend.availability_reason())

    model_path = ensure_mediapipe_model()
    assert model_path.exists() and model_path.stat().st_size > 1_000_000

    # Run real inference on synthetic RGB frames + metric depth + camera poses
    h, w = 480, 640
    frames = [np.full((h, w, 3), 120, dtype=np.uint8) for _ in range(5)]
    depths = [np.full((h, w), 0.55, dtype=np.float32) for _ in range(5)]
    poses = [np.eye(4, dtype=np.float64) for _ in range(5)]
    res = backend.predict_sequence(frames, depths=depths, poses_T_world_cam=poses)

    assert res.backend_name == "mediapipe"
    assert res.num_frames == 5
    assert res.runtime_s > 0.0
    assert res.fps > 0.0
    assert res.metadata["used_metric_depth"] is True
    assert res.metadata["used_world_poses"] is True


@pytest.mark.perception
def test_mediapipe_real_hand_photo_detection_and_aria_export() -> None:
    from PIL import Image

    sample_path = Path.home() / ".cache" / "mnesis-datasets" / "mediapipe_samples" / "woman_hands.jpg"
    if not sample_path.is_file():
        pytest.skip(f"Sample hand image not cached at {sample_path}")

    backend = MediaPipeHandBackend(MediaPipeConfig(running_mode="VIDEO", smoothing_method="one_euro"))
    if not backend.is_available():
        pytest.skip(backend.availability_reason())

    img = np.asarray(Image.open(sample_path).convert("RGB"), dtype=np.uint8)
    h, w, _ = img.shape
    frames = [img for _ in range(6)]
    ts = [i * 33_333 for i in range(6)]
    depths = [np.full((h, w), 0.55, dtype=np.float32) for _ in range(6)]
    poses = [np.eye(4, dtype=np.float64) for _ in range(6)]

    res = backend.predict_sequence(frames, timestamps_us=ts, depths=depths, poses_T_world_cam=poses)
    assert res.detection_rate() >= 0.8
    rows = res.to_aria_mps_rows()
    assert len(rows) >= 5
    assert len(rows[0]) == 27
    # Verify metric depth anchoring produced plausible wrist depths around 0.55m
    depths_detected = [
        obs.wrist_depth_m
        for fr in res.frames
        for obs in (fr.left, fr.right)
        if obs is not None
    ]
    assert depths_detected and all(0.45 <= z <= 0.65 for z in depths_detected)
