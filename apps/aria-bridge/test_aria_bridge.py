"""Comprehensive unit tests for Project Aria MPS Compatibility Bridge (`apps/aria-bridge`)."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
VDK_PY = ROOT_DIR / "repos" / "visor-kit" / "clients" / "python"
APP_DIR = Path(__file__).resolve().parent
GSPLAT_DIR = ROOT_DIR / "apps" / "gsplat-scanner"
for _p in (str(ROOT_DIR), str(VDK_PY), str(GSPLAT_DIR), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_local_module(name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bridge_app = _load_local_module("aria_bridge_app", APP_DIR / "app.py")
from quality_gate import (
    SphericalCoverageGrid,
    evaluate_frame,
    export_nerfstudio_dataset,
    make_synthetic_frame,
)
from vrs_mps_bridge import (
    CLOSED_LOOP_TRAJECTORY_COLUMNS,
    HAND_TRACKING_RESULTS_COLUMNS,
    OPEN_LOOP_TRAJECTORY_COLUMNS,
    QUALITY_TIER_LEGACY_SFM_DEPTHCRAFTER,
    QUALITY_TIER_LOCAL_MPS,
    SEMIDENSE_POINTS_COLUMNS,
    WRIST_AND_PALM_POSES_COLUMNS,
    HandPoseFrame,
    HandSideSample,
    Point3DSample,
    build_demo_session,
    build_local_mps_session,
    canonical_quality_tier,
    export_aria_mps_bundle,
    is_tier2_quality,
    load_gsplat_scanner_session,
    load_vdk_session,
    rotation_matrix_to_quaternion_xyzw,
    validate_aria_mps_bundle,
)

from apps.shared.hud_theme import MAX_WORDS_PER_SCREEN, validate_hud_layout


class _MockVisor:
    """Async Visor double capturing display & haptic RPC calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.welcome = {"methods": ["display.layout.show", "display.cards.set", "band.buzz"]}

    def supports(self, name: str) -> bool:
        return name in self.welcome["methods"]

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((method, params))
        return {"ok": True}


def test_demo_export_exact_aria_mps_column_parity(tmp_path: Path) -> None:
    session = build_demo_session(session_id="test-demo-01", num_frames=10)
    report = export_aria_mps_bundle(session, tmp_path)
    validation = validate_aria_mps_bundle(tmp_path)

    assert validation.ok, f"Validation failed: {validation.errors}"
    assert report.frame_count == 10
    assert report.band_event_count == 10
    assert report.point_count == 24
    assert not (tmp_path / "mps" / "eye_gaze").exists()

    with (tmp_path / "mps" / "slam" / "closed_loop_trajectory.csv").open(encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = tuple(next(reader))
        rows = list(reader)
    assert header == CLOSED_LOOP_TRAJECTORY_COLUMNS
    assert len(header) == 20
    assert len(rows) == 10

    with (tmp_path / "mps" / "slam" / "open_loop_trajectory.csv").open(encoding="utf-8") as fh:
        reader = csv.reader(fh)
        assert tuple(next(reader)) == OPEN_LOOP_TRAJECTORY_COLUMNS
        assert len(list(reader)) == 10

    with (tmp_path / "mps" / "hand_tracking" / "wrist_and_palm_poses.csv").open(encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header_h = tuple(next(reader))
        rows_h = list(reader)
    assert header_h == WRIST_AND_PALM_POSES_COLUMNS
    assert len(header_h) == 27
    assert len(rows_h) == 10

    with gzip.open(tmp_path / "mps" / "slam" / "semidense_points.csv.gz", "rt", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        assert tuple(next(reader)) == SEMIDENSE_POINTS_COLUMNS
        assert len(list(reader)) == 24


def test_online_calibration_jsonl_and_manifests(tmp_path: Path) -> None:
    session = build_demo_session(num_frames=8)
    export_aria_mps_bundle(session, tmp_path)

    calib_lines = (tmp_path / "mps" / "slam" / "online_calibration.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(calib_lines) == 3
    first = json.loads(calib_lines[0])
    assert first["CameraCalibrations"][0]["Label"] == "camera-rgb"
    assert first["CameraCalibrations"][0]["ConfigData"]["ImageWidth"] == 1920
    assert first["ImuCalibrations"][0]["Label"] == "imu-glasses"
    assert first["ImageSizes"] == [[1920, 1080]]
    assert first["ReadoutTimesSec"][0][0] == 0

    diff = json.loads((tmp_path / "aria_gen2_field_diff.json").read_text(encoding="utf-8"))
    assert diff["can_submit_to_meta_cloud_mps"] is False
    assert any(c["fidelity_status"] == "hardware_absent" for c in diff["field_comparisons"])
    assert "right_eye_600x600_additive_waveguide_hud" in diff["display_exclusive_capabilities"]

    ego = json.loads((tmp_path / "ego_manifest.json").read_text(encoding="utf-8"))
    assert ego["sensor_availability"]["eye_gaze"] == "hardware_absent"
    assert ego["sensor_availability"]["slam_cv_cameras"] == 0

    rerun = json.loads((tmp_path / "rerun_ingest_manifest.json").read_text(encoding="utf-8"))
    assert len(rerun["frame_index"]) == 8
    assert "closed_loop_trajectory" in rerun["streams"]


def test_import_gsplat_scanner_export_directory(tmp_path: Path) -> None:
    scan_dir = tmp_path / "gsplat_scan"
    aria_dir = tmp_path / "aria_out"

    grid = SphericalCoverageGrid()
    for idx, yaw in enumerate((15.0, 45.0, 75.0, 105.0, 135.0)):
        img = make_synthetic_frame(sharp=True, seed=idx + 1)
        rep = evaluate_frame(img, angular_vel_rad_s=0.25)
        grid.record_frame(yaw_deg=yaw, pitch_deg=10.0, quality=rep)
    export_nerfstudio_dataset(scan_dir, grid)

    # Also drop a Neural Band JSONL alongside the scan
    (scan_dir / "band_log.jsonl").write_text(
        json.dumps({"tracking_timestamp_us": 100_000, "handedness": "right", "finger": "index", "action": "pinch"})
        + "\n",
        encoding="utf-8",
    )

    session = load_gsplat_scanner_session(scan_dir)
    assert session.source_type == "gsplat_scanner"
    assert session.quality_tier == "tier2_display_sfm_depthcrafter"
    assert len(session.frames) == 5
    assert len(session.band_samples) == 1

    export_report = export_aria_mps_bundle(session, aria_dir)
    validation = validate_aria_mps_bundle(aria_dir)
    assert validation.ok, f"Validation errors: {validation.errors}"
    assert export_report.frame_count == 5
    assert export_report.point_count == 5


def test_import_visor_vdk_session_json(tmp_path: Path) -> None:
    vdk_json = tmp_path / "vdk_session.json"
    vdk_payload = {
        "session_id": "vdk-live-09",
        "camera": {"width": 1920, "height": 1080, "fx": 1220.0, "fy": 1220.0},
        "glasses_motion": [
            {
                "tracking_timestamp_us": 100_000,
                "accelerometer": [0.1, 0.0, 9.81],
                "gyroscope": [0.01, -0.02, 0.15],
                "orientation": [0.0, 0.0, 0.0, 1.0],
            },
            {
                "tracking_timestamp_us": 200_000,
                "accelerometer": [0.2, -0.05, 9.81],
                "gyroscope": [0.02, -0.01, 0.18],
                "orientation": [0.0, 0.0, 0.05, 0.9987],
            },
        ],
        "frames": [
            {"tracking_timestamp_us": 100_000, "file_path": "frames/f001.jpg"},
            {"tracking_timestamp_us": 200_000, "file_path": "frames/f002.jpg"},
            {"tracking_timestamp_us": 300_000, "file_path": "frames/f003.jpg"},
        ],
        "band_events": [
            {
                "tracking_timestamp_us": 150_000,
                "handedness": "left",
                "finger": "index",
                "gesture": "pinch",
                "derived": "episode_start",
            }
        ],
    }
    vdk_json.write_text(json.dumps(vdk_payload), encoding="utf-8")

    session = load_vdk_session(vdk_json)
    assert session.source_type == "visor_vdk"
    assert len(session.frames) == 3
    assert len(session.glasses_imu) == 2
    assert session.band_samples[0].handedness == "left"

    out_dir = tmp_path / "vdk_mps_out"
    export_aria_mps_bundle(session, out_dir)
    validation = validate_aria_mps_bundle(out_dir)
    assert validation.ok, validation.errors

    # Verify left hand confidence > 0 and right hand confidence == -1.0
    with (out_dir / "mps" / "hand_tracking" / "wrist_and_palm_poses.csv").open(encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    assert float(row["left_tracking_confidence"]) > 0.0
    assert float(row["right_tracking_confidence"]) == -1.0


def test_rotation_matrix_to_quaternion_is_unit_length() -> None:
    theta = np.deg2rad(60.0)
    rot_z = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    q = rotation_matrix_to_quaternion_xyzw(rot_z)
    assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-6
    assert abs(q[2] - np.sin(theta / 2.0)) < 1e-6
    assert abs(q[3] - np.cos(theta / 2.0)) < 1e-6


def test_hud_and_briefing_card_obey_40_word_redline(tmp_path: Path) -> None:
    session = build_demo_session(num_frames=6)
    report = export_aria_mps_bundle(session, tmp_path)
    validation = validate_aria_mps_bundle(tmp_path)

    progress_hud = bridge_app.build_progress_hud("导出中", 0.5, "6 帧 · 6 腕带")
    completion_hud = bridge_app.build_completion_hud(report, validation)
    card_payload = bridge_app.build_session_briefing_card(report, validation)

    for name, payload in (
        ("progress_hud", progress_hud),
        ("completion_hud", completion_hud),
        ("briefing_card", card_payload),
    ):
        res = validate_hud_layout(payload, max_words=MAX_WORDS_PER_SCREEN)
        assert res.ok, f"{name} violated HUD redlines: {res.violations}"
        assert res.word_count <= MAX_WORDS_PER_SCREEN


@pytest.mark.asyncio
async def test_run_bridge_pushes_hud_card_and_haptic(tmp_path: Path) -> None:
    mock_visor = _MockVisor()
    result = await bridge_app.run_bridge(
        mode="fake",
        port=8099,
        serial=None,
        network_url=None,
        network_token=None,
        input_dir=None,
        output_dir=tmp_path / "mps_bundle",
        num_frames=8,
        dry_run=False,
        visor_client=mock_visor,
    )

    assert result["validation"]["ok"] is True
    assert result["buzzed"] is True
    methods = [m for m, _ in mock_visor.calls]
    assert methods == ["display.layout.show", "display.cards.set", "display.layout.show", "band.buzz"]


def test_cli_arg_resolution() -> None:
    parser = bridge_app.build_arg_parser()

    demo_args = parser.parse_args(["--demo", "--port", "8099"])
    assert bridge_app.resolve_mode(demo_args) == "fake"
    assert demo_args.port == 8099

    adb_args = parser.parse_args(["--adb", "--serial", "3A231FDJG0008A"])
    assert bridge_app.resolve_mode(adb_args) == "adb"
    assert adb_args.serial == "3A231FDJG0008A"


def test_build_local_mps_session_tier2_and_21kp_hands(tmp_path: Path) -> None:
    assert canonical_quality_tier(QUALITY_TIER_LEGACY_SFM_DEPTHCRAFTER) == QUALITY_TIER_LOCAL_MPS
    assert is_tier2_quality(QUALITY_TIER_LOCAL_MPS) is True
    assert is_tier2_quality(QUALITY_TIER_LEGACY_SFM_DEPTHCRAFTER) is True

    poses = np.repeat(np.eye(4)[None, :, :], 4, axis=0)
    for idx in range(4):
        poses[idx, :3, 3] = [0.1 * idx, 0.0, 1.5]
    timestamps = [100_000 * (i + 1) for i in range(4)]
    lms = tuple((0.01 * j, -0.02, 0.4 + 0.005 * j) for j in range(21))
    hand_frames = [
        HandPoseFrame(
            tracking_timestamp_us=timestamps[0],
            right=HandSideSample(
                confidence=0.92,
                wrist_position_device=(0.1, -0.1, 0.4),
                palm_position_device=(0.12, -0.08, 0.45),
                palm_normal_device=(0.0, 0.0, 1.0),
                wrist_normal_device=(0.0, 1.0, 0.0),
                landmarks_21_device=lms,
            ),
        )
    ]

    session = build_local_mps_session(
        session_id="local-mps-test",
        timestamps_us=timestamps,
        poses_t_world_cam=poses,
        frame_paths=[f"frames/f{i}.png" for i in range(4)],
        hand_poses=hand_frames,
        points_3d=[Point3DSample(uid=1, position_world=(0.0, 0.0, 2.0))],
        pose_source="local_mps_da3_ba",
    )
    assert session.quality_tier == QUALITY_TIER_LOCAL_MPS
    report = export_aria_mps_bundle(session, tmp_path)
    validation = validate_aria_mps_bundle(tmp_path)
    assert validation.ok, validation.errors
    assert "hand_tracking_results" in report.files

    with (tmp_path / "mps" / "hand_tracking" / "hand_tracking_results.csv").open(encoding="utf-8") as fh:
        header = tuple(next(csv.reader(fh)))
    assert header == HAND_TRACKING_RESULTS_COLUMNS
    assert len(header) == 155

    ego = json.loads((tmp_path / "ego_manifest.json").read_text(encoding="utf-8"))
    assert ego["quality_tier"] == QUALITY_TIER_LOCAL_MPS
    assert ego["canonical_quality_tier"] == QUALITY_TIER_LOCAL_MPS
