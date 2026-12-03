"""Tests for ego-capture recorder, ChArUco camera calibration, and visual-IMU time sync.

Lightweight tests run under the default ``.venv/bin/pytest`` (no OpenCV required).
OpenCV ChArUco board rendering & end-to-end camera calibration tests are marked
``@pytest.mark.perception`` and run under ``.venv-perception/bin/pytest -m perception``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[3]
EGO_CAPTURE_DIR = ROOT_DIR / "apps" / "ego-capture"
LOCAL_MPS_DIR = ROOT_DIR / "apps" / "local-mps"
VDK_PY = ROOT_DIR / "repos" / "visor-kit" / "clients" / "python"

for _p in (str(ROOT_DIR), str(VDK_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_module(name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


recorder = _load_module("mnesis_ego_capture_recorder", EGO_CAPTURE_DIR / "recorder.py")
calib = _load_module("mnesis_local_mps_calib", LOCAL_MPS_DIR / "calib.py")
sync = _load_module("mnesis_local_mps_sync", LOCAL_MPS_DIR / "sync.py")

import visor_kit

from apps.shared.hud_theme import validate_hud_layout

# ---------------------------------------------------------------------------
# Helpers for synthetic video & mock Visor
# ---------------------------------------------------------------------------


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_tiny_mp4(path: Path, *, width: int = 160, height: int = 120, fps: int = 15, duration_s: float = 1.0) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={width}x{height}:rate={fps}:duration={duration_s}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(max(1, fps // 2)),
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30.0)
    return path


def _mp4_to_annex_b_packets(mp4_path: Path, *, width: int, height: int, fps: int) -> list[tuple[dict[str, Any], bytes]]:
    """Extract Annex-B H.264 NAL units from ``mp4_path`` as VDK ``camera.live`` (header, payload) tuples."""
    raw_h264 = mp4_path.with_suffix(".h264")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-c:v",
            "copy",
            "-bsf:v",
            "h264_mp4toannexb",
            str(raw_h264),
        ],
        check=True,
        capture_output=True,
        timeout=30.0,
    )
    data = raw_h264.read_bytes()
    # Split Annex-B stream on 0x000001 / 0x00000001 start codes
    starts: list[tuple[int, int]] = []
    i = 0
    n = len(data)
    while i + 2 < n:
        if data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1:
            sc_start = i - 1 if i > 0 and data[i - 1] == 0 else i
            starts.append((sc_start, i + 3))
            i += 3
        else:
            i += 1

    nals: list[bytes] = []
    for idx, (_sc, body_start) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else n
        nals.append(data[body_start:end])

    config_bytes = bytearray()
    frames: list[tuple[bytes, bool]] = []
    current = bytearray()
    pending = bytearray()
    is_key = False
    for nal in nals:
        if not nal:
            continue
        nal_type = nal[0] & 0x1F
        if nal_type in (7, 8) and not frames and not current:
            config_bytes += b"\x00\x00\x00\x01" + nal
        elif nal_type in (1, 5):
            if current:
                frames.append((bytes(current), is_key))
                current = bytearray()
                is_key = False
            current += pending + b"\x00\x00\x00\x01" + nal
            pending = bytearray()
            is_key = is_key or (nal_type == 5)
        else:
            pending += b"\x00\x00\x00\x01" + nal
    if current:
        frames.append((bytes(current), is_key))

    records: list[tuple[dict[str, Any], bytes]] = [
        (
            {
                "kind": "video",
                "codec": "video/avc",
                "ptsUs": 0,
                "config": True,
                "key": False,
                "width": width,
                "height": height,
            },
            bytes(config_bytes),
        )
    ]
    step_us = round(1_000_000 / fps)
    for idx, (payload, key) in enumerate(frames):
        records.append(
            (
                {
                    "kind": "video",
                    "codec": "video/avc",
                    "ptsUs": idx * step_us,
                    "config": False,
                    "key": key,
                },
                payload,
            )
        )
    return records


class _MockVisor:
    """In-memory VDK Visor stub supporting camera.live, motion/gesture topics, captures, HUD, and buzz."""

    def __init__(
        self,
        *,
        camera_records: list[tuple[dict[str, Any], bytes]] | None = None,
        glasses_motion: list[dict[str, Any]] | None = None,
        band_gestures: list[dict[str, Any]] | None = None,
        band_motion_error: visor_kit.VisorError | None = None,
        captures: list[dict[str, Any]] | None = None,
        import_uri_map: dict[str, str] | None = None,
    ) -> None:
        self.welcome = {
            "protocol": 1,
            "visor": "mock-test",
            "methods": [
                "glasses.status",
                "band.status",
                "band.buzz",
                "display.layout.show",
                "captures.list",
                "captures.import",
            ],
            "topics": ["glasses.motion", "band.motion", "band.gestures"],
            "feeds": ["camera.live"],
        }
        self._camera_records = camera_records or []
        self._glasses_motion = glasses_motion or []
        self._band_gestures = band_gestures or []
        self._band_motion_error = band_motion_error
        self._captures = captures or []
        self._import_uri_map = import_uri_map or {}
        self.hud_payloads: list[dict[str, Any]] = []
        self.buzz_calls: list[dict[str, Any]] = []
        self.closed = False

    def supports(self, name: str) -> bool:
        return any(name in self.welcome.get(k, []) for k in ("methods", "topics", "feeds"))

    async def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        if method == "glasses.status":
            return {"paired": True, "link": "connected", "model": "Mock Display", "battery": 85, "display": True}
        if method == "band.status":
            return {"paired": True, "link": "connected", "battery": 75, "shared": self._band_motion_error is None}
        if method == "band.buzz":
            self.buzz_calls.append(params)
            return None
        if method == "display.layout.show":
            self.hud_payloads.append(params)
            return None
        if method == "captures.list":
            return list(self._captures)
        if method == "captures.import":
            cid = params["id"]
            base = next((c for c in self._captures if c["id"] == cid), {"id": cid, "type": "video"})
            return {**base, "uri": self._import_uri_map[cid]}
        raise visor_kit.VisorError({"code": "unsupported", "message": f"Unknown method {method}"})

    async def feed(self, name: str, params: dict[str, Any] | None = None):
        assert name == "camera.live"
        for hdr, payload in self._camera_records:
            await asyncio.sleep(0.002)
            yield hdr, payload

    async def subscribe(self, topic: str, params: dict[str, Any] | None = None):
        if topic == "glasses.motion":
            for ev in self._glasses_motion:
                await asyncio.sleep(0.002)
                yield ev
            return
        if topic == "band.motion":
            if self._band_motion_error is not None:
                raise self._band_motion_error
            return
        if topic == "band.gestures":
            for ev in self._band_gestures:
                await asyncio.sleep(0.002)
                yield ev
            return
        raise visor_kit.VisorError({"code": "unsupported", "message": f"Unknown topic {topic}"})

    async def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Ego-Capture Recorder & Session Directory Tests (lightweight)
# ---------------------------------------------------------------------------


def test_annex_b_and_codec_and_adts_helpers() -> None:
    assert recorder.ensure_annex_b(b"\x00\x00\x00\x01\x67\x42") == b"\x00\x00\x00\x01\x67\x42"
    assert recorder.ensure_annex_b(b"\x00\x00\x01\x65\x88") == b"\x00\x00\x01\x65\x88"
    assert recorder.ensure_annex_b(b"\x67\x42") == b"\x00\x00\x00\x01\x67\x42"
    assert recorder.ensure_annex_b(b"") == b""

    assert recorder.codec_to_ffmpeg_format("video/hevc") == ("hevc", ".h265")
    assert recorder.codec_to_ffmpeg_format("video/avc") == ("h264", ".h264")

    adts = recorder.wrap_aac_adts(b"\x11\x22\x33", sample_rate=48000, channels=1)
    assert len(adts) == 10
    assert adts[0] == 0xFF and (adts[1] & 0xF0) == 0xF0


@pytest.mark.asyncio
async def test_record_live_session_with_mock_visor(tmp_path: Path) -> None:
    if not _ffmpeg_available():
        pytest.skip("ffmpeg/ffprobe not installed")

    src_mp4 = _make_tiny_mp4(tmp_path / "src.mp4", width=160, height=120, fps=15, duration_s=0.8)
    cam_records = _mp4_to_annex_b_packets(src_mp4, width=160, height=120, fps=15)
    assert len(cam_records) > 5

    gm_events = [
        {
            "time": 1_000_000_000 + i * 33_333_333,
            "accelerometer": {"x": 0.0, "y": -9.81, "z": 0.0},
            "gyroscope": {"x": 0.1 * i, "y": -0.05, "z": 0.02},
            "source": "glasses",
        }
        for i in range(10)
    ]
    gesture_events = [
        {"finger": "index", "action": "pinch", "derived": "tap", "time": 1733200000100},
        {"finger": "middle", "action": "pinch", "derived": "tap", "time": 1733200000400},
    ]

    mock_visor = _MockVisor(
        camera_records=cam_records,
        glasses_motion=gm_events,
        band_gestures=gesture_events,
        band_motion_error=visor_kit.VisorError({"code": "unsupported", "message": "not_shared"}),
    )

    session_dir = tmp_path / "live_session"
    cfg = recorder.CaptureConfig(
        output_dir=session_dir,
        session_id="test-live-001",
        quality="medium",
        frame_rate=15,
        glasses_motion_hz=30,
        band_motion_hz=30,
        duration_s=5.0,
        hud_interval_s=10.0,
    )
    summary = await recorder.record_live_session(cfg, visor=mock_visor)

    assert summary.remux_ok is True
    assert summary.video_path is not None and summary.video_path.is_file()
    assert summary.frame_count == len(cam_records) - 1  # excluding config record
    assert summary.glasses_motion_count == 10
    assert summary.band_motion_count == 0
    assert summary.band_gesture_count == 2

    ok, errs = recorder.validate_session_dir(session_dir)
    assert ok, f"Session validation errors: {errs}"

    meta = recorder.load_session(session_dir)
    assert meta["session_id"] == "test-live-001"
    assert meta["video"]["width"] == 160
    assert meta["video"]["height"] == 120
    assert meta["video"]["config_count"] == 1
    assert meta["streams"]["band_motion"]["status"] == "unsupported"

    frames = recorder.read_jsonl(session_dir / "frames.jsonl")
    assert len(frames) == summary.frame_count
    assert frames[0]["frame_idx"] == 0
    assert frames[0]["key"] is True
    assert frames[-1]["pts_us"] > frames[0]["pts_us"]

    # Every pushed HUD layout must comply with Phidias <=40 word redline
    assert len(mock_visor.hud_payloads) >= 2
    for layout_payload in mock_visor.hud_payloads:
        val = validate_hud_layout(layout_payload)
        assert val.ok, f"HUD violation: {val.violations}"
    assert len(mock_visor.buzz_calls) == 2


def test_import_from_video_and_cli_and_validation(tmp_path: Path) -> None:
    if not _ffmpeg_available():
        pytest.skip("ffmpeg/ffprobe not installed")

    src_mp4 = _make_tiny_mp4(tmp_path / "local_clip.mp4", width=192, height=144, fps=12, duration_s=1.0)
    imu_file = tmp_path / "imu.jsonl"
    imu_file.write_text(
        json.dumps({"time": 1000000000, "gyroscope": {"x": 0.1, "y": 0.2, "z": 0.3}}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "from_video_session"
    summary = recorder.import_from_video(src_mp4, out_dir, session_id="vid-test-01", imu_jsonl=imu_file)

    assert summary.source == "from_video"
    assert summary.frame_count >= 10
    assert summary.glasses_motion_count == 1
    assert (out_dir / "video.mp4").is_file()
    ok, errs = recorder.validate_session_dir(out_dir)
    assert ok, f"Validation failed: {errs}"

    frames = recorder.read_jsonl(out_dir / "frames.jsonl")
    pts = [r["pts_us"] for r in frames]
    assert pts == sorted(pts)

    # Also test CLI entrypoint --from-video --json
    cli_out = tmp_path / "cli_video_session"
    app_mod = _load_module("mnesis_ego_capture_app", EGO_CAPTURE_DIR / "app.py")
    rc = app_mod.main(["--from-video", str(src_mp4), "--output-dir", str(cli_out), "--json"])
    assert rc == 0
    ok_cli, errs_cli = recorder.validate_session_dir(cli_out)
    assert ok_cli, f"CLI validation failed: {errs_cli}"

    # Negative validation test: corrupt frames.jsonl count mismatch
    (cli_out / "frames.jsonl").write_text("", encoding="utf-8")
    ok_bad, errs_bad = recorder.validate_session_dir(cli_out)
    assert not ok_bad
    assert any("frame_count" in e for e in errs_bad)


@pytest.mark.asyncio
async def test_import_from_captures_with_mock_visor(tmp_path: Path) -> None:
    if not _ffmpeg_available():
        pytest.skip("ffmpeg/ffprobe not installed")

    cap_mp4 = _make_tiny_mp4(tmp_path / "glasses_native.mp4", width=160, height=120, fps=10, duration_s=0.6)
    mock_visor = _MockVisor(
        captures=[
            {"id": "photo-1", "type": "photo", "time": 100, "size": 1024},
            {"id": "video-2", "type": "video", "time": 200, "size": cap_mp4.stat().st_size},
        ],
        import_uri_map={"video-2": f"file://{cap_mp4}"},
    )

    out_dir = tmp_path / "capture_import_session"
    summary = await recorder.import_from_captures(out_dir, visor=mock_visor, push_hud=True)
    assert summary.source == "from_captures"
    assert summary.frame_count >= 5
    ok, errs = recorder.validate_session_dir(out_dir)
    assert ok, f"Capture import validation errors: {errs}"
    meta = recorder.load_session(out_dir)
    assert meta["extra"]["capture"]["id"] == "video-2"


# ---------------------------------------------------------------------------
# 2. Calibration Schema, Prior & Board HTML Tests (lightweight)
# ---------------------------------------------------------------------------


def test_estimate_prior_intrinsics_and_schema_roundtrip(tmp_path: Path) -> None:
    prior_portrait = calib.estimate_prior_intrinsics(1080, 1920)
    assert prior_portrait.source == "estimated_prior"
    assert prior_portrait.reprojection_error is None
    assert prior_portrait.cx == pytest.approx(540.0)
    assert prior_portrait.cy == pytest.approx(960.0)
    assert prior_portrait.fx == pytest.approx(prior_portrait.fy)
    assert 800.0 < prior_portrait.fx < 1600.0
    assert len(prior_portrait.dist) == 5

    prior_hfov = calib.estimate_prior_intrinsics(1280, 720, hfov_deg=90.0)
    assert prior_hfov.fx == pytest.approx(640.0, rel=1e-4)

    out_json = tmp_path / "display_camera_calibration.json"
    calib.save_calibration(prior_portrait, out_json)
    loaded = calib.load_calibration(out_json)
    assert loaded.source == "estimated_prior"
    assert loaded.width == 1080 and loaded.height == 1920
    assert np.allclose(loaded.k_matrix(), prior_portrait.k_matrix())

    # Validate charuco dict schema checks
    good_charuco = {
        "K": [[1100.0, 0.0, 540.0], [0.0, 1100.0, 960.0], [0.0, 0.0, 1.0]],
        "dist": [-0.08, 0.02, 0.0, 0.0, 0.0],
        "width": 1080,
        "height": 1920,
        "reprojection_error": 0.41,
        "source": "charuco",
    }
    ok, errs = calib.validate_calibration_dict(good_charuco)
    assert ok, f"Unexpected errors: {errs}"

    bad_charuco = {**good_charuco, "reprojection_error": None}
    ok_bad, errs_bad = calib.validate_calibration_dict(bad_charuco)
    assert not ok_bad
    assert any("reprojection_error" in e for e in errs_bad)

    bad_source = {**good_charuco, "source": "unknown"}
    ok_src, _ = calib.validate_calibration_dict(bad_source)
    assert not ok_src


def test_charuco_board_config_and_html_renderer() -> None:
    cfg = calib.CharucoBoardConfig(squares_x=7, squares_y=5, square_length_m=0.030, marker_length_m=0.022)
    html = calib.render_board_html("charuco_board.png", cfg)
    assert "ChArUco 7×5" in html
    assert "DICT_4X4_50" in html
    assert "requestFullscreen" in html
    assert "charuco_board.png" in html

    with pytest.raises(ValueError, match="strictly smaller"):
        calib.CharucoBoardConfig(square_length_m=0.020, marker_length_m=0.025).validate()


# ---------------------------------------------------------------------------
# 3. Visual-IMU Time Synchronization Tests (lightweight, <5 ms error)
# ---------------------------------------------------------------------------


def _synthetic_omega_3d(t: np.ndarray) -> np.ndarray:
    """Rich, non-periodic 3D rotational motion (rad/s) mimicking head turns & nods."""
    wx = (
        0.9 * np.exp(-0.5 * ((t - 2.3) / 0.28) ** 2)
        - 1.3 * np.exp(-0.5 * ((t - 5.8) / 0.22) ** 2)
        + 0.7 * np.sin(2.0 * math.pi * 0.43 * t) * np.exp(-0.5 * ((t - 9.2) / 1.4) ** 2)
        + 1.1 * np.exp(-0.5 * ((t - 13.7) / 0.30) ** 2)
    )
    wy = (
        1.5 * np.exp(-0.5 * ((t - 3.9) / 0.25) ** 2)
        + 0.8 * np.exp(-0.5 * ((t - 7.6) / 0.35) ** 2)
        - 1.4 * np.exp(-0.5 * ((t - 11.4) / 0.20) ** 2)
        + 0.9 * np.exp(-0.5 * ((t - 16.1) / 0.27) ** 2)
    )
    wz = (
        0.6 * np.exp(-0.5 * ((t - 4.7) / 0.30) ** 2)
        + 1.2 * np.exp(-0.5 * ((t - 8.5) / 0.24) ** 2)
        - 0.8 * np.exp(-0.5 * ((t - 14.9) / 0.32) ** 2)
    )
    return np.stack([wx, wy, wz], axis=1)


@pytest.mark.parametrize("true_offset_s", [0.137, -0.243, 0.0, 0.512])
def test_sync_recovers_known_offset_under_5ms(true_offset_s: float) -> None:
    rng = np.random.default_rng(42)
    # Visual sampled at 30 Hz, IMU at 100 Hz
    t_vis = np.arange(0.0, 18.0, 1.0 / 30.0)
    t_imu = np.arange(0.0, 18.0, 1.0 / 100.0)

    # Arbitrary fixed extrinsic rotation between camera and IMU frames (magnitude is invariant!)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1

    vis_omega = _synthetic_omega_3d(t_vis) + rng.normal(0.0, 0.015, size=(len(t_vis), 3))
    # Physical time for IMU sample at t_imu is t_vis = t_imu + true_offset_s
    imu_omega_cam = _synthetic_omega_3d(t_imu + true_offset_s)
    imu_gyro = (imu_omega_cam @ q.T) + rng.normal(0.0, 0.01, size=(len(t_imu), 3))

    res = sync.estimate_time_offset(t_vis, vis_omega, t_imu, imu_gyro, max_offset_s=1.5)
    err_ms = abs(res.offset_s - true_offset_s) * 1000.0

    assert res.reliable is True
    assert res.correlation > 0.95
    assert err_ms < 5.0, f"Time sync error {err_ms:.3f} ms >= 5.0 ms (est={res.offset_s:.6f}, true={true_offset_s:.6f})"


def test_sync_handles_disjoint_clock_epochs_under_5ms() -> None:
    t_vis = np.arange(0.0, 18.0, 1.0 / 24.0)
    epoch_base = 1_733_200_000.0
    true_sub_offset = -0.083
    true_total_offset = -epoch_base + true_sub_offset
    t_imu = epoch_base + np.arange(0.0, 18.0, 1.0 / 60.0)

    vis_omega = _synthetic_omega_3d(t_vis)
    imu_gyro = _synthetic_omega_3d(t_imu + true_total_offset)

    res = sync.estimate_time_offset(t_vis, vis_omega, t_imu, imu_gyro, max_offset_s=1.0)
    err_ms = abs(res.offset_s - true_total_offset) * 1000.0
    assert res.reliable is True
    assert err_ms < 5.0, f"Disjoint-epoch error {err_ms:.3f} ms >= 5.0 ms"

    aligned = res.apply_to_imu_timestamps(t_imu)
    assert abs(aligned[0] - true_sub_offset) * 1000.0 < 5.0


def test_sync_recovers_offset_and_linear_drift_under_5ms() -> None:
    # 24-second signal with rich excitation across all windows
    t_vis = np.arange(0.0, 24.0, 1.0 / 30.0)
    t_imu = np.arange(0.0, 24.0, 1.0 / 100.0)
    true_offset = 0.162
    true_drift = 0.004  # 4000 ppm clock drift (~96 ms over 24 s)

    def _rich_signal(t: np.ndarray) -> np.ndarray:
        wx = np.zeros_like(t)
        wy = np.zeros_like(t)
        for center, amp, width in (
            (1.8, 1.3, 0.22),
            (4.1, 1.6, 0.19),
            (6.9, 1.2, 0.25),
            (9.4, 1.7, 0.18),
            (12.2, 1.4, 0.21),
            (15.1, 1.8, 0.20),
            (17.9, 1.3, 0.23),
            (20.6, 1.6, 0.19),
            (22.4, 1.5, 0.20),
        ):
            wx += amp * np.exp(-0.5 * ((t - center) / width) ** 2)
            wy += 0.5 * amp * np.exp(-0.5 * ((t - (center + 0.35)) / width) ** 2)
        return np.stack([wx, wy, np.zeros_like(t)], axis=1)

    t_ref = float(t_imu[0])
    t_imu_true_vis = t_imu + true_offset + true_drift * (t_imu - t_ref)

    vis_omega = _rich_signal(t_vis)
    imu_gyro = _rich_signal(t_imu_true_vis)

    res = sync.estimate_time_offset(
        t_vis,
        vis_omega,
        t_imu,
        imu_gyro,
        max_offset_s=1.0,
        estimate_drift=True,
        num_drift_windows=6,
    )
    assert res.reliable is True
    assert len(res.window_offsets) >= 3
    assert abs(res.offset_s - true_offset) * 1000.0 < 5.0
    assert abs(res.drift - true_drift) < 1e-3

    # Verify worst-case timestamp error across the entire 24s span is < 5 ms
    aligned = res.apply_to_imu_timestamps(t_imu)
    max_err_ms = float(np.max(np.abs(aligned - t_imu_true_vis))) * 1000.0
    assert max_err_ms < 5.0, f"Max drift-corrected alignment error {max_err_ms:.2f} ms >= 5.0 ms"


def test_sync_from_integrated_poses_and_jsonl(tmp_path: Path) -> None:
    def _rodrigues(rotvec: np.ndarray) -> np.ndarray:
        theta = float(np.linalg.norm(rotvec))
        if theta < 1e-9:
            return np.eye(3, dtype=np.float64)
        k = rotvec / theta
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
        return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)

    dt = 1.0 / 30.0
    t_vis = np.arange(0.0, 18.0, dt)
    omega_true = _synthetic_omega_3d(t_vis)

    # Integrate angular velocity into 4x4 T_world_cam poses
    poses = np.zeros((len(t_vis), 4, 4), dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    poses[0] = np.eye(4, dtype=np.float64)
    for i in range(len(t_vis) - 1):
        R = R @ _rodrigues(0.5 * (omega_true[i] + omega_true[i + 1]) * dt)
        poses[i + 1] = np.eye(4, dtype=np.float64)
        poses[i + 1, :3, :3] = R

    mid_ts, vis_ang_vel = sync.angular_velocity_from_poses(t_vis, poses)
    assert len(mid_ts) == len(t_vis) - 1

    true_offset = -0.118
    t_imu = np.arange(0.0, 18.0, 1.0 / 60.0)
    imu_gyro = _synthetic_omega_3d(t_imu + true_offset)

    gm_path = tmp_path / "glasses_motion.jsonl"
    with gm_path.open("w", encoding="utf-8") as fh:
        for t_s, g in zip(t_imu, imu_gyro):
            fh.write(
                json.dumps(
                    {
                        "time": round(t_s * 1e9),
                        "gyroscope": {"x": float(g[0]), "y": float(g[1]), "z": float(g[2])},
                    }
                )
                + "\n"
            )

    loaded_t, loaded_g = sync.load_imu_gyro_from_jsonl(gm_path)
    res = sync.estimate_time_offset(mid_ts, vis_ang_vel, loaded_t, loaded_g, max_offset_s=1.0)
    assert res.reliable is True
    assert abs(res.offset_s - true_offset) * 1000.0 < 5.0


def test_sync_unexcited_signal_is_unreliable() -> None:
    t = np.linspace(0.0, 5.0, 100)
    zeros = np.zeros((100, 3), dtype=np.float64)
    res = sync.estimate_time_offset(t, zeros, t, zeros)
    assert res.reliable is False


# ---------------------------------------------------------------------------
# 4. Heavy OpenCV ChArUco Calibration Tests (@pytest.mark.perception)
# ---------------------------------------------------------------------------


@pytest.mark.perception
def test_charuco_board_generation_and_synthetic_calibration_e2e(tmp_path: Path) -> None:
    import cv2

    board_cfg = calib.CharucoBoardConfig(
        squares_x=7,
        squares_y=5,
        square_length_m=0.030,
        marker_length_m=0.022,
        dictionary="DICT_4X4_50",
    )
    board_dir = tmp_path / "board"
    paths = calib.generate_charuco_board(board_dir, board_config=board_cfg, width_px=1400, height_px=1000, margin_px=0)
    assert paths["png"].is_file() and paths["png"].stat().st_size > 1000
    assert paths["html"].is_file() and "data:image/png;base64," in paths["html"].read_text(encoding="utf-8")
    assert paths["json"].is_file()

    # Render tight board texture (margin=0) so pixel coordinates map linearly to board metric coordinates
    tex_w, tex_h = 1400, 1000
    board_img = calib.render_charuco_board_image(board_cfg, width_px=tex_w, height_px=tex_h, margin_px=0)
    board_w_m = board_cfg.squares_x * board_cfg.square_length_m
    board_h_m = board_cfg.squares_y * board_cfg.square_length_m
    src_corners_px = np.array(
        [[0.0, 0.0], [tex_w, 0.0], [tex_w, tex_h], [0.0, tex_h]],
        dtype=np.float32,
    )
    src_corners_3d = np.array(
        [[0.0, 0.0, 0.0], [board_w_m, 0.0, 0.0], [board_w_m, board_h_m, 0.0], [0.0, board_h_m, 0.0]],
        dtype=np.float64,
    )

    img_w, img_h = 640, 480
    K_gt = np.array([[620.0, 0.0, 320.0], [0.0, 620.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_gt = np.zeros(5, dtype=np.float64)

    # Synthesize 14 tilted/rotated views of the ChArUco board
    pose_specs = [
        ((0.25, 0.10, 0.05), (-0.11, -0.08, 0.42)),
        ((-0.25, 0.15, -0.05), (-0.10, -0.07, 0.44)),
        ((0.15, -0.28, 0.08), (-0.12, -0.08, 0.45)),
        ((-0.18, -0.25, -0.10), (-0.09, -0.07, 0.43)),
        ((0.35, 0.0, 0.12), (-0.11, -0.08, 0.48)),
        ((-0.35, 0.05, -0.12), (-0.10, -0.07, 0.46)),
        ((0.05, 0.35, 0.18), (-0.11, -0.08, 0.47)),
        ((0.0, -0.35, -0.18), (-0.10, -0.07, 0.47)),
        ((0.28, 0.24, 0.25), (-0.12, -0.06, 0.50)),
        ((-0.26, -0.22, -0.22), (-0.09, -0.09, 0.49)),
        ((0.22, -0.30, 0.30), (-0.11, -0.07, 0.52)),
        ((-0.24, 0.28, -0.28), (-0.10, -0.08, 0.51)),
        ((0.12, 0.18, -0.06), (-0.13, -0.06, 0.39)),
        ((-0.12, -0.18, 0.06), (-0.08, -0.09, 0.40)),
    ]

    frames: list[np.ndarray] = []
    for rvec_t, tvec_t in pose_specs:
        rvec = np.array(rvec_t, dtype=np.float64).reshape(3, 1)
        tvec = np.array(tvec_t, dtype=np.float64).reshape(3, 1)
        proj, _ = cv2.projectPoints(src_corners_3d, rvec, tvec, K_gt, dist_gt)
        dst_corners_px = proj.reshape(4, 2).astype(np.float32)
        H = cv2.getPerspectiveTransform(src_corners_px, dst_corners_px)
        warped = cv2.warpPerspective(
            board_img,
            H,
            (img_w, img_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=180,
        )
        frames.append(cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR))

    # Write frames to an MP4 and run calibrate_from_video end-to-end
    cal_video = tmp_path / "charuco_calib.mp4"
    writer = cv2.VideoWriter(str(cal_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (img_w, img_h))
    assert writer.isOpened()
    for f in frames:
        writer.write(f)
    writer.release()

    out_json = tmp_path / "display_camera_calibration.json"
    result = calib.calibrate_from_video(
        cal_video,
        output_path=out_json,
        board_config=board_cfg,
        frame_stride=1,
        min_corners=6,
        min_views=5,
        fallback_prior=False,
    )

    assert out_json.is_file()
    ok, errs = calib.validate_calibration_dict(json.loads(out_json.read_text(encoding="utf-8")))
    assert ok, f"Calibration JSON schema errors: {errs}"
    assert result.source == "charuco"
    assert result.reprojection_error is not None and result.reprojection_error < 1.5
    assert result.num_frames_used >= 8
    assert abs(result.fx - 620.0) / 620.0 < 0.05
    assert abs(result.fy - 620.0) / 620.0 < 0.05
    assert abs(result.cx - 320.0) < 20.0
    assert abs(result.cy - 240.0) < 20.0


@pytest.mark.perception
def test_charuco_video_fallback_to_estimated_prior(tmp_path: Path) -> None:
    import cv2

    blank_video = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(blank_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(8):
        writer.write(np.full((240, 320, 3), 128, dtype=np.uint8))
    writer.release()

    out_json = tmp_path / "fallback_calib.json"
    result = calib.calibrate_from_video(blank_video, output_path=out_json, frame_stride=1, fallback_prior=True)
    assert result.source == "estimated_prior"
    assert result.reprojection_error is None
    assert out_json.is_file()
