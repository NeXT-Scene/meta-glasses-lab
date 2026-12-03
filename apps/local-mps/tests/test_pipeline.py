"""Unit and perception integration tests for Mnesis Local MPS pipeline."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[3]
LOCAL_MPS_DIR = ROOT_DIR / "apps" / "local-mps"
ARIA_BRIDGE_DIR = ROOT_DIR / "apps" / "aria-bridge"
GSPLAT_DIR = ROOT_DIR / "apps" / "gsplat-scanner"
VDK_PY = ROOT_DIR / "repos" / "visor-kit" / "clients" / "python"
for _p in (str(ROOT_DIR), str(VDK_PY), str(GSPLAT_DIR), str(ARIA_BRIDGE_DIR), str(LOCAL_MPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_local_module(name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


from geometry.base import GeometryBackend, GeometryResult
from ingest import filter_and_select_keyframes, ingest_ego_capture
from pipeline import (
    PipelineConfig,
    run_local_mps_pipeline,
    verify_with_official_projectaria_tools,
)
from quality_gate import make_synthetic_frame
from vrs_mps_bridge import (
    QUALITY_TIER_LOCAL_MPS,
    HandPoseFrame,
    HandSideSample,
    validate_aria_mps_bundle,
)

from apps.shared.hud_theme import MAX_WORDS_PER_SCREEN, validate_hud_layout

local_mps_app = _load_local_module("local_mps_app", LOCAL_MPS_DIR / "app.py")


class _SyntheticGeometryBackend(GeometryBackend):
    """Deterministic synthetic geometry backend for fast unit testing in main `.venv`."""

    name = "synthetic_test_geom"
    license_name = "Apache-2.0"
    commercial_ok = True
    is_metric = True

    def run(
        self,
        frames: list[np.ndarray],
        intrinsics_hint: np.ndarray | None = None,
    ) -> GeometryResult:
        n = len(frames)
        h, w = frames[0].shape[:2]
        k = (
            intrinsics_hint.copy()
            if intrinsics_hint is not None
            else np.array([[w * 0.8, 0.0, w * 0.5], [0.0, w * 0.8, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        )
        poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
        for i in range(n):
            angle = 0.08 * i
            poses[i, :3, :3] = np.array(
                [
                    [math.cos(angle), -math.sin(angle), 0.0],
                    [math.sin(angle), math.cos(angle), 0.0],
                    [0.0, 0.0, 1.0],
                ]
            )
            poses[i, :3, 3] = [0.12 * i, 0.04 * math.sin(angle), 1.5]

        depths = np.full((n, h, w), 2.0, dtype=np.float32)
        confs = np.full((n, h, w), 0.9, dtype=np.float32)
        return GeometryResult(
            poses_T_world_cam=poses,
            intrinsics=k,
            depths=depths,
            confidences=confs,
            is_metric=True,
            runtime_s=0.01,
            peak_mem_gb=0.1,
            metadata={"backend": self.name},
        )


class _MockVisor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.welcome = {"methods": ["display.layout.show", "display.cards.set", "band.buzz"]}

    def supports(self, name: str) -> bool:
        return name in self.welcome["methods"]

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((method, params))
        return {"ok": True}


def _make_image_dir(root: Path, count: int = 6) -> Path:
    img_dir = root / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        img = make_synthetic_frame(width=160, height=120, sharp=True, seed=idx + 10)
        img.save(img_dir / f"frame_{idx + 1:04d}.png")
    return img_dir


def test_ingest_sharpness_filter_rejects_blurry_frames() -> None:
    frames = [
        np.asarray(make_synthetic_frame(sharp=True, seed=1)),
        np.asarray(make_synthetic_frame(sharp=False, seed=2)),
        np.asarray(make_synthetic_frame(sharp=True, seed=3)),
        np.asarray(make_synthetic_frame(sharp=False, seed=4)),
        np.asarray(make_synthetic_frame(sharp=True, seed=5)),
        np.asarray(make_synthetic_frame(sharp=True, seed=6)),
    ]
    ts = [100_000 * (i + 1) for i in range(len(frames))]
    kept_imgs, kept_meta, rejected = filter_and_select_keyframes(
        frames, ts, min_sharpness=60.0, max_frames=10, keep_min_frames=2
    )
    assert len(kept_imgs) == 4
    assert len(kept_meta) == 4
    assert rejected == 2


def test_ingest_ego_capture_frame_dir_and_jsonl(tmp_path: Path) -> None:
    cap_dir = tmp_path / "ego_cap_01"
    fdir = cap_dir / "frames"
    fdir.mkdir(parents=True)
    for i in range(5):
        Image.fromarray(np.asarray(make_synthetic_frame(sharp=True, seed=i + 1))).save(fdir / f"f_{i:04d}.png")
    (cap_dir / "session.json").write_text(json.dumps({"session_id": "cap-01", "fps": 10.0}), encoding="utf-8")
    (cap_dir / "glasses_motion.jsonl").write_text(
        json.dumps({"tracking_timestamp_us": 100_000, "accelerometer": [0.0, 0.0, 9.81], "gyroscope": [0.0, 0.0, 0.0]})
        + "\n",
        encoding="utf-8",
    )
    (cap_dir / "band_gestures.jsonl").write_text(
        json.dumps({"tracking_timestamp_us": 120_000, "finger": "index", "action": "pinch"}) + "\n",
        encoding="utf-8",
    )

    ing = ingest_ego_capture(cap_dir, stride=1, max_frames=10, min_sharpness=20.0)
    assert ing.session_id == "cap-01"
    assert len(ing.frames) == 5
    assert len(ing.glasses_imu) == 1
    assert len(ing.band_gestures) == 1


def test_pipeline_end_to_end_and_stage_cache(tmp_path: Path) -> None:
    img_dir = _make_image_dir(tmp_path, count=6)
    out_dir = tmp_path / "local_mps_out"

    def _fake_hands(ingested: Any, _geom: Any, _cam: Any, _band: Any) -> list[HandPoseFrame]:
        lms = tuple((0.02 * j, -0.01, 0.45 + 0.004 * j) for j in range(21))
        return [
            HandPoseFrame(
                tracking_timestamp_us=ingested.frame_meta[0].tracking_timestamp_us,
                right=HandSideSample(
                    confidence=0.91,
                    wrist_position_device=(0.15, -0.1, 0.45),
                    palm_position_device=(0.16, -0.07, 0.50),
                    palm_normal_device=(0.0, 0.0, 1.0),
                    wrist_normal_device=(0.0, 1.0, 0.0),
                    landmarks_21_device=lms,
                ),
            )
        ]

    def _fake_blur(frames: list[np.ndarray], _out_dir: Path) -> dict[str, Any]:
        return {"status": "ok", "frames_processed": len(frames), "faces_blurred": 1, "plates_blurred": 0}

    cfg = PipelineConfig(
        output_dir=out_dir,
        image_dir=img_dir,
        stride=1,
        max_frames=10,
        min_sharpness=10.0,
        pixel_stride_points=8,
    )
    summary1 = run_local_mps_pipeline(
        cfg,
        geometry_backend=_SyntheticGeometryBackend(),
        custom_hand_runner=_fake_hands,
        custom_blur_runner=_fake_blur,
    )
    assert summary1.validation_ok is True
    assert summary1.quality_tier == QUALITY_TIER_LOCAL_MPS
    assert summary1.frame_count == 6
    assert summary1.point_count > 0
    assert summary1.hand_frame_count == 1
    assert summary1.privacy_stats["faces_blurred"] == 1
    assert "geometry" not in summary1.stage_cache_hits
    assert validate_aria_mps_bundle(out_dir).ok is True

    # Second run reuses geometry cache
    summary2 = run_local_mps_pipeline(
        cfg,
        geometry_backend=_SyntheticGeometryBackend(),
        custom_hand_runner=_fake_hands,
        custom_blur_runner=_fake_blur,
    )
    assert "geometry" in summary2.stage_cache_hits

    # Re-run from geometry invalidates geometry cache
    cfg_rerun = PipelineConfig(
        output_dir=out_dir,
        image_dir=img_dir,
        stride=1,
        max_frames=10,
        min_sharpness=10.0,
        pixel_stride_points=8,
        rerun_from="geometry",
    )
    summary3 = run_local_mps_pipeline(
        cfg_rerun,
        geometry_backend=_SyntheticGeometryBackend(),
        custom_hand_runner=_fake_hands,
        custom_blur_runner=_fake_blur,
    )
    assert "geometry" not in summary3.stage_cache_hits


@pytest.mark.asyncio
async def test_cli_hud_redline_and_visor_push(tmp_path: Path) -> None:
    img_dir = _make_image_dir(tmp_path, count=5)
    out_dir = tmp_path / "hud_out"
    summary = run_local_mps_pipeline(
        PipelineConfig(output_dir=out_dir, image_dir=img_dir, stride=1, max_frames=5, min_sharpness=10.0),
        geometry_backend=_SyntheticGeometryBackend(),
    )

    prog_hud = local_mps_app.build_progress_hud("geometry", 0.4, "5 帧处理中")
    comp_hud = local_mps_app.build_completion_hud(summary)
    card = local_mps_app.build_briefing_card(summary)
    for payload in (prog_hud, comp_hud, card):
        res = validate_hud_layout(payload, max_words=MAX_WORDS_PER_SCREEN)
        assert res.ok, res.violations

    mock_visor = _MockVisor()
    push_res = await local_mps_app.push_summary_to_visor(
        summary,
        mode="fake",
        port=8099,
        serial=None,
        network_url=None,
        network_token=None,
        visor_client=mock_visor,
    )
    assert push_res["buzzed"] is True
    assert [m for m, _ in mock_visor.calls] == ["display.cards.set", "display.layout.show", "band.buzz"]


def test_third_party_lock_json_valid() -> None:
    lock_path = LOCAL_MPS_DIR / "third_party.lock.json"
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "mnesis.third_party_lock.v1"
    names = {r["name"] for r in data["repositories"]}
    assert {"projectaria_tools", "Depth-Anything-3", "EgoBlur"}.issubset(names)


@pytest.mark.perception
def test_official_pat_reader_and_rerun_rrd_export(tmp_path: Path) -> None:
    """Verify official projectaria_tools.core.mps readers & Rerun .rrd export in `.venv-perception`."""
    img_dir = _make_image_dir(tmp_path, count=6)
    out_dir = tmp_path / "pat_rrd_out"
    lms = tuple((0.02 * j, -0.01, 0.45 + 0.004 * j) for j in range(21))

    def _fake_hands(ingested: Any, _geom: Any, _cam: Any, _band: Any) -> list[HandPoseFrame]:
        return [
            HandPoseFrame(
                tracking_timestamp_us=ingested.frame_meta[0].tracking_timestamp_us,
                right=HandSideSample(
                    confidence=0.95,
                    wrist_position_device=(0.15, -0.1, 0.45),
                    palm_position_device=(0.16, -0.07, 0.50),
                    palm_normal_device=(0.0, 0.0, 1.0),
                    wrist_normal_device=(0.0, 1.0, 0.0),
                    landmarks_21_device=lms,
                ),
            )
        ]

    summary = run_local_mps_pipeline(
        PipelineConfig(
            output_dir=out_dir,
            image_dir=img_dir,
            stride=1,
            max_frames=6,
            min_sharpness=10.0,
            pixel_stride_points=8,
            run_blur=False,
        ),
        geometry_backend=_SyntheticGeometryBackend(),
        custom_hand_runner=_fake_hands,
    )
    assert summary.validation_ok is True
    pat_res = verify_with_official_projectaria_tools(out_dir)
    assert pat_res["available"] is True
    assert pat_res["ok"] is True, pat_res
    assert pat_res["readers"]["closed_loop_trajectory"] == 6
    assert pat_res["readers"]["open_loop_trajectory"] == 6
    assert pat_res["readers"]["online_calibration"] >= 1
    assert pat_res["readers"]["semidense_points"] > 0
    assert pat_res["readers"]["wrist_and_palm_poses"] == 1
    assert pat_res["readers"]["hand_tracking_results"] == 1

    assert summary.rrd_path is not None
    rrd_file = Path(summary.rrd_path)
    assert rrd_file.exists() and rrd_file.stat().st_size > 0
