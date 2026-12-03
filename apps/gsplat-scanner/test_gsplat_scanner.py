"""Unit and integration tests for apps/gsplat-scanner."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parents[1]
VDK_PY = ROOT_DIR / "repos" / "visor-kit" / "clients" / "python"
for _p in (str(APP_DIR), str(ROOT_DIR), str(VDK_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_local(module_alias: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_alias, APP_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_alias] = mod
    spec.loader.exec_module(mod)
    return mod


from visor_kit.layout import MAX_CARD_BYTES, RED

_gate = _load_local("gsplat_scanner_quality_gate", "quality_gate.py")
_app = _load_local("gsplat_scanner_app", "app.py")

HUD_MAX_CHARS = _app.HUD_MAX_CHARS
GsplatScanSession = _app.GsplatScanSession
build_scanner_card = _app.build_scanner_card
build_scanner_hud = _app.build_scanner_hud
count_layout_chars = _app.count_layout_chars
push_scanner_state = _app.push_scanner_state
validate_card_size = _app.validate_card_size
validate_hud_layout = _app.validate_hud_layout

TOTAL_SECTORS = _gate.TOTAL_SECTORS
DebouncedVelocityGate = _gate.DebouncedVelocityGate
SphericalCoverageGrid = _gate.SphericalCoverageGrid
compute_exposure_metrics = _gate.compute_exposure_metrics
compute_laplacian_variance = _gate.compute_laplacian_variance
evaluate_frame = _gate.evaluate_frame
export_nerfstudio_dataset = _gate.export_nerfstudio_dataset
make_synthetic_frame = _gate.make_synthetic_frame


class FakeRpcVisor:
    """In-memory Visor RPC stub recording all method calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((method, params or {}))
        return {}


def test_laplacian_sharpness_and_exposure_gate() -> None:
    sharp_img = make_synthetic_frame(sharp=True, brightness=135.0, seed=1)
    blurry_img = make_synthetic_frame(sharp=False, brightness=135.0, seed=1)
    dark_img = make_synthetic_frame(sharp=True, brightness=10.0, seed=2)
    bright_img = make_synthetic_frame(sharp=True, brightness=250.0, seed=3)

    sharp_var = compute_laplacian_variance(sharp_img)
    blurry_var = compute_laplacian_variance(blurry_img)
    assert sharp_var > 200.0
    assert blurry_var < 20.0

    rep_sharp = evaluate_frame(sharp_img, angular_vel_rad_s=0.3)
    assert rep_sharp.passed
    assert rep_sharp.reject_reason is None

    rep_blur = evaluate_frame(blurry_img, angular_vel_rad_s=0.3)
    assert not rep_blur.passed
    assert rep_blur.reject_reason == "motion_blur"

    assert compute_exposure_metrics(dark_img).status == "underexposed"
    assert compute_exposure_metrics(bright_img).status == "overexposed"


def test_debounced_velocity_gate() -> None:
    t = [0.0]
    gate = DebouncedVelocityGate(
        max_angular_vel=1.2, debounce_count=2, cooldown_s=1.5, clock=lambda: t[0]
    )

    # Single spike is raw-overspeed but does NOT buzz until debounce_count=2
    raw1, buzz1 = gate.update(1.8)
    assert raw1 is True
    assert buzz1 is False

    # Second consecutive overspeed triggers buzz
    raw2, buzz2 = gate.update(1.9)
    assert raw2 is True
    assert buzz2 is True

    # Immediate third overspeed is suppressed by cooldown
    t[0] += 0.5
    raw3, buzz3 = gate.update(2.0)
    assert raw3 is True
    assert buzz3 is False

    # Normal speed resets debounce counter
    t[0] += 2.0
    raw4, buzz4 = gate.update(0.4)
    assert raw4 is False
    assert buzz4 is False


def test_spherical_36_sector_coverage_and_nbv() -> None:
    grid = SphericalCoverageGrid()
    sharp = make_synthetic_frame(sharp=True, seed=5)
    rep_ok = evaluate_frame(sharp, angular_vel_rad_s=0.2)
    rep_bad = evaluate_frame(make_synthetic_frame(sharp=False), angular_vel_rad_s=0.2)

    # Bad frame does not cover sector
    _sec_bad, added_bad = grid.record_frame(15.0, 10.0, rep_bad)
    assert added_bad is False
    assert grid.covered_count == 0

    # Cover all 12 sectors on Horizon ring (pitch = 10°)
    for i in range(12):
        sec_id, added = grid.record_frame(i * 30.0 + 15.0, 10.0, rep_ok)
        assert added is True
        assert 12 <= sec_id < 24

    assert grid.covered_count == 12
    assert grid.ring_counts() == [0, 12, 0]
    assert abs(grid.coverage_ratio - (12.0 / TOTAL_SECTORS)) < 1e-6

    # Next-Best-View should suggest either low or high ring since horizon is full
    nbv = grid.next_best_view(current_yaw_deg=15.0, current_pitch_deg=10.0)
    assert not nbv.complete
    assert nbv.ring_idx in (0, 2)
    assert len(nbv.direction_hint) <= 18


def test_transforms_json_and_colmap_export(tmp_path: Path) -> None:
    grid = SphericalCoverageGrid()
    images: dict[str, Any] = {}
    for idx, yaw in enumerate((15.0, 75.0, 135.0, 195.0)):
        img = make_synthetic_frame(sharp=True, seed=idx)
        rep = evaluate_frame(img, angular_vel_rad_s=0.3)
        rel_path = f"images/frame_{idx + 1:04d}.png"
        grid.record_frame(yaw, 12.0, rep, file_path=rel_path)
        images[rel_path] = img

    export_info = export_nerfstudio_dataset(tmp_path, grid, images_by_path=images)
    assert export_info["accepted_frames"] == 4
    assert export_info["covered_sectors"] == 4

    transforms_path = tmp_path / "transforms.json"
    manifest_path = tmp_path / "frame_quality_manifest.json"
    assert transforms_path.exists()
    assert manifest_path.exists()
    assert (tmp_path / "colmap" / "sparse" / "0" / "cameras.txt").exists()
    assert (tmp_path / "colmap" / "sparse" / "0" / "images.txt").exists()
    assert (tmp_path / "depthcrafter" / "depthcrafter_manifest.json").exists()

    data = json.loads(transforms_path.read_text(encoding="utf-8"))
    assert data["camera_model"] == "OPENCV"
    assert len(data["frames"]) == 4
    for frame in data["frames"]:
        mat = np.array(frame["transform_matrix"], dtype=np.float64)
        assert mat.shape == (4, 4)
        assert np.allclose(mat[3, :], [0.0, 0.0, 0.0, 1.0])
        rot = mat[:3, :3]
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)
        assert abs(np.linalg.det(rot) - 1.0) < 1e-4
        assert (tmp_path / frame["file_path"]).exists()


def test_scanner_hud_limit_card_size_and_buzz() -> None:
    async def scenario() -> None:
        visor = FakeRpcVisor()
        session = GsplatScanSession(debounce_count=2, cooldown_s=0.0)
        sharp = make_synthetic_frame(sharp=True, seed=11)

        session.process_frame(sharp, yaw_deg=15.0, pitch_deg=10.0, angular_vel_rad_s=0.4)
        hud_ok = build_scanner_hud(session)
        card_ok = build_scanner_card(session)
        assert validate_hud_layout(hud_ok) <= HUD_MAX_CHARS
        assert validate_card_size(card_ok) < MAX_CARD_BYTES
        assert "detail" in card_ok

        # Trigger debounced overspeed (2 samples > 1.2 rad/s)
        session.process_frame(sharp, yaw_deg=45.0, pitch_deg=10.0, angular_vel_rad_s=1.8)
        session.process_frame(sharp, yaw_deg=75.0, pitch_deg=10.0, angular_vel_rad_s=1.9)
        hud_fast = build_scanner_hud(session)
        assert count_layout_chars(hud_fast) <= HUD_MAX_CHARS
        assert hud_fast["root"]["children"][0]["children"][0]["color"] == RED

        summary = await push_scanner_state(visor, session)
        assert summary["buzzed"] is True
        methods = [m for m, _ in visor.calls]
        assert methods == ["display.cards.set", "display.layout.show", "band.buzz"]

    asyncio.run(scenario())
