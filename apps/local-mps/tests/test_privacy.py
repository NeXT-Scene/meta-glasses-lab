"""Unit and perception tests for Mnesis Local MPS EgoBlur privacy module."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

LOCAL_MPS_DIR = Path(__file__).resolve().parents[1]
if str(LOCAL_MPS_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_MPS_DIR))

from privacy.egoblur import (
    EGOBLUR_DOWNLOAD_URL,
    EGOBLUR_LICENSE,
    MEDIAPIPE_LICENSE,
    OPENCV_LICENSE,
    DetectionBox,
    EgoBlurConfig,
    EgoBlurProcessor,
    EgoBlurWeightsNotFoundError,
    InsufficientDiskSpaceError,
    blur_boxes_on_frame,
    blur_frames,
    check_disk_budget,
    gaussian_blur_roi,
    get_free_disk_gb,
    make_gaussian_kernel_1d,
    nms_xyxy_numpy,
    resolve_egoblur_weight_paths,
    save_image,
    scale_box,
)


def _make_checkerboard_frame(height: int = 128, width: int = 160) -> np.ndarray:
    """Create a high-frequency RGB checkerboard frame for verifying blur attenuation."""
    yy, xx = np.indices((height, width))
    pattern = (((yy // 4) + (xx // 4)) % 2).astype(np.uint8) * 255
    return np.stack([pattern, 255 - pattern, pattern], axis=-1)


# --- Lightweight Unit Tests (run in main .venv without torch/cv2/mediapipe) ---


def test_verified_licenses_are_commercial_apache2() -> None:
    assert EGOBLUR_LICENSE == "Apache-2.0"
    assert MEDIAPIPE_LICENSE == "Apache-2.0"
    assert OPENCV_LICENSE == "Apache-2.0"
    assert "projectaria.com/tools/egoblur" in EGOBLUR_DOWNLOAD_URL


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device": "cuda"},
        {"backend": "unknown_backend"},
        {"missing_weights_policy": "ignore"},
        {"blur_shape": "circle"},
        {"input_color_order": "rgba"},
        {"face_score_threshold": -0.1},
        {"face_score_threshold": 1.2},
        {"lp_score_threshold": -0.01},
        {"lp_score_threshold": 1.01},
        {"nms_iou_threshold": -0.5},
        {"nms_iou_threshold": 1.5},
        {"scale_factor_detections": 0.0},
        {"scale_factor_detections": -1.0},
        {"blur_kernel_size": 1},
        {"blur_kernel_size": 2},
        {"blur_kernel_size": 50},
        {"blur_kernel_size": True},
        {"blur_sigma": -1.0},
        {"enable_face_blur": False, "enable_lp_blur": False},
        {"min_free_disk_gb": -2.0},
    ],
)
def test_config_validation_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        EgoBlurConfig(**kwargs)


def test_missing_weights_error_and_skip_policies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EGOBLUR_FACE_MODEL_PATH", raising=False)
    monkeypatch.delenv("EGOBLUR_LP_MODEL_PATH", raising=False)
    monkeypatch.delenv("EGOBLUR_MODEL_DIR", raising=False)

    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()

    # Policy: error -> raises EgoBlurWeightsNotFoundError with official portal URL
    cfg_err = EgoBlurConfig(model_dir=empty_dir, missing_weights_policy="error")
    with pytest.raises(EgoBlurWeightsNotFoundError) as exc_info:
        EgoBlurProcessor(cfg_err)
    assert EGOBLUR_DOWNLOAD_URL in str(exc_info.value)

    # Explicit egoblur backend without weights also raises by default
    cfg_explicit = EgoBlurConfig(
        model_dir=empty_dir, backend="egoblur", missing_weights_policy="fallback"
    )
    with pytest.raises(EgoBlurWeightsNotFoundError):
        EgoBlurProcessor(cfg_explicit)

    # Policy: skip -> graceful passthrough with structured stats
    cfg_skip = EgoBlurConfig(model_dir=empty_dir, missing_weights_policy="skip")
    frame = _make_checkerboard_frame(64, 80)
    res = blur_frames([frame, frame.copy()], config=cfg_skip)

    assert len(res.frames) == 2
    assert np.array_equal(res.frames[0], frame)
    assert res.stats.frames_processed == 2
    assert res.stats.faces_blurred == 0
    assert res.stats.plates_blurred == 0
    assert res.stats.avg_ms_per_frame >= 0.0
    assert res.stats.backend == "noop_skip"
    assert res.stats.warnings
    stats_dict = res.stats.to_dict()
    for required_key in (
        "frames_processed",
        "faces_blurred",
        "plates_blurred",
        "avg_ms_per_frame",
        "backend",
        "license",
    ):
        assert required_key in stats_dict


def test_weight_path_resolution_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    default_face = model_dir / "ego_blur_face.jit"
    default_face.write_bytes(b"placeholder-face")
    env_lp = tmp_path / "custom_lp.jit"
    env_lp.write_bytes(b"placeholder-lp")

    monkeypatch.setenv("EGOBLUR_LP_MODEL_PATH", str(env_lp))
    monkeypatch.delenv("EGOBLUR_FACE_MODEL_PATH", raising=False)

    cfg = EgoBlurConfig(model_dir=model_dir)
    face_p, lp_p = resolve_egoblur_weight_paths(cfg)
    assert face_p == default_face
    assert lp_p == env_lp


def test_disk_budget_guard(tmp_path: Path) -> None:
    free_gb = get_free_disk_gb(tmp_path)
    assert free_gb > 0.0
    # Requesting impossibly large download must fail guard
    with pytest.raises(InsufficientDiskSpaceError):
        check_disk_budget(
            required_bytes=int((free_gb + 100.0) * (1024**3)),
            target_dir=tmp_path,
            min_free_gb=10.0,
        )


def test_scale_box_and_nms_numpy() -> None:
    x1, y1, x2, y2 = scale_box((10.0, 20.0, 30.0, 40.0), 100, 100, 1.5)
    assert (x1, y1, x2, y2) == (5, 15, 35, 45)
    # Clamping near frame edge
    cx1, cy1, cx2, cy2 = scale_box((0.0, 0.0, 20.0, 20.0), 50, 50, 2.0)
    assert (cx1, cy1, cx2, cy2) == (0, 0, 30, 30)

    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [12.0, 12.0, 52.0, 52.0],  # high IoU with box 0 -> suppressed
            [80.0, 80.0, 110.0, 110.0],  # disjoint -> kept
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.80, 0.90], dtype=np.float32)
    keep = nms_xyxy_numpy(boxes, scores, iou_threshold=0.3)
    assert keep.tolist() == [0, 2]
    assert nms_xyxy_numpy(np.empty((0, 4)), np.empty((0,)), 0.3).size == 0


def test_gaussian_blur_kernel_ellipse_and_rectangle() -> None:
    kernel = make_gaussian_kernel_1d(15, sigma=0.0)
    assert kernel.shape == (15,)
    assert np.isclose(kernel.sum(), 1.0, atol=1e-5)
    assert kernel[7] == kernel.max()

    frame = _make_checkerboard_frame(128, 160)
    box = DetectionBox(x1=40.0, y1=32.0, x2=120.0, y2=96.0, score=0.95, label="face")

    # Test pure-NumPy backend explicitly (works in main .venv with zero cv2)
    rect_blurred = blur_boxes_on_frame(
        frame,
        [box],
        kernel_size=21,
        scale_factor=1.0,
        blur_shape="rectangle",
        prefer_opencv=False,
    )
    # Outside region untouched
    assert np.array_equal(rect_blurred[:20, :20], frame[:20, :20])
    # Center variance strongly reduced by Gaussian smoothing
    orig_std = float(frame[48:80, 60:100].std())
    blur_std = float(rect_blurred[48:80, 60:100].std())
    assert blur_std < orig_std * 0.35

    # Ellipse mask blurs center while leaving box corner untouched
    ell_blurred = blur_boxes_on_frame(
        frame,
        [box],
        kernel_size=21,
        scale_factor=1.0,
        blur_shape="ellipse",
        prefer_opencv=False,
    )
    assert np.array_equal(ell_blurred[32, 40], frame[32, 40])
    assert float(ell_blurred[56:72, 72:88].std()) < orig_std * 0.35

    # Grayscale and RGBA frames supported cleanly
    gray = frame[:, :, 0]
    gray_blurred = blur_boxes_on_frame(
        gray, [box], kernel_size=15, scale_factor=1.0, prefer_opencv=False
    )
    assert gray_blurred.shape == gray.shape
    assert float(gray_blurred[56:72, 72:88].std()) < float(gray[56:72, 72:88].std()) * 0.4

    # Direct ROI helper check
    roi_out = gaussian_blur_roi(frame[32:96, 40:120], kernel_size=15, prefer_opencv=False)
    assert roi_out.shape == (64, 80, 3)


def test_directory_batch_processing_and_saving(tmp_path: Path) -> None:
    in_dir = tmp_path / "frames_in"
    out_dir = tmp_path / "frames_out"
    in_dir.mkdir()

    for idx in range(3):
        img = _make_checkerboard_frame(64, 96)
        save_image(img, in_dir / f"frame_{idx:03d}.png", color_order="rgb")

    cfg = EgoBlurConfig(
        model_dir=tmp_path / "no_weights",
        backend="noop_skip",
        missing_weights_policy="skip",
    )
    res = blur_frames(in_dir, config=cfg, output_dir=out_dir)

    assert res.stats.frames_processed == 3
    assert len(res.frames) == 3
    assert len(res.output_paths) == 3
    for p in res.output_paths:
        assert p.is_file()


# --- Heavy Perception Integration Tests (run in .venv-perception) ---


@pytest.mark.perception
def test_torchscript_egoblur_contract_and_mps_fallback(tmp_path: Path) -> None:
    """Verify real PyTorch TorchScript EgoBlur Gen1 interface and MPS->CPU fallback."""
    import torch

    class _MockEgoBlurGen1Face(torch.nn.Module):
        def forward(
            self, x: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            # Simulate an op incompatible with MPS to verify graceful CPU fallback
            if x.device.type == "mps":
                raise RuntimeError("Simulated unsupported Faster R-CNN op on MPS")
            boxes = torch.tensor(
                [[30.0, 20.0, 90.0, 80.0], [32.0, 22.0, 92.0, 82.0]],
                dtype=torch.float32,
            )
            labels = torch.tensor([1, 1], dtype=torch.int64)
            scores = torch.tensor([0.96, 0.82], dtype=torch.float32)
            dims = torch.tensor([x.shape[1], x.shape[2]], dtype=torch.int64)
            return boxes, labels, scores, dims

    class _MockEgoBlurGen1LP(torch.nn.Module):
        def forward(
            self, x: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            boxes = torch.tensor([[100.0, 90.0, 150.0, 115.0]], dtype=torch.float32)
            labels = torch.tensor([1], dtype=torch.int64)
            scores = torch.tensor([0.91], dtype=torch.float32)
            dims = torch.tensor([x.shape[1], x.shape[2]], dtype=torch.int64)
            return boxes, labels, scores, dims

    face_jit = tmp_path / "ego_blur_face.jit"
    lp_jit = tmp_path / "ego_blur_lp.jit"
    torch.jit.script(_MockEgoBlurGen1Face()).save(str(face_jit))
    torch.jit.script(_MockEgoBlurGen1LP()).save(str(lp_jit))

    cfg = EgoBlurConfig(
        face_model_path=face_jit,
        lp_model_path=lp_jit,
        device="auto",
        face_score_threshold=0.7,
        lp_score_threshold=0.7,
        nms_iou_threshold=0.3,
        blur_kernel_size=31,
        scale_factor_detections=1.0,
    )
    frames = [_make_checkerboard_frame(128, 160) for _ in range(4)]
    res = blur_frames(frames, config=cfg)

    assert res.stats.backend == "egoblur"
    assert res.stats.license == "Apache-2.0"
    assert res.stats.frames_processed == 4
    # Overlapping face box suppressed by NMS -> 1 face + 1 plate per frame
    assert res.stats.faces_blurred == 4
    assert res.stats.plates_blurred == 4
    assert res.stats.avg_ms_per_frame > 0.0
    if torch.backends.mps.is_available():
        assert res.stats.mps_fallback_to_cpu is True
        assert res.stats.device_used == "cpu"
        assert res.stats.mps_fallback_reason is not None

    # Confirm actual blurring inside face ROI
    assert float(res.frames[0][35:65, 45:75].std()) < float(
        frames[0][35:65, 45:75].std()
    ) * 0.4


@pytest.mark.perception
def test_real_tum_or_local_frames_end_to_end_benchmark(tmp_path: Path) -> None:
    """End-to-end latency & blur benchmark on real TUM RGB-D frames using Apache-2.0 backends."""
    tum_rgb_dir = (
        Path.home()
        / ".cache"
        / "mnesis-datasets"
        / "tum"
        / "rgbd_dataset_freiburg1_desk"
        / "rgb"
    )
    if tum_rgb_dir.is_dir() and any(tum_rgb_dir.glob("*.png")):
        source: Path | list[np.ndarray] = tum_rgb_dir
        max_frames = 15
    else:
        # Fallback to synthetic frames if TUM dataset is not downloaded
        source = [_make_checkerboard_frame(480, 640) for _ in range(10)]
        max_frames = 10

    # 1. Test offline OpenCV Haar Apache-2.0 fallback
    haar_cfg = EgoBlurConfig(
        backend="opencv_haar",
        device="cpu",
        blur_kernel_size=51,
        enable_face_blur=True,
        enable_lp_blur=True,
    )
    haar_res = blur_frames(source, config=haar_cfg, max_frames=max_frames)
    assert haar_res.stats.backend == "opencv_haar"
    assert haar_res.stats.license == "Apache-2.0"
    assert haar_res.stats.frames_processed == max_frames
    assert haar_res.stats.avg_ms_per_frame > 0.0

    # 2. Test MediaPipe BlazeFace Apache-2.0 fallback (auto-fetches ~230 KB tflite)
    mp_cfg = EgoBlurConfig(
        backend="mediapipe_blazeface",
        device="cpu",
        blur_kernel_size=51,
        enable_face_blur=True,
        enable_lp_blur=True,
        allow_fallback_download=True,
    )
    mp_res = blur_frames(
        source,
        config=mp_cfg,
        output_dir=tmp_path / "blurred_mp",
        max_frames=max_frames,
    )
    assert mp_res.stats.backend == "mediapipe_blazeface"
    assert mp_res.stats.license == "Apache-2.0"
    assert mp_res.stats.frames_processed == max_frames
    assert mp_res.stats.avg_ms_per_frame > 0.0
    assert len(mp_res.output_paths) == max_frames
    # Disk safety invariant: always >= 10 GB free
    assert get_free_disk_gb(Path.home()) >= 10.0
