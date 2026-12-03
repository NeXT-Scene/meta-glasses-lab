"""Meta EgoBlur first-person privacy blurring module for Mnesis Local MPS.

Official Upstream Reference & Verified Licensing
==============================================
- Upstream repository: ``https://github.com/facebookresearch/EgoBlur``
- Verified upstream commit: ``28133e56a98e11fcce591dcd1d502a45b09d8fab`` (v2.0.1)
- Code & Model License: **Apache-2.0** (both research and commercial use permitted;
  verified in upstream ``LICENSE``, ``pyproject.toml``, ``projectaria/EgoBlur`` HF card,
  and ``https://www.projectaria.com/tools/egoblur/license/``).
- Official TorchScript weights (``ego_blur_face.jit`` / ``ego_blur_lp.jit``, Gen 1 & Gen 2,
  ~400 MB each, Faster R-CNN with ResNeXt backbone, ~104M parameters):
  Meta does **not** redistribute the ``.jit`` weights inside the GitHub repository, PyPI
  wheel (``egoblur==2.0.1``, 57 KB), or Hugging Face repository (``projectaria/EgoBlur``,
  contains only ``README.md``). Official downloads require manually submitting an email
  and accepting the Apache-2.0 model license agreement at:
      ``https://www.projectaria.com/tools/egoblur/``
  This module **never** bypasses Meta's download form. Once downloaded by the user, place
  the extracted ``.jit`` files into ``~/.cache/mnesis-models/egoblur/`` (or set
  ``EGOBLUR_FACE_MODEL_PATH`` / ``EGOBLUR_LP_MODEL_PATH`` / ``EGOBLUR_MODEL_DIR``).

Commercially-Compliant Fallback Backends (When Official ``.jit`` Weights Are Absent)
====================================================================================
When ``missing_weights_policy="fallback"`` (default) and no local ``.jit`` weights exist:
1. ``mediapipe_blazeface`` (**Apache-2.0**): Google MediaPipe ``FaceDetector`` using the
   publicly hosted ``blaze_face_short_range.tflite`` (~230 KB, cached under
   ``~/.cache/mnesis-models/egoblur/fallback/``), optionally paired with OpenCV's built-in
   license-plate Haar cascade when ``enable_lp_blur=True``.
2. ``opencv_haar`` (**Apache-2.0**): OpenCV built-in Haar cascades
   (``haarcascade_frontalface_default.xml`` + ``haarcascade_russian_plate_number.xml``),
   zero external downloads, 100% offline.
3. ``noop_skip``: Graceful passthrough with structured warning if neither EgoBlur weights
   nor optional CV runtimes are available (or when ``missing_weights_policy="skip"``).

Apple Silicon (M2 Max / MPS) Safety
===================================
Meta EgoBlur TorchScript graphs (Faster R-CNN / Detectron2) frequently include operators
such as ``torchvision::nms`` or dynamic ROI ops that are unsupported on PyTorch MPS.
When ``device="auto"`` or ``device="mps"``, this module attempts MPS execution and
automatically falls back to CPU on any MPS operator error, recording the fallback reason
in ``PrivacyBlurStats``.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np

logger = logging.getLogger(__name__)

# --- Verified Upstream & Licensing Constants ---

EGOBLUR_REPO_URL = "https://github.com/facebookresearch/EgoBlur"
EGOBLUR_UPSTREAM_COMMIT = "28133e56a98e11fcce591dcd1d502a45b09d8fab"
EGOBLUR_UPSTREAM_VERSION = "2.0.1"
EGOBLUR_LICENSE = "Apache-2.0"
EGOBLUR_DOWNLOAD_URL = "https://www.projectaria.com/tools/egoblur/"

MEDIAPIPE_BLAZEFACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/latest/"
    "blaze_face_short_range.tflite"
)
MEDIAPIPE_BLAZEFACE_FILENAME = "blaze_face_short_range.tflite"
MEDIAPIPE_LICENSE = "Apache-2.0"
OPENCV_LICENSE = "Apache-2.0"

DEFAULT_MODEL_DIR = Path.home() / ".cache" / "mnesis-models" / "egoblur"
MIN_FREE_DISK_GB = 10.0

DEFAULT_FACE_WEIGHT_CANDIDATES: tuple[str, ...] = (
    "ego_blur_face.jit",
    "ego_blur_face_gen2.jit",
    "ego_blur_face_gen1.jit",
)
DEFAULT_LP_WEIGHT_CANDIDATES: tuple[str, ...] = (
    "ego_blur_lp.jit",
    "ego_blur_lp_gen2.jit",
    "ego_blur_lp_gen1.jit",
)

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

DeviceChoice = Literal["auto", "mps", "cpu"]
BackendChoice = Literal[
    "auto",
    "egoblur",
    "mediapipe_blazeface",
    "opencv_haar",
    "noop_skip",
]
MissingWeightsPolicy = Literal["fallback", "skip", "error"]
BlurShape = Literal["ellipse", "rectangle"]
ColorOrder = Literal["rgb", "bgr"]
DetectionLabel = Literal["face", "license_plate"]


class EgoBlurWeightsNotFoundError(FileNotFoundError):
    """Raised when EgoBlur TorchScript weights are required but missing on disk."""


class InsufficientDiskSpaceError(RuntimeError):
    """Raised when downloading a model would violate the >= 10 GB free-space budget."""


@dataclass(frozen=True)
class DetectionBox:
    """Single 2D PII detection bounding box in pixel XYXY coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: DetectionLabel

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": round(float(self.x1), 2),
            "y1": round(float(self.y1), 2),
            "x2": round(float(self.x2), 2),
            "y2": round(float(self.y2), 2),
            "score": round(float(self.score), 4),
            "label": self.label,
        }


@dataclass
class EgoBlurConfig:
    """Configuration for first-person face and license-plate privacy blurring."""

    face_model_path: Path | str | None = None
    lp_model_path: Path | str | None = None
    model_dir: Path | str = DEFAULT_MODEL_DIR
    device: DeviceChoice = "auto"
    face_score_threshold: float = 0.7
    lp_score_threshold: float = 0.7
    nms_iou_threshold: float = 0.3
    scale_factor_detections: float = 1.15
    blur_kernel_size: int = 51
    blur_sigma: float = 0.0
    blur_shape: BlurShape = "ellipse"
    input_color_order: ColorOrder = "rgb"
    backend: BackendChoice = "auto"
    missing_weights_policy: MissingWeightsPolicy = "fallback"
    allow_fallback_download: bool = True
    enable_face_blur: bool = True
    enable_lp_blur: bool = True
    min_free_disk_gb: float = MIN_FREE_DISK_GB

    def __post_init__(self) -> None:
        self.model_dir = Path(self.model_dir).expanduser()
        if self.face_model_path is not None:
            self.face_model_path = Path(self.face_model_path).expanduser()
        if self.lp_model_path is not None:
            self.lp_model_path = Path(self.lp_model_path).expanduser()
        self.validate()

    def validate(self) -> None:
        """Validate configuration bounds and enum values."""
        if self.device not in ("auto", "mps", "cpu"):
            raise ValueError(f"Unsupported device {self.device!r}; expected auto|mps|cpu")
        if self.backend not in (
            "auto",
            "egoblur",
            "mediapipe_blazeface",
            "opencv_haar",
            "noop_skip",
        ):
            raise ValueError(f"Unsupported backend {self.backend!r}")
        if self.missing_weights_policy not in ("fallback", "skip", "error"):
            raise ValueError(
                f"Unsupported missing_weights_policy {self.missing_weights_policy!r}; "
                "expected fallback|skip|error"
            )
        if self.blur_shape not in ("ellipse", "rectangle"):
            raise ValueError(
                f"Unsupported blur_shape {self.blur_shape!r}; expected ellipse|rectangle"
            )
        if self.input_color_order not in ("rgb", "bgr"):
            raise ValueError(
                f"Unsupported input_color_order {self.input_color_order!r}; expected rgb|bgr"
            )
        if not 0.0 <= self.face_score_threshold <= 1.0:
            raise ValueError(
                f"face_score_threshold must be in [0.0, 1.0], got {self.face_score_threshold}"
            )
        if not 0.0 <= self.lp_score_threshold <= 1.0:
            raise ValueError(
                f"lp_score_threshold must be in [0.0, 1.0], got {self.lp_score_threshold}"
            )
        if not 0.0 <= self.nms_iou_threshold <= 1.0:
            raise ValueError(
                f"nms_iou_threshold must be in [0.0, 1.0], got {self.nms_iou_threshold}"
            )
        if self.scale_factor_detections <= 0.0:
            raise ValueError(
                f"scale_factor_detections must be > 0, got {self.scale_factor_detections}"
            )
        if (
            not isinstance(self.blur_kernel_size, int)
            or isinstance(self.blur_kernel_size, bool)
            or self.blur_kernel_size < 3
            or self.blur_kernel_size % 2 == 0
        ):
            raise ValueError(
                f"blur_kernel_size must be an odd integer >= 3, got {self.blur_kernel_size}"
            )
        if self.blur_sigma < 0.0:
            raise ValueError(f"blur_sigma must be >= 0.0, got {self.blur_sigma}")
        if not self.enable_face_blur and not self.enable_lp_blur:
            raise ValueError(
                "At least one of enable_face_blur or enable_lp_blur must be True"
            )
        if self.min_free_disk_gb < 0.0:
            raise ValueError(
                f"min_free_disk_gb must be >= 0.0, got {self.min_free_disk_gb}"
            )


@dataclass
class PrivacyBlurStats:
    """Structured telemetry emitted by a batch privacy-blurring run."""

    frames_processed: int
    faces_blurred: int
    plates_blurred: int
    avg_ms_per_frame: float
    backend: str
    license: str
    device_requested: str = "auto"
    device_used: str = "cpu"
    mps_fallback_to_cpu: bool = False
    mps_fallback_reason: str | None = None
    total_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)
    per_frame_detections: list[list[dict[str, Any]]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PrivacyBlurResult:
    """Blurred output frames, optional saved paths, and structured statistics."""

    frames: list[np.ndarray]
    stats: PrivacyBlurStats
    output_paths: list[Path] = field(default_factory=list)


# --- Disk Guard & Weight Resolution Helpers ---


def get_free_disk_gb(path: Path | str | None = None) -> float:
    """Return available disk space in GiB for the filesystem containing ``path``."""
    target = Path.home() if path is None else Path(path).expanduser()
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    return usage.free / (1024**3)


def check_disk_budget(
    required_bytes: int,
    target_dir: Path | str = DEFAULT_MODEL_DIR,
    min_free_gb: float = MIN_FREE_DISK_GB,
) -> float:
    """Verify disk space remains >= ``min_free_gb`` after writing ``required_bytes``."""
    free_gb = get_free_disk_gb(target_dir)
    required_gb = required_bytes / (1024**3)
    remaining_gb = free_gb - required_gb
    if remaining_gb < min_free_gb:
        raise InsufficientDiskSpaceError(
            f"Refusing download: free disk space is {free_gb:.2f} GiB; downloading "
            f"{required_gb:.3f} GiB would leave {remaining_gb:.2f} GiB, below the "
            f"required >= {min_free_gb:.1f} GiB safety reserve."
        )
    return free_gb


def resolve_egoblur_weight_paths(
    config: EgoBlurConfig,
) -> tuple[Path | None, Path | None]:
    """Resolve local EgoBlur TorchScript face & license-plate weight paths.

    Resolution priority per model:
    1. Explicit ``config.face_model_path`` / ``config.lp_model_path``
    2. Environment variables ``EGOBLUR_FACE_MODEL_PATH`` / ``EGOBLUR_LP_MODEL_PATH``
    3. Standard filenames inside ``EGOBLUR_MODEL_DIR`` or ``config.model_dir``
       (default ``~/.cache/mnesis-models/egoblur/``)
    """
    env_dir = os.environ.get("EGOBLUR_MODEL_DIR")
    search_dir = Path(env_dir).expanduser() if env_dir else Path(config.model_dir)

    def _resolve_one(
        explicit: Path | str | None,
        env_var: str,
        candidates: tuple[str, ...],
        enabled: bool,
    ) -> Path | None:
        if not enabled:
            return None
        if explicit is not None:
            p = Path(explicit).expanduser()
            return p if p.is_file() else None
        env_path = os.environ.get(env_var)
        if env_path:
            p = Path(env_path).expanduser()
            if p.is_file():
                return p
        for name in candidates:
            candidate = search_dir / name
            if candidate.is_file():
                return candidate
        return None

    face_path = _resolve_one(
        config.face_model_path,
        "EGOBLUR_FACE_MODEL_PATH",
        DEFAULT_FACE_WEIGHT_CANDIDATES,
        config.enable_face_blur,
    )
    lp_path = _resolve_one(
        config.lp_model_path,
        "EGOBLUR_LP_MODEL_PATH",
        DEFAULT_LP_WEIGHT_CANDIDATES,
        config.enable_lp_blur,
    )
    return face_path, lp_path


def missing_weights_message(model_dir: Path) -> str:
    """Return actionable, compliant instructions for obtaining Meta EgoBlur weights."""
    return (
        f"Meta EgoBlur TorchScript weights (ego_blur_face.jit / ego_blur_lp.jit) were not "
        f"found in {model_dir}. Official EgoBlur weights (Apache-2.0, ~400 MB each) are "
        f"distributed via Meta's Project Aria email agreement form at "
        f"{EGOBLUR_DOWNLOAD_URL} and cannot be auto-downloaded without submitting the form. "
        f"Download the official .jit files manually and place them in {model_dir}, or set "
        f"EGOBLUR_FACE_MODEL_PATH / EGOBLUR_LP_MODEL_PATH."
    )


# --- Geometry, NMS, and Gaussian Blur Kernels (Pure NumPy + Optional OpenCV) ---


def scale_box(
    box: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    scale_factor: float,
) -> tuple[int, int, int, int]:
    """Scale an XYXY bounding box around its center and clamp to frame bounds."""
    x1, y1, x2, y2 = box
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    cx = x1 + w * 0.5
    cy = y1 + h * 0.5
    half_w = w * scale_factor * 0.5
    half_h = h * scale_factor * 0.5

    ix1 = int(max(0, min(frame_width, round(cx - half_w))))
    iy1 = int(max(0, min(frame_height, round(cy - half_h))))
    ix2 = int(max(0, min(frame_width, round(cx + half_w))))
    iy2 = int(max(0, min(frame_height, round(cy + half_h))))
    return ix1, iy1, ix2, iy2


def nms_xyxy_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Pure-NumPy Non-Maximum Suppression for XYXY boxes (device-agnostic fallback)."""
    if boxes.size == 0 or scores.size == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes[:, 0].astype(np.float64)
    y1 = boxes[:, 1].astype(np.float64)
    x2 = boxes[:, 2].astype(np.float64)
    y2 = boxes[:, 3].astype(np.float64)
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def make_gaussian_kernel_1d(kernel_size: int, sigma: float = 0.0) -> np.ndarray:
    """Create a normalized 1D Gaussian kernel matching OpenCV's default sigma rule."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}")
    eff_sigma = sigma if sigma > 0.0 else 0.3 * ((kernel_size - 1) * 0.5 - 1.0) + 0.8
    radius = kernel_size // 2
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (xs / eff_sigma) ** 2)
    weights /= weights.sum()
    return weights.astype(np.float32)


def _gaussian_blur_numpy(roi: np.ndarray, kernel_size: int, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur implemented purely in NumPy (zero CV dependency)."""
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return roi.copy()

    # Clamp effective kernel size when ROI is smaller than the configured kernel
    eff_k = min(kernel_size, max(3, (min(h, w) // 2) * 2 + 1))
    if eff_k % 2 == 0:
        eff_k = max(3, eff_k - 1)

    kernel = make_gaussian_kernel_1d(eff_k, sigma)
    pad = eff_k // 2
    orig_dtype = roi.dtype
    arr = roi.astype(np.float32, copy=False)
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[:, :, None]

    # Horizontal pass
    padded_x = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    win_x = np.lib.stride_tricks.sliding_window_view(padded_x, eff_k, axis=1)
    # win_x shape: (H, W, C, K)
    blur_x = np.tensordot(win_x, kernel, axes=([3], [0]))

    # Vertical pass
    padded_y = np.pad(blur_x, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    win_y = np.lib.stride_tricks.sliding_window_view(padded_y, eff_k, axis=0)
    # win_y shape: (H, W, C, K)
    blur_xy = np.tensordot(win_y, kernel, axes=([3], [0]))

    if is_2d:
        blur_xy = blur_xy[:, :, 0]
    if np.issubdtype(orig_dtype, np.integer):
        info = np.iinfo(orig_dtype)
        return np.clip(np.rint(blur_xy), info.min, info.max).astype(orig_dtype)
    return blur_xy.astype(orig_dtype)


def gaussian_blur_roi(
    roi: np.ndarray,
    kernel_size: int = 51,
    sigma: float = 0.0,
    prefer_opencv: bool = True,
) -> np.ndarray:
    """Apply 2D Gaussian blur to an image ROI using OpenCV when available, else NumPy."""
    if roi.size == 0:
        return roi.copy()
    if prefer_opencv:
        try:
            import cv2

            return cv2.GaussianBlur(roi, (kernel_size, kernel_size), sigma)
        except ImportError:
            pass
    return _gaussian_blur_numpy(roi, kernel_size=kernel_size, sigma=sigma)


def blur_boxes_on_frame(
    frame: np.ndarray,
    boxes: Sequence[DetectionBox | tuple[float, float, float, float]],
    kernel_size: int = 51,
    sigma: float = 0.0,
    scale_factor: float = 1.15,
    blur_shape: BlurShape = "ellipse",
    prefer_opencv: bool = True,
) -> np.ndarray:
    """Apply Gaussian blur to all detected bounding boxes on a copy of ``frame``.

    Supports grayscale ``(H, W)``, RGB/BGR ``(H, W, 3)``, and RGBA ``(H, W, 4)`` arrays.
    """
    if frame.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {frame.shape}")
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}")

    output = frame.copy()
    if not boxes:
        return output

    height, width = output.shape[:2]
    for item in boxes:
        raw_box = (
            (item.x1, item.y1, item.x2, item.y2)
            if isinstance(item, DetectionBox)
            else (float(item[0]), float(item[1]), float(item[2]), float(item[3]))
        )
        x1, y1, x2, y2 = scale_box(raw_box, width, height, scale_factor)
        roi_w = x2 - x1
        roi_h = y2 - y1
        if roi_w < 2 or roi_h < 2:
            continue

        roi = output[y1:y2, x1:x2]
        blurred_roi = gaussian_blur_roi(
            roi,
            kernel_size=kernel_size,
            sigma=sigma,
            prefer_opencv=prefer_opencv,
        )
        if blur_shape == "rectangle":
            output[y1:y2, x1:x2] = blurred_roi
        else:
            yy, xx = np.ogrid[:roi_h, :roi_w]
            cy = (roi_h - 1) * 0.5
            cx = (roi_w - 1) * 0.5
            ry = max(roi_h * 0.5, 1.0)
            rx = max(roi_w * 0.5, 1.0)
            ellipse_mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
            if output.ndim == 3:
                output[y1:y2, x1:x2] = np.where(
                    ellipse_mask[:, :, None], blurred_roi, roi
                )
            else:
                output[y1:y2, x1:x2] = np.where(ellipse_mask, blurred_roi, roi)

    return output


# --- Image Frame I/O (OpenCV or Pillow) ---


def _normalize_frame_channels(
    frame: np.ndarray,
    color_order: ColorOrder,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rgb_uint8, bgr_uint8)`` views for detector consumption."""
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
        return rgb, rgb
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported frame shape {frame.shape}; expected (H,W[,3|4])")

    if color_order == "rgb":
        rgb = np.ascontiguousarray(arr)
        bgr = np.ascontiguousarray(arr[:, :, ::-1])
    else:
        bgr = np.ascontiguousarray(arr)
        rgb = np.ascontiguousarray(arr[:, :, ::-1])
    return rgb, bgr


def load_image(path: Path | str, color_order: ColorOrder = "rgb") -> np.ndarray:
    """Load an image file into a ``uint8`` NumPy array in ``rgb`` or ``bgr`` order."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    try:
        import cv2

        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"OpenCV failed to decode image: {p}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if color_order == "rgb" else bgr
    except ImportError:
        from PIL import Image

        with Image.open(p) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return rgb if color_order == "rgb" else np.ascontiguousarray(rgb[:, :, ::-1])


def save_image(
    frame: np.ndarray,
    path: Path | str,
    color_order: ColorOrder = "rgb",
) -> Path:
    """Save a ``uint8`` NumPy image array to disk using OpenCV or Pillow."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb, bgr = _normalize_frame_channels(frame, color_order)
    try:
        import cv2

        ok = cv2.imwrite(str(out_path), bgr)
        if not ok:
            raise OSError(f"OpenCV failed to write image: {out_path}")
    except ImportError:
        from PIL import Image

        Image.fromarray(rgb).save(out_path)
    return out_path


# --- Detector Backends ---


class _BaseDetectorBackend:
    """Internal detector protocol implemented by EgoBlur and fallback backends."""

    name: str = "noop_skip"
    license_name: str = "N/A"
    device_used: str = "cpu"
    mps_fallback_to_cpu: bool = False
    mps_fallback_reason: str | None = None

    def detect(
        self,
        rgb: np.ndarray,
        bgr: np.ndarray,
    ) -> tuple[list[DetectionBox], list[DetectionBox]]:
        return [], []


class _NoOpSkipBackend(_BaseDetectorBackend):
    name = "noop_skip"
    license_name = "N/A (skipped)"
    device_used = "cpu"


class _TorchScriptEgoBlurBackend(_BaseDetectorBackend):
    """Meta EgoBlur TorchScript detector (Gen 1 & Gen 2 compatible, Apache-2.0).

    Supports Apple Silicon MPS with automatic per-call CPU fallback whenever a
    TorchScript graph triggers an unsupported MPS operator (e.g. ``torchvision::nms``
    or dynamic Faster R-CNN ROI operations).
    """

    name = "egoblur"
    license_name = EGOBLUR_LICENSE

    def __init__(
        self,
        face_model_path: Path | None,
        lp_model_path: Path | None,
        config: EgoBlurConfig,
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required to run EgoBlur TorchScript models. "
                "Run inside .venv-perception or install torch."
            ) from exc

        self._torch = torch
        self._config = config
        self.device_used = self._resolve_initial_device(config.device)
        self._face_model = self._load_jit(face_model_path) if face_model_path else None
        self._lp_model = self._load_jit(lp_model_path) if lp_model_path else None

    def _resolve_initial_device(self, requested: DeviceChoice) -> str:
        mps_ok = bool(
            hasattr(self._torch.backends, "mps")
            and self._torch.backends.mps.is_available()
        )
        if requested == "cpu":
            return "cpu"
        if requested == "mps":
            if mps_ok:
                return "mps"
            self.mps_fallback_to_cpu = True
            self.mps_fallback_reason = "torch.backends.mps.is_available() is False"
            return "cpu"
        return "mps" if mps_ok else "cpu"

    def _load_jit(self, weight_path: Path) -> Any:
        torch = self._torch
        model = torch.jit.load(str(weight_path), map_location="cpu")
        model.eval()
        if self.device_used == "mps":
            try:
                model = model.to("mps")
            except (RuntimeError, NotImplementedError, TypeError, torch.jit.Error) as exc:
                self._switch_to_cpu(f"MPS model transfer unsupported: {exc}")
                model = model.to("cpu")
        return model

    def _switch_to_cpu(self, reason: str) -> None:
        if self.device_used != "cpu":
            logger.warning("EgoBlur falling back from MPS to CPU: %s", reason)
        self.device_used = "cpu"
        self.mps_fallback_to_cpu = True
        if self.mps_fallback_reason is None:
            self.mps_fallback_reason = reason
        if getattr(self, "_face_model", None) is not None:
            self._face_model = self._face_model.to("cpu")
        if getattr(self, "_lp_model", None) is not None:
            self._lp_model = self._lp_model.to("cpu")

    @staticmethod
    def _unpack_torchscript_outputs(
        outputs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract ``(boxes_xyxy, scores)`` from Gen 1 or Gen 2 TorchScript outputs."""
        # EgoBlur Gen 1 returns (boxes, labels, scores, dims)
        # EgoBlur Gen 2 traced returns (boxes, labels, ..., scores, ...) or [Instance]
        if isinstance(outputs, (tuple, list)) and len(outputs) == 4:
            boxes, _labels, scores, _dims = outputs
        elif isinstance(outputs, (tuple, list)) and len(outputs) == 5:
            boxes, _labels, _extra, scores, _dims = outputs
        elif isinstance(outputs, (tuple, list)) and len(outputs) == 2:
            boxes, scores = outputs
        elif isinstance(outputs, dict) and "boxes" in outputs and "scores" in outputs:
            boxes, scores = outputs["boxes"], outputs["scores"]
        else:
            raise ValueError(
                f"Unsupported EgoBlur TorchScript output structure: {type(outputs)}"
            )

        boxes_np = (
            boxes.detach().cpu().numpy()
            if hasattr(boxes, "detach")
            else np.asarray(boxes)
        )
        scores_np = (
            scores.detach().cpu().numpy()
            if hasattr(scores, "detach")
            else np.asarray(scores)
        )
        if boxes_np.ndim == 3 and boxes_np.shape[0] == 1:
            boxes_np = boxes_np[0]
        if scores_np.ndim == 2 and scores_np.shape[0] == 1:
            scores_np = scores_np[0]
        return boxes_np.reshape(-1, 4), scores_np.reshape(-1)

    def _run_model(
        self,
        model: Any,
        bgr: np.ndarray,
        score_threshold: float,
        label: DetectionLabel,
    ) -> list[DetectionBox]:
        torch = self._torch
        chw = np.ascontiguousarray(np.transpose(bgr, (2, 0, 1)))
        tensor = torch.from_numpy(chw)

        with torch.no_grad():
            if self.device_used == "mps":
                try:
                    outputs = model(tensor.to("mps"))
                except (
                    RuntimeError,
                    NotImplementedError,
                    TypeError,
                    torch.jit.Error,
                ) as exc:
                    self._switch_to_cpu(f"MPS TorchScript forward unsupported: {exc}")
                    model = model.to("cpu")
                    outputs = model(tensor.to("cpu"))
            else:
                outputs = model(tensor.to("cpu"))

        boxes_np, scores_np = self._unpack_torchscript_outputs(outputs)
        if boxes_np.shape[0] == 0:
            return []

        keep_nms = nms_xyxy_numpy(boxes_np, scores_np, self._config.nms_iou_threshold)
        boxes_np = boxes_np[keep_nms]
        scores_np = scores_np[keep_nms]

        keep_score = np.where(scores_np >= score_threshold)[0]
        results: list[DetectionBox] = []
        for idx in keep_score:
            x1, y1, x2, y2 = boxes_np[idx]
            results.append(
                DetectionBox(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    score=float(scores_np[idx]),
                    label=label,
                )
            )
        return results

    def detect(
        self,
        rgb: np.ndarray,
        bgr: np.ndarray,
    ) -> tuple[list[DetectionBox], list[DetectionBox]]:
        faces = (
            self._run_model(
                self._face_model,
                bgr,
                self._config.face_score_threshold,
                "face",
            )
            if self._face_model is not None and self._config.enable_face_blur
            else []
        )
        plates = (
            self._run_model(
                self._lp_model,
                bgr,
                self._config.lp_score_threshold,
                "license_plate",
            )
            if self._lp_model is not None and self._config.enable_lp_blur
            else []
        )
        return faces, plates


class _OpenCVHaarBackend(_BaseDetectorBackend):
    """Offline Apache-2.0 OpenCV Haar Cascade fallback for faces and license plates."""

    name = "opencv_haar"
    license_name = OPENCV_LICENSE
    device_used = "cpu"

    def __init__(self, config: EgoBlurConfig) -> None:
        import cv2

        self._cv2 = cv2
        self._config = config
        cascade_dir = Path(cv2.data.haarcascades)
        self._face_cascade = None
        self._lp_cascade = None

        if config.enable_face_blur:
            face_xml = cascade_dir / "haarcascade_frontalface_default.xml"
            if face_xml.is_file():
                clf = cv2.CascadeClassifier(str(face_xml))
                if not clf.empty():
                    self._face_cascade = clf

        if config.enable_lp_blur:
            for name in (
                "haarcascade_russian_plate_number.xml",
                "haarcascade_licence_plate_rus_16stages.xml",
            ):
                lp_xml = cascade_dir / name
                if lp_xml.is_file():
                    clf = cv2.CascadeClassifier(str(lp_xml))
                    if not clf.empty():
                        self._lp_cascade = clf
                        break

    def detect(
        self,
        rgb: np.ndarray,
        bgr: np.ndarray,
    ) -> tuple[list[DetectionBox], list[DetectionBox]]:
        cv2 = self._cv2
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces: list[DetectionBox] = []
        plates: list[DetectionBox] = []

        if self._face_cascade is not None:
            min_neighbors = max(3, round(3 + self._config.face_score_threshold * 4))
            rects = self._face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=min_neighbors,
                minSize=(24, 24),
            )
            for x, y, w, h in rects:
                faces.append(
                    DetectionBox(
                        x1=float(x),
                        y1=float(y),
                        x2=float(x + w),
                        y2=float(y + h),
                        score=max(self._config.face_score_threshold, 0.75),
                        label="face",
                    )
                )

        if self._lp_cascade is not None:
            min_neighbors = max(3, round(3 + self._config.lp_score_threshold * 4))
            rects = self._lp_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=min_neighbors,
                minSize=(30, 12),
            )
            for x, y, w, h in rects:
                plates.append(
                    DetectionBox(
                        x1=float(x),
                        y1=float(y),
                        x2=float(x + w),
                        y2=float(y + h),
                        score=max(self._config.lp_score_threshold, 0.75),
                        label="license_plate",
                    )
                )

        return faces, plates


class _MediaPipeBlazeFaceBackend(_BaseDetectorBackend):
    """Apache-2.0 MediaPipe BlazeFace fallback (+ optional OpenCV Haar plate detector).

    Uses Google's publicly hosted ``blaze_face_short_range.tflite`` (~230 KB, Apache-2.0)
    cached in ``~/.cache/mnesis-models/egoblur/fallback/``.
    """

    name = "mediapipe_blazeface"
    license_name = MEDIAPIPE_LICENSE
    device_used = "cpu"

    def __init__(self, config: EgoBlurConfig) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self._config = config
        model_path = self._ensure_model_file(config)

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=float(config.face_score_threshold),
            min_suppression_threshold=float(config.nms_iou_threshold),
        )
        self._detector = mp_vision.FaceDetector.create_from_options(options)

        # Optional license-plate complement via Apache-2.0 OpenCV Haar if installed
        self._lp_helper: _OpenCVHaarBackend | None = None
        if config.enable_lp_blur:
            try:
                lp_cfg = EgoBlurConfig(
                    model_dir=config.model_dir,
                    device="cpu",
                    face_score_threshold=config.face_score_threshold,
                    lp_score_threshold=config.lp_score_threshold,
                    nms_iou_threshold=config.nms_iou_threshold,
                    scale_factor_detections=config.scale_factor_detections,
                    blur_kernel_size=config.blur_kernel_size,
                    blur_sigma=config.blur_sigma,
                    blur_shape=config.blur_shape,
                    input_color_order=config.input_color_order,
                    backend="opencv_haar",
                    missing_weights_policy="skip",
                    enable_face_blur=False,
                    enable_lp_blur=True,
                )
                self._lp_helper = _OpenCVHaarBackend(lp_cfg)
            except (ImportError, OSError, RuntimeError):
                self._lp_helper = None

    @staticmethod
    def _ensure_model_file(config: EgoBlurConfig) -> Path:
        fallback_dir = Path(config.model_dir) / "fallback"
        model_path = fallback_dir / MEDIAPIPE_BLAZEFACE_FILENAME
        if model_path.is_file() and model_path.stat().st_size > 1024:
            return model_path
        if not config.allow_fallback_download:
            raise FileNotFoundError(
                f"Fallback BlazeFace model not found at {model_path} and "
                "allow_fallback_download=False"
            )
        # ~230 KB download; enforce >= 10 GB free-space reserve regardless
        check_disk_budget(
            required_bytes=512 * 1024,
            target_dir=fallback_dir,
            min_free_gb=config.min_free_disk_gb,
        )
        fallback_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = model_path.with_suffix(".tflite.part")
        try:
            with urllib.request.urlopen(MEDIAPIPE_BLAZEFACE_URL, timeout=20) as resp:
                data = resp.read()
            tmp_path.write_bytes(data)
            tmp_path.replace(model_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return model_path

    def detect(
        self,
        rgb: np.ndarray,
        bgr: np.ndarray,
    ) -> tuple[list[DetectionBox], list[DetectionBox]]:
        faces: list[DetectionBox] = []
        if self._config.enable_face_blur:
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )
            result = self._detector.detect(mp_image)
            for det in result.detections or []:
                bbox = det.bounding_box
                score = (
                    float(det.categories[0].score)
                    if det.categories
                    else self._config.face_score_threshold
                )
                if score < self._config.face_score_threshold:
                    continue
                faces.append(
                    DetectionBox(
                        x1=float(bbox.origin_x),
                        y1=float(bbox.origin_y),
                        x2=float(bbox.origin_x + bbox.width),
                        y2=float(bbox.origin_y + bbox.height),
                        score=score,
                        label="face",
                    )
                )

        plates: list[DetectionBox] = []
        if self._lp_helper is not None and self._config.enable_lp_blur:
            _, plates = self._lp_helper.detect(rgb, bgr)
        return faces, plates

    def close(self) -> None:
        if hasattr(self, "_detector") and self._detector is not None:
            self._detector.close()
            self._detector = None


# --- Main Processor Class ---


class EgoBlurProcessor:
    """Batch first-person PII (face & license-plate) privacy processor.

    Prefers official Meta EgoBlur TorchScript models (Apache-2.0) when local weights
    are present, and gracefully supports commercially-compliant fallbacks
    (MediaPipe BlazeFace Apache-2.0 / OpenCV Haar Apache-2.0) or skip/error policies
    when weights have not yet been downloaded from Project Aria.
    """

    def __init__(self, config: EgoBlurConfig | None = None) -> None:
        self.config = config or EgoBlurConfig()
        self._warnings: list[str] = []
        self._backend: _BaseDetectorBackend = self._initialize_backend()

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def license_name(self) -> str:
        return self._backend.license_name

    @property
    def warnings(self) -> list[str]:
        return list(self._warnings)

    def _initialize_backend(self) -> _BaseDetectorBackend:
        cfg = self.config
        face_path, lp_path = resolve_egoblur_weight_paths(cfg)
        has_egoblur_weights = face_path is not None or lp_path is not None

        if cfg.backend == "noop_skip":
            self._warnings.append("Privacy blurring explicitly set to noop_skip.")
            return _NoOpSkipBackend()

        if cfg.backend == "egoblur":
            if not has_egoblur_weights:
                msg = missing_weights_message(Path(cfg.model_dir))
                if cfg.missing_weights_policy == "skip":
                    self._warnings.append(msg)
                    return _NoOpSkipBackend()
                raise EgoBlurWeightsNotFoundError(msg)
            return _TorchScriptEgoBlurBackend(face_path, lp_path, cfg)

        if cfg.backend == "mediapipe_blazeface":
            return _MediaPipeBlazeFaceBackend(cfg)

        if cfg.backend == "opencv_haar":
            return _OpenCVHaarBackend(cfg)

        # backend == "auto"
        if has_egoblur_weights:
            try:
                return _TorchScriptEgoBlurBackend(face_path, lp_path, cfg)
            except RuntimeError as exc:
                self._warnings.append(
                    f"EgoBlur weights found but TorchScript runtime unavailable: {exc}"
                )
                if cfg.missing_weights_policy == "error":
                    raise
                if cfg.missing_weights_policy == "skip":
                    return _NoOpSkipBackend()

        missing_msg = missing_weights_message(Path(cfg.model_dir))
        if cfg.missing_weights_policy == "error":
            raise EgoBlurWeightsNotFoundError(missing_msg)
        if cfg.missing_weights_policy == "skip":
            self._warnings.append(missing_msg)
            return _NoOpSkipBackend()

        # missing_weights_policy == "fallback"
        self._warnings.append(
            f"{missing_msg} Falling back to commercially-compliant open-source detector."
        )
        try:
            return _MediaPipeBlazeFaceBackend(cfg)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self._warnings.append(f"MediaPipe BlazeFace fallback unavailable: {exc}")

        try:
            return _OpenCVHaarBackend(cfg)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self._warnings.append(f"OpenCV Haar fallback unavailable: {exc}")

        self._warnings.append(
            "No local CV runtime available; running graceful noop_skip passthrough."
        )
        return _NoOpSkipBackend()

    def process_frame(
        self,
        frame: np.ndarray,
    ) -> tuple[np.ndarray, list[DetectionBox], list[DetectionBox]]:
        """Detect and blur faces/license plates on a single frame."""
        rgb, bgr = _normalize_frame_channels(frame, self.config.input_color_order)
        faces, plates = self._backend.detect(rgb, bgr)
        all_boxes = [*faces, *plates]
        blurred = blur_boxes_on_frame(
            frame,
            all_boxes,
            kernel_size=self.config.blur_kernel_size,
            sigma=self.config.blur_sigma,
            scale_factor=self.config.scale_factor_detections,
            blur_shape=self.config.blur_shape,
        )
        return blurred, faces, plates

    def process_frames(
        self,
        frames: Sequence[np.ndarray],
        output_dir: Path | str | None = None,
        filenames: Sequence[str] | None = None,
    ) -> PrivacyBlurResult:
        """Process a sequence of in-memory NumPy frames and return blurred outputs + stats."""
        if filenames is not None and len(filenames) != len(frames):
            raise ValueError(
                f"filenames length ({len(filenames)}) must match frames length ({len(frames)})"
            )

        out_dir_path = Path(output_dir).expanduser() if output_dir is not None else None
        if out_dir_path is not None:
            out_dir_path.mkdir(parents=True, exist_ok=True)

        blurred_frames: list[np.ndarray] = []
        output_paths: list[Path] = []
        per_frame_dets: list[list[dict[str, Any]]] = []
        total_faces = 0
        total_plates = 0

        t0 = time.perf_counter()
        for idx, frame in enumerate(frames):
            blurred, faces, plates = self.process_frame(frame)
            total_faces += len(faces)
            total_plates += len(plates)
            blurred_frames.append(blurred)
            per_frame_dets.append([b.to_dict() for b in (*faces, *plates)])

            if out_dir_path is not None:
                fname = filenames[idx] if filenames is not None else f"frame_{idx:06d}.png"
                saved = save_image(
                    blurred,
                    out_dir_path / fname,
                    color_order=self.config.input_color_order,
                )
                output_paths.append(saved)

        total_ms = (time.perf_counter() - t0) * 1000.0
        n_frames = len(frames)
        avg_ms = (total_ms / n_frames) if n_frames > 0 else 0.0

        stats = PrivacyBlurStats(
            frames_processed=n_frames,
            faces_blurred=total_faces,
            plates_blurred=total_plates,
            avg_ms_per_frame=round(avg_ms, 3),
            backend=self._backend.name,
            license=self._backend.license_name,
            device_requested=self.config.device,
            device_used=self._backend.device_used,
            mps_fallback_to_cpu=self._backend.mps_fallback_to_cpu,
            mps_fallback_reason=self._backend.mps_fallback_reason,
            total_ms=round(total_ms, 3),
            warnings=list(self._warnings),
            per_frame_detections=per_frame_dets,
        )
        return PrivacyBlurResult(
            frames=blurred_frames,
            stats=stats,
            output_paths=output_paths,
        )

    def process_directory(
        self,
        input_dir: Path | str,
        output_dir: Path | str | None = None,
        extensions: tuple[str, ...] = IMAGE_EXTENSIONS,
        max_frames: int | None = None,
    ) -> PrivacyBlurResult:
        """Load all image frames in ``input_dir`` (sorted), blur PII, and optionally save."""
        in_dir = Path(input_dir).expanduser()
        if not in_dir.is_dir():
            raise FileNotFoundError(f"Input frame directory not found: {in_dir}")

        ext_set = {e.lower() for e in extensions}
        image_files = sorted(
            p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in ext_set
        )
        if max_frames is not None:
            if max_frames < 0:
                raise ValueError(f"max_frames must be >= 0, got {max_frames}")
            image_files = image_files[:max_frames]

        frames = [
            load_image(p, color_order=self.config.input_color_order) for p in image_files
        ]
        filenames = [p.name for p in image_files]
        return self.process_frames(frames, output_dir=output_dir, filenames=filenames)

    def close(self) -> None:
        if hasattr(self._backend, "close"):
            self._backend.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def blur_frames(
    source: Path | str | Sequence[np.ndarray],
    config: EgoBlurConfig | None = None,
    output_dir: Path | str | None = None,
    max_frames: int | None = None,
) -> PrivacyBlurResult:
    """High-level entry point accepting either a frame directory or ``list[np.ndarray]``."""
    with EgoBlurProcessor(config=config) as processor:
        if isinstance(source, (Path, str)):
            return processor.process_directory(
                source,
                output_dir=output_dir,
                max_frames=max_frames,
            )
        frames = list(source[:max_frames]) if max_frames is not None else list(source)
        return processor.process_frames(frames, output_dir=output_dir)
