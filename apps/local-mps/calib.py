"""OpenCV ChArUco camera intrinsics calibration and estimated-prior fallback.

Supports:
1. Generating a ChArUco calibration board PNG + fullscreen Mac-screen HTML page
   for quick screen-based calibration of Meta Ray-Ban Display (`greatwhite`).
2. Calibrating camera intrinsics ``K`` and radial-tangential distortion ``dist``
   from a recorded calibration video (or frame list) into
   ``display_camera_calibration.json`` with ``source="charuco"``.
3. Generating physically reasonable fallback intrinsics with
   ``source="estimated_prior"`` when no ChArUco calibration video is available.

Pure-Python helpers (schema validation, JSON load/save, estimated prior, HTML
rendering) run in the lightweight ``.venv``; OpenCV ChArUco rendering and
detection run in ``.venv-perception`` (or any environment with ``opencv-python``
/ ``opencv-contrib-python``).
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

CALIB_SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT_FILENAME = "display_camera_calibration.json"
DEFAULT_DFOV_DEG = 85.0  # Meta Ray-Ban Display (~85 deg diagonal FOV across portrait/landscape)

SUPPORTED_DICTIONARIES: tuple[str, ...] = (
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_6X6_50",
    "DICT_6X6_250",
)


@dataclass(frozen=True)
class CharucoBoardConfig:
    """Physical and topological specification of a ChArUco calibration board."""

    squares_x: int = 7
    squares_y: int = 5
    square_length_m: float = 0.030
    marker_length_m: float = 0.022
    dictionary: str = "DICT_4X4_50"

    def validate(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise ValueError("ChArUco board requires at least 3x3 squares")
        if self.square_length_m <= 0 or self.marker_length_m <= 0:
            raise ValueError("square_length_m and marker_length_m must be positive")
        if self.marker_length_m >= self.square_length_m:
            raise ValueError("marker_length_m must be strictly smaller than square_length_m")
        if self.dictionary not in SUPPORTED_DICTIONARIES:
            raise ValueError(f"Unsupported dictionary {self.dictionary!r}; expected one of {SUPPORTED_DICTIONARIES}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CameraCalibration:
    """Pinhole + radial-tangential camera calibration matching ``display_camera_calibration.json``."""

    K: list[list[float]]
    dist: list[float]
    width: int
    height: int
    reprojection_error: float | None
    source: str  # "charuco" | "estimated_prior"
    camera_model: str = "pinhole_radtan"
    num_frames_used: int = 0
    num_frames_total: int = 0
    board: dict[str, Any] | None = None
    created_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    schema_version: str = CALIB_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def fx(self) -> float:
        return float(self.K[0][0])

    @property
    def fy(self) -> float:
        return float(self.K[1][1])

    @property
    def cx(self) -> float:
        return float(self.K[0][2])

    @property
    def cy(self) -> float:
        return float(self.K[1][2])

    def k_matrix(self) -> np.ndarray:
        return np.asarray(self.K, dtype=np.float64)

    def dist_array(self) -> np.ndarray:
        return np.asarray(self.dist, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "camera_model": self.camera_model,
            "width": int(self.width),
            "height": int(self.height),
            "fx": round(self.fx, 6),
            "fy": round(self.fy, 6),
            "cx": round(self.cx, 6),
            "cy": round(self.cy, 6),
            "K": [[float(v) for v in row] for row in self.K],
            "dist": [float(v) for v in self.dist],
            "reprojection_error": float(self.reprojection_error) if self.reprojection_error is not None else None,
            "num_frames_used": int(self.num_frames_used),
            "num_frames_total": int(self.num_frames_total),
            "board": self.board,
            "created_utc": self.created_utc,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraCalibration:
        ok, errs = validate_calibration_dict(data)
        if not ok:
            raise ValueError(f"Invalid calibration JSON: {'; '.join(errs)}")
        return cls(
            K=[[float(v) for v in row] for row in data["K"]],
            dist=[float(v) for v in data["dist"]],
            width=int(data["width"]),
            height=int(data["height"]),
            reprojection_error=(
                float(data["reprojection_error"]) if data.get("reprojection_error") is not None else None
            ),
            source=str(data["source"]),
            camera_model=str(data.get("camera_model", "pinhole_radtan")),
            num_frames_used=int(data.get("num_frames_used", 0)),
            num_frames_total=int(data.get("num_frames_total", 0)),
            board=data.get("board"),
            created_utc=str(data.get("created_utc", "")),
            schema_version=str(data.get("schema_version", CALIB_SCHEMA_VERSION)),
            metadata=dict(data.get("metadata") or {}),
        )


def validate_calibration_dict(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate a ``display_camera_calibration.json`` dictionary against schema requirements."""
    errors: list[str] = []
    for req in ("K", "dist", "width", "height", "reprojection_error", "source"):
        if req not in data:
            errors.append(f"Missing required field {req!r}")
    if errors:
        return False, errors

    source = data.get("source")
    if source not in ("charuco", "estimated_prior"):
        errors.append(f"Invalid source {source!r}; expected 'charuco' or 'estimated_prior'")

    width = data.get("width")
    height = data.get("height")
    if not isinstance(width, int) or width <= 0:
        errors.append(f"width must be a positive int, got {width!r}")
    if not isinstance(height, int) or height <= 0:
        errors.append(f"height must be a positive int, got {height!r}")

    K = data.get("K")
    if not (isinstance(K, list) and len(K) == 3 and all(isinstance(r, list) and len(r) == 3 for r in K)):
        errors.append("K must be a 3x3 list of numbers")
    else:
        try:
            k_arr = np.asarray(K, dtype=np.float64)
            if not np.all(np.isfinite(k_arr)):
                errors.append("K contains non-finite values")
            elif k_arr[0, 0] <= 0 or k_arr[1, 1] <= 0:
                errors.append("Focal lengths fx/fy in K must be positive")
        except (TypeError, ValueError):
            errors.append("K entries must be numeric")

    dist = data.get("dist")
    if not isinstance(dist, list) or len(dist) < 4:
        errors.append("dist must be a list of at least 4 distortion coefficients")
    else:
        try:
            d_arr = np.asarray(dist, dtype=np.float64)
            if not np.all(np.isfinite(d_arr)):
                errors.append("dist contains non-finite values")
        except (TypeError, ValueError):
            errors.append("dist entries must be numeric")

    reproj = data.get("reprojection_error")
    if source == "charuco":
        if not isinstance(reproj, (int, float)) or not math.isfinite(float(reproj)) or float(reproj) < 0:
            errors.append("charuco calibration requires a finite non-negative reprojection_error")
    elif reproj is not None and (not isinstance(reproj, (int, float)) or float(reproj) < 0):
        errors.append("reprojection_error must be None or non-negative float")

    return len(errors) == 0, errors


def estimate_prior_intrinsics(
    width: int,
    height: int,
    *,
    hfov_deg: float | None = None,
    dfov_deg: float = DEFAULT_DFOV_DEG,
    note: str | None = None,
) -> CameraCalibration:
    """Build a fallback camera calibration using an FOV prior (``source="estimated_prior"``)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}")
    if hfov_deg is not None:
        if not (10.0 <= hfov_deg <= 170.0):
            raise ValueError(f"hfov_deg must be in [10, 170], got {hfov_deg}")
        focal = 0.5 * float(width) / math.tan(math.radians(hfov_deg) / 2.0)
        fov_meta = {"hfov_deg": float(hfov_deg)}
    else:
        if not (10.0 <= dfov_deg <= 170.0):
            raise ValueError(f"dfov_deg must be in [10, 170], got {dfov_deg}")
        diag = math.hypot(float(width), float(height))
        focal = 0.5 * diag / math.tan(math.radians(dfov_deg) / 2.0)
        fov_meta = {"dfov_deg": float(dfov_deg)}

    cx = float(width) / 2.0
    cy = float(height) / 2.0
    K = [
        [round(focal, 6), 0.0, round(cx, 6)],
        [0.0, round(focal, 6), round(cy, 6)],
        [0.0, 0.0, 1.0],
    ]
    meta: dict[str, Any] = dict(fov_meta)
    if note:
        meta["note"] = note
    return CameraCalibration(
        K=K,
        dist=[0.0, 0.0, 0.0, 0.0, 0.0],
        width=int(width),
        height=int(height),
        reprojection_error=None,
        source="estimated_prior",
        metadata=meta,
    )


def save_calibration(calib: CameraCalibration, output_path: str | Path) -> Path:
    """Write ``CameraCalibration`` to JSON (creating parent directories if needed)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calib.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_calibration(path: str | Path) -> CameraCalibration:
    """Load and validate a ``display_camera_calibration.json`` file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return CameraCalibration.from_dict(data)


def render_board_html(
    png_src: str,
    board_config: CharucoBoardConfig,
    *,
    title: str = "Mnesis ChArUco Calibration Target",
) -> str:
    """Generate a self-contained fullscreen HTML page to display the ChArUco board on a Mac screen."""
    board_config.validate()
    sq_mm = board_config.square_length_m * 1000.0
    mk_mm = board_config.marker_length_m * 1000.0
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: 100%; height: 100%;
      background: #111; color: #f4f0e7;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      overflow: hidden;
    }}
    .board-wrap {{
      background: #ffffff;
      padding: 24px;
      border-radius: 6px;
      display: flex; align-items: center; justify-content: center;
      max-width: 94vw; max-height: 84vh;
    }}
    .board-wrap img {{
      display: block;
      max-width: 90vw; max-height: 78vh;
      width: auto; height: auto;
      image-rendering: pixelated;
    }}
    .hud-bar {{
      margin-top: 12px;
      font-size: 13px;
      color: #a39b8b;
      display: flex; gap: 16px; align-items: center;
    }}
    .hud-bar button {{
      background: #d8794f; color: #111; border: none; border-radius: 4px;
      padding: 6px 12px; font-weight: 600; cursor: pointer;
    }}
    body.fullscreen-mode .hud-bar {{ opacity: 0.15; transition: opacity 0.2s; }}
    body.fullscreen-mode .hud-bar:hover {{ opacity: 1.0; }}
  </style>
</head>
<body>
  <div class="board-wrap">
    <img src="{png_src}" alt="ChArUco {board_config.squares_x}x{board_config.squares_y} ({board_config.dictionary})" />
  </div>
  <div class="hud-bar">
    <span>ChArUco {board_config.squares_x}×{board_config.squares_y} · {board_config.dictionary} · square {sq_mm:.1f} mm · marker {mk_mm:.1f} mm</span>
    <span>Record 15–25 angles (tilt, rotate, near &amp; far) with glasses</span>
    <button id="fsBtn" onclick="toggleFS()">Fullscreen (F)</button>
  </div>
  <script>
    function toggleFS() {{
      if (!document.fullscreenElement) {{
        document.documentElement.requestFullscreen().catch(() => {{}});
      }} else {{
        document.exitFullscreen().catch(() => {{}});
      }}
    }}
    document.addEventListener("fullscreenchange", () => {{
      document.body.classList.toggle("fullscreen-mode", !!document.fullscreenElement);
    }});
    document.addEventListener("keydown", (e) => {{
      if (e.key === "f" || e.key === "F") toggleFS();
    }});
  </script>
</body>
</html>
"""


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (cv2) is required for ChArUco board rendering and camera calibration. "
            "Run under .venv-perception/bin/python or install opencv-python."
        ) from exc
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("Installed OpenCV build lacks cv2.aruco; install opencv-python >= 4.7 or opencv-contrib-python.")
    return cv2


def _build_cv2_charuco(cv2: Any, cfg: CharucoBoardConfig) -> tuple[Any, Any]:
    """Create ``(dictionary, board)`` compatible with OpenCV 4.7+ and legacy 4.x builds."""
    cfg.validate()
    dict_id = getattr(cv2.aruco, cfg.dictionary)
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    else:
        aruco_dict = cv2.aruco.Dictionary_get(dict_id)

    if hasattr(cv2.aruco, "CharucoBoard"):
        board = cv2.aruco.CharucoBoard(
            (cfg.squares_x, cfg.squares_y),
            float(cfg.square_length_m),
            float(cfg.marker_length_m),
            aruco_dict,
        )
    else:
        board = cv2.aruco.CharucoBoard_create(
            cfg.squares_x,
            cfg.squares_y,
            float(cfg.square_length_m),
            float(cfg.marker_length_m),
            aruco_dict,
        )
    return aruco_dict, board


def render_charuco_board_image(
    board_config: CharucoBoardConfig | None = None,
    *,
    width_px: int = 1600,
    height_px: int = 1140,
    margin_px: int = 60,
) -> np.ndarray:
    """Render a ChArUco board as a uint8 grayscale NumPy image via OpenCV."""
    cfg = board_config or CharucoBoardConfig()
    cv2 = _import_cv2()
    _, board = _build_cv2_charuco(cv2, cfg)
    if hasattr(board, "generateImage"):
        img = board.generateImage((int(width_px), int(height_px)), marginSize=int(margin_px), borderBits=1)
    else:
        img = board.draw((int(width_px), int(height_px)), marginSize=int(margin_px), borderBits=1)
    return np.asarray(img, dtype=np.uint8)


def generate_charuco_board(
    output_dir: str | Path,
    *,
    board_config: CharucoBoardConfig | None = None,
    width_px: int = 1600,
    height_px: int = 1140,
    margin_px: int = 60,
    embed_png_in_html: bool = True,
) -> dict[str, Path]:
    """Write ``charuco_board.png``, ``charuco_board.html``, and ``charuco_board.json`` to ``output_dir``."""
    cfg = board_config or CharucoBoardConfig()
    cfg.validate()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cv2 = _import_cv2()
    img = render_charuco_board_image(cfg, width_px=width_px, height_px=height_px, margin_px=margin_px)
    png_path = out_dir / "charuco_board.png"
    ok = cv2.imwrite(str(png_path), img)
    if not ok:
        raise RuntimeError(f"Failed to write ChArUco PNG to {png_path}")

    if embed_png_in_html:
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        png_src = f"data:image/png;base64,{b64}"
    else:
        png_src = png_path.name

    html_path = out_dir / "charuco_board.html"
    html_path.write_text(render_board_html(png_src, cfg), encoding="utf-8")

    meta_path = out_dir / "charuco_board.json"
    meta_path.write_text(
        json.dumps(
            {
                **cfg.to_dict(),
                "width_px": int(width_px),
                "height_px": int(height_px),
                "margin_px": int(margin_px),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"png": png_path, "html": html_path, "json": meta_path}


def _detect_charuco_corners(
    cv2: Any,
    gray: np.ndarray,
    aruco_dict: Any,
    board: Any,
    detector: Any | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Detect ChArUco corners and IDs on a single grayscale image across OpenCV versions."""
    if detector is not None:
        charuco_corners, charuco_ids, _marker_corners, _marker_ids = detector.detectBoard(gray)
        return charuco_corners, charuco_ids

    if hasattr(cv2.aruco, "ArucoDetector"):
        marker_detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        marker_corners, marker_ids, _ = marker_detector.detectMarkers(gray)
    else:
        params = cv2.aruco.DetectorParameters_create()
        marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

    if marker_ids is None or len(marker_ids) == 0:
        return None, None

    retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, gray, board
    )
    if retval is None or retval <= 0:
        return None, None
    return charuco_corners, charuco_ids


def _has_non_collinear_points(obj_pts: np.ndarray) -> bool:
    """Return True when 2D planar object points span both X and Y (non-degenerate for homography)."""
    pts = obj_pts.reshape(-1, 3)[:, :2]
    if len(pts) < 4:
        return False
    centered = pts - pts.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    return len(svals) >= 2 and float(svals[1]) > 1e-4


def calibrate_from_frames(
    frames: Sequence[np.ndarray],
    *,
    board_config: CharucoBoardConfig | None = None,
    min_corners: int = 6,
    min_views: int = 5,
    max_views: int = 60,
    fallback_prior: bool = False,
) -> CameraCalibration:
    """Calibrate camera intrinsics from an iterable of BGR/RGB/grayscale NumPy frames."""
    if not frames:
        raise ValueError("frames sequence is empty")

    cfg = board_config or CharucoBoardConfig()
    cfg.validate()

    first = np.asarray(frames[0])
    height, width = int(first.shape[0]), int(first.shape[1])

    cv2 = _import_cv2()
    aruco_dict, board = _build_cv2_charuco(cv2, cfg)
    detector = cv2.aruco.CharucoDetector(board) if hasattr(cv2.aruco, "CharucoDetector") else None

    candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
    board_corners_3d = (
        np.asarray(board.getChessboardCorners(), dtype=np.float32)
        if hasattr(board, "getChessboardCorners")
        else np.asarray(board.chessboardCorners, dtype=np.float32)
    )

    for frame in frames:
        arr = np.asarray(frame)
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
        corners, ids = _detect_charuco_corners(cv2, gray, aruco_dict, board, detector)
        if corners is None or ids is None or len(ids) < min_corners:
            continue

        if hasattr(board, "matchImagePoints"):
            obj_pts, img_pts = board.matchImagePoints(corners, ids)
        else:
            flat_ids = ids.reshape(-1)
            obj_pts = board_corners_3d[flat_ids].reshape(-1, 1, 3)
            img_pts = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)

        if obj_pts is None or img_pts is None or len(obj_pts) < min_corners:
            continue
        if not _has_non_collinear_points(obj_pts):
            continue

        # Score by corner count * normalized bounding-box spread for view selection
        xy = img_pts.reshape(-1, 2)
        spread = float((xy[:, 0].max() - xy[:, 0].min()) * (xy[:, 1].max() - xy[:, 1].min())) / max(
            1.0, float(width * height)
        )
        score = float(len(obj_pts)) * (0.25 + spread)
        candidates.append((score, obj_pts.astype(np.float32), img_pts.astype(np.float32)))

    if len(candidates) < min_views:
        msg = f"Only {len(candidates)} valid ChArUco views detected (need >= {min_views})"
        if fallback_prior:
            logger.warning("%s; falling back to estimated_prior intrinsics", msg)
            return estimate_prior_intrinsics(width, height, note=msg)
        raise RuntimeError(msg)

    if len(candidates) > max_views:
        # Keep top-scoring views while preserving temporal coverage
        indices = np.linspace(0, len(candidates) - 1, max_views, dtype=int)
        selected = [candidates[int(i)] for i in sorted(set(indices))]
    else:
        selected = candidates

    obj_points_list = [c[1] for c in selected]
    img_points_list = [c[2] for c in selected]

    rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points_list,
        img_points_list,
        (width, height),
        None,
        None,
    )
    dist_flat = np.asarray(dist, dtype=np.float64).reshape(-1).tolist()
    while len(dist_flat) < 5:
        dist_flat.append(0.0)

    return CameraCalibration(
        K=[[float(v) for v in row] for row in np.asarray(K, dtype=np.float64).tolist()],
        dist=[float(v) for v in dist_flat[:5]],
        width=width,
        height=height,
        reprojection_error=round(float(rms), 6),
        source="charuco",
        num_frames_used=len(selected),
        num_frames_total=len(frames),
        board=cfg.to_dict(),
    )


def calibrate_from_video(
    video_path: str | Path,
    *,
    output_path: str | Path | None = None,
    board_config: CharucoBoardConfig | None = None,
    frame_stride: int = 5,
    min_corners: int = 6,
    min_views: int = 5,
    max_views: int = 60,
    fallback_prior: bool = True,
) -> CameraCalibration:
    """Read frames from a calibration video, calibrate via ChArUco, and optionally save JSON."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Calibration video not found: {src}")

    cv2 = _import_cv2()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {src}")

    sampled: list[np.ndarray] = []
    stride = max(1, int(frame_stride))
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                sampled.append(frame)
            idx += 1
    finally:
        cap.release()

    if not sampled:
        raise RuntimeError(f"Decoded 0 frames from video: {src}")

    calib = calibrate_from_frames(
        sampled,
        board_config=board_config,
        min_corners=min_corners,
        min_views=min_views,
        max_views=max_views,
        fallback_prior=fallback_prior,
    )
    calib.metadata["video_path"] = str(src)
    calib.metadata["frame_stride"] = stride
    if output_path is not None:
        save_calibration(calib, output_path)
    return calib


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-mps-calib",
        description="OpenCV ChArUco camera calibration & estimated-prior generator for Meta Ray-Ban Display.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_board = sub.add_parser("board", help="Generate ChArUco PNG + fullscreen Mac HTML target")
    p_board.add_argument("--output-dir", default="/tmp/mnesis_charuco_board", help="Directory for PNG & HTML outputs")
    p_board.add_argument("--squares-x", type=int, default=7)
    p_board.add_argument("--squares-y", type=int, default=5)
    p_board.add_argument("--square-mm", type=float, default=30.0)
    p_board.add_argument("--marker-mm", type=float, default=22.0)
    p_board.add_argument("--dictionary", choices=SUPPORTED_DICTIONARIES, default="DICT_4X4_50")
    p_board.add_argument("--width-px", type=int, default=1600)
    p_board.add_argument("--height-px", type=int, default=1140)

    p_cal = sub.add_parser("calibrate", help="Calibrate camera intrinsics from a recorded ChArUco video")
    p_cal.add_argument("--video", required=True, help="Path to recorded calibration MP4 video")
    p_cal.add_argument("--output", default=DEFAULT_OUTPUT_FILENAME, help="Output display_camera_calibration.json path")
    p_cal.add_argument("--squares-x", type=int, default=7)
    p_cal.add_argument("--squares-y", type=int, default=5)
    p_cal.add_argument("--square-mm", type=float, default=30.0)
    p_cal.add_argument("--marker-mm", type=float, default=22.0)
    p_cal.add_argument("--dictionary", choices=SUPPORTED_DICTIONARIES, default="DICT_4X4_50")
    p_cal.add_argument("--stride", type=int, default=5, help="Sample every N-th frame")
    p_cal.add_argument("--no-fallback", action="store_true", help="Raise error instead of estimated_prior fallback")

    p_prior = sub.add_parser("prior", help="Generate fallback estimated_prior display_camera_calibration.json")
    p_prior.add_argument("--width", type=int, required=True)
    p_prior.add_argument("--height", type=int, required=True)
    p_prior.add_argument("--hfov-deg", type=float, default=None)
    p_prior.add_argument("--dfov-deg", type=float, default=DEFAULT_DFOV_DEG)
    p_prior.add_argument("--output", default=DEFAULT_OUTPUT_FILENAME)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")

    try:
        if args.command == "board":
            cfg = CharucoBoardConfig(
                squares_x=args.squares_x,
                squares_y=args.squares_y,
                square_length_m=args.square_mm / 1000.0,
                marker_length_m=args.marker_mm / 1000.0,
                dictionary=args.dictionary,
            )
            paths = generate_charuco_board(
                args.output_dir,
                board_config=cfg,
                width_px=args.width_px,
                height_px=args.height_px,
            )
            print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
            return 0

        if args.command == "calibrate":
            cfg = CharucoBoardConfig(
                squares_x=args.squares_x,
                squares_y=args.squares_y,
                square_length_m=args.square_mm / 1000.0,
                marker_length_m=args.marker_mm / 1000.0,
                dictionary=args.dictionary,
            )
            calib = calibrate_from_video(
                args.video,
                output_path=args.output,
                board_config=cfg,
                frame_stride=args.stride,
                fallback_prior=not args.no_fallback,
            )
            print(json.dumps(calib.to_dict(), indent=2))
            return 0

        if args.command == "prior":
            calib = estimate_prior_intrinsics(
                args.width,
                args.height,
                hfov_deg=args.hfov_deg,
                dfov_deg=args.dfov_deg,
            )
            save_calibration(calib, args.output)
            print(json.dumps(calib.to_dict(), indent=2))
            return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[calib] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
