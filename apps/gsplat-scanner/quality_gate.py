"""Frame quality gate, 36-sector spherical coverage, Next-Best-View, and Nerfstudio/COLMAP export.

Designed for Meta Ray-Ban Display 1080p capture workflows feeding DepthCrafter,
SpatialForge, and 3DGS/4DGS reconstruction pipelines:
- Pure numpy + Pillow Laplacian sharpness variance & luminance exposure checks
- Debounced angular-velocity gate (triggers band.buzz only on sustained overspeed)
- 3 pitch rings x 12 azimuth bins (36 sectors) spherical coverage grid + NBV planner
- COLMAP / Nerfstudio ``transforms.json`` + DepthCrafter frame quality manifest export
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ImageInput = Image.Image | np.ndarray

NUM_PITCH_RINGS = 3
NUM_AZIMUTH_BINS = 12
TOTAL_SECTORS = NUM_PITCH_RINGS * NUM_AZIMUTH_BINS  # 36

# Pitch ring boundaries (degrees): Low [-35, -5), Horizon [-5, 25), High [25, 60]
PITCH_RINGS: tuple[tuple[float, float, str], ...] = (
    (-35.0, -5.0, "低环"),
    (-5.0, 25.0, "平视环"),
    (25.0, 60.0, "高环"),
)

DEFAULT_MIN_LAPLACIAN_VAR = 80.0
DEFAULT_MIN_LUMA = 40.0
DEFAULT_MAX_LUMA = 220.0
DEFAULT_MAX_CLIP_RATIO = 0.25
DEFAULT_MAX_ANGULAR_VEL_RAD_S = 1.2


def _to_grayscale_array(image: ImageInput) -> np.ndarray:
    """Convert a PIL Image or numpy array into a float64 2D luminance array [0, 255]."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L"), dtype=np.float64)
        return arr
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        # ITU-R BT.601 luma
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[:, :, 0]
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def compute_laplacian_variance(image: ImageInput) -> float:
    """Compute discrete 3x3 4-neighbor Laplacian variance as a sharpness metric."""
    gray = _to_grayscale_array(image)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[0:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, 0:-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


@dataclass
class ExposureMetrics:
    mean_luma: float
    underexposed_ratio: float
    overexposed_ratio: float
    status: str  # "ok" | "underexposed" | "overexposed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_luma": round(self.mean_luma, 2),
            "underexposed_ratio": round(self.underexposed_ratio, 4),
            "overexposed_ratio": round(self.overexposed_ratio, 4),
            "status": self.status,
        }


def compute_exposure_metrics(
    image: ImageInput,
    min_luma: float = DEFAULT_MIN_LUMA,
    max_luma: float = DEFAULT_MAX_LUMA,
    max_clip_ratio: float = DEFAULT_MAX_CLIP_RATIO,
) -> ExposureMetrics:
    """Evaluate brightness mean and under/over-exposure clipping ratios."""
    gray = _to_grayscale_array(image)
    total = float(gray.size) if gray.size else 1.0
    mean_luma = float(np.mean(gray)) if gray.size else 0.0
    under_ratio = float(np.sum(gray < 20.0)) / total
    over_ratio = float(np.sum(gray > 240.0)) / total

    if mean_luma < min_luma or under_ratio > max_clip_ratio:
        status = "underexposed"
    elif mean_luma > max_luma or over_ratio > max_clip_ratio:
        status = "overexposed"
    else:
        status = "ok"

    return ExposureMetrics(
        mean_luma=mean_luma,
        underexposed_ratio=under_ratio,
        overexposed_ratio=over_ratio,
        status=status,
    )


class DebouncedVelocityGate:
    """Angular-velocity overspeed gate with consecutive-sample debounce and cooldown."""

    def __init__(
        self,
        max_angular_vel: float = DEFAULT_MAX_ANGULAR_VEL_RAD_S,
        debounce_count: int = 2,
        cooldown_s: float = 1.5,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_angular_vel = float(max_angular_vel)
        self.debounce_count = max(1, int(debounce_count))
        self.cooldown_s = float(cooldown_s)
        self._clock = clock or time.monotonic
        self._consecutive_over = 0
        self._last_trigger_ts: float | None = None

    def update(self, angular_vel_rad_s: float) -> tuple[bool, bool]:
        """Return ``(is_overspeed, should_buzz_alert)``."""
        is_over = abs(float(angular_vel_rad_s)) > self.max_angular_vel
        if not is_over:
            self._consecutive_over = 0
            return False, False

        self._consecutive_over += 1
        if self._consecutive_over < self.debounce_count:
            return True, False

        now = self._clock()
        if self._last_trigger_ts is not None and (now - self._last_trigger_ts) < self.cooldown_s:
            return True, False

        self._last_trigger_ts = now
        return True, True


@dataclass
class FrameQualityReport:
    sharpness_var: float
    sharpness_ok: bool
    exposure: ExposureMetrics
    exposure_ok: bool
    angular_vel_rad_s: float
    overspeed_raw: bool
    overspeed_alert: bool
    passed: bool
    reject_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sharpness_var": round(self.sharpness_var, 2),
            "sharpness_ok": self.sharpness_ok,
            "exposure": self.exposure.to_dict(),
            "exposure_ok": self.exposure_ok,
            "angular_vel_rad_s": round(self.angular_vel_rad_s, 3),
            "overspeed_raw": self.overspeed_raw,
            "overspeed_alert": self.overspeed_alert,
            "passed": self.passed,
            "reject_reason": self.reject_reason,
        }


def evaluate_frame(
    image: ImageInput,
    angular_vel_rad_s: float = 0.0,
    velocity_gate: DebouncedVelocityGate | None = None,
    min_laplacian_var: float = DEFAULT_MIN_LAPLACIAN_VAR,
) -> FrameQualityReport:
    """Run sharpness, exposure, and debounced angular-velocity gate on one frame."""
    sharpness = compute_laplacian_variance(image)
    sharpness_ok = sharpness >= min_laplacian_var
    exposure = compute_exposure_metrics(image)
    exposure_ok = exposure.status == "ok"

    gate = velocity_gate or DebouncedVelocityGate(debounce_count=1)
    overspeed_raw, overspeed_alert = gate.update(angular_vel_rad_s)

    passed = sharpness_ok and exposure_ok and not overspeed_raw
    reject_reason = None
    if overspeed_raw:
        reject_reason = "angular_overspeed"
    elif not sharpness_ok:
        reject_reason = "motion_blur"
    elif not exposure_ok:
        reject_reason = exposure.status

    return FrameQualityReport(
        sharpness_var=sharpness,
        sharpness_ok=sharpness_ok,
        exposure=exposure,
        exposure_ok=exposure_ok,
        angular_vel_rad_s=float(angular_vel_rad_s),
        overspeed_raw=overspeed_raw,
        overspeed_alert=overspeed_alert,
        passed=passed,
        reject_reason=reject_reason,
    )


@dataclass
class SectorRecord:
    sector_id: int
    ring_idx: int
    az_idx: int
    covered: bool = False
    best_sharpness: float = 0.0
    frame_count: int = 0
    best_frame_path: str | None = None
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0


@dataclass
class CapturedFrame:
    frame_id: int
    file_path: str
    yaw_deg: float
    pitch_deg: float
    sector_id: int
    quality: FrameQualityReport
    timestamp: float = field(default_factory=time.time)


@dataclass
class NextBestView:
    complete: bool
    sector_id: int | None
    ring_idx: int | None
    az_idx: int | None
    target_yaw_deg: float
    target_pitch_deg: float
    delta_yaw_deg: float
    delta_pitch_deg: float
    direction_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _wrap_angle_deg(delta: float) -> float:
    return ((delta + 180.0) % 360.0) - 180.0


def pose_to_sector(yaw_deg: float, pitch_deg: float) -> tuple[int, int, int]:
    """Map ``(yaw_deg, pitch_deg)`` to ``(ring_idx, az_idx, sector_id)`` in 3x12 grid."""
    az_norm = float(yaw_deg) % 360.0
    az_idx = min(NUM_AZIMUTH_BINS - 1, int(az_norm // (360.0 / NUM_AZIMUTH_BINS)))

    ring_idx = 1  # Horizon fallback
    if pitch_deg < PITCH_RINGS[0][1]:
        ring_idx = 0
    elif pitch_deg >= PITCH_RINGS[2][0]:
        ring_idx = 2

    sector_id = ring_idx * NUM_AZIMUTH_BINS + az_idx
    return ring_idx, az_idx, sector_id


def sector_center_pose(ring_idx: int, az_idx: int) -> tuple[float, float]:
    """Return canonical ``(yaw_deg, pitch_deg)`` center for a sector."""
    yaw_deg = az_idx * (360.0 / NUM_AZIMUTH_BINS) + (180.0 / NUM_AZIMUTH_BINS)
    low, high, _ = PITCH_RINGS[ring_idx]
    pitch_deg = 0.5 * (low + high)
    return yaw_deg, pitch_deg


class SphericalCoverageGrid:
    """3 pitch rings x 12 azimuth sectors (36 sectors) spherical reconstruction tracker."""

    def __init__(self) -> None:
        self.sectors: list[SectorRecord] = [
            SectorRecord(
                sector_id=r * NUM_AZIMUTH_BINS + a,
                ring_idx=r,
                az_idx=a,
                yaw_deg=sector_center_pose(r, a)[0],
                pitch_deg=sector_center_pose(r, a)[1],
            )
            for r in range(NUM_PITCH_RINGS)
            for a in range(NUM_AZIMUTH_BINS)
        ]
        self.captured_frames: list[CapturedFrame] = []
        self.all_reports: list[dict[str, Any]] = []

    @property
    def covered_count(self) -> int:
        return sum(1 for s in self.sectors if s.covered)

    @property
    def coverage_ratio(self) -> float:
        return self.covered_count / float(TOTAL_SECTORS)

    @property
    def coverage_percent(self) -> int:
        return round(self.coverage_ratio * 100.0)

    def ring_counts(self) -> list[int]:
        """Return number of covered sectors per pitch ring [low, horizon, high]."""
        return [
            sum(1 for s in self.sectors if s.ring_idx == r and s.covered)
            for r in range(NUM_PITCH_RINGS)
        ]

    def record_frame(
        self,
        yaw_deg: float,
        pitch_deg: float,
        quality: FrameQualityReport,
        file_path: str = "",
    ) -> tuple[int, bool]:
        """Record a frame evaluation into the 36-sector grid. Returns ``(sector_id, newly_covered)``."""
        ring_idx, az_idx, sector_id = pose_to_sector(yaw_deg, pitch_deg)
        frame_id = len(self.all_reports) + 1
        rel_path = file_path or f"images/frame_{frame_id:04d}.png"

        self.all_reports.append(
            {
                "frame_id": frame_id,
                "file_path": rel_path,
                "yaw_deg": round(yaw_deg % 360.0, 2),
                "pitch_deg": round(pitch_deg, 2),
                "sector_id": sector_id,
                "ring_idx": ring_idx,
                "az_idx": az_idx,
                **quality.to_dict(),
            }
        )

        if not quality.passed:
            return sector_id, False

        sector = self.sectors[sector_id]
        newly_covered = not sector.covered
        sector.covered = True
        sector.frame_count += 1
        if quality.sharpness_var >= sector.best_sharpness:
            sector.best_sharpness = quality.sharpness_var
            sector.best_frame_path = rel_path
            sector.yaw_deg = yaw_deg % 360.0
            sector.pitch_deg = pitch_deg

        self.captured_frames.append(
            CapturedFrame(
                frame_id=frame_id,
                file_path=rel_path,
                yaw_deg=yaw_deg % 360.0,
                pitch_deg=pitch_deg,
                sector_id=sector_id,
                quality=quality,
            )
        )
        return sector_id, newly_covered

    def next_best_view(self, current_yaw_deg: float = 0.0, current_pitch_deg: float = 10.0) -> NextBestView:
        """Select nearest uncovered spherical sector and format <=18-char direction hint."""
        uncovered = [s for s in self.sectors if not s.covered]
        if not uncovered:
            return NextBestView(
                complete=True,
                sector_id=None,
                ring_idx=None,
                az_idx=None,
                target_yaw_deg=current_yaw_deg % 360.0,
                target_pitch_deg=current_pitch_deg,
                delta_yaw_deg=0.0,
                delta_pitch_deg=0.0,
                direction_hint="扫描完成 36/36",
            )

        def cost(sec: SectorRecord) -> tuple[float, int]:
            ty, tp = sector_center_pose(sec.ring_idx, sec.az_idx)
            dy = abs(_wrap_angle_deg(ty - current_yaw_deg))
            dp = abs(tp - current_pitch_deg)
            return (dy + 1.5 * dp, sec.sector_id)

        best = min(uncovered, key=cost)
        ty, tp = sector_center_pose(best.ring_idx, best.az_idx)
        dy = _wrap_angle_deg(ty - current_yaw_deg)
        dp = tp - current_pitch_deg

        if abs(dy) < 10.0:
            yaw_hint = "正前"
        elif dy > 0:
            yaw_hint = f"右转{round(abs(dy))}°"
        else:
            yaw_hint = f"左转{round(abs(dy))}°"

        if abs(dp) < 8.0:
            pitch_hint = "平视"
        elif dp > 0:
            pitch_hint = f"抬头{round(abs(dp))}°"
        else:
            pitch_hint = f"低头{round(abs(dp))}°"

        return NextBestView(
            complete=False,
            sector_id=best.sector_id,
            ring_idx=best.ring_idx,
            az_idx=best.az_idx,
            target_yaw_deg=round(ty, 1),
            target_pitch_deg=round(tp, 1),
            delta_yaw_deg=round(dy, 1),
            delta_pitch_deg=round(dp, 1),
            direction_hint=f"{yaw_hint} {pitch_hint}",
        )


def pose_to_c2w_matrix(yaw_deg: float, pitch_deg: float, radius_m: float = 1.5) -> list[list[float]]:
    """Construct an orthonormal 4x4 camera-to-world transform matrix looking at the origin."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)

    # Camera position on sphere around origin (Z-up world)
    cx = radius_m * math.cos(pitch) * math.cos(yaw)
    cy = radius_m * math.cos(pitch) * math.sin(yaw)
    cz = radius_m * math.sin(pitch)
    cam_pos = np.array([cx, cy, cz], dtype=np.float64)

    # Nerfstudio/OpenGL convention: camera -Z looks at origin, +Y up
    forward = -cam_pos / max(1e-8, float(np.linalg.norm(cam_pos)))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.99:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    right = np.cross(forward, world_up)
    right /= max(1e-8, float(np.linalg.norm(right)))
    up = np.cross(right, forward)
    up /= max(1e-8, float(np.linalg.norm(up)))

    # Columns: [right, up, -forward, cam_pos]
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -forward
    c2w[:3, 3] = cam_pos
    return [[round(float(val), 6) for val in row] for row in c2w]


def make_synthetic_frame(
    width: int = 160,
    height: int = 120,
    sharp: bool = True,
    brightness: float = 135.0,
    seed: int = 0,
) -> Image.Image:
    """Create a deterministic synthetic RGB frame for testing and --demo mode."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    if sharp:
        checker = ((xx // 8 + yy // 8) % 2) * 140.0 - 70.0
        stripes = 35.0 * np.sin(xx * 0.45) + 25.0 * np.cos(yy * 0.35)
        noise = rng.normal(0.0, 12.0, size=(height, width))
        base = brightness + checker + stripes + noise
    else:
        # Smooth low-frequency gradient -> very low Laplacian variance
        base = brightness + 6.0 * np.sin(xx * 0.04) + 6.0 * np.cos(yy * 0.04)

    base = np.clip(base, 0.0, 255.0).astype(np.uint8)
    rgb = np.stack([base, np.clip(base * 0.96, 0, 255).astype(np.uint8), base], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def export_nerfstudio_dataset(
    output_dir: str | Path,
    grid: SphericalCoverageGrid,
    width: int = 1920,
    height: int = 1080,
    fl_x: float = 1240.0,
    fl_y: float = 1240.0,
    images_by_path: dict[str, Image.Image] | None = None,
) -> dict[str, Any]:
    """Export COLMAP, Nerfstudio ``transforms.json``, and DepthCrafter quality manifests."""
    out = Path(output_dir)
    images_dir = out / "images"
    colmap_dir = out / "colmap" / "sparse" / "0"
    depth_dir = out / "depthcrafter"
    images_dir.mkdir(parents=True, exist_ok=True)
    colmap_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    frames_json: list[dict[str, Any]] = []
    colmap_image_lines: list[str] = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]

    for idx, cf in enumerate(grid.captured_frames, start=1):
        c2w = pose_to_c2w_matrix(cf.yaw_deg, cf.pitch_deg)
        if images_by_path and cf.file_path in images_by_path:
            dest = out / cf.file_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            images_by_path[cf.file_path].save(dest)

        frames_json.append(
            {
                "file_path": cf.file_path,
                "transform_matrix": c2w,
                "sharpness": round(cf.quality.sharpness_var, 2),
                "mean_luma": round(cf.quality.exposure.mean_luma, 2),
                "sector_id": cf.sector_id,
                "yaw_deg": round(cf.yaw_deg, 2),
                "pitch_deg": round(cf.pitch_deg, 2),
                "depth_map_path": f"depthcrafter/frame_{cf.frame_id:04d}.exr",
            }
        )
        colmap_image_lines.append(
            f"{idx} 1.0 0.0 0.0 0.0 {c2w[0][3]} {c2w[1][3]} {c2w[2][3]} 1 {Path(cf.file_path).name}"
        )
        colmap_image_lines.append("")

    transforms = {
        "camera_model": "OPENCV",
        "fl_x": fl_x,
        "fl_y": fl_y,
        "cx": width / 2.0,
        "cy": height / 2.0,
        "w": width,
        "h": height,
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "aabb_scale": 4,
        "frames": frames_json,
    }
    transforms_path = out / "transforms.json"
    transforms_path.write_text(json.dumps(transforms, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "total_frames_evaluated": len(grid.all_reports),
        "accepted_frames": len(grid.captured_frames),
        "covered_sectors": grid.covered_count,
        "total_sectors": TOTAL_SECTORS,
        "coverage_ratio": round(grid.coverage_ratio, 4),
        "ring_counts": grid.ring_counts(),
        "frames": grid.all_reports,
    }
    manifest_path = out / "frame_quality_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    (colmap_dir / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        f"1 OPENCV {width} {height} {fl_x} {fl_y} {width / 2.0} {height / 2.0} 0 0 0 0\n",
        encoding="utf-8",
    )
    (colmap_dir / "images.txt").write_text("\n".join(colmap_image_lines) + "\n", encoding="utf-8")
    (colmap_dir / "points3D.txt").write_text("# 3D point list\n", encoding="utf-8")

    depth_manifest = {
        "pipeline": "DepthCrafter-v1.0.1 + SpatialForge + Mnesis-4DGS",
        "exr_enabled": True,
        "sequence_length": len(frames_json),
        "frames": [f["file_path"] for f in frames_json],
    }
    (depth_dir / "depthcrafter_manifest.json").write_text(
        json.dumps(depth_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "output_dir": str(out),
        "transforms_path": str(transforms_path),
        "manifest_path": str(manifest_path),
        "accepted_frames": len(frames_json),
        "covered_sectors": grid.covered_count,
        "coverage_percent": grid.coverage_percent,
    }
