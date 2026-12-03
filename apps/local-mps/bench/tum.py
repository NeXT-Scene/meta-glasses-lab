"""TUM RGB-D dataset loader with RGB-to-groundtruth timestamp association."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_TUM_ROOT = Path.home() / ".cache" / "mnesis-datasets" / "tum"

# Standard ROS/TUM RGB-D camera calibration intrinsics (640x480)
TUM_INTRINSICS: dict[str, np.ndarray] = {
    "freiburg1": np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]], dtype=np.float64),
    "freiburg2": np.array([[520.9, 0.0, 325.1], [0.0, 521.0, 249.7], [0.0, 0.0, 1.0]], dtype=np.float64),
    "freiburg3": np.array([[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]], dtype=np.float64),
}


@dataclass
class TumSequence:
    """Loaded TUM RGB-D sequence subset with synchronized GT poses."""

    name: str
    frames: list[np.ndarray]
    timestamps_s: np.ndarray
    gt_poses_T_world_cam: np.ndarray
    intrinsics: np.ndarray
    image_paths: list[str]


def quat_xyzw_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion ``(qx, qy, qz, qw)`` to a 3x3 rotation matrix."""
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = q / n
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _parse_rgb_txt(path: Path) -> list[tuple[float, str]]:
    entries: list[tuple[float, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            entries.append((float(parts[0]), parts[1]))
    return entries


def _parse_groundtruth_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    stamps: list[float] = []
    poses: list[np.ndarray] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        ts = float(parts[0])
        tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
        qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = quat_xyzw_to_matrix(qx, qy, qz, qw)
        T[:3, 3] = [tx, ty, tz]
        stamps.append(ts)
        poses.append(T)
    return np.asarray(stamps, dtype=np.float64), np.stack(poses, axis=0)


def resolve_tum_dir(seq_name: str, tum_root: Path | None = None) -> Path:
    """Resolve sequence directory under ``tum_root`` supporting both short and ``rgbd_dataset_`` names."""
    root = tum_root or DEFAULT_TUM_ROOT
    candidates = [
        Path(seq_name),
        root / seq_name,
        root / f"rgbd_dataset_{seq_name}",
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / "rgb.txt").exists() and (cand / "groundtruth.txt").exists():
            return cand
    raise FileNotFoundError(
        f"TUM sequence {seq_name!r} not found under {root} (checked {[str(c) for c in candidates]})"
    )


def _infer_intrinsics(seq_name: str) -> np.ndarray:
    lower = seq_name.lower()
    for key, mat in TUM_INTRINSICS.items():
        if key in lower:
            return mat.copy()
    return TUM_INTRINSICS["freiburg1"].copy()


def load_tum_sequence(
    seq_name: str,
    tum_root: Path | None = None,
    stride: int = 8,
    max_frames: int = 120,
    max_time_diff_s: float = 0.02,
    load_images: bool = True,
) -> TumSequence:
    """Load a subsampled TUM RGB-D sequence with nearest-timestamp GT SE(3) poses."""
    seq_dir = resolve_tum_dir(seq_name, tum_root=tum_root)
    rgb_entries = _parse_rgb_txt(seq_dir / "rgb.txt")
    gt_stamps, gt_poses = _parse_groundtruth_txt(seq_dir / "groundtruth.txt")

    matched_ts: list[float] = []
    matched_paths: list[str] = []
    matched_poses: list[np.ndarray] = []

    for ts, rel_path in rgb_entries[:: max(1, stride)]:
        idx = int(np.searchsorted(gt_stamps, ts))
        best_idx = None
        best_diff = max_time_diff_s
        for cand in (idx - 1, idx):
            if 0 <= cand < len(gt_stamps):
                diff = abs(float(gt_stamps[cand]) - ts)
                if diff <= best_diff:
                    best_diff = diff
                    best_idx = cand
        if best_idx is None:
            continue
        matched_ts.append(ts)
        matched_paths.append(str(seq_dir / rel_path))
        matched_poses.append(gt_poses[best_idx])
        if len(matched_ts) >= max_frames:
            break

    if not matched_ts:
        raise ValueError(f"No RGB-GT matches found in {seq_dir} within {max_time_diff_s}s")

    frames: list[np.ndarray] = []
    if load_images:
        for p in matched_paths:
            with Image.open(p) as im:
                frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8))

    return TumSequence(
        name=seq_dir.name,
        frames=frames,
        timestamps_s=np.asarray(matched_ts, dtype=np.float64),
        gt_poses_T_world_cam=np.stack(matched_poses, axis=0),
        intrinsics=_infer_intrinsics(seq_dir.name),
        image_paths=matched_paths,
    )


def make_synthetic_tum_sequence(
    num_frames: int = 12,
    width: int = 160,
    height: int = 120,
    seed: int = 42,
) -> TumSequence:
    """Generate a deterministic synthetic RGB + SE(3) trajectory sequence for unit tests."""
    rng = np.random.default_rng(seed)
    K = np.array([[140.0, 0.0, width / 2.0], [0.0, 140.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    poses: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    stamps = np.linspace(0.0, (num_frames - 1) * 0.1, num_frames)

    yy, xx = np.mgrid[0:height, 0:width]
    for i in range(num_frames):
        theta = 0.08 * i
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array(
            [
                [np.cos(theta), 0.0, np.sin(theta)],
                [0.0, 1.0, 0.0],
                [-np.sin(theta), 0.0, np.cos(theta)],
            ],
            dtype=np.float64,
        )
        T[:3, 3] = [0.15 * i, 0.05 * np.sin(theta), 0.02 * i]
        poses.append(T)

        shift = int(i * 4)
        pattern = (((xx + shift) // 12 + yy // 12) % 2) * 120 + 60
        noise = rng.integers(0, 15, size=(height, width))
        gray = np.clip(pattern + noise, 0, 255).astype(np.uint8)
        frames.append(np.stack([gray, gray, gray], axis=-1))

    return TumSequence(
        name="synthetic_tum",
        frames=frames,
        timestamps_s=stamps,
        gt_poses_T_world_cam=np.stack(poses, axis=0),
        intrinsics=K,
        image_paths=[f"synthetic_{i:04d}.png" for i in range(num_frames)],
    )
