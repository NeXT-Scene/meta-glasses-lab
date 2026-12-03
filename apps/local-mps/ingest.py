"""Multi-source video/frame ingestion & sharpness-gated keyframe selection for Local MPS.

Supports:
- ``ego-capture`` session directory (``session.json``, ``video.mp4``, ``frames.jsonl``,
  optional ``glasses_motion.jsonl``, ``band_motion.jsonl``, ``band_gestures.jsonl``)
- Standalone MP4/MOV video file (plus optional IMU JSONL)
- TUM RGB-D sequence (via ``apps/local-mps/bench/tum.py``)
- Directory of RGB images (``*.png`` / ``*.jpg``)

Reuses ``apps/gsplat-scanner/quality_gate.py`` (``evaluate_frame``) for Laplacian
sharpness and exposure quality gating so blurry frames are filtered before geometry.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
GSPLAT_DIR = ROOT_DIR / "apps" / "gsplat-scanner"
LOCAL_MPS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT_DIR), str(GSPLAT_DIR), str(LOCAL_MPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from quality_gate import DEFAULT_MIN_LAPLACIAN_VAR, evaluate_frame


@dataclass
class IngestedFrame:
    """Single selected keyframe with quality metrics and timestamps."""

    frame_index: int
    tracking_timestamp_us: int
    utc_timestamp_ns: int
    file_path: str
    sharpness_var: float
    mean_luma: float
    quality_score: float
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IngestedSession:
    """Normalized ingested session ready for calibration, geometry, hands, and privacy."""

    session_id: str
    source_type: str  # "ego_capture" | "video" | "tum" | "image_dir"
    source_path: str
    frames: list[np.ndarray]
    frame_meta: list[IngestedFrame]
    fps: float = 30.0
    intrinsics_hint: np.ndarray | None = None
    gt_poses_T_world_cam: np.ndarray | None = None
    glasses_imu: list[dict[str, Any]] = field(default_factory=list)
    band_motion: list[dict[str, Any]] = field(default_factory=list)
    band_gestures: list[dict[str, Any]] = field(default_factory=list)
    rejected_count: int = 0
    total_decoded: int = 0

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "fps": self.fps,
            "rejected_count": self.rejected_count,
            "total_decoded": self.total_decoded,
            "intrinsics_hint": None if self.intrinsics_hint is None else self.intrinsics_hint.tolist(),
            "frame_meta": [m.to_dict() for m in self.frame_meta],
            "glasses_imu_count": len(self.glasses_imu),
            "band_motion_count": len(self.band_motion),
            "band_gestures_count": len(self.band_gestures),
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def decode_video_frames(
    video_path: str | Path,
    *,
    stride: int = 1,
    max_frames: int = 200,
) -> tuple[list[np.ndarray], list[int], float]:
    """Decode RGB uint8 frames from a video file using OpenCV, PyAV, or ffmpeg fallback.

    Returns ``(rgb_frames, timestamps_us, fps)``.
    """
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video file not found: {vp}")

    stride = max(1, int(stride))
    max_frames = max(1, int(max_frames))

    # 1. Try OpenCV
    try:
        import cv2

        cap = cv2.VideoCapture(str(vp))
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0.0:
                fps = 30.0
            frames: list[np.ndarray] = []
            ts_us: list[int] = []
            idx = 0
            while len(frames) < max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    t_us = round(pos_ms * 1000.0) if pos_ms > 0 else round(idx * 1_000_000.0 / fps)
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    ts_us.append(t_us)
                idx += 1
            cap.release()
            if frames:
                return frames, ts_us, fps
    except ImportError:
        pass

    # 2. Try PyAV
    try:
        import av

        frames = []
        ts_us = []
        with av.open(str(vp)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 30.0
            for idx, frame in enumerate(container.decode(video=0)):
                if idx % stride != 0:
                    continue
                frames.append(frame.to_ndarray(format="rgb24"))
                if frame.pts is not None and stream.time_base is not None:
                    ts_us.append(round(float(frame.pts * stream.time_base) * 1_000_000.0))
                else:
                    ts_us.append(round(idx * 1_000_000.0 / fps))
                if len(frames) >= max_frames:
                    break
        if frames:
            return frames, ts_us, fps
    except ImportError:
        pass

    # 3. Fallback to ffmpeg CLI -> temporary PNGs
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "Unable to decode video: none of opencv-python, av (PyAV), or ffmpeg CLI is available."
        )
    with tempfile.TemporaryDirectory(prefix="mnesis_ingest_") as tmp:
        out_pat = str(Path(tmp) / "frame_%06d.png")
        vf = f"select=not(mod(n\\,{stride}))"
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(vp),
            "-vf",
            vf,
            "-vsync",
            "vfr",
            "-frames:v",
            str(max_frames),
            out_pat,
        ]
        subprocess.run(cmd, check=True)
        pngs = sorted(Path(tmp).glob("frame_*.png"))
        fps = 30.0
        frames = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in pngs]
        ts_us = [round(i * stride * 1_000_000.0 / fps) for i in range(len(frames))]
        return frames, ts_us, fps


def filter_and_select_keyframes(
    frames: list[np.ndarray],
    timestamps_us: list[int],
    *,
    frame_paths: list[str] | None = None,
    min_sharpness: float = DEFAULT_MIN_LAPLACIAN_VAR,
    max_frames: int = 120,
    keep_min_frames: int = 4,
    save_dir: Path | None = None,
    base_utc_ns: int | None = None,
) -> tuple[list[np.ndarray], list[IngestedFrame], int]:
    """Run quality_gate sharpness/exposure evaluation and select up to `max_frames` sharp keyframes."""
    if len(frames) != len(timestamps_us):
        raise ValueError(f"frames ({len(frames)}) and timestamps_us ({len(timestamps_us)}) length mismatch")

    utc0 = base_utc_ns if base_utc_ns is not None else int(time.time() * 1e9)
    scored: list[tuple[int, np.ndarray, int, float, float, bool]] = []
    for idx, (img, ts_us) in enumerate(zip(frames, timestamps_us, strict=True)):
        rep = evaluate_frame(img, min_laplacian_var=min_sharpness)
        scored.append((idx, img, int(ts_us), float(rep.sharpness_var), float(rep.exposure.mean_luma), bool(rep.passed)))

    passed = [item for item in scored if item[5]]
    rejected_count = len(scored) - len(passed)

    # Guarantee we never drop below keep_min_frames on low-texture/synthetic scenes
    if len(passed) < min(keep_min_frames, len(scored)):
        by_sharp = sorted(scored, key=lambda x: x[3], reverse=True)
        kept_indices = {x[0] for x in by_sharp[: min(keep_min_frames, len(scored))]}
        passed = [item for item in scored if item[0] in kept_indices]
        rejected_count = len(scored) - len(passed)

    # Uniformly subsample if still above max_frames
    if len(passed) > max_frames:
        pick = np.linspace(0, len(passed) - 1, max_frames, dtype=int)
        passed = [passed[int(i)] for i in pick]

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    selected_imgs: list[np.ndarray] = []
    selected_meta: list[IngestedFrame] = []
    for out_i, (orig_idx, img, ts_us, sharp, luma, _ok) in enumerate(passed):
        h, w = img.shape[:2]
        if frame_paths is not None and orig_idx < len(frame_paths):
            fpath = frame_paths[orig_idx]
        elif save_dir is not None:
            dest = save_dir / f"frame_{out_i + 1:04d}.png"
            Image.fromarray(img).save(dest)
            fpath = str(dest)
        else:
            fpath = f"frames/frame_{out_i + 1:04d}.png"

        q_score = min(1.0, max(0.25, sharp / max(min_sharpness * 3.0, 1.0)))
        selected_imgs.append(img)
        selected_meta.append(
            IngestedFrame(
                frame_index=orig_idx,
                tracking_timestamp_us=ts_us,
                utc_timestamp_ns=utc0 + ts_us * 1000,
                file_path=fpath,
                sharpness_var=round(sharp, 2),
                mean_luma=round(luma, 2),
                quality_score=round(q_score, 4),
                width=int(w),
                height=int(h),
            )
        )
    return selected_imgs, selected_meta, rejected_count


def ingest_ego_capture(
    session_dir: str | Path,
    *,
    stride: int = 5,
    max_frames: int = 120,
    min_sharpness: float = DEFAULT_MIN_LAPLACIAN_VAR,
    save_frames_dir: Path | None = None,
) -> IngestedSession:
    """Ingest a standard `apps/ego-capture/` session directory."""
    root = Path(session_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"ego-capture directory not found: {root}")

    session_meta = (
        json.loads((root / "session.json").read_text(encoding="utf-8"))
        if (root / "session.json").exists()
        else {}
    )
    session_id = str(session_meta.get("session_id", root.name))
    base_utc_ns = int(session_meta.get("start_utc_ns", time.time() * 1e9))

    frames_log = _read_jsonl(root / "frames.jsonl")
    video_path = root / "video.mp4"
    frames_subdir = root / "frames"

    raw_frames: list[np.ndarray] = []
    raw_ts_us: list[int] = []
    raw_paths: list[str] | None = None
    fps = float(session_meta.get("fps", 30.0))

    if video_path.exists():
        raw_frames, decoded_ts_us, fps = decode_video_frames(
            video_path, stride=stride, max_frames=max_frames * 2
        )
        if frames_log:
            # Align ptsUs from frames.jsonl by strided index
            raw_ts_us = []
            for k in range(len(raw_frames)):
                src_idx = k * max(1, stride)
                if src_idx < len(frames_log):
                    entry = frames_log[src_idx]
                    ts_val = entry.get("pts_us", entry.get("ptsUs", entry.get("tracking_timestamp_us")))
                    raw_ts_us.append(int(ts_val) if ts_val is not None else decoded_ts_us[k])
                else:
                    raw_ts_us.append(decoded_ts_us[k])
        else:
            raw_ts_us = decoded_ts_us
    elif frames_subdir.is_dir():
        img_files = sorted(
            [p for p in frames_subdir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
        img_files = img_files[:: max(1, stride)][: max_frames * 2]
        raw_frames = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in img_files]
        raw_paths = [str(p) for p in img_files]
        raw_ts_us = [round(i * stride * 1_000_000.0 / max(fps, 1.0)) for i in range(len(raw_frames))]
    else:
        raise FileNotFoundError(f"No video.mp4 or frames/ directory found in ego-capture session: {root}")

    selected_imgs, selected_meta, rejected = filter_and_select_keyframes(
        raw_frames,
        raw_ts_us,
        frame_paths=raw_paths,
        min_sharpness=min_sharpness,
        max_frames=max_frames,
        save_dir=save_frames_dir,
        base_utc_ns=base_utc_ns,
    )

    glasses_imu = _read_jsonl(root / "glasses_motion.jsonl")
    band_motion = _read_jsonl(root / "band_motion.jsonl")
    band_gestures = _read_jsonl(root / "band_gestures.jsonl")

    return IngestedSession(
        session_id=session_id,
        source_type="ego_capture",
        source_path=str(root),
        frames=selected_imgs,
        frame_meta=selected_meta,
        fps=fps,
        glasses_imu=glasses_imu,
        band_motion=band_motion,
        band_gestures=band_gestures,
        rejected_count=rejected,
        total_decoded=len(raw_frames),
    )


def ingest_video(
    video_path: str | Path,
    *,
    imu_path: str | Path | None = None,
    session_id: str | None = None,
    stride: int = 5,
    max_frames: int = 120,
    min_sharpness: float = DEFAULT_MIN_LAPLACIAN_VAR,
    save_frames_dir: Path | None = None,
) -> IngestedSession:
    """Ingest a standalone MP4/MOV video (plus optional IMU JSONL)."""
    vp = Path(video_path)
    raw_frames, raw_ts_us, fps = decode_video_frames(vp, stride=stride, max_frames=max_frames * 2)
    selected_imgs, selected_meta, rejected = filter_and_select_keyframes(
        raw_frames,
        raw_ts_us,
        min_sharpness=min_sharpness,
        max_frames=max_frames,
        save_dir=save_frames_dir,
    )
    glasses_imu = _read_jsonl(Path(imu_path)) if imu_path else []
    return IngestedSession(
        session_id=session_id or vp.stem,
        source_type="video",
        source_path=str(vp),
        frames=selected_imgs,
        frame_meta=selected_meta,
        fps=fps,
        glasses_imu=glasses_imu,
        rejected_count=rejected,
        total_decoded=len(raw_frames),
    )


def ingest_tum(
    seq_name: str,
    *,
    tum_root: Path | None = None,
    stride: int = 8,
    max_frames: int = 120,
    min_sharpness: float = 20.0,
) -> IngestedSession:
    """Ingest a TUM RGB-D sequence (e.g. `freiburg1_desk`) with GT poses and intrinsics."""
    from bench.tum import load_tum_sequence

    seq = load_tum_sequence(seq_name, tum_root=tum_root, stride=stride, max_frames=max_frames)
    t0 = float(seq.timestamps_s[0]) if len(seq.timestamps_s) > 0 else 0.0
    ts_us = [round((float(t) - t0) * 1_000_000.0) for t in seq.timestamps_s]
    base_utc_ns = round(t0 * 1e9) if t0 > 1e8 else int(time.time() * 1e9)

    selected_imgs, selected_meta, rejected = filter_and_select_keyframes(
        seq.frames,
        ts_us,
        frame_paths=seq.image_paths,
        min_sharpness=min_sharpness,
        max_frames=max_frames,
        keep_min_frames=len(seq.frames),  # Preserve full TUM eval set for fair ATE comparison
        base_utc_ns=base_utc_ns,
    )
    kept_idx = [m.frame_index for m in selected_meta]
    gt_poses = seq.gt_poses_T_world_cam[kept_idx] if len(kept_idx) else seq.gt_poses_T_world_cam

    return IngestedSession(
        session_id=f"tum-{seq.name}",
        source_type="tum",
        source_path=seq.name,
        frames=selected_imgs,
        frame_meta=selected_meta,
        fps=30.0 / max(1, stride),
        intrinsics_hint=seq.intrinsics,
        gt_poses_T_world_cam=gt_poses,
        rejected_count=rejected,
        total_decoded=len(seq.frames),
    )


def ingest_image_dir(
    image_dir: str | Path,
    *,
    session_id: str | None = None,
    fps: float = 10.0,
    stride: int = 1,
    max_frames: int = 120,
    min_sharpness: float = 10.0,
) -> IngestedSession:
    """Ingest a directory of RGB PNG/JPG frames."""
    root = Path(image_dir)
    files = sorted(p for p in root.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    files = files[:: max(1, stride)]
    if not files:
        raise FileNotFoundError(f"No RGB images found in {root}")
    frames = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in files]
    ts_us = [round(i * stride * 1_000_000.0 / max(fps, 1.0)) for i in range(len(frames))]
    selected_imgs, selected_meta, rejected = filter_and_select_keyframes(
        frames,
        ts_us,
        frame_paths=[str(p) for p in files],
        min_sharpness=min_sharpness,
        max_frames=max_frames,
    )
    return IngestedSession(
        session_id=session_id or root.name,
        source_type="image_dir",
        source_path=str(root),
        frames=selected_imgs,
        frame_meta=selected_meta,
        fps=fps,
        rejected_count=rejected,
        total_decoded=len(frames),
    )
