"""Depth Anything 3 (DA3) adapter for Apple Silicon (MPS / CPU)."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .base import (
    GeometryBackend,
    GeometryResult,
    get_mps_mem_gb,
    get_peak_rss_gb,
    select_torch_device,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
DA3_REPO_DIR = ROOT_DIR / "third_party" / "Depth-Anything-3"
DEFAULT_MODELS_CACHE = Path.home() / ".cache" / "mnesis-models"


def _ensure_cache_env() -> None:
    os.environ.setdefault("HF_HOME", str(DEFAULT_MODELS_CACHE))
    os.environ.setdefault("TORCH_HOME", str(DEFAULT_MODELS_CACHE))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _ensure_da3_path() -> None:
    for cand in (DA3_REPO_DIR, DA3_REPO_DIR / "src"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))

    # Avoid pulling heavy optional export deps (moviepy/open3d) when only running inference.
    if "depth_anything_3.utils.export" not in sys.modules:
        import types

        stub = types.ModuleType("depth_anything_3.utils.export")
        stub.export = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        stub.SUPPORTED_EXPORT_FORMATS = frozenset()  # type: ignore[attr-defined]
        sys.modules["depth_anything_3.utils.export"] = stub


def _extrinsics_w2c_to_c2w(extrinsics: np.ndarray) -> np.ndarray:
    """Convert ``(N, 3, 4)`` or ``(N, 4, 4)`` world-to-cam matrices into ``(N, 4, 4)`` T_world_cam."""
    ext = np.asarray(extrinsics, dtype=np.float64)
    n = ext.shape[0]
    if ext.shape[1:] == (3, 4):
        w2c = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
        w2c[:, :3, :4] = ext
    elif ext.shape[1:] == (4, 4):
        w2c = ext
    else:
        raise ValueError(f"Unexpected DA3 extrinsics shape: {ext.shape}")
    return np.linalg.inv(w2c)


class DepthAnything3Backend(GeometryBackend):
    """Adapter for ByteDance-Seed/Depth-Anything-3 (Apache-2.0 code & weights)."""

    name = "da3"
    license_name = "Apache-2.0"
    commercial_ok = True
    is_metric = False

    def __init__(
        self,
        model_id: str = "depth-anything/DA3-BASE",
        device: str | None = None,
        process_res: int = 336,
    ) -> None:
        self.model_id = model_id
        self.device = device or select_torch_device(prefer_mps=True)
        self.process_res = process_res
        self.is_metric = "metric" in model_id.lower()
        self._model: Any = None

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        _ensure_da3_path()
        try:
            import torch  # noqa: F401
            from depth_anything_3.api import DepthAnything3  # noqa: F401

            return True, "ok"
        except ImportError as exc:
            return False, f"DepthAnything3 unavailable: {exc}"

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        _ensure_cache_env()
        _ensure_da3_path()
        import torch
        from depth_anything_3.api import DepthAnything3

        # Patch hardcoded CUDA calls inside upstream helpers if running on MPS/CPU
        if self.device != "cuda" and not torch.cuda.is_available():
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

        model = DepthAnything3.from_pretrained(self.model_id)
        try:
            model = model.to(self.device)
        except (RuntimeError, NotImplementedError):
            self.device = "cpu"
            model = model.to("cpu")
        model.eval()
        self._model = model
        return model

    def run(
        self,
        frames: list[np.ndarray],
        intrinsics_hint: np.ndarray | None = None,
    ) -> GeometryResult:
        if not frames:
            raise ValueError("frames must not be empty")

        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason)

        import torch

        t0 = time.perf_counter()
        rss_before = get_peak_rss_gb()
        model = self._load_model()

        with tempfile.TemporaryDirectory(prefix="da3_frames_") as tmpdir:
            img_paths: list[str] = []
            for idx, frame in enumerate(frames):
                p = Path(tmpdir) / f"{idx:05d}.png"
                Image.fromarray(frame).save(p)
                img_paths.append(str(p))

            with torch.no_grad():
                try:
                    pred = model.inference(img_paths, process_res=self.process_res)
                except TypeError:
                    pred = model.inference(img_paths)
                except RuntimeError:
                    if self.device == "mps":
                        self.device = "cpu"
                        model = model.to("cpu")
                        pred = model.inference(img_paths)
                    else:
                        raise

        runtime_s = time.perf_counter() - t0
        peak_mem = max(get_peak_rss_gb() - rss_before, get_mps_mem_gb(), get_peak_rss_gb())

        depths = getattr(pred, "depth", None)
        if depths is not None:
            depths = np.asarray(depths, dtype=np.float32)

        conf = getattr(pred, "conf", None)
        if conf is not None:
            conf = np.asarray(conf, dtype=np.float32)

        extrinsics = getattr(pred, "extrinsics", None)
        if extrinsics is not None:
            poses = _extrinsics_w2c_to_c2w(np.asarray(extrinsics))
        else:
            poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], len(frames), axis=0)

        intr = getattr(pred, "intrinsics", None)
        if intr is not None:
            intrinsics = np.asarray(intr, dtype=np.float64)
        elif intrinsics_hint is not None:
            intrinsics = np.asarray(intrinsics_hint, dtype=np.float64).copy()
            if depths is not None:
                dh, dw = depths.shape[1], depths.shape[2]
                oh, ow = frames[0].shape[:2]
                if (dh, dw) != (oh, ow):
                    sx, sy = dw / float(ow), dh / float(oh)
                    if intrinsics.ndim == 2:
                        intrinsics[0, :] *= sx
                        intrinsics[1, :] *= sy
                    else:
                        intrinsics[:, 0, :] *= sx
                        intrinsics[:, 1, :] *= sy
        else:
            h, w = (depths.shape[1], depths.shape[2]) if depths is not None else frames[0].shape[:2]
            f = float(max(h, w))
            intrinsics = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])

        res = GeometryResult(
            poses_T_world_cam=poses,
            intrinsics=intrinsics,
            depths=depths,
            confidences=conf,
            is_metric=self.is_metric,
            runtime_s=runtime_s,
            peak_mem_gb=peak_mem,
            metadata={
                "backend": self.name,
                "model_id": self.model_id,
                "device": self.device,
                "license": self.license_name,
            },
        )
        res.validate()
        return res
