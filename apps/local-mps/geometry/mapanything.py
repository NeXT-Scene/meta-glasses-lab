"""MapAnything (facebookresearch/map-anything, Apache-2.0 variant) adapter."""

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
MAPANYTHING_REPO_DIR = ROOT_DIR / "third_party" / "map-anything"
DEFAULT_MODELS_CACHE = Path.home() / ".cache" / "mnesis-models"


def _ensure_mapanything_env() -> None:
    os.environ.setdefault("HF_HOME", str(DEFAULT_MODELS_CACHE))
    os.environ.setdefault("TORCH_HOME", str(DEFAULT_MODELS_CACHE))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if MAPANYTHING_REPO_DIR.is_dir() and str(MAPANYTHING_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(MAPANYTHING_REPO_DIR))


class MapAnythingBackend(GeometryBackend):
    """Adapter for Meta MapAnything using strictly the Apache-2.0 checkpoint."""

    name = "mapanything"
    license_name = "Apache-2.0"
    commercial_ok = True
    is_metric = True

    def __init__(
        self,
        model_id: str = "facebook/map-anything-apache",
        device: str | None = None,
    ) -> None:
        if "apache" not in model_id.lower():
            raise ValueError(
                f"Only Apache-2.0 MapAnything weights are permitted for commercial use; got {model_id!r}"
            )
        self.model_id = model_id
        self.device = device or select_torch_device(prefer_mps=True)
        self._model: Any = None

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        _ensure_mapanything_env()
        try:
            import torch  # noqa: F401
            from mapanything.models import MapAnything  # noqa: F401

            return True, "ok"
        except ImportError as exc:
            return False, f"MapAnything unavailable: {exc}"

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        _ensure_mapanything_env()
        from mapanything.models import MapAnything

        model = MapAnything.from_pretrained(self.model_id)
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
        from mapanything.utils.image import load_images

        t0 = time.perf_counter()
        model = self._load_model()

        with tempfile.TemporaryDirectory(prefix="mapanything_") as tmpdir:
            for idx, frame in enumerate(frames):
                Image.fromarray(frame).save(Path(tmpdir) / f"{idx:05d}.png")
            views = load_images(tmpdir)

        with torch.no_grad():
            try:
                preds = model.infer(views, memory_efficient_inference=True)
            except RuntimeError:
                if self.device == "mps":
                    self.device = "cpu"
                    model = model.to("cpu")
                    preds = model.infer(views, memory_efficient_inference=True)
                else:
                    raise

        runtime_s = time.perf_counter() - t0
        peak_mem = max(get_peak_rss_gb(), get_mps_mem_gb())

        poses_list: list[np.ndarray] = []
        depths_list: list[np.ndarray] = []
        confs_list: list[np.ndarray] = []
        intr_list: list[np.ndarray] = []

        for pred in preds:
            pose = pred["camera_poses"][0].detach().cpu().numpy().astype(np.float64)
            poses_list.append(pose)
            if "depth_z" in pred:
                depths_list.append(pred["depth_z"][0, :, :, 0].detach().cpu().numpy().astype(np.float32))
            if "conf" in pred:
                confs_list.append(pred["conf"][0].detach().cpu().numpy().astype(np.float32))
            if "intrinsics" in pred:
                intr_list.append(pred["intrinsics"][0].detach().cpu().numpy().astype(np.float64))

        poses = np.stack(poses_list, axis=0)
        depths = np.stack(depths_list, axis=0) if len(depths_list) == len(frames) else None
        confs = np.stack(confs_list, axis=0) if len(confs_list) == len(frames) else None
        if len(intr_list) == len(frames):
            intrinsics = np.stack(intr_list, axis=0)
        elif intrinsics_hint is not None:
            intrinsics = np.asarray(intrinsics_hint, dtype=np.float64)
        else:
            h, w = frames[0].shape[:2]
            f = float(max(h, w))
            intrinsics = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])

        res = GeometryResult(
            poses_T_world_cam=poses,
            intrinsics=intrinsics,
            depths=depths,
            confidences=confs,
            is_metric=True,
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
