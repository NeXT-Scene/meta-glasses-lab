"""Pi3 / Pi3X (yyfz/Pi3) adapter for Apple Silicon (MPS / CPU)."""

from __future__ import annotations

import os
import sys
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
PI3_REPO_DIR = ROOT_DIR / "third_party" / "Pi3"
DEFAULT_MODELS_CACHE = Path.home() / ".cache" / "mnesis-models"


def _ensure_pi3_env() -> None:
    os.environ.setdefault("HF_HOME", str(DEFAULT_MODELS_CACHE))
    os.environ.setdefault("TORCH_HOME", str(DEFAULT_MODELS_CACHE))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if PI3_REPO_DIR.is_dir() and str(PI3_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(PI3_REPO_DIR))


def _frames_to_pi3_tensor(frames: list[np.ndarray], target_size: int = 518) -> Any:
    """Convert RGB uint8 frames to ``(1, N, 3, H, W)`` float tensor normalized to [0, 1] with /14 dims."""
    import torch

    h, w = frames[0].shape[:2]
    scale = target_size / float(max(h, w))
    new_w = max(14, (round(w * scale) // 14) * 14)
    new_h = max(14, (round(h * scale) // 14) * 14)

    tensors = []
    for frame in frames:
        im = Image.fromarray(frame).resize((new_w, new_h), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(tensors, dim=0).unsqueeze(0)


class Pi3Backend(GeometryBackend):
    """Adapter for yyfz/Pi3 & Pi3X (Code: BSD-3-Clause; Weights: CC-BY-NC-4.0)."""

    name = "pi3"
    license_name = "BSD-3-Clause (code) / CC-BY-NC-4.0 (weights)"
    commercial_ok = False
    is_metric = False

    def __init__(
        self,
        model_id: str = "yyfz233/Pi3",
        device: str | None = None,
        target_size: int = 420,
    ) -> None:
        self.model_id = model_id
        self.device = device or select_torch_device(prefer_mps=True)
        self.target_size = target_size
        self._model: Any = None

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        _ensure_pi3_env()
        try:
            import pi3  # noqa: F401
            import torch  # noqa: F401

            return True, "ok"
        except ImportError as exc:
            return False, f"Pi3 unavailable: {exc}"

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        _ensure_pi3_env()
        from pi3.models.pi3 import Pi3

        model = Pi3.from_pretrained(self.model_id)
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
        model = self._load_model()
        imgs = _frames_to_pi3_tensor(frames, target_size=self.target_size).to(self.device)

        with torch.no_grad():
            try:
                out = model(imgs)
            except RuntimeError:
                if self.device == "mps":
                    self.device = "cpu"
                    model = model.to("cpu")
                    out = model(imgs.to("cpu"))
                else:
                    raise

        runtime_s = time.perf_counter() - t0
        peak_mem = max(get_peak_rss_gb(), get_mps_mem_gb())

        # Pi3 outputs camera_poses (B, N, 4, 4) as camera-to-world and local_points (B, N, H, W, 3)
        poses = out["camera_poses"][0].detach().cpu().numpy().astype(np.float64)
        local_pts = out.get("local_points")
        depths = None
        if local_pts is not None:
            depths = local_pts[0, :, :, :, 2].detach().cpu().numpy().astype(np.float32)

        conf = out.get("conf")
        if conf is not None:
            conf_arr = torch.sigmoid(conf[0].squeeze(-1)).detach().cpu().numpy().astype(np.float32)
        else:
            conf_arr = None

        h, w = frames[0].shape[:2]
        if intrinsics_hint is not None:
            intrinsics = np.asarray(intrinsics_hint, dtype=np.float64)
        else:
            f = float(max(h, w))
            intrinsics = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])

        res = GeometryResult(
            poses_T_world_cam=poses,
            intrinsics=intrinsics,
            depths=depths,
            confidences=conf_arr,
            is_metric=False,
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
