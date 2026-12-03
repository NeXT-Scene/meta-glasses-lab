"""Core geometry reconstruction interfaces and resource helpers for Mnesis Local MPS."""

from __future__ import annotations

import resource
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class GeometryResult:
    """Unified output of a local geometry reconstruction backend.

    All poses are camera-to-world ``SE(3)`` matrices ``T_world_cam`` of shape ``(N, 4, 4)``.
    """

    poses_T_world_cam: np.ndarray
    intrinsics: np.ndarray
    depths: np.ndarray | None = None
    confidences: np.ndarray | None = None
    is_metric: bool = False
    runtime_s: float = 0.0
    peak_mem_gb: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.poses_T_world_cam = np.asarray(self.poses_T_world_cam, dtype=np.float64)
        self.intrinsics = np.asarray(self.intrinsics, dtype=np.float64)
        if self.depths is not None:
            self.depths = np.asarray(self.depths, dtype=np.float32)
        if self.confidences is not None:
            self.confidences = np.asarray(self.confidences, dtype=np.float32)

    @property
    def num_frames(self) -> int:
        return int(self.poses_T_world_cam.shape[0])

    def positions(self) -> np.ndarray:
        """Return camera world positions of shape ``(N, 3)``."""
        return self.poses_T_world_cam[:, :3, 3].copy()

    def intrinsics_for(self, index: int) -> np.ndarray:
        """Return ``(3, 3)`` intrinsics matrix for frame ``index``."""
        if self.intrinsics.ndim == 2:
            return self.intrinsics
        return self.intrinsics[index]

    def validate(self) -> None:
        """Validate tensor shapes and SE(3) pose structure."""
        if self.poses_T_world_cam.ndim != 3 or self.poses_T_world_cam.shape[1:] != (4, 4):
            raise ValueError(
                f"poses_T_world_cam must have shape (N, 4, 4), got {self.poses_T_world_cam.shape}"
            )
        n = self.num_frames
        if self.intrinsics.ndim == 2:
            if self.intrinsics.shape != (3, 3):
                raise ValueError(f"intrinsics must be (3, 3), got {self.intrinsics.shape}")
        elif self.intrinsics.ndim == 3:
            if self.intrinsics.shape != (n, 3, 3):
                raise ValueError(
                    f"per-frame intrinsics must be ({n}, 3, 3), got {self.intrinsics.shape}"
                )
        else:
            raise ValueError(f"Invalid intrinsics ndim: {self.intrinsics.ndim}")

        if self.depths is not None and (self.depths.ndim != 3 or self.depths.shape[0] != n):
            raise ValueError(f"depths must have shape ({n}, H, W), got {self.depths.shape}")
        if self.confidences is not None and (
            self.confidences.ndim != 3 or self.confidences.shape[0] != n
        ):
            raise ValueError(
                f"confidences must have shape ({n}, H, W), got {self.confidences.shape}"
            )


class GeometryBackend(ABC):
    """Abstract base class for geometry reconstruction backends."""

    name: str = "base"
    license_name: str = "unknown"
    commercial_ok: bool = False
    is_metric: bool = False

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        """Return ``(available, reason)`` without raising."""
        return True, "ok"

    @abstractmethod
    def run(
        self,
        frames: list[np.ndarray],
        intrinsics_hint: np.ndarray | None = None,
    ) -> GeometryResult:
        """Reconstruct camera poses, intrinsics, and optional depths from RGB frames."""


def select_torch_device(prefer_mps: bool = True) -> str:
    """Select PyTorch compute device safely on Apple Silicon (MPS or CPU, never hardcoded CUDA)."""
    try:
        import torch

        if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def get_peak_rss_gb() -> float:
    """Return process peak RSS memory in GiB (macOS ru_maxrss is bytes, Linux is KiB)."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / float(1024**3)
    return rss / float(1024**2)


def get_mps_mem_gb() -> float:
    """Return current PyTorch MPS allocated memory in GiB if active, else 0.0."""
    try:
        import torch

        if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return float(torch.mps.current_allocated_memory()) / float(1024**3)
    except (ImportError, RuntimeError, AttributeError):
        return 0.0
    return 0.0
