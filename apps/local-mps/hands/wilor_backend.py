"""Pluggable high-accuracy WiLoR (MANO-based) 3D hand tracking backend.

WiLoR (Potamias et al., CVPR 2025) produces high-fidelity 3D hand meshes and
21 MANO keypoints, but requires the user to register and accept the Max Planck
Institute MANO license (https://mano.is.tue.mpg.de/) and supply ``MANO_RIGHT.pkl``
(and optionally ``MANO_LEFT.pkl``) locally.

This module:
- Checks ``MANO_MODEL_DIR`` or ``~/.cache/mnesis-models/mano`` for MANO assets.
- NEVER downloads or bypasses MANO licensing.
- Gracefully skips with clear, actionable instructions when MANO or ``wilor`` /
  ``wilor_mini`` is absent (never crashing the pipeline).
- Runs device-agnostic PyTorch inference (MPS on Apple Silicon with CPU fallback)
  when both MANO files and WiLoR runtime packages are lawfully installed.
"""

from __future__ import annotations

import importlib.util
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .base import (
    DEFAULT_PALM_WIDTH_M,
    HandBackend,
    HandCameraIntrinsics,
    HandFrameResult,
    HandObservation,
    HandSequenceResult,
    apply_world_transform_to_frame,
    compute_wrist_palm_pose_from_keypoints,
    get_model_cache_dir,
)
from .mediapipe_backend import (
    anchor_hand_to_metric_depth,
    interpolate_short_occlusions,
    smooth_hand_sequence,
)

MANO_REGISTRATION_URL = "https://mano.is.tue.mpg.de/"
MANO_REQUIRED_CANDIDATES: tuple[str, ...] = ("MANO_RIGHT.pkl", "MANO_RIGHT.npz")
MANO_OPTIONAL_CANDIDATES: tuple[str, ...] = ("MANO_LEFT.pkl", "MANO_LEFT.npz")


class WiLoRUnavailableError(RuntimeError):
    """Raised when WiLoR is invoked with ``allow_skip=False`` while unavailable."""


@dataclass(frozen=True)
class WiLoRStatus:
    """Structured readiness report for the optional WiLoR + MANO backend."""

    available: bool
    mano_dir: str
    mano_dir_exists: bool
    mano_files_found: tuple[str, ...]
    missing_mano_files: tuple[str, ...]
    wilor_package: str | None
    torch_installed: bool
    torch_mps_available: bool
    device: str
    reason: str
    setup_instructions: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_mano_dir(mano_dir: str | Path | None = None) -> Path:
    """Resolve MANO model directory from argument, ``MANO_MODEL_DIR``, or default cache."""
    if mano_dir is not None:
        return Path(mano_dir).expanduser()
    env_dir = os.environ.get("MANO_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return get_model_cache_dir() / "mano"


def check_wilor_availability(mano_dir: str | Path | None = None) -> WiLoRStatus:
    """Inspect MANO license assets, WiLoR Python package, and Apple MPS readiness."""
    resolved = resolve_mano_dir(mano_dir)
    dir_exists = resolved.is_dir()

    found: list[str] = []
    if dir_exists:
        for fname in (*MANO_REQUIRED_CANDIDATES, *MANO_OPTIONAL_CANDIDATES):
            if (resolved / fname).is_file():
                found.append(fname)

    has_right = any(f in found for f in MANO_REQUIRED_CANDIDATES)
    missing: list[str] = []
    if not has_right:
        missing.append("MANO_RIGHT.pkl")

    wilor_pkg: str | None = None
    for pkg in ("wilor_mini", "wilor"):
        if importlib.util.find_spec(pkg) is not None:
            wilor_pkg = pkg
            break

    torch_installed = importlib.util.find_spec("torch") is not None
    mps_available = False
    device = "cpu"
    if torch_installed:
        try:
            import torch  # type: ignore[import-not-found]

            mps_available = bool(
                getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
            )
            device = "mps" if mps_available else "cpu"
        except (ImportError, RuntimeError, AttributeError, OSError):
            mps_available = False
            device = "cpu"

    reasons: list[str] = []
    if not dir_exists or not has_right:
        reasons.append(
            f"MANO model file(s) missing in {resolved} (expected MANO_RIGHT.pkl; "
            f"register at {MANO_REGISTRATION_URL} — never bypassed automatically)"
        )
    if wilor_pkg is None:
        reasons.append("neither `wilor_mini` nor `wilor` is installed in this Python environment")
    if not torch_installed:
        reasons.append("`torch` is not installed in this Python environment")

    available = len(reasons) == 0
    reason = (
        f"ready (package={wilor_pkg}, mano_dir={resolved}, device={device})"
        if available
        else "; ".join(reasons)
    )
    instructions = (
        "To enable the optional WiLoR backend:\n"
        f"  1. Register & accept the MPI MANO license at {MANO_REGISTRATION_URL}\n"
        f"  2. Place MANO_RIGHT.pkl (and optionally MANO_LEFT.pkl) in {resolved}\n"
        "     or export MANO_MODEL_DIR=/path/to/mano\n"
        "  3. Install wilor-mini into .venv-perception: "
        ".venv-perception/bin/pip install wilor-mini (uses PyTorch MPS/CPU; avoids CUDA-only renderers)."
    )

    return WiLoRStatus(
        available=available,
        mano_dir=str(resolved),
        mano_dir_exists=dir_exists,
        mano_files_found=tuple(found),
        missing_mano_files=tuple(missing),
        wilor_package=wilor_pkg,
        torch_installed=torch_installed,
        torch_mps_available=mps_available,
        device=device,
        reason=reason,
        setup_instructions=instructions,
    )


@dataclass
class WiLoRConfig:
    """Configuration for optional WiLoR hand tracking backend."""

    mano_dir: str | Path | None = None
    allow_skip: bool = True
    prefer_mps: bool = True
    palm_width_m: float = DEFAULT_PALM_WIDTH_M
    smoothing_method: str = "one_euro"
    max_occlusion_gap_s: float = 0.5


class WiLoRHandBackend(HandBackend):
    """Optional high-accuracy WiLoR + MANO backend with license-respecting graceful skip."""

    name = "wilor"
    license_name = "MIT (code) + MANO Non-Commercial Research License (weights/model)"
    requires_external_license = True

    def __init__(self, config: WiLoRConfig | None = None) -> None:
        self.config = config or WiLoRConfig()

    def status(self) -> WiLoRStatus:
        return check_wilor_availability(self.config.mano_dir)

    def is_available(self) -> bool:
        return self.status().available

    def availability_reason(self) -> str:
        return self.status().reason

    def _run_wilor_mini_frame(
        self,
        pipe: Any,
        rgb: np.ndarray,
        *,
        intrinsics: HandCameraIntrinsics,
        depth_map: np.ndarray | None,
    ) -> dict[str, HandObservation]:
        """Parse `wilor_mini` prediction dictionary into standard `HandObservation`s."""
        outputs = pipe.predict(rgb) or []
        hands: dict[str, HandObservation] = {}
        for idx, item in enumerate(outputs):
            is_right = bool(item.get("is_right", 1))
            side = "right" if is_right else "left"
            preds = item.get("wilor_preds", item)
            kp3_raw = preds.get("pred_keypoints_3d")
            kp2_raw = preds.get("pred_keypoints_2d")
            if kp3_raw is None:
                continue
            kp3_rel = np.asarray(kp3_raw, dtype=np.float64).reshape(-1, 3)[:21]
            if kp3_rel.shape != (21, 3):
                continue

            if kp2_raw is not None:
                kp2 = np.asarray(kp2_raw, dtype=np.float64).reshape(-1, 2)[:21]
                kp3_cam, z_wrist, depth_source = anchor_hand_to_metric_depth(
                    kp2,
                    kp3_rel,
                    intrinsics,
                    depth_map=depth_map,
                    palm_width_m=self.config.palm_width_m,
                )
            else:
                kp2 = None
                cam_t = preds.get("pred_cam_t_full")
                if cam_t is not None:
                    t_vec = np.asarray(cam_t, dtype=np.float64).reshape(3)
                    kp3_cam = kp3_rel + t_vec[None, :]
                else:
                    kp3_cam = kp3_rel.copy()
                z_wrist = float(kp3_cam[0, 2])
                depth_source = "wilor_mano"

            wrist_pose = compute_wrist_palm_pose_from_keypoints(kp3_cam, handedness=side)
            conf = float(item.get("confidence", item.get("score", 0.90)))
            obs = HandObservation(
                handedness=side,
                confidence=conf,
                keypoints_3d_cam=kp3_cam,
                wrist_palm_cam=wrist_pose,
                keypoints_2d_px=kp2,
                wrist_depth_m=z_wrist,
                depth_source=depth_source,
                pose_source="wilor",
                metadata={"wilor_raw_index": idx},
            )
            if side not in hands or obs.confidence > hands[side].confidence:
                hands[side] = obs
        return hands

    def predict_sequence(
        self,
        frames: Sequence[np.ndarray],
        *,
        timestamps_us: Sequence[int] | None = None,
        depths: Sequence[np.ndarray | None] | None = None,
        poses_T_world_cam: np.ndarray | Sequence[np.ndarray | None] | None = None,
        intrinsics: HandCameraIntrinsics | dict[str, Any] | Any | None = None,
    ) -> HandSequenceResult:
        st = self.status()
        n = len(frames)
        if timestamps_us is None:
            ts_list = [round(i * (1_000_000.0 / 30.0)) for i in range(n)]
        else:
            if len(timestamps_us) != n:
                raise ValueError(f"timestamps_us length ({len(timestamps_us)}) != frames length ({n})")
            ts_list = [int(t) for t in timestamps_us]

        if not st.available:
            if not self.config.allow_skip:
                raise WiLoRUnavailableError(f"{st.reason}\n\n{st.setup_instructions}")
            empty_frames = [
                HandFrameResult(
                    frame_index=i,
                    timestamp_us=ts_list[i],
                    T_world_cam=(
                        None
                        if (poses_T_world_cam is None or i >= len(poses_T_world_cam) or poses_T_world_cam[i] is None)
                        else np.asarray(poses_T_world_cam[i], dtype=np.float64)
                    ),
                )
                for i in range(n)
            ]
            return HandSequenceResult(
                backend_name=self.name,
                frames=empty_frames,
                runtime_s=0.0,
                metadata={
                    "skipped": True,
                    "skip_reason": st.reason,
                    "setup_instructions": st.setup_instructions,
                    "wilor_status": st.to_dict(),
                    "license": self.license_name,
                },
            )

        if n == 0:
            return HandSequenceResult(backend_name=self.name, frames=[], runtime_s=0.0)

        import torch  # type: ignore[import-not-found]

        device_str = "mps" if (self.config.prefer_mps and st.torch_mps_available) else "cpu"
        device = torch.device(device_str)
        # WiLoR relies on fp32 on MPS/CPU for stable MANO skinning
        dtype = torch.float32

        t_start = time.perf_counter()
        if st.wilor_package == "wilor_mini":
            from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (  # type: ignore[import-not-found]
                WiLorHandPose3dEstimationPipeline,
            )

            pipe = WiLorHandPose3dEstimationPipeline(device=device, dtype=dtype)
        else:
            if self.config.allow_skip:
                return HandSequenceResult(
                    backend_name=self.name,
                    frames=[HandFrameResult(frame_index=i, timestamp_us=ts_list[i]) for i in range(n)],
                    runtime_s=0.0,
                    metadata={
                        "skipped": True,
                        "skip_reason": "Found upstream `wilor` without `wilor_mini` pipeline API; install `wilor-mini`.",
                        "wilor_status": st.to_dict(),
                    },
                )
            raise WiLoRUnavailableError("Install `wilor-mini` for device-agnostic Apple Silicon inference.")

        raw_results: list[HandFrameResult] = []
        for i, frame in enumerate(frames):
            rgb = np.ascontiguousarray(frame, dtype=np.uint8)
            h, w, _ = rgb.shape
            cam = HandCameraIntrinsics.from_any(intrinsics, image_width=w, image_height=h)
            depth_map = depths[i] if (depths is not None and i < len(depths)) else None
            t_wc = (
                poses_T_world_cam[i]
                if (poses_T_world_cam is not None and i < len(poses_T_world_cam))
                else None
            )
            parsed = self._run_wilor_mini_frame(
                pipe,
                rgb,
                intrinsics=cam,
                depth_map=depth_map,
            )
            fr = HandFrameResult(
                frame_index=i,
                timestamp_us=ts_list[i],
                left=parsed.get("left"),
                right=parsed.get("right"),
            )
            if t_wc is not None:
                apply_world_transform_to_frame(fr, np.asarray(t_wc, dtype=np.float64))
            raw_results.append(fr)

        post = interpolate_short_occlusions(raw_results, max_gap_s=self.config.max_occlusion_gap_s)
        post = smooth_hand_sequence(post, method=self.config.smoothing_method)
        runtime_s = time.perf_counter() - t_start
        return HandSequenceResult(
            backend_name=self.name,
            frames=post,
            runtime_s=runtime_s,
            metadata={
                "skipped": False,
                "device": device_str,
                "wilor_status": st.to_dict(),
                "license": self.license_name,
            },
        )
