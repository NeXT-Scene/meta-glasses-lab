"""pycolmap incremental SIFT SfM baseline and Learned-Pose + COLMAP BA hybrid backend."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .base import GeometryBackend, GeometryResult, get_peak_rss_gb


def _rotmat_to_qvec_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to COLMAP ``(qw, qx, qy, qz)``."""
    trace = np.trace(R)
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    return q / np.linalg.norm(q)


def _colmap_image_to_T_world_cam(img_obj: Any) -> np.ndarray:
    """Convert pycolmap Image ``cam_from_world`` (Rigid3d) into ``4x4`` T_world_cam."""
    pose_cw = img_obj.cam_from_world() if callable(img_obj.cam_from_world) else img_obj.cam_from_world
    mat_cw = np.asarray(pose_cw.matrix(), dtype=np.float64)
    T_cw = np.eye(4, dtype=np.float64)
    T_cw[:3, :4] = mat_cw[:3, :4]
    return np.linalg.inv(T_cw)


def _import_pycolmap() -> Any:
    """Import pycolmap safely on macOS arm64 (preload torch first to avoid libomp ABI SIGSEGV)."""
    try:
        import torch  # noqa: F401
    except ImportError:
        pass
    import pycolmap

    return pycolmap


def _extract_and_match_sift(
    db_path: Path,
    img_dir: Path,
    intrinsics_hint: np.ndarray | None,
    sequential: bool = True,
) -> None:
    pycolmap = _import_pycolmap()

    reader_opts = pycolmap.ImageReaderOptions()
    if intrinsics_hint is not None:
        K = intrinsics_hint if intrinsics_hint.ndim == 2 else intrinsics_hint[0]
        reader_opts.camera_model = "PINHOLE"
        reader_opts.camera_params = f"{K[0, 0]},{K[1, 1]},{K[0, 2]},{K[1, 2]}"

    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(img_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
    )
    if sequential:
        pycolmap.match_sequential(database_path=str(db_path))
    else:
        pycolmap.match_exhaustive(database_path=str(db_path))


class ColmapSiftBackend(GeometryBackend):
    """Pure pycolmap SIFT incremental SfM baseline (New BSD License)."""

    name = "colmap_sift"
    license_name = "BSD-3-Clause (COLMAP)"
    commercial_ok = True
    is_metric = False

    def __init__(self, sequential_matching: bool = True) -> None:
        self.sequential_matching = sequential_matching

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        try:
            _import_pycolmap()

            return True, "ok"
        except ImportError as exc:
            return False, f"pycolmap unavailable: {exc}"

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

        pycolmap = _import_pycolmap()

        t0 = time.perf_counter()
        n = len(frames)
        h, w = frames[0].shape[:2]

        with tempfile.TemporaryDirectory(prefix="colmap_sift_") as tmpdir:
            tmp = Path(tmpdir)
            img_dir = tmp / "images"
            out_dir = tmp / "sparse"
            img_dir.mkdir()
            out_dir.mkdir()
            db_path = tmp / "database.db"

            names: list[str] = []
            for idx, frame in enumerate(frames):
                name = f"frame_{idx:05d}.png"
                names.append(name)
                Image.fromarray(frame).save(img_dir / name)

            _extract_and_match_sift(
                db_path=db_path,
                img_dir=img_dir,
                intrinsics_hint=intrinsics_hint,
                sequential=self.sequential_matching,
            )
            maps = pycolmap.incremental_mapping(
                database_path=str(db_path),
                image_path=str(img_dir),
                output_path=str(out_dir),
            )

        runtime_s = time.perf_counter() - t0
        peak_mem = get_peak_rss_gb()

        poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
        registered = 0
        num_points3d = 0
        intrinsics = (
            np.asarray(intrinsics_hint, dtype=np.float64)
            if intrinsics_hint is not None
            else np.array([[max(h, w), 0.0, w / 2.0], [0.0, max(h, w), h / 2.0], [0.0, 0.0, 1.0]])
        )

        if maps:
            best_rec = max(maps.values(), key=lambda rec: rec.num_reg_images())
            by_name = {img.name: img for img in best_rec.images.values()}
            for idx, name in enumerate(names):
                if name in by_name:
                    poses[idx] = _colmap_image_to_T_world_cam(by_name[name])
                    registered += 1
            num_points3d = best_rec.num_points3D()
            if intrinsics_hint is None and best_rec.cameras:
                cam = next(iter(best_rec.cameras.values()))
                intrinsics = np.asarray(cam.calibration_matrix(), dtype=np.float64)

        res = GeometryResult(
            poses_T_world_cam=poses,
            intrinsics=intrinsics,
            depths=None,
            confidences=None,
            is_metric=False,
            runtime_s=runtime_s,
            peak_mem_gb=peak_mem,
            metadata={
                "backend": self.name,
                "registered_frames": registered,
                "total_frames": n,
                "num_points3d": num_points3d,
                "license": self.license_name,
            },
        )
        res.validate()
        return res


class HybridLearnedBaBackend(GeometryBackend):
    """Combines a learned front-end backend's initial poses with pycolmap Bundle Adjustment."""

    def __init__(self, frontend: GeometryBackend | None = None) -> None:
        if frontend is None:
            from .da3 import DepthAnything3Backend

            frontend = DepthAnything3Backend(model_id="depth-anything/DA3-BASE")
        self.frontend = frontend
        self.name = f"{frontend.name}+pycolmap_ba"
        self.license_name = frontend.license_name
        self.commercial_ok = frontend.commercial_ok
        self.is_metric = frontend.is_metric

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        ok_colmap, reason_colmap = ColmapSiftBackend.is_available()
        if not ok_colmap:
            return False, reason_colmap
        from .da3 import DepthAnything3Backend

        return DepthAnything3Backend.is_available()

    def run(
        self,
        frames: list[np.ndarray],
        intrinsics_hint: np.ndarray | None = None,
    ) -> GeometryResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason)

        pycolmap = _import_pycolmap()

        t0 = time.perf_counter()
        init_res = self.frontend.run(frames, intrinsics_hint=intrinsics_hint)
        len(frames)

        with tempfile.TemporaryDirectory(prefix="colmap_hybrid_") as tmpdir:
            tmp = Path(tmpdir)
            img_dir = tmp / "images"
            img_dir.mkdir()
            db_path = tmp / "database.db"

            names: list[str] = []
            for idx, frame in enumerate(frames):
                name = f"frame_{idx:05d}.png"
                names.append(name)
                Image.fromarray(frame).save(img_dir / name)

            K = intrinsics_hint if intrinsics_hint is not None else init_res.intrinsics
            _extract_and_match_sift(
                db_path=db_path,
                img_dir=img_dir,
                intrinsics_hint=K,
                sequential=True,
            )

            with pycolmap.Database.open(str(db_path)) as db:
                db_cameras = db.read_all_cameras()
                db_images = {im.name: im for im in db.read_all_images()}

            rec = pycolmap.Reconstruction()
            h, w = frames[0].shape[:2]
            K0 = K if K.ndim == 2 else K[0]
            if db_cameras:
                cam = db_cameras[0]
                cam_id = cam.camera_id
            else:
                cam_id = 1
                cam = pycolmap.Camera(
                    model="PINHOLE",
                    width=w,
                    height=h,
                    params=[float(K0[0, 0]), float(K0[1, 1]), float(K0[0, 2]), float(K0[1, 2])],
                    camera_id=cam_id,
                )
            if hasattr(rec, "add_camera_with_trivial_rig"):
                rec.add_camera_with_trivial_rig(cam)
            else:
                rec.add_camera(cam)

            for idx, name in enumerate(names):
                T_cw = np.linalg.inv(init_res.poses_T_world_cam[idx])
                q_wxyz = _rotmat_to_qvec_wxyz(T_cw[:3, :3])
                # pycolmap Rigid3d expects Rotation3d(xyzw)
                rot = pycolmap.Rotation3d(
                    np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
                )
                rigid = pycolmap.Rigid3d(rot, T_cw[:3, 3])
                img_id = db_images[name].image_id if name in db_images else idx + 1
                if hasattr(rec, "add_image_with_trivial_frame"):
                    c_img = pycolmap.Image(
                        name=name,
                        camera_id=cam_id,
                        image_id=img_id,
                    )
                    rec.add_image_with_trivial_frame(c_img, rigid)
                else:
                    c_img = pycolmap.Image(
                        name=name,
                        camera_id=cam_id,
                        cam_from_world=rigid,
                        image_id=img_id,
                    )
                    c_img.registered = True
                    rec.add_image(c_img)

            ba_refined = False
            try:
                rec = pycolmap.triangulate_points(
                    reconstruction=rec,
                    database_path=str(db_path),
                    image_path=str(img_dir),
                    output_path=str(tmp),
                )
                if rec.num_points3D() >= 12:
                    pycolmap.bundle_adjustment(rec)
                    ba_refined = True
            except (RuntimeError, ValueError):
                ba_refined = False

        runtime_s = time.perf_counter() - t0
        peak_mem = max(init_res.peak_mem_gb, get_peak_rss_gb())

        poses = init_res.poses_T_world_cam.copy()
        if ba_refined:
            by_name = {img.name: img for img in rec.images.values()}
            for idx, name in enumerate(names):
                if name in by_name:
                    poses[idx] = _colmap_image_to_T_world_cam(by_name[name])

        res = GeometryResult(
            poses_T_world_cam=poses,
            intrinsics=init_res.intrinsics.copy(),
            depths=init_res.depths,
            confidences=init_res.confidences,
            is_metric=init_res.is_metric,
            runtime_s=runtime_s,
            peak_mem_gb=peak_mem,
            metadata={
                **init_res.metadata,
                "backend": self.name,
                "ba_refined": ba_refined,
                "ba_points3d": rec.num_points3D() if ba_refined else 0,
            },
        )
        res.validate()
        return res
