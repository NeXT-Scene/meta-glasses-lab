"""Geometry reconstruction bake-off runner on TUM RGB-D sequences."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

LOCAL_MPS_DIR = Path(__file__).resolve().parents[1]
if str(LOCAL_MPS_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_MPS_DIR))

from bench.metrics import (
    compute_ate,
    compute_rpe,
    cross_check_with_evo,
    rank_candidates,
)
from bench.tum import (
    TumSequence,
    load_tum_sequence,
    make_synthetic_tum_sequence,
)
from geometry.base import GeometryBackend, GeometryResult
from geometry.colmap_baseline import ColmapSiftBackend, HybridLearnedBaBackend
from geometry.da3 import DepthAnything3Backend
from geometry.mapanything import MapAnythingBackend
from geometry.pi3 import Pi3Backend


class _DryRunBackend(GeometryBackend):
    """Lightweight deterministic backend used only in ``--dry-run`` smoke checks."""

    name = "dry_run_oracle"
    license_name = "MIT"
    commercial_ok = True
    is_metric = True

    def __init__(self, gt_poses: np.ndarray, K: np.ndarray) -> None:
        self._gt_poses = gt_poses
        self._K = K

    def run(
        self,
        frames: list[np.ndarray],
        intrinsics_hint: np.ndarray | None = None,
    ) -> GeometryResult:
        n = len(frames)
        h, w = frames[0].shape[:2]
        depths = np.full((n, h, w), 2.0, dtype=np.float32)
        confs = np.ones((n, h, w), dtype=np.float32)
        return GeometryResult(
            poses_T_world_cam=self._gt_poses[:n].copy(),
            intrinsics=intrinsics_hint if intrinsics_hint is not None else self._K,
            depths=depths,
            confidences=confs,
            is_metric=True,
            runtime_s=0.05,
            peak_mem_gb=0.2,
            metadata={"backend": self.name},
        )


def dir_size_gb(path: Path) -> float:
    """Compute recursive directory size in GiB (excluding symlinks to avoid HF double-counting)."""
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())
    return float(total) / float(1024**3)


def evaluate_backend_on_sequence(
    backend: GeometryBackend,
    seq: TumSequence,
    disk_gb: float = 0.0,
) -> dict[str, Any]:
    """Run one backend on one TUM sequence and compute ATE, RPE, evo check, and resource stats."""
    avail, reason = backend.is_available()
    if not avail:
        return {
            "backend": backend.name,
            "sequence": seq.name,
            "available": False,
            "license_name": backend.license_name,
            "commercial_ok": backend.commercial_ok,
            "is_metric": backend.is_metric,
            "disk_gb": disk_gb,
            "notes": reason,
        }

    try:
        res = backend.run(seq.frames, intrinsics_hint=seq.intrinsics)
    except (RuntimeError, ValueError, OSError, MemoryError) as exc:
        return {
            "backend": backend.name,
            "sequence": seq.name,
            "available": False,
            "license_name": backend.license_name,
            "commercial_ok": backend.commercial_ok,
            "is_metric": backend.is_metric,
            "disk_gb": disk_gb,
            "notes": f"runtime error: {exc}",
        }

    ate_sim3 = compute_ate(res.poses_T_world_cam, seq.gt_poses_T_world_cam, with_scale=True)
    ate_se3 = compute_ate(res.poses_T_world_cam, seq.gt_poses_T_world_cam, with_scale=False)
    rpe = compute_rpe(
        res.poses_T_world_cam,
        seq.gt_poses_T_world_cam,
        delta=1,
        align_scale=1.0 if res.is_metric else ate_sim3.scale,
    )
    evo_stats = cross_check_with_evo(
        res.poses_T_world_cam,
        seq.gt_poses_T_world_cam,
        seq.timestamps_s,
    )

    return {
        "backend": backend.name,
        "sequence": seq.name,
        "available": True,
        "license_name": backend.license_name,
        "commercial_ok": backend.commercial_ok,
        "is_metric": res.is_metric,
        "num_frames": len(seq.frames),
        "ate_sim3_rmse_m": round(ate_sim3.rmse_m, 5),
        "ate_sim3_median_m": round(ate_sim3.median_m, 5),
        "ate_se3_rmse_m": round(ate_se3.rmse_m, 5),
        "scale": round(ate_sim3.scale, 5),
        "scale_error": round(ate_sim3.scale_error, 5),
        "rpe_trans_rmse_m": round(rpe.trans_rmse_m, 5),
        "rpe_rot_rmse_deg": round(rpe.rot_rmse_deg, 4),
        "evo_cross_check": evo_stats,
        "runtime_s": round(res.runtime_s, 3),
        "peak_mem_gb": round(res.peak_mem_gb, 3),
        "disk_gb": round(disk_gb, 3),
        "metadata": res.metadata,
    }


def build_default_candidates(names: list[str] | None = None) -> list[tuple[GeometryBackend, float]]:
    """Construct candidate backends with estimated cache footprint."""
    all_map: dict[str, tuple[GeometryBackend, float]] = {
        "da3": (DepthAnything3Backend(model_id="depth-anything/DA3-BASE"), 0.504),
        "pi3": (Pi3Backend(model_id="yyfz233/Pi3"), 3.57),
        "mapanything": (MapAnythingBackend(model_id="facebook/map-anything-apache"), 4.58),
        "colmap_sift": (ColmapSiftBackend(sequential_matching=True), 0.05),
    }
    if not names:
        return list(all_map.values())
    return [all_map[k] for k in names if k in all_map]


def run_bakeoff(
    seq_names: list[str],
    stride: int = 8,
    max_frames: int = 120,
    backend_names: list[str] | None = None,
    include_hybrid: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run all selected geometry backends across TUM sequences and compute composite rankings."""
    sequences: list[TumSequence] = []
    if dry_run:
        sequences.append(make_synthetic_tum_sequence(num_frames=12))
    else:
        for s_name in seq_names:
            sequences.append(load_tum_sequence(s_name, stride=stride, max_frames=max_frames))

    raw_records: list[dict[str, Any]] = []
    for seq in sequences:
        if dry_run:
            rec = evaluate_backend_on_sequence(
                _DryRunBackend(seq.gt_poses_T_world_cam, seq.intrinsics), seq, disk_gb=0.0
            )
            raw_records.append(rec)
            continue

        candidates = build_default_candidates(backend_names)
        learned_available: list[tuple[GeometryBackend, float]] = []
        for backend, disk_est in candidates:
            rec = evaluate_backend_on_sequence(backend, seq, disk_gb=disk_est)
            raw_records.append(rec)
            if rec.get("available") and backend.name in ("da3", "mapanything", "pi3"):
                learned_available.append((backend, disk_est))

        if include_hybrid and learned_available and ColmapSiftBackend.is_available()[0]:
            best_learned, disk_est = learned_available[0]
            hybrid = HybridLearnedBaBackend(best_learned)
            raw_records.append(evaluate_backend_on_sequence(hybrid, seq, disk_gb=disk_est))

    # Aggregate across sequences per backend
    by_backend: dict[str, list[dict[str, Any]]] = {}
    for rec in raw_records:
        by_backend.setdefault(rec["backend"], []).append(rec)

    agg_inputs: list[dict[str, Any]] = []
    for b_name, recs in by_backend.items():
        avail_recs = [r for r in recs if r.get("available")]
        if not avail_recs:
            agg_inputs.append(recs[0])
            continue
        agg_inputs.append(
            {
                "backend": b_name,
                "available": True,
                "license_name": avail_recs[0]["license_name"],
                "commercial_ok": avail_recs[0]["commercial_ok"],
                "is_metric": avail_recs[0]["is_metric"],
                "ate_sim3_rmse_m": float(np.mean([r["ate_sim3_rmse_m"] for r in avail_recs])),
                "scale_error": float(np.mean([r["scale_error"] for r in avail_recs])),
                "runtime_s": float(np.mean([r["runtime_s"] for r in avail_recs])),
                "peak_mem_gb": float(np.max([r["peak_mem_gb"] for r in avail_recs])),
                "disk_gb": float(np.max([r["disk_gb"] for r in avail_recs])),
                "notes": f"evaluated on {len(avail_recs)}/{len(recs)} sequences",
            }
        )

    rankings = [asdict(s) for s in rank_candidates(agg_inputs)]
    return {
        "sequences": [s.name for s in sequences],
        "stride": stride,
        "max_frames": max_frames,
        "raw_records": raw_records,
        "rankings": rankings,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Local MPS Geometry Bake-off on TUM RGB-D")
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["freiburg1_desk", "freiburg2_xyz"],
        help="TUM sequence names under ~/.cache/mnesis-datasets/tum",
    )
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--backends", nargs="*", default=None)
    parser.add_argument("--no-hybrid", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-json", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_bakeoff(
        seq_names=args.sequences,
        stride=args.stride,
        max_frames=args.max_frames,
        backend_names=args.backends,
        include_hybrid=not args.no_hybrid,
        dry_run=args.dry_run,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output_json:
        Path(args.output_json).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
