"""Local MPS geometry reconstruction backends, metric scaling, and point fusion."""

from .base import (
    GeometryBackend,
    GeometryResult,
    get_mps_mem_gb,
    get_peak_rss_gb,
    select_torch_device,
)
from .colmap_baseline import ColmapSiftBackend, HybridLearnedBaBackend
from .da3 import DepthAnything3Backend
from .mapanything import MapAnythingBackend
from .pi3 import Pi3Backend
from .points import Point3DSample, geometry_to_semidense_points
from .scale import (
    apply_scale_and_gravity,
    detect_stationary_mask,
    estimate_gravity_alignment,
    estimate_metric_scale,
)

__all__ = [
    "ColmapSiftBackend",
    "DepthAnything3Backend",
    "GeometryBackend",
    "GeometryResult",
    "HybridLearnedBaBackend",
    "MapAnythingBackend",
    "Pi3Backend",
    "Point3DSample",
    "apply_scale_and_gravity",
    "detect_stationary_mask",
    "estimate_gravity_alignment",
    "estimate_metric_scale",
    "geometry_to_semidense_points",
    "get_mps_mem_gb",
    "get_peak_rss_gb",
    "select_torch_device",
]
