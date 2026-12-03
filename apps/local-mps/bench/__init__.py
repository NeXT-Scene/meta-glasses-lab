"""Benchmark utilities for TUM RGB-D loading, trajectory metrics, and geometry bake-off."""

from .metrics import (
    ATEResult,
    BakeoffScore,
    RPEResult,
    compute_ate,
    compute_rpe,
    cross_check_with_evo,
    rank_candidates,
    umeyama_align,
)
from .tum import (
    TUM_INTRINSICS,
    TumSequence,
    load_tum_sequence,
    make_synthetic_tum_sequence,
)

__all__ = [
    "TUM_INTRINSICS",
    "ATEResult",
    "BakeoffScore",
    "RPEResult",
    "TumSequence",
    "compute_ate",
    "compute_rpe",
    "cross_check_with_evo",
    "load_tum_sequence",
    "make_synthetic_tum_sequence",
    "rank_candidates",
    "umeyama_align",
]
