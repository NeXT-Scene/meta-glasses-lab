"""Mnesis Ego-Capture: VDK live recorder & video/capture session importer for Meta Ray-Ban Display."""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from recorder import (
    DEFAULT_MOTION_RATE_HZ,
    VALID_FRAME_RATES,
    VALID_MOTION_RATES,
    VALID_QUALITIES,
    CaptureConfig,
    SessionSummary,
    ensure_annex_b,
    import_from_captures,
    import_from_video,
    load_session,
    probe_visor_capture_capabilities,
    read_jsonl,
    record_live_session,
    remux_annex_b_to_mp4,
    validate_session_dir,
)

__all__ = [
    "DEFAULT_MOTION_RATE_HZ",
    "VALID_FRAME_RATES",
    "VALID_MOTION_RATES",
    "VALID_QUALITIES",
    "CaptureConfig",
    "SessionSummary",
    "ensure_annex_b",
    "import_from_captures",
    "import_from_video",
    "load_session",
    "probe_visor_capture_capabilities",
    "read_jsonl",
    "record_live_session",
    "remux_annex_b_to_mp4",
    "validate_session_dir",
]
