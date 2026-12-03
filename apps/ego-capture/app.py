"""Mnesis Ego-Capture CLI: VDK live recorder + video/captures session importer.

Usage examples:
    # Probe FakeVisor capabilities on :8099
    .venv/bin/python apps/ego-capture/app.py --probe --fake --port 8099

    # Record live from real Meta Ray-Ban Display via Pixel 8 Pro ADB
    .venv/bin/python apps/ego-capture/app.py --adb --serial 3A231FDJG0008A \\
        --quality high --frame-rate 24 --duration 30 --output-dir /tmp/mnesis_session_01

    # Build a standard ego-capture session directory from a local MP4
    .venv/bin/python apps/ego-capture/app.py --from-video /path/to/clip.mp4 \\
        --output-dir /tmp/mnesis_session_vid

    # Import a native glasses video via captures.list / captures.import + adb pull
    .venv/bin/python apps/ego-capture/app.py --from-captures --adb --serial 3A231FDJG0008A \\
        --output-dir /tmp/mnesis_session_cap
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
VDK_PY = ROOT_DIR / "repos" / "visor-kit" / "clients" / "python"
APP_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT_DIR), str(VDK_PY), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import visor_kit
from recorder import (
    DEFAULT_MOTION_RATE_HZ,
    VALID_FRAME_RATES,
    VALID_MOTION_RATES,
    VALID_QUALITIES,
    CaptureConfig,
    import_from_captures,
    import_from_video,
    probe_visor_capture_capabilities,
    record_live_session,
    validate_session_dir,
)

from apps.shared.connector import DEFAULT_FAKE_PORT, DEFAULT_PIXEL_SERIAL, connect_auto

DEFAULT_OUTPUT_DIR = "/tmp/mnesis_ego_capture"


def _resolve_mode(args: argparse.Namespace) -> str:
    if args.adb:
        return "adb"
    if args.fake:
        return "fake"
    if args.network:
        return "network"
    return "auto"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ego-capture",
        description="Record or import Meta Ray-Ban Display ego-capture sessions for Local MPS.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--adb", action="store_true", help="Connect to Android phone over ADB")
    mode_group.add_argument("--fake", action="store_true", help="Connect to local FakeVisor")
    mode_group.add_argument("--network", action="store_true", help="Connect via Visor LAN Network Door")

    parser.add_argument("--serial", default=None, help=f"ADB device serial (default on --adb: {DEFAULT_PIXEL_SERIAL})")
    parser.add_argument("--port", type=int, default=DEFAULT_FAKE_PORT, help=f"FakeVisor port (default: {DEFAULT_FAKE_PORT})")
    parser.add_argument("--url", default=None, help="Visor Network Door WebSocket URL")
    parser.add_argument("--token", default=None, help="Visor Network Door bearer token")

    action_group = parser.add_mutually_exclusive_group()
    action_group.add_argument("--probe", action="store_true", help="Probe Visor/FakeVisor camera.live & sensor capabilities")
    action_group.add_argument("--from-video", metavar="MP4", help="Build a standard session dir from a local video file")
    action_group.add_argument(
        "--from-captures",
        action="store_true",
        help="Import a native glasses video via captures.list + captures.import + adb pull",
    )

    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help=f"Session output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--session-id", default=None, help="Explicit session ID")
    parser.add_argument("--capture-id", default=None, help="Specific capture ID for --from-captures")

    # Local video auxiliary streams
    parser.add_argument("--imu", default=None, help="Optional glasses_motion.jsonl to attach with --from-video")
    parser.add_argument("--band-motion", default=None, help="Optional band_motion.jsonl to attach with --from-video")
    parser.add_argument("--band-gestures", default=None, help="Optional band_gestures.jsonl to attach with --from-video")

    # Live recording options
    parser.add_argument("--quality", choices=VALID_QUALITIES, default="medium", help="VDK camera.live quality")
    parser.add_argument("--frame-rate", type=int, choices=VALID_FRAME_RATES, default=24, help="VDK camera.live FPS")
    parser.add_argument("--audio", action="store_true", help="Also capture glasses microphone audio (AAC-LC)")
    parser.add_argument(
        "--glasses-motion-hz",
        type=int,
        choices=VALID_MOTION_RATES,
        default=DEFAULT_MOTION_RATE_HZ,
        help="glasses.motion rateHz",
    )
    parser.add_argument(
        "--band-motion-hz",
        type=int,
        choices=VALID_MOTION_RATES,
        default=DEFAULT_MOTION_RATE_HZ,
        help="band.motion rateHz",
    )
    parser.add_argument("--duration", type=float, default=None, help="Stop recording after N seconds (default: Ctrl-C)")
    parser.add_argument("--probe-timeout", type=float, default=1.5, help="Timeout (s) when probing camera.live")
    parser.add_argument("--keep-raw", action="store_true", help="Keep raw Annex-B elementary stream after MP4 remux")
    parser.add_argument("--no-hud", action="store_true", help="Disable HUD status pushes during capture")
    parser.add_argument("--no-buzz", action="store_true", help="Disable Neural Band haptic buzz on start/stop")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
    return parser


async def _run_async(args: argparse.Namespace) -> dict[str, Any]:
    mode = _resolve_mode(args)
    serial = args.serial or (DEFAULT_PIXEL_SERIAL if mode == "adb" else None)

    if args.probe:
        async with await connect_auto(mode, port=args.port, serial=serial, url=args.url, token=args.token) as visor:
            return await probe_visor_capture_capabilities(visor, live_probe_timeout_s=args.probe_timeout)

    if args.from_video:
        summary = import_from_video(
            args.from_video,
            args.output_dir,
            session_id=args.session_id,
            imu_jsonl=args.imu,
            band_motion_jsonl=args.band_motion,
            band_gestures_jsonl=args.band_gestures,
        )
        ok, errs = validate_session_dir(summary.session_dir)
        out = summary.to_dict()
        out["valid"] = ok
        out["validation_errors"] = errs
        return out

    if args.from_captures:
        summary = await import_from_captures(
            args.output_dir,
            mode=mode,
            port=args.port,
            serial=serial,
            url=args.url,
            token=args.token,
            capture_id=args.capture_id,
            session_id=args.session_id,
            push_hud=not args.no_hud,
        )
        ok, errs = validate_session_dir(summary.session_dir)
        out = summary.to_dict()
        out["valid"] = ok
        out["validation_errors"] = errs
        return out

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass

    cfg = CaptureConfig(
        output_dir=Path(args.output_dir),
        session_id=args.session_id,
        quality=args.quality,
        frame_rate=args.frame_rate,
        audio=args.audio,
        glasses_motion_hz=args.glasses_motion_hz,
        band_motion_hz=args.band_motion_hz,
        duration_s=args.duration,
        push_hud=not args.no_hud,
        buzz=not args.no_buzz,
        keep_raw=args.keep_raw,
    )
    summary = await record_live_session(
        cfg,
        mode=mode,
        port=args.port,
        serial=serial,
        url=args.url,
        token=args.token,
        stop_event=stop_event,
    )
    ok, errs = validate_session_dir(summary.session_dir)
    out = summary.to_dict()
    out["valid"] = ok
    out["validation_errors"] = errs
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s [%(name)s] %(message)s",
    )
    try:
        result = asyncio.run(_run_async(args))
    except (OSError, RuntimeError, ValueError, TimeoutError, visor_kit.VisorError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"[ego-capture] ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if args.probe:
            probe = result["camera_live_probe"]
            print(f"Visor: {result['visor_version']} ({result['target']['mode']} -> {result['target']['detail']})")
            print(f"camera.live supported={result['supports']['camera.live']} probe={probe['status']}")
            if probe.get("detail"):
                print(f"  detail: {probe['detail']}")
            print(f"streams: {json.dumps(result['supports'])}")
        else:
            print(
                f"[ego-capture] {result['source']} -> {result['session_dir']} "
                f"(frames={result['frame_count']}, glasses_imu={result['glasses_motion_count']}, "
                f"band_imu={result['band_motion_count']}, gestures={result['band_gesture_count']}, "
                f"remux_ok={result['remux_ok']}, valid={result['valid']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
