"""Mnesis Local MPS CLI & Meta Ray-Ban Display HUD Push App.

Runs the full local workstation perception pipeline (ingest -> calib -> geometry
-> scale/gravity -> semi-dense points -> sync -> 3D hands -> EgoBlur -> Aria MPS
v2.4.1 export -> official projectaria_tools verification -> Rerun .rrd) and
optionally pushes <=40-word Phidias HUD progress & summary cards to FakeVisor or
real Meta Ray-Ban Display glasses.

Examples:
    # Run on TUM freiburg1_desk in .venv-perception
    .venv-perception/bin/python apps/local-mps/app.py --tum freiburg1_desk \\
        --output-dir /tmp/mnesis_local_mps_tum --backend auto

    # Run on an ego-capture session and push HUD summary to FakeVisor :8099
    .venv-perception/bin/python apps/local-mps/app.py --session /tmp/ego_cap_01 \\
        --output-dir /tmp/mnesis_local_mps_out --push --fake --port 8099

    # Run on a standalone MP4 + IMU and push to real glasses via Pixel 8 Pro ADB
    .venv-perception/bin/python apps/local-mps/app.py --video demo.mp4 --imu imu.jsonl \\
        --output-dir /tmp/mnesis_local_mps_out --push --adb --serial 3A231FDJG0008A
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT_DIR = Path(__file__).resolve().parents[2]
VDK_PY = ROOT_DIR / "repos" / "visor-kit" / "clients" / "python"
LOCAL_MPS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT_DIR), str(VDK_PY), str(LOCAL_MPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline import (
    PIPELINE_STAGES,
    PipelineConfig,
    PipelineSummary,
    run_local_mps_pipeline,
)
from visor_kit import layout as vk

from apps.shared.connector import (
    DEFAULT_FAKE_PORT,
    DEFAULT_PIXEL_SERIAL,
    connect_auto,
    get_connection_target,
    safe_buzz,
    set_card,
    show_layout,
)
from apps.shared.hud_theme import (
    ACCENT_AEGEAN,
    CREAM,
    GREEN,
    INK_SECONDARY,
    MAX_WORDS_PER_SCREEN,
    RED,
    TERRA_BRIGHT,
    phidias_briefing,
    phidias_card,
    phidias_header,
    phidias_layout,
    phidias_metric,
    phidias_progress,
    phidias_status_pill,
    validate_hud_layout,
)

CARD_ID = "local-mps"
DEFAULT_OUTPUT_DIR = "/tmp/mnesis_local_mps_out"


def build_progress_hud(stage: str, fraction: float, detail: str) -> dict[str, Any]:
    """Build <=40-word Phidias HUD showing Local MPS progress."""
    pct = f"{round(min(1.0, max(0.0, fraction)) * 100)}%"
    return phidias_briefing(
        title="Local MPS",
        summary=f"{stage}\n{detail}",
        status=pct,
        hint="Tier-2 局部重建中",
        progress_value=fraction,
        icon="sparkles",
        strict=True,
    )


def build_completion_hud(summary: PipelineSummary) -> dict[str, Any]:
    """Build <=40-word Phidias HUD summarizing a finished Local MPS run."""
    color = GREEN if summary.validation_ok else RED
    status = "PAT 校验通过" if summary.validation_ok else "校验异常"
    ate_badge = f"ATE {summary.tum_ate_rmse_m:.2f}m" if summary.tum_ate_rmse_m is not None else "Tier-2"

    payload = phidias_layout(
        phidias_header("Local MPS 就绪", badge=ate_badge, icon="sparkles", accent=color),
        vk.row(
            phidias_metric(str(summary.frame_count), "轨迹帧"),
            phidias_metric(str(summary.point_count), "3D点云"),
            phidias_metric(str(summary.hand_frame_count), "手部帧"),
            align="space_between",
            gap=12,
        ),
        phidias_progress(1.0, color=color),
        phidias_status_pill(f"{status} · {summary.backend_used}", color=color),
    )
    validate_hud_layout(payload, max_words=MAX_WORDS_PER_SCREEN, strict=True)
    return payload


def build_briefing_card(summary: PipelineSummary) -> dict[str, Any]:
    """Build Phidias Briefing Card (`display.cards.set`) for Local MPS."""
    color = GREEN if summary.validation_ok else RED
    rrd_label = "已导出 .rrd" if summary.rrd_path else "无 .rrd"

    page_metrics = vk.page(
        phidias_header("Local MPS 指标", icon="sparkles", accent=color),
        vk.row(
            phidias_metric(str(summary.frame_count), "关键帧"),
            phidias_metric(str(summary.point_count), "点云"),
            align="space_between",
            gap=16,
        ),
        vk.text(
            f"后端 {summary.backend_used} · {rrd_label}",
            style="body",
            color=CREAM,
            max_lines=2,
        ),
        vk.text("Tier-2 Aria MPS 兼容", style="meta", color=ACCENT_AEGEAN, max_lines=1),
    )

    blur_frames = summary.privacy_stats.get("frames_processed", 0)
    page_pipeline = vk.page(
        phidias_header("手部与隐私", icon="bell", accent=TERRA_BRIGHT),
        vk.text(f"手部 {summary.hand_frame_count} 帧 · 脱敏 {blur_frames} 帧", style="body", color=CREAM, max_lines=2),
        vk.text(f"时间偏移 {summary.sync_offset_s * 1000.0:.1f} ms", style="meta", color=INK_SECONDARY, max_lines=1),
    )

    return phidias_card(
        CARD_ID,
        "Local MPS",
        phidias_header("Local MPS", badge="Tier-2", icon="sparkles", accent=color),
        vk.text(
            f"{summary.frame_count} 帧 · {summary.point_count} 点 · {summary.backend_used}",
            style="body",
            color=CREAM,
            max_lines=1,
        ),
        phidias_progress(1.0 if summary.validation_ok else 0.5, color=color),
        phidias_status_pill(rrd_label, color=color),
        icon="sparkles",
        pages=[page_metrics, page_pipeline],
        strict=True,
    )


async def push_summary_to_visor(
    summary: PipelineSummary,
    *,
    mode: str,
    port: int,
    serial: str | None,
    network_url: str | None,
    network_token: str | None,
    visor_client: Any | None = None,
) -> dict[str, Any]:
    """Push <=40-word completion HUD + Briefing Card + haptic buzz to Visor."""
    hud = build_completion_hud(summary)
    card = build_briefing_card(summary)

    if visor_client is not None:
        await set_card(visor_client, card)
        await show_layout(visor_client, hud)
        buzzed = await safe_buzz(visor_client, duration_ms=90, strength=2)
        return {"target": {"mode": "injected", "detail": "mock-visor"}, "buzzed": buzzed}

    async with await connect_auto(
        mode=mode,
        port=port,
        serial=serial,
        url=network_url,
        token=network_token,
    ) as visor:
        target = get_connection_target(visor)
        await set_card(visor, card)
        await show_layout(visor, hud)
        buzzed = await safe_buzz(visor, duration_ms=90, strength=2)
        return {"target": {"mode": target.mode, "detail": target.detail}, "buzzed": buzzed}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mnesis Local MPS — workstation Aria-compatible perception pipeline."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--session", type=str, help="Path to an ego-capture session directory.")
    src.add_argument("--video", type=str, help="Path to an MP4/MOV video file.")
    src.add_argument("--tum", type=str, help="TUM RGB-D sequence name (e.g. freiburg1_desk).")
    src.add_argument("--image-dir", type=str, help="Path to a directory of RGB PNG/JPG frames.")

    parser.add_argument("--imu", type=str, default=None, help="Optional IMU JSONL when using --video.")
    parser.add_argument("--tum-root", type=str, default=None, help="Override TUM dataset root directory.")
    parser.add_argument("--calibration", type=str, default=None, help="Path to ChArUco calibration JSON.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "hybrid", "da3-base+pycolmap_ba", "da3", "pi3", "mapanything", "colmap"),
        help="Geometry reconstruction backend (default: auto -> da3-base+pycolmap_ba).",
    )
    parser.add_argument("--stride", type=int, default=8, help="Frame subsampling stride (default: 8).")
    parser.add_argument("--max-frames", type=int, default=120, help="Maximum keyframes to process (default: 120).")
    parser.add_argument("--no-hands", action="store_true", help="Disable 3D hand tracking stage.")
    parser.add_argument(
        "--hands-backend",
        type=str,
        default="auto",
        choices=("auto", "mediapipe", "wilor"),
        help="Hand tracking backend (default: auto).",
    )
    parser.add_argument("--no-blur", action="store_true", help="Disable EgoBlur privacy stage.")
    parser.add_argument(
        "--rerun-from",
        type=str,
        default=None,
        choices=PIPELINE_STAGES,
        help="Invalidate cache from this stage onward and re-run.",
    )

    # Display push flags
    parser.add_argument("--push", action="store_true", help="Push <=40-word summary HUD & card to Visor.")
    parser.add_argument("--adb", action="store_true", help="Push over ADB to Pixel 8 Pro.")
    parser.add_argument(
        "--serial",
        type=str,
        default=DEFAULT_PIXEL_SERIAL,
        help=f"ADB device serial (default: {DEFAULT_PIXEL_SERIAL}).",
    )
    parser.add_argument("--fake", action="store_true", help="Push to FakeVisor simulator.")
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_FAKE_PORT,
        help=f"FakeVisor port (default: {DEFAULT_FAKE_PORT}).",
    )
    parser.add_argument("--network-url", type=str, default=None, help="Visor LAN Network Door URL.")
    parser.add_argument("--network-token", type=str, default=None, help="Visor LAN Network Door token.")
    return parser


def resolve_push_mode(args: argparse.Namespace) -> str:
    if args.adb:
        return "adb"
    if args.network_url:
        return "network"
    if args.fake:
        return "fake"
    return "auto"


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = PipelineConfig(
        output_dir=Path(args.output_dir),
        session_dir=Path(args.session) if args.session else None,
        video_path=Path(args.video) if args.video else None,
        imu_path=Path(args.imu) if args.imu else None,
        tum_sequence=args.tum,
        tum_root=Path(args.tum_root) if args.tum_root else None,
        image_dir=Path(args.image_dir) if args.image_dir else None,
        calibration_path=Path(args.calibration) if args.calibration else None,
        backend=args.backend,
        stride=args.stride,
        max_frames=args.max_frames,
        run_hands=not args.no_hands,
        hands_backend=args.hands_backend,
        run_blur=not args.no_blur,
        rerun_from=args.rerun_from,
    )

    summary = run_local_mps_pipeline(cfg)
    result: dict[str, Any] = {"summary": summary.to_dict()}

    if args.push:
        push_info = asyncio.run(
            push_summary_to_visor(
                summary,
                mode=resolve_push_mode(args),
                port=args.port,
                serial=args.serial if args.adb else None,
                network_url=args.network_url,
                network_token=args.network_token,
            )
        )
        result["push"] = push_info

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if summary.validation_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
