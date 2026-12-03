"""Aria-Compatible Session Bridge CLI & Meta Ray-Ban Display HUD App.

Exports Meta Ray-Ban Display (`greatwhite` + Neural Band) sessions — from
`apps/gsplat-scanner/`, recorded Visor/VDK JSON sessions, or a built-in
synthetic demo — into a Project Aria MPS-compatible directory tree and pushes
an optical-safe (<=40 words) progress HUD + Briefing Card to FakeVisor or real
glasses via ADB/Network Door.

Usage:
    # FakeVisor demo on :8099
    .venv/bin/python apps/aria-bridge/app.py --demo --port 8099

    # Real Meta Ray-Ban Display via Pixel 8 Pro ADB
    .venv/bin/python apps/aria-bridge/app.py --adb --serial 3A231FDJG0008A

    # Convert an existing gsplat-scanner export directory
    .venv/bin/python apps/aria-bridge/app.py --demo --port 8099 \\
        --input-dir /tmp/mnesis_gsplat_export --output-dir /tmp/mnesis_aria_mps_export
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
VDK_PY = ROOT_DIR / "repos" / "visor-kit" / "clients" / "python"
APP_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT_DIR), str(VDK_PY), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from visor_kit import layout as vk
from vrs_mps_bridge import (
    DisplaySessionInput,
    ExportReport,
    ValidationReport,
    build_demo_session,
    export_aria_mps_bundle,
    load_gsplat_scanner_session,
    load_vdk_session,
    validate_aria_mps_bundle,
)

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

CARD_ID = "aria-bridge"
DEFAULT_OUTPUT_DIR = "/tmp/mnesis_aria_mps_export"


def load_session_from_input(
    input_dir: str | Path | None,
    *,
    num_frames: int = 12,
    session_id: str = "greatwhite-demo-001",
) -> DisplaySessionInput:
    """Resolve input path (gsplat-scanner dir or VDK JSON) or synthesize a demo session."""
    if input_dir is None:
        return build_demo_session(session_id=session_id, num_frames=num_frames)

    path = Path(input_dir)
    if path.is_file():
        return load_vdk_session(path)
    if (path / "transforms.json").exists():
        return load_gsplat_scanner_session(path, session_id=session_id)
    vdk_candidate = path / "vdk_session.json"
    if vdk_candidate.exists():
        return load_vdk_session(vdk_candidate)
    raise FileNotFoundError(
        f"Input path {path} must be a VDK session JSON file or a gsplat-scanner directory containing transforms.json."
    )


def build_progress_hud(stage_label: str, fraction: float, detail_line: str) -> dict[str, Any]:
    """Build <=40-word Phidias HUD showing Aria MPS export progress."""
    pct = f"{round(min(1.0, max(0.0, fraction)) * 100)}%"
    return phidias_briefing(
        title="Aria MPS Bridge",
        summary=f"{stage_label}\n{detail_line}",
        status=pct,
        hint="Display -> Aria MPS Schema",
        progress_value=fraction,
        icon="sparkles",
        strict=True,
    )


def build_completion_hud(report: ExportReport, validation: ValidationReport) -> dict[str, Any]:
    """Build <=40-word Phidias HUD summarizing the exported Aria-compatible session."""
    status_color = GREEN if validation.ok else RED
    status_label = "MPS 校验通过" if validation.ok else "MPS 校验异常"
    tier_short = "Tier-2 SfM" if "tier2" in report.quality_tier else "Tier-3 先验"

    payload = phidias_layout(
        phidias_header("Aria 会话就绪", badge=tier_short, icon="sparkles", accent=status_color),
        vk.row(
            phidias_metric(str(report.frame_count), "轨迹帧"),
            phidias_metric(str(report.band_event_count), "腕带事件"),
            phidias_metric(str(report.point_count), "点云"),
            align="space_between",
            gap=12,
        ),
        phidias_progress(1.0, color=status_color),
        phidias_status_pill(f"{status_label} · {validation.checks_passed}项", color=status_color),
    )
    validate_hud_layout(payload, max_words=MAX_WORDS_PER_SCREEN, strict=True)
    return payload


def build_session_briefing_card(report: ExportReport, validation: ValidationReport) -> dict[str, Any]:
    """Build Phidias Briefing Card (`display.cards.set`) for Aria-Compatible Session."""
    status_color = GREEN if validation.ok else RED
    status_text = "兼容校验通过" if validation.ok else "存在字段告警"
    tier_short = "Tier-2" if "tier2" in report.quality_tier else "Tier-3"

    page_summary = vk.page(
        phidias_header("Aria MPS 导出", icon="sparkles", accent=status_color),
        vk.row(
            phidias_metric(str(report.frame_count), "6DoF 帧"),
            phidias_metric(f"{report.duration_sec:.1f}s", "时长"),
            align="space_between",
            gap=16,
        ),
        vk.text(
            f"等级 {tier_short} · 点云 {report.point_count} · 腕带 {report.band_event_count}",
            style="body",
            color=CREAM,
            max_lines=2,
        ),
        vk.text("已生成 Rerun 与下游清单", style="meta", color=ACCENT_AEGEAN, max_lines=1),
    )

    page_gaps = vk.page(
        phidias_header("Gen 2 差异提示", icon="bell", accent=TERRA_BRIGHT),
        vk.text("无红外眼动 · 无四目CV相机", style="body", color=TERRA_BRIGHT, max_lines=2),
        vk.text("严禁直传云端MPS · 走本地替代栈", style="meta", color=INK_SECONDARY, max_lines=2),
        vk.text(f"差异项已标注: {report.aria_gen2_gap_count} 项", style="meta", color=CREAM, max_lines=1),
    )

    built = phidias_card(
        CARD_ID,
        "Aria Bridge",
        phidias_header("Aria 会话", badge=tier_short, icon="sparkles", accent=status_color),
        vk.text(
            f"{report.frame_count} 帧轨迹 · {report.band_event_count} 腕带",
            style="body",
            color=CREAM,
            max_lines=1,
        ),
        phidias_progress(1.0 if validation.ok else 0.6, color=status_color),
        phidias_status_pill(status_text, color=status_color),
        icon="sparkles",
        pages=[page_summary, page_gaps],
        strict=True,
    )
    return built


async def run_bridge(
    *,
    mode: str,
    port: int,
    serial: str | None,
    network_url: str | None,
    network_token: str | None,
    input_dir: str | Path | None,
    output_dir: str | Path,
    num_frames: int = 12,
    dry_run: bool = False,
    visor_client: Any | None = None,
) -> dict[str, Any]:
    """Run export + schema validation and push Aria-Compatible Session cards to Visor."""
    session = load_session_from_input(input_dir, num_frames=num_frames)
    report = export_aria_mps_bundle(session, output_dir)
    validation = validate_aria_mps_bundle(output_dir)

    progress_hud = build_progress_hud(
        "导出 Aria MPS 兼容包",
        0.55,
        f"轨迹 {report.frame_count} 帧 · 腕带 {report.band_event_count} 条",
    )
    completion_hud = build_completion_hud(report, validation)
    briefing_card = build_session_briefing_card(report, validation)

    pushed_target: dict[str, str] | None = None
    buzzed = False

    if not dry_run:
        if visor_client is not None:
            await show_layout(visor_client, progress_hud)
            await set_card(visor_client, briefing_card)
            await show_layout(visor_client, completion_hud)
            buzzed = await safe_buzz(visor_client, duration_ms=90, strength=2)
            pushed_target = {"mode": "injected", "detail": "mock-visor"}
        else:
            async with await connect_auto(
                mode=mode,
                port=port,
                serial=serial,
                url=network_url,
                token=network_token,
            ) as visor:
                target = get_connection_target(visor)
                pushed_target = {"mode": target.mode, "detail": target.detail}
                await show_layout(visor, progress_hud)
                await asyncio.sleep(0.15)
                await set_card(visor, briefing_card)
                await show_layout(visor, completion_hud)
                buzzed = await safe_buzz(visor, duration_ms=90, strength=2)

    return {
        "export": report.to_dict(),
        "validation": validation.to_dict(),
        "hud_word_counts": {
            "progress": validate_hud_layout(progress_hud).word_count,
            "completion": validate_hud_layout(completion_hud).word_count,
            "card_peak": validate_hud_layout(briefing_card).word_count,
        },
        "target": pushed_target,
        "buzzed": buzzed,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Meta Ray-Ban Display sessions to Project Aria MPS schema & push HUD card."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run in FakeVisor demo mode (defaults to ws://127.0.0.1:8099).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_FAKE_PORT,
        help=f"FakeVisor HTTP/WS port (default: {DEFAULT_FAKE_PORT}).",
    )
    parser.add_argument(
        "--adb",
        action="store_true",
        help="Connect to real Meta Ray-Ban Display via Android phone ADB.",
    )
    parser.add_argument(
        "--serial",
        type=str,
        default=DEFAULT_PIXEL_SERIAL,
        help=f"ADB device serial (default: {DEFAULT_PIXEL_SERIAL}).",
    )
    parser.add_argument("--network-url", type=str, default=None, help="Visor LAN Network Door URL.")
    parser.add_argument("--network-token", type=str, default=None, help="Visor LAN Network Door token.")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Optional gsplat-scanner export directory or VDK session JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination directory for Aria MPS-compatible bundle (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=12,
        help="Number of synthetic frames when --input-dir is omitted (default: 12).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Export and validate locally without pushing to Visor/FakeVisor.",
    )
    return parser


def resolve_mode(args: argparse.Namespace) -> str:
    if args.adb:
        return "adb"
    if args.network_url:
        return "network"
    if args.demo:
        return "fake"
    return "auto"


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    mode = resolve_mode(args)
    result = asyncio.run(
        run_bridge(
            mode=mode,
            port=args.port,
            serial=args.serial if args.adb else None,
            network_url=args.network_url,
            network_token=args.network_token,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            num_frames=args.frames,
            dry_run=args.dry_run,
        )
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["validation"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
