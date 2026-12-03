"""3DGS / 4DGS Spherical Scanner HUD & Quality Gate App for Meta Ray-Ban Display.

Combines DepthCrafter / SpatialForge capture quality gating with Visor Display:
- Real-time 36-sector (3 pitch rings x 12 azimuth bins) Briefing Card + chart
- <=40-char Next-Best-View HUD guidance on 600x600 additive display
- Debounced angular-velocity band.buzz deceleration alert
- COLMAP / Nerfstudio ``transforms.json`` + DepthCrafter manifest export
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

import visor_kit
from quality_gate import (
    DEFAULT_MAX_ANGULAR_VEL_RAD_S,
    TOTAL_SECTORS,
    DebouncedVelocityGate,
    FrameQualityReport,
    NextBestView,
    SphericalCoverageGrid,
    evaluate_frame,
    export_nerfstudio_dataset,
    make_synthetic_frame,
)
from visor_kit.layout import (
    BLUE,
    GREEN,
    MAX_CARD_BYTES,
    RED,
    card,
    chart,
    column,
    field,
    header,
    layout,
    page,
    progress,
    stat,
    text,
)

HUD_MAX_CHARS = 40
CARD_ID = "gsplat-scanner"
IVORY = "#F5F2EB"
MINT = "#00E5A3"
AMBER = "#FFB020"


def count_layout_chars(node: Any) -> int:
    """Count visible characters across all ``text`` elements in a Visor layout tree."""
    if isinstance(node, dict):
        total = 0
        if node.get("type") == "text":
            total += len(str(node.get("text", "")))
        if "root" in node:
            total += count_layout_chars(node["root"])
        for child in node.get("children", []) or []:
            total += count_layout_chars(child)
        return total
    if isinstance(node, list):
        return sum(count_layout_chars(item) for item in node)
    return 0


def validate_hud_layout(hud_layout: dict[str, Any], max_chars: int = HUD_MAX_CHARS) -> int:
    """Ensure HUD layout complies with the <=40-char single-screen optical rule."""
    chars = count_layout_chars(hud_layout)
    if chars > max_chars:
        raise ValueError(f"HUD text length {chars} exceeds limit {max_chars}")
    return chars


def validate_card_size(built_card: dict[str, Any], max_bytes: int = MAX_CARD_BYTES) -> int:
    """Ensure BriefingCard serialized JSON size fits within BriefingCard.MAX_BYTES."""
    size = len(json.dumps(built_card, ensure_ascii=False).encode("utf-8"))
    if size > max_bytes:
        raise ValueError(f"BriefingCard size {size} bytes exceeds limit {max_bytes}")
    return size


def _clip_line(line: str, max_len: int) -> str:
    return line if len(line) <= max_len else line[: max(0, max_len - 1)] + "…"


class GsplatScanSession:
    """Stateful 3DGS scanning session tracking 36-sector grid, sharpness, and NBV."""

    def __init__(
        self,
        max_angular_vel: float = DEFAULT_MAX_ANGULAR_VEL_RAD_S,
        debounce_count: int = 2,
        cooldown_s: float = 0.0,
    ) -> None:
        self.grid = SphericalCoverageGrid()
        self.velocity_gate = DebouncedVelocityGate(
            max_angular_vel=max_angular_vel,
            debounce_count=debounce_count,
            cooldown_s=cooldown_s,
        )
        self.current_yaw_deg: float = 0.0
        self.current_pitch_deg: float = 10.0
        self.sharpness_history: list[float] = []
        self.images_by_path: dict[str, Any] = {}
        self.last_report: FrameQualityReport | None = None
        self.last_export: dict[str, Any] | None = None

    def process_frame(
        self,
        image: Any,
        yaw_deg: float,
        pitch_deg: float,
        angular_vel_rad_s: float = 0.3,
        save_image: bool = False,
    ) -> dict[str, Any]:
        """Evaluate frame quality, update 36-sector coverage, and compute Next-Best-View."""
        self.current_yaw_deg = float(yaw_deg) % 360.0
        self.current_pitch_deg = float(pitch_deg)

        report = evaluate_frame(
            image,
            angular_vel_rad_s=angular_vel_rad_s,
            velocity_gate=self.velocity_gate,
        )
        self.last_report = report
        self.sharpness_history.append(round(report.sharpness_var, 1))
        if len(self.sharpness_history) > 20:
            self.sharpness_history = self.sharpness_history[-20:]

        frame_num = len(self.grid.all_reports) + 1
        rel_path = f"images/frame_{frame_num:04d}.png"
        sector_id, newly_covered = self.grid.record_frame(
            yaw_deg=self.current_yaw_deg,
            pitch_deg=self.current_pitch_deg,
            quality=report,
            file_path=rel_path,
        )
        if report.passed and save_image:
            self.images_by_path[rel_path] = image

        nbv = self.grid.next_best_view(self.current_yaw_deg, self.current_pitch_deg)
        return {
            "sector_id": sector_id,
            "newly_covered": newly_covered,
            "covered_sectors": self.grid.covered_count,
            "total_sectors": TOTAL_SECTORS,
            "coverage_percent": self.grid.coverage_percent,
            "quality": report.to_dict(),
            "nbv": nbv.to_dict(),
        }

    def export(self, output_dir: str | Path) -> dict[str, Any]:
        self.last_export = export_nerfstudio_dataset(
            output_dir=output_dir,
            grid=self.grid,
            images_by_path=self.images_by_path or None,
        )
        return self.last_export


def build_scanner_hud(
    session: GsplatScanSession,
    nbv: NextBestView | None = None,
    report: FrameQualityReport | None = None,
) -> dict[str, Any]:
    """Build <=40-char high-contrast Next-Best-View or overspeed warning HUD."""
    rep = report or session.last_report
    next_view = nbv or session.grid.next_best_view(
        session.current_yaw_deg, session.current_pitch_deg
    )

    if rep is not None and rep.overspeed_raw:
        line1 = "⚠ 移动过快 请减速"
        line2 = _clip_line(f"角速 {rep.angular_vel_rad_s:.1f} rad/s", 14)
        line3 = "放慢等待清晰帧"
        hud = layout(
            column(
                text(line1, style="title", color=RED, max_lines=1),
                text(line2, style="heading", color=IVORY, max_lines=1),
                text(line3, style="body", color=AMBER, max_lines=1),
                gap=10,
                padding=24,
                align="center",
            )
        )
        validate_hud_layout(hud)
        return hud

    cov = session.grid.covered_count
    pct = session.grid.coverage_percent
    line1 = _clip_line(f"3DGS {cov}/{TOTAL_SECTORS} ({pct}%)", 15)
    line2 = _clip_line(f"→ {next_view.direction_hint}", 14)
    if rep is not None and not rep.sharpness_ok:
        line3 = "当前偏糊 稳住重拍"
        status_color = AMBER
    else:
        sharp_v = round(rep.sharpness_var) if rep is not None else 0
        line3 = _clip_line(f"清晰 {sharp_v} · 正常", 11)
        status_color = MINT

    hud = layout(
        column(
            text(line1, style="title", color=BLUE, max_lines=1),
            text(line2, style="heading", color=IVORY, max_lines=1),
            text(line3, style="meta", color=status_color, max_lines=1),
            gap=10,
            padding=24,
            align="center",
        )
    )
    validate_hud_layout(hud)
    return hud


def build_scanner_card(session: GsplatScanSession) -> dict[str, Any]:
    """Build 36-sector spherical scan Briefing Card with sharpness chart and 2 detail pages."""
    cov = session.grid.covered_count
    ratio = session.grid.coverage_ratio
    pct = session.grid.coverage_percent
    rings = session.grid.ring_counts()
    nbv = session.grid.next_best_view(session.current_yaw_deg, session.current_pitch_deg)
    rep = session.last_report

    series = session.sharpness_history or [0.0]
    if len(series) < 2:
        series = [series[0], series[0]]

    bar_color = GREEN if pct >= 80 else (RED if (rep and rep.overspeed_raw) else BLUE)

    page1 = page(
        header("3×12 球面覆盖环", icon="four_corner_frame"),
        field("高环 (+25°..60°)", f"{rings[2]} / 12"),
        field("平视 (-5°..25°)", f"{rings[1]} / 12"),
        field("低环 (-35°..-5°)", f"{rings[0]} / 12"),
        chart([float(r) for r in rings], style="bars", color=MINT),
    )

    last_sharp = f"{rep.sharpness_var:.0f}" if rep else "—"
    last_luma = f"{rep.exposure.mean_luma:.0f}" if rep else "—"
    export_status = (
        f"已导出 {session.last_export['accepted_frames']} 帧"
        if session.last_export
        else "待导出 transforms.json"
    )
    page2 = page(
        header("清晰度与 DepthCrafter", icon="mountain_square"),
        field("拉普拉斯方差", last_sharp),
        field("曝光均亮", last_luma),
        field("导出状态", export_status),
        chart(series, color=BLUE),
    )

    built = card(
        CARD_ID,
        "3DGS 扫描仪",
        header("3DGS 空间扫描", icon="four_corner_frame"),
        stat(f"{cov} / {TOTAL_SECTORS}", f"覆盖 {pct}% · {nbv.direction_hint}"),
        progress(ratio, color=bar_color),
        chart(series, color=MINT),
        icon="four_corner_frame",
        pages=[page1, page2],
    )
    validate_card_size(built)
    return built


async def connect_visor(
    mode: str = "fake",
    port: int = 8099,
    adb_serial: str | None = "3A231FDJG0008A",
    network_url: str | None = None,
    token: str | None = None,
):
    """Connect using apps.shared.connector when present, else direct visor_kit."""
    try:
        from apps.shared.connector import connect_auto
    except ImportError:
        connect_auto = None

    if connect_auto is not None:
        return await connect_auto(
            mode=mode,
            port=port,
            serial=adb_serial,
            url=network_url,
            token=token,
        )

    if mode == "adb":
        return await visor_kit.connect_adb(adb_serial)
    if mode == "network":
        if not network_url or not token:
            raise ValueError("--network requires --token")
        return await visor_kit.connect_network(network_url, token)
    return await visor_kit.connect_fake(port)


async def push_scanner_state(visor: Any, session: GsplatScanSession) -> dict[str, Any]:
    """Push 36-sector Briefing Card, <=40-char NBV HUD, and debounced overspeed buzz."""
    hud = build_scanner_hud(session)
    briefing = build_scanner_card(session)

    await visor.call("display.cards.set", briefing)
    await visor.call("display.layout.show", hud)

    buzzed = False
    if session.last_report is not None and session.last_report.overspeed_alert:
        await visor.call("band.buzz", {"durationMs": 220, "strength": 220})
        buzzed = True

    return {
        "hud_chars": count_layout_chars(hud),
        "card_bytes": len(json.dumps(briefing, ensure_ascii=False).encode("utf-8")),
        "covered_sectors": session.grid.covered_count,
        "total_sectors": TOTAL_SECTORS,
        "coverage_percent": session.grid.coverage_percent,
        "buzzed": buzzed,
    }


async def step_scan_demo(
    port: int = 8099,
    yaw_deg: float = 45.0,
    pitch_deg: float = 10.0,
    angular_vel_rad_s: float = 0.4,
    sharp: bool = True,
    export_dir: str | None = None,
) -> dict[str, Any]:
    """Interactive single-step scan helper for Mission Control / API callers."""
    session = GsplatScanSession(debounce_count=1)
    frame = make_synthetic_frame(sharp=sharp, seed=int(yaw_deg + pitch_deg))
    step_info = session.process_frame(
        frame,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        angular_vel_rad_s=angular_vel_rad_s,
        save_image=bool(export_dir),
    )
    if export_dir:
        session.export(export_dir)
    visor = await connect_visor(mode="fake", port=port)
    async with visor:
        push_info = await push_scanner_state(visor, session)
    return {**step_info, **push_info, "export": session.last_export}


async def run_demo(
    mode: str = "fake",
    port: int = 8099,
    adb_serial: str | None = "3A231FDJG0008A",
    network_url: str | None = None,
    token: str | None = None,
    export_dir: str | Path = "/tmp/mnesis_gsplat_export",
    steps: int = 14,
) -> dict[str, Any]:
    """Run an end-to-end 3DGS scan demo: quality gate, overspeed buzz, NBV HUD, and export."""
    session = GsplatScanSession(debounce_count=2, cooldown_s=0.0)
    visor = await connect_visor(
        mode=mode,
        port=port,
        adb_serial=adb_serial,
        network_url=network_url,
        token=token,
    )
    async with visor:
        # Walk across horizon & high rings with a couple of blurry / overspeed frames
        demo_trajectory = [
            (15.0 + i * 30.0, 10.0 if i < 9 else 40.0, 0.45, True)
            for i in range(max(4, steps))
        ]
        # Inject one blurry frame and a 2-sample debounced overspeed burst mid-scan
        mid = len(demo_trajectory) // 2
        demo_trajectory.insert(mid, (135.0, 10.0, 0.4, False))
        demo_trajectory.insert(mid + 1, (150.0, 10.0, 1.85, True))
        demo_trajectory.insert(mid + 2, (165.0, 10.0, 1.95, True))

        buzz_count = 0
        for idx, (yaw, pitch, ang_vel, is_sharp) in enumerate(demo_trajectory):
            img = make_synthetic_frame(sharp=is_sharp, seed=idx + 10)
            session.process_frame(
                img,
                yaw_deg=yaw,
                pitch_deg=pitch,
                angular_vel_rad_s=ang_vel,
                save_image=True,
            )
            if session.last_report and session.last_report.overspeed_alert:
                await visor.call("band.buzz", {"durationMs": 220, "strength": 220})
                buzz_count += 1

        # Finish on a crisp frame so the final HUD shows Next-Best-View guidance
        final_img = make_synthetic_frame(sharp=True, seed=99)
        session.process_frame(
            final_img,
            yaw_deg=(15.0 + len(demo_trajectory) * 30.0) % 360.0,
            pitch_deg=42.0,
            angular_vel_rad_s=0.35,
            save_image=True,
        )
        export_info = session.export(export_dir)
        push_info = await push_scanner_state(visor, session)

        return {
            **push_info,
            "buzz_alerts": buzz_count,
            "export": export_info,
            "nbv": session.grid.next_best_view(
                session.current_yaw_deg, session.current_pitch_deg
            ).to_dict(),
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3DGS / 4DGS Spherical Scanner for Visor")
    parser.add_argument("--demo", action="store_true", help="Run simulated 36-sector scan & export")
    parser.add_argument("--port", type=int, default=8099, help="FakeVisor port (default: 8099)")
    parser.add_argument("--adb", nargs="?", const="3A231FDJG0008A", default=None, help="Connect via ADB")
    parser.add_argument("--network", default=None, help="Visor Network Door WebSocket URL")
    parser.add_argument("--token", default=None, help="Visor Network Door token")
    parser.add_argument(
        "--export-dir",
        default="/tmp/mnesis_gsplat_export",
        help="Output directory for Nerfstudio/COLMAP/DepthCrafter export",
    )
    parser.add_argument("--steps", type=int, default=14, help="Number of scan steps in --demo")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.adb is not None:
        mode = "adb"
    elif args.network is not None:
        mode = "network"
    else:
        mode = "fake"

    summary = asyncio.run(
        run_demo(
            mode=mode,
            port=args.port,
            adb_serial=args.adb or "3A231FDJG0008A",
            network_url=args.network,
            token=args.token,
            export_dir=args.export_dir,
            steps=args.steps,
        )
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
