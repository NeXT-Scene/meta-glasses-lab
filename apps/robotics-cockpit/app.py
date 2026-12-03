"""AIRBOT Play Dual-Arm & LeRobot Cockpit for Meta Ray-Ban Display (Visor/VDK).

Pushes <=40-char high-contrast HUDs, dual-arm Briefing Cards with charts/pages,
blind-operation Neural Band episode controls with haptic feedback, and red
overload alerts (notify.post + voice.speak + band.buzz + alert HUD).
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
from telemetry_sim import (
    EPISODE_IDLE,
    EPISODE_RECORDING,
    EPISODE_REVIEW,
    AirbotDualArmSimulator,
    DualArmTelemetry,
    OverloadAlert,
    RosbridgeTelemetryAdapter,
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
CARD_ID = "robotics-cockpit"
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


def build_cockpit_hud(telemetry: DualArmTelemetry) -> dict[str, Any]:
    """Build a <=40-char high-contrast 600x600 HUD layout for normal or overload state."""
    if telemetry.has_overload:
        alert = telemetry.primary_alert
        assert alert is not None
        line1 = "⚠ 关节过载告警"
        line2 = _clip_line(f"{alert.arm_label_cn}{alert.short_joint} {alert.value:.1f}{alert.unit}", 14)
        line3 = "请立即降载"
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

    ep = telemetry.episode
    l_peak = telemetry.left.max_torque_nm
    r_peak = telemetry.right.max_torque_nm
    max_temp = max(telemetry.left.max_temp_c, telemetry.right.max_temp_c)

    if ep.state == EPISODE_RECORDING:
        line1 = _clip_line(f"● 录制 EP#{ep.episode_index:02d}", 13)
        line2 = _clip_line(f"L{l_peak:.1f} R{r_peak:.1f}Nm", 13)
        line3 = _clip_line(f"{ep.duration_s:.0f}s 捏合停止", 12)
        accent = MINT
    elif ep.state == EPISODE_REVIEW:
        line1 = _clip_line(f"EP#{ep.episode_index:02d} 待确认", 12)
        line2 = "← 废弃 | 保存 →"
        line3 = "左右切或捏合"
        accent = AMBER
    else:
        line1 = "AIRBOT 双臂就绪"
        line2 = _clip_line(f"已存{ep.saved_count}集 {max_temp:.0f}°C", 13)
        line3 = "捏合开始录制"
        accent = BLUE

    hud = layout(
        column(
            text(line1, style="title", color=accent, max_lines=1),
            text(line2, style="heading", color=IVORY, max_lines=1),
            text(line3, style="meta", color=IVORY, max_lines=1),
            gap=10,
            padding=24,
            align="center",
        )
    )
    validate_hud_layout(hud)
    return hud


def build_cockpit_card(telemetry: DualArmTelemetry) -> dict[str, Any]:
    """Build AIRBOT dual-arm Briefing Card with torque chart and 2 detail pages."""
    ep = telemetry.episode
    l_peak = telemetry.left.max_torque_nm
    r_peak = telemetry.right.max_torque_nm
    peak = max(l_peak, r_peak)
    load_ratio = min(1.0, peak / 18.0)

    state_cn = {
        EPISODE_IDLE: "待机",
        EPISODE_RECORDING: "录制中",
        EPISODE_REVIEW: "待确认",
    }.get(ep.state, ep.state)

    if telemetry.has_overload:
        alert = telemetry.primary_alert
        assert alert is not None
        headline = f"{alert.value:.1f} {alert.unit}"
        caption = f"⚠ {alert.arm_label_cn} {alert.short_joint} 过载"
        bar_color = RED
        chart_color = RED
    else:
        headline = f"EP #{ep.episode_index:02d}"
        caption = f"{state_cn} · 已存 {ep.saved_count} 集"
        bar_color = RED if load_ratio > 0.85 else (GREEN if ep.state == EPISODE_RECORDING else BLUE)
        chart_color = MINT

    torque_series = telemetry.torque_history or [peak]
    if len(torque_series) < 2:
        torque_series = [torque_series[0], torque_series[0]]

    temp_series = telemetry.temp_history or [telemetry.left.max_temp_c]
    if len(temp_series) < 2:
        temp_series = [temp_series[0], temp_series[0]]

    page1 = page(
        header("双臂 12-DOF 力矩", icon="sliders_horizontal"),
        field("左臂峰值", f"{l_peak:.1f} Nm ({telemetry.left.peak_torque_joint})"),
        field("右臂峰值", f"{r_peak:.1f} Nm ({telemetry.right.peak_torque_joint})"),
        field(
            "G2 夹爪",
            f"L {int(telemetry.left.gripper_norm * 100)}% / R {int(telemetry.right.gripper_norm * 100)}%",
        ),
        chart([abs(t) for t in telemetry.left.torques_nm], style="bars", color=BLUE),
    )
    page2 = page(
        header("LeRobot 采集与温控", icon="chart_line"),
        field("采集状态", f"{state_cn} ({ep.duration_s:.1f}s)"),
        field("已存 / 废弃", f"{ep.saved_count} / {ep.discarded_count}"),
        field(
            "最高温度",
            f"L {telemetry.left.max_temp_c:.1f}°C / R {telemetry.right.max_temp_c:.1f}°C",
        ),
        chart(temp_series, color=AMBER),
    )

    built = card(
        CARD_ID,
        "AIRBOT 遥操作",
        header("AIRBOT 双臂", icon="sliders_horizontal"),
        stat(headline, caption),
        progress(load_ratio, color=bar_color),
        chart(torque_series, color=chart_color),
        icon="sliders_horizontal",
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


async def push_overload_alert(visor: Any, alert: OverloadAlert) -> None:
    """Trigger multi-modal overload alert: notify.post + voice.speak + band.buzz."""
    arm_cn = alert.arm_label_cn
    short_j = alert.short_joint
    await visor.call(
        "notify.post",
        {
            "id": "airbot-overload",
            "title": "AIRBOT 关节过载",
            "text": f"{arm_cn} {short_j} {alert.value:.1f}{alert.unit} (阈值 {alert.threshold}{alert.unit})",
        },
    )
    await visor.call(
        "voice.speak",
        {"text": f"警告，AIRBOT {arm_cn} {short_j} 力矩过载，请立即降载"},
    )
    await visor.call("band.buzz", {"durationMs": 500, "strength": 255})


async def push_cockpit_snapshot(
    visor: Any,
    telemetry: DualArmTelemetry,
    notify_overload: bool = True,
) -> dict[str, Any]:
    """Push Briefing Card and <=40-char HUD layout to Visor, handling overload alerts."""
    hud = build_cockpit_hud(telemetry)
    briefing = build_cockpit_card(telemetry)

    await visor.call("display.cards.set", briefing)
    await visor.call("display.layout.show", hud)

    if notify_overload and telemetry.has_overload and telemetry.primary_alert is not None:
        await push_overload_alert(visor, telemetry.primary_alert)

    return {
        "hud_chars": count_layout_chars(hud),
        "card_bytes": len(json.dumps(briefing, ensure_ascii=False).encode("utf-8")),
        "episode": telemetry.episode.to_dict(),
        "alerts": [a.to_dict() for a in telemetry.alerts],
    }


async def apply_blind_gesture(
    visor: Any,
    sim: AirbotDualArmSimulator,
    finger: str,
    action: str,
    derived: str | None = None,
) -> str:
    """Apply a band gesture to the episode state machine and vibrate band to confirm."""
    outcome = sim.episode.handle_gesture(finger, action, derived)
    if outcome in ("started", "pending_review", "saved"):
        await visor.call("band.buzz", {"durationMs": 80, "strength": 180})
    elif outcome == "discarded":
        await visor.call("band.buzz", {"durationMs": 220, "strength": 220})
    return outcome


async def run_demo(
    mode: str = "fake",
    port: int = 8099,
    adb_serial: str | None = "3A231FDJG0008A",
    network_url: str | None = None,
    token: str | None = None,
    include_overload: bool = True,
    watch: bool = False,
    rosbridge_url: str | None = None,
) -> dict[str, Any]:
    """Run robotics-cockpit demo against FakeVisor or real Visor and return summary."""
    sim = AirbotDualArmSimulator()
    visor = await connect_visor(
        mode=mode,
        port=port,
        adb_serial=adb_serial,
        network_url=network_url,
        token=token,
    )
    async with visor:
        # 1. Idle state
        snap = sim.step(0.1)
        await push_cockpit_snapshot(visor, snap, notify_overload=False)

        # 2. Blind gesture: pinch -> start LeRobot episode
        await apply_blind_gesture(visor, sim, "index", "tap")
        for _ in range(3):
            snap = sim.step(0.4)
        await push_cockpit_snapshot(visor, snap, notify_overload=False)

        # 3. Blind gesture: pinch -> stop -> swipe right -> save
        await apply_blind_gesture(visor, sim, "index", "tap")
        await apply_blind_gesture(visor, sim, "thumb", "right")
        snap = sim.step(0.2)
        await push_cockpit_snapshot(visor, snap, notify_overload=False)

        # 4. Start a second episode actively recording
        await apply_blind_gesture(visor, sim, "index", "tap")
        snap = sim.step(0.3)

        if include_overload:
            sim.inject_overload(arm="left", joint_index=2, torque_nm=22.4)
            snap = sim.step(0.2)
            result = await push_cockpit_snapshot(visor, snap, notify_overload=True)
            # Clear overload only if not explicitly requested to stay on alert screen
            # Keep overload state visible when include_overload=True unless watch continues
        else:
            result = await push_cockpit_snapshot(visor, snap, notify_overload=False)

        if watch:
            await _watch_loop(visor, sim, rosbridge_url=rosbridge_url)

        return result


async def trigger_overload_demo(
    port: int = 8099,
    arm: str = "left",
    joint_index: int = 2,
    torque_nm: float = 22.4,
) -> dict[str, Any]:
    """Helper for Mission Control / API callers to inject and push an overload alert."""
    sim = AirbotDualArmSimulator()
    sim.episode.start()
    sim.inject_overload(arm=arm, joint_index=joint_index, torque_nm=torque_nm)
    snap = sim.step(0.2)
    visor = await connect_visor(mode="fake", port=port)
    async with visor:
        return await push_cockpit_snapshot(visor, snap, notify_overload=True)


async def _watch_loop(
    visor: Any,
    sim: AirbotDualArmSimulator,
    rosbridge_url: str | None = None,
) -> None:
    """Live telemetry + Neural Band gesture loop."""
    stop_event = asyncio.Event()

    async def gesture_listener() -> None:
        try:
            async for event in visor.subscribe("band.gestures"):
                outcome = await apply_blind_gesture(
                    visor,
                    sim,
                    event.get("finger", ""),
                    event.get("action", ""),
                    event.get("derived"),
                )
                if outcome != "ignored":
                    snap = sim.step(0.1)
                    await push_cockpit_snapshot(visor, snap, notify_overload=snap.has_overload)
        except (visor_kit.VisorError, OSError, asyncio.CancelledError):
            stop_event.set()

    async def telemetry_loop() -> None:
        if rosbridge_url:
            adapter = RosbridgeTelemetryAdapter(rosbridge_url, fallback_sim=sim)
            async for snap in adapter.stream():
                await push_cockpit_snapshot(visor, snap, notify_overload=snap.has_overload)
                if stop_event.is_set():
                    break
        else:
            while not stop_event.is_set():
                snap = sim.step(0.5)
                await push_cockpit_snapshot(visor, snap, notify_overload=snap.has_overload)
                await asyncio.sleep(1.0)

    tasks: list[asyncio.Task[Any]] = [
        asyncio.create_task(gesture_listener()),
        asyncio.create_task(telemetry_loop()),
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for t in tasks:
            t.cancel()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIRBOT Dual-Arm & LeRobot Glasses Cockpit")
    parser.add_argument("--demo", action="store_true", help="Push simulated dual-arm cockpit & alert")
    parser.add_argument("--port", type=int, default=8099, help="FakeVisor port (default: 8099)")
    parser.add_argument("--adb", nargs="?", const="3A231FDJG0008A", default=None, help="Connect via ADB")
    parser.add_argument("--network", default=None, help="Visor Network Door WebSocket URL")
    parser.add_argument("--token", default=None, help="Visor Network Door token")
    parser.add_argument("--rosbridge", default=None, help="Optional rosbridge WebSocket URL")
    parser.add_argument(
        "--no-overload",
        action="store_true",
        help="Run --demo without injecting joint overload alert",
    )
    parser.add_argument("--watch", action="store_true", help="Keep streaming telemetry & band gestures")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.adb is not None:
        mode = "adb"
    elif args.network is not None:
        mode = "network"
    else:
        mode = "fake"

    watch = args.watch or (not args.demo and args.rosbridge is not None)
    summary = asyncio.run(
        run_demo(
            mode=mode,
            port=args.port,
            adb_serial=args.adb or "3A231FDJG0008A",
            network_url=args.network,
            token=args.token,
            include_overload=not args.no_overload,
            watch=watch,
            rosbridge_url=args.rosbridge,
        )
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
