"""Mnesis Bee runtime: ephemeral stream listener, Mute Zone, band.buzz, <=40-char HUD & Briefing card."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

from visor_kit import VisorError, connect_adb, connect_fake, connect_network
from visor_kit import layout as vk_layout

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from extractor import (
    BeeMemoryPack,
    StreamingMemoryExtractor,
    export_ics,
    generate_daily_digest,
    generate_ics,
)

HUD_MAX_CHARS = 40
COLOR_BG = "#000000"
COLOR_IVORY = "#F4F1EA"
COLOR_TERRACOTTA = "#D95D39"
COLOR_GREEN = "#00E676"
COLOR_AMBER = "#FFB020"


def count_layout_chars(node: dict[str, Any]) -> int:
    """Recursively count total characters across all `text` nodes in a layout."""
    if not isinstance(node, dict):
        return 0
    total = 0
    if "root" in node and isinstance(node["root"], dict):
        total += count_layout_chars(node["root"])
    if node.get("type") == "text":
        total += len(str(node.get("text", "")))
    for child in node.get("children", []) or []:
        if isinstance(child, dict):
            total += count_layout_chars(child)
    return total


def _trim(text: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if limit <= 0:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1] + "…" if limit > 1 else cleaned[:1]


def format_bee_lines(line1: str, line2: str, line3: str, max_chars: int = HUD_MAX_CHARS) -> tuple[str, str, str]:
    """Clamp 3 HUD lines strictly to <= max_chars total."""
    l1 = re.sub(r"\s+", " ", line1).strip() or "🐝 Bee"
    l2 = re.sub(r"\s+", " ", line2).strip() or "记忆就绪"
    l3 = re.sub(r"\s+", " ", line3).strip() or "捏合确认"
    if len(l1) + len(l2) + len(l3) <= max_chars:
        return (l1, l2, l3)
    b1 = min(len(l1), max(8, int(max_chars * 0.32)))
    b2 = min(len(l2), max(10, int(max_chars * 0.43)))
    out1 = _trim(l1, b1)
    out2 = _trim(l2, min(b2, max_chars - len(out1)))
    out3 = _trim(l3, max(0, max_chars - len(out1) - len(out2)))
    return (out1, out2, out3)


def build_bee_hud(
    lines: tuple[str, str, str],
    accent: str = COLOR_AMBER,
) -> dict[str, Any]:
    """Build minimalist <=40-char Phidias HUD layout for Mnesis Bee."""
    l1, l2, l3 = format_bee_lines(*lines, max_chars=HUD_MAX_CHARS)
    built = vk_layout.layout(
        vk_layout.text(l1, style="heading", color=accent, max_lines=1),
        vk_layout.text(l2, style="title", color=COLOR_IVORY, max_lines=1),
        vk_layout.text(l3, style="meta", color=COLOR_GREEN, max_lines=1),
        gap=12,
        padding=32,
        background=COLOR_BG,
    )
    assert count_layout_chars(built) <= HUD_MAX_CHARS, "Bee HUD exceeded 40-char red line"
    return built


def _summarize_top_memory(pack: BeeMemoryPack) -> str:
    if pack.events:
        ev = pack.events[-1]
        return f"日程: {ev.title}"
    if pack.todos:
        return f"待办: {pack.todos[-1].title}"
    if pack.recommendations:
        return f"雷达: {pack.recommendations[-1].name}"
    if pack.contacts:
        c = pack.contacts[-1]
        return f"CRM: {c.person}·{c.preference}"
    return "等待高价值对话"


def build_bee_card(pack: BeeMemoryPack, muted: bool = False) -> dict[str, Any]:
    """Build Mnesis Bee Briefing Card with pinch-to-confirm / mute controls."""
    status_label = "隐私静音" if muted else f"待确认 {pack.pending_count()} 条"
    summary_text = "静音区已开启，暂停抓取" if muted else _trim(_summarize_top_memory(pack), 24)

    todo_lines = [vk_layout.field("待办", _trim(t.title, 22)) for t in pack.todos[-2:]] or [
        vk_layout.text("暂无待办", style="meta")
    ]
    event_lines = [
        vk_layout.field(ev.start_dt.strftime("%m-%d %H:%M"), _trim(ev.title, 18))
        for ev in pack.events[-2:]
    ] or [vk_layout.text("暂无日程", style="meta")]
    radar_lines = [
        vk_layout.field(r.kind.upper(), _trim(r.name, 18)) for r in pack.recommendations[-2:]
    ] + [
        vk_layout.field(c.person, _trim(c.preference, 18)) for c in pack.contacts[-2:]
    ]
    if not radar_lines:
        radar_lines = [vk_layout.text("暂无雷达与CRM", style="meta")]

    return vk_layout.card(
        "mnesis-bee",
        "Mnesis Bee",
        vk_layout.header("Mnesis Bee", icon="light_bulb"),
        vk_layout.stat(f"{pack.total_count()} 条记忆", status_label),
        vk_layout.text(summary_text, style="body", max_lines=1),
        vk_layout.buttons(
            vk_layout.button("bee_confirm", "确认归档", primary=True, toast="已归档"),
            vk_layout.button("bee_mute", "隐私静音", toast="静音已切换"),
        ),
        icon="light_bulb",
        pages=[
            vk_layout.page(vk_layout.header("待办与日程", icon="calendar"), *todo_lines, *event_lines),
            vk_layout.page(vk_layout.header("雷达与CRM", icon="star"), *radar_lines),
        ],
    )


class MuteZoneController:
    """Privacy Mute Zone toggle: drops incoming transcripts immediately when muted."""

    def __init__(self, muted: bool = False) -> None:
        self.muted = muted

    def set_muted(self, muted: bool) -> bool:
        self.muted = bool(muted)
        return self.muted

    def toggle(self) -> bool:
        self.muted = not self.muted
        return self.muted


async def safe_buzz(visor: Any, duration_ms: int = 120, strength: int = 180) -> bool:
    """Trigger gentle Neural Band haptic buzz if connected and paired."""
    if visor is None:
        return False
    if hasattr(visor, "supports") and not visor.supports("band.buzz"):
        return False
    try:
        await visor.call("band.buzz", {"durationMs": duration_ms, "strength": strength})
        return True
    except VisorError:
        return False


class MnesisBeeRuntime:
    """Connects streaming extractor with Visor transcripts, Neural Band haptics, and Display HUD."""

    def __init__(
        self,
        extractor: StreamingMemoryExtractor | None = None,
        mute_ctrl: MuteZoneController | None = None,
    ) -> None:
        self.extractor = extractor or StreamingMemoryExtractor()
        self.mute_ctrl = mute_ctrl or MuteZoneController()

    async def process_text(
        self,
        text: str,
        speaker: str = "对话",
        source: str = "voice.transcripts",
        visor: Any = None,
    ) -> BeeMemoryPack:
        """Ingest text if not in Mute Zone; buzz + push HUD/Briefing card on new memories."""
        if self.mute_ctrl.muted:
            if visor is not None:
                hud = build_bee_hud(("🔇 隐私静音区", "已暂停记忆抓取", "中指长按恢复"), accent=COLOR_TERRACOTTA)
                await visor.call("display.layout.show", hud)
                await visor.call("display.cards.set", build_bee_card(self.extractor.pack, muted=True))
            return BeeMemoryPack(provider=self.extractor.active_provider())

        delta = self.extractor.ingest_transcript(text, speaker=speaker, source=source)
        if delta.total_count() > 0:
            await safe_buzz(visor, duration_ms=120, strength=180)
            if visor is not None:
                hud = build_bee_hud(
                    (
                        f"🐝 捕获 {delta.total_count()} 条记忆",
                        _summarize_top_memory(delta),
                        "捏合确认归档",
                    ),
                    accent=COLOR_AMBER,
                )
                await visor.call("display.layout.show", hud)
                await visor.call("display.cards.set", build_bee_card(self.extractor.pack, muted=False))
        return delta

    async def confirm_archive(self, visor: Any = None) -> int:
        """Archive all pending extracted memories (triggered by pinch gesture or card click)."""
        archived = self.extractor.pack.archive_pending()
        await safe_buzz(visor, duration_ms=60, strength=150)
        if visor is not None:
            hud = build_bee_hud(
                (f"✓ 已归档 {archived} 条", "零音频留存生效", "已同步 Daily Digest"),
                accent=COLOR_GREEN,
            )
            await visor.call("display.layout.show", hud)
            await visor.call("display.cards.set", build_bee_card(self.extractor.pack, muted=self.mute_ctrl.muted))
        return archived

    async def toggle_mute(self, visor: Any = None) -> bool:
        """Toggle privacy Mute Zone and update glasses HUD + card."""
        now_muted = self.mute_ctrl.toggle()
        await safe_buzz(visor, duration_ms=80, strength=140)
        if visor is not None:
            if now_muted:
                hud = build_bee_hud(("🔇 隐私静音区", "停止识别与缓存", "中指长按恢复"), accent=COLOR_TERRACOTTA)
            else:
                hud = build_bee_hud(("🐝 记忆监听恢复", "零音频实时提取中", "中指长按静音"), accent=COLOR_GREEN)
            await visor.call("display.layout.show", hud)
            await visor.call("display.cards.set", build_bee_card(self.extractor.pack, muted=now_muted))
        return now_muted

    async def handle_gesture(self, gesture: dict[str, Any], visor: Any = None) -> str:
        """Respond to Neural Band gestures: index tap/click -> archive; middle hold -> toggle mute."""
        finger = str(gesture.get("finger", "")).lower()
        action = str(gesture.get("derived") or gesture.get("action") or "").lower()
        if finger == "index" and action in ("tap", "click", "double_tap"):
            await self.confirm_archive(visor=visor)
            return "archived"
        if finger == "middle" and action in ("hold", "double_tap"):
            await self.toggle_mute(visor=visor)
            return "toggled_mute"
        return "ignored"

    async def handle_card_click(self, click: dict[str, Any], visor: Any = None) -> str:
        """Respond to Briefing card or layout button clicks."""
        btn_id = str(click.get("id", ""))
        if btn_id == "bee_confirm":
            await self.confirm_archive(visor=visor)
            return "archived"
        if btn_id == "bee_mute":
            await self.toggle_mute(visor=visor)
            return "toggled_mute"
        return "ignored"

    async def listen_live(self, visor: Any, duration_seconds: float | None = None) -> None:
        """Subscribe concurrently to voice.transcripts, assistant.turns, band.gestures, and card clicks."""

        async def _watch_transcripts() -> None:
            if not visor.supports("voice.transcripts"):
                return
            async for item in visor.subscribe("voice.transcripts", {"partials": False}):
                if item.get("partial"):
                    continue
                text = str(item.get("text") or "").strip()
                if text:
                    await self.process_text(text, speaker="佩戴者", source="voice.transcripts", visor=visor)

        async def _watch_assistant() -> None:
            if not visor.supports("assistant.turns"):
                return
            async for turn in visor.subscribe("assistant.turns"):
                q = str(turn.get("question") or "").strip()
                a = str(turn.get("answer") or "").strip()
                combined = "\n".join(x for x in (q, a) if x)
                if combined:
                    await self.process_text(combined, speaker="助手对话", source="assistant.turns", visor=visor)

        async def _watch_gestures() -> None:
            if not visor.supports("band.gestures"):
                return
            async for g in visor.subscribe("band.gestures"):
                await self.handle_gesture(g, visor=visor)

        async def _watch_clicks() -> None:
            if not visor.supports("display.cards.clicks"):
                return
            async for clk in visor.subscribe("display.cards.clicks"):
                await self.handle_card_click(clk, visor=visor)

        tasks = [
            asyncio.create_task(_watch_transcripts()),
            asyncio.create_task(_watch_assistant()),
            asyncio.create_task(_watch_gestures()),
            asyncio.create_task(_watch_clicks()),
        ]
        try:
            if duration_seconds is not None:
                await asyncio.sleep(duration_seconds)
            else:
                await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def connect_visor(
    port: int = 8099,
    transport: str = "fake",
    url: str | None = None,
    token: str | None = None,
    serial: str | None = None,
) -> Any:
    if transport == "adb":
        return await connect_adb(serial=serial)
    if transport == "network":
        if not url or not token:
            raise ValueError("network transport requires --url and --token")
        return await connect_network(url, token)
    return await connect_fake(port=port)


_DEFAULT_DEMO_TRANSCRIPTS = [
    "我: 明天下午3点在3号会议室和林工对齐架构，我待会把接口文档发给大家。",
    "Alex: Remember to check out the paper 《SpatialForge》, and let's grab coffee—Alex 只喝燕麦拿铁，不加糖。",
    "Sarah: Also I'll send the Behringer FLOW 8 routing presets by Friday; Sarah prefers async Slack updates.",
]


async def run_demo(
    port: int = 8099,
    transport: str = "fake",
    transcripts: list[str] | None = None,
    mute: bool = False,
    dry_run: bool = False,
    out_dir: str | Path | None = None,
    pause_seconds: float = 0.5,
) -> dict[str, Any]:
    """Run Mnesis Bee extraction demo, push HUD & Briefing cards, pinch-confirm, and export .ics/.md."""
    runtime = MnesisBeeRuntime(mute_ctrl=MuteZoneController(muted=mute))
    visor = None if dry_run else await connect_visor(port=port, transport=transport)
    feed = transcripts if transcripts else _DEFAULT_DEMO_TRANSCRIPTS

    try:
        for line in feed:
            await runtime.process_text(line, source="demo", visor=visor)
            if not dry_run and pause_seconds > 0:
                await asyncio.sleep(pause_seconds)

        archived_count = 0
        if not mute and runtime.extractor.pack.pending_count() > 0:
            before_pending = runtime.extractor.pack.pending_count()
            await runtime.handle_gesture(
                {"finger": "index", "action": "tap", "derived": "tap"},
                visor=visor,
            )
            archived_count = before_pending - runtime.extractor.pack.pending_count()
    finally:
        if visor is not None:
            await visor.close()

    ics_text = generate_ics(runtime.extractor.pack.events)
    digest_md = generate_daily_digest(runtime.extractor.pack)

    exported_files: dict[str, str] = {}
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        ics_path = export_ics(runtime.extractor.pack.events, out_path / "mnesis_bee_events.ics")
        md_path = out_path / "daily_digest.md"
        md_path.write_text(digest_md, encoding="utf-8")
        exported_files = {"ics": str(ics_path), "digest": str(md_path)}

    return {
        "muted": runtime.mute_ctrl.muted,
        "archived_by_pinch": archived_count,
        "memory": runtime.extractor.pack.to_dict(),
        "ics": ics_text,
        "daily_digest": digest_md,
        "exported_files": exported_files,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mnesis Bee Ephemeral Memory Assistant")
    parser.add_argument("--demo", action="store_true", help="Run bilingual demo pipeline")
    parser.add_argument("--live", action="store_true", help="Listen to voice.transcripts & assistant.turns")
    parser.add_argument("--port", type=int, default=8099, help="FakeVisor port (default: 8099)")
    parser.add_argument("--transport", choices=["fake", "adb", "network"], default="fake")
    parser.add_argument("--url", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--serial", default=None)
    parser.add_argument(
        "--transcript",
        action="append",
        default=[],
        help="Inject one or more conversation transcript lines",
    )
    parser.add_argument("--mute", action="store_true", help="Enable Privacy Mute Zone")
    parser.add_argument("--out-dir", default="/tmp/mnesis_bee_output", help="Directory for .ics and digest.md")
    parser.add_argument("--dry-run", action="store_true", help="Run without connecting to Visor")
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> None:
    if args.live:
        visor = await connect_visor(
            port=args.port,
            transport=args.transport,
            url=args.url,
            token=args.token,
            serial=args.serial,
        )
        runtime = MnesisBeeRuntime(mute_ctrl=MuteZoneController(muted=args.mute))
        try:
            await runtime.listen_live(visor)
        finally:
            await visor.close()
        return

    summary = await run_demo(
        port=args.port,
        transport=args.transport,
        transcripts=args.transcript or None,
        mute=args.mute,
        dry_run=args.dry_run,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary["memory"], ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
