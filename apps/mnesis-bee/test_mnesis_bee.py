"""Tests for Mnesis Bee (4-pillar bilingual extractor, .ics export, Daily Digest, Mute Zone, Visor streams)."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent


def _load_local(mod_name: str, file_name: str):
    if str(_APP_DIR) not in sys.path:
        sys.path.insert(0, str(_APP_DIR))
    spec = importlib.util.spec_from_file_location(mod_name, _APP_DIR / file_name)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_bee_app = _load_local("mnesis_bee_app", "app.py")
_bee_ext = _load_local("mnesis_bee_extractor", "extractor.py")

HUD_MAX_CHARS = _bee_app.HUD_MAX_CHARS
MnesisBeeRuntime = _bee_app.MnesisBeeRuntime
MuteZoneController = _bee_app.MuteZoneController
count_layout_chars = _bee_app.count_layout_chars
run_demo = _bee_app.run_demo

StreamingMemoryExtractor = _bee_ext.StreamingMemoryExtractor
export_ics = _bee_ext.export_ics
generate_daily_digest = _bee_ext.generate_daily_digest
generate_ics = _bee_ext.generate_ics


class FakeStream:
    def __init__(self, items: list[dict]) -> None:
        self._items = list(items)
        self._idx = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._idx >= len(self._items):
            await asyncio.sleep(0.05)
            raise StopAsyncIteration
        val = self._items[self._idx]
        self._idx += 1
        return val

    async def aclose(self) -> None:
        return None


class FakeBeeVisor:
    def __init__(self, streams: dict[str, list[dict]] | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._streams = streams or {}
        self._supported = {
            "band.buzz",
            "display.layout.show",
            "display.cards.set",
            "voice.transcripts",
            "assistant.turns",
            "band.gestures",
            "display.cards.clicks",
        }

    def supports(self, name: str) -> bool:
        return name in self._supported

    async def call(self, method: str, params=None):
        self.calls.append((method, params or {}))
        return {}

    async def subscribe(self, topic: str, params=None):
        stream = FakeStream(self._streams.get(topic, []))
        async for item in stream:
            yield item

    async def close(self) -> None:
        return None


def test_bilingual_four_pillar_extraction_and_zero_disk_policy(tmp_path: Path) -> None:
    extractor = StreamingMemoryExtractor(provider="offline")
    assert extractor.ephemeral_audio_policy == "zero_disk"

    ref_time = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)
    transcript = (
        "我: 明天下午3点在3号会议室和林工对齐架构，我今天把接口文档发给你。\n"
        "Alex: Check out the book 《The Design of Everyday Things》 and Behringer FLOW 8.\n"
        "Sarah: I'll send the CAD files by Friday. Alex 只喝燕麦拿铁，Sarah prefers async Slack updates."
    )
    pack = extractor.ingest_transcript(transcript, timestamp=ref_time)

    assert len(pack.todos) >= 2
    assert any("接口文档" in t.title for t in pack.todos)
    assert any("CAD files" in t.title for t in pack.todos)

    assert len(pack.events) >= 1
    ev = pack.events[0]
    assert "3号会议室" in ev.location
    assert ev.start_dt.date().isoformat() == "2026-12-03"

    assert any(r.name == "The Design of Everyday Things" and r.kind == "book" for r in pack.recommendations)
    assert any("FLOW 8" in r.name and r.kind == "hardware" for r in pack.recommendations)

    assert any(c.person == "Alex" and "燕麦拿铁" in c.preference for c in pack.contacts)
    assert any(c.person == "Sarah" and "async Slack" in c.preference for c in pack.contacts)

    # Standard .ics validation
    ics_text = generate_ics(pack.events)
    assert "BEGIN:VCALENDAR" in ics_text
    assert "BEGIN:VEVENT" in ics_text
    assert "DTSTART:" in ics_text
    assert "SUMMARY:" in ics_text
    ics_file = export_ics(pack.events, tmp_path / "calendar.ics")
    assert ics_file.is_file()

    # Daily digest Markdown validation
    digest = generate_daily_digest(pack, date_str="2026-12-02")
    assert "# Mnesis Bee Daily Memory Digest — 2026-12-02" in digest
    assert "zero_disk" in digest
    assert "To-Do" in digest
    assert "CRM" in digest

    # Ephemeral buffer purge leaves zero transient turns
    assert len(extractor.buffered_turns) == 3
    extractor.purge_transcript_buffer()
    assert len(extractor.buffered_turns) == 0


def test_mute_zone_blocks_capture_and_pinch_archives_with_buzz() -> None:
    async def _run() -> None:
        visor = FakeBeeVisor()
        runtime = MnesisBeeRuntime(
            extractor=StreamingMemoryExtractor(provider="offline"),
            mute_ctrl=MuteZoneController(muted=True),
        )

        # While muted, nothing is extracted
        delta_muted = await runtime.process_text(
            "我明天把合同发给张总，张总不喜欢香菜。",
            visor=visor,
        )
        assert delta_muted.total_count() == 0
        assert runtime.extractor.pack.total_count() == 0
        assert any(m == "display.layout.show" for m, _ in visor.calls)
        assert not any(m == "band.buzz" for m, _ in visor.calls)

        # Unmute via middle hold gesture, then ingest
        visor.calls.clear()
        action = await runtime.handle_gesture({"finger": "middle", "action": "hold"}, visor=visor)
        assert action == "toggled_mute"
        assert runtime.mute_ctrl.muted is False

        delta_live = await runtime.process_text(
            "明天下午2点在Zoom和李工开会，我今晚整理纪要发大家。",
            visor=visor,
        )
        assert delta_live.total_count() >= 2
        assert any(m == "band.buzz" for m, _ in visor.calls)
        layouts = [p for m, p in visor.calls if m == "display.layout.show"]
        assert layouts and all(count_layout_chars(ly) <= HUD_MAX_CHARS for ly in layouts)

        # Pinch gesture confirms and archives pending memories
        visor.calls.clear()
        res = await runtime.handle_gesture({"finger": "index", "derived": "tap"}, visor=visor)
        assert res == "archived"
        assert runtime.extractor.pack.pending_count() == 0
        archived_layout = next(p for m, p in visor.calls if m == "display.layout.show")
        assert count_layout_chars(archived_layout) <= HUD_MAX_CHARS

    asyncio.run(_run())


def test_live_streams_ingest_and_pinch_confirm() -> None:
    async def _run() -> None:
        visor = FakeBeeVisor(
            streams={
                "voice.transcripts": [
                    {"text": "partial ignored", "partial": True},
                    {"text": "记得买一本《芯片战争》，我明天把报价单发过去。", "partial": False},
                ],
                "assistant.turns": [
                    {
                        "question": "周四上午10点半在B座开会，帮我记一下",
                        "answer": "好的，已记录。另外王芳常用飞书沟通。",
                    }
                ],
                "band.gestures": [],
                "display.cards.clicks": [{"card": "mnesis-bee", "id": "bee_confirm"}],
            }
        )
        runtime = MnesisBeeRuntime(extractor=StreamingMemoryExtractor(provider="offline"))
        await runtime.listen_live(visor, duration_seconds=0.12)
        pack = runtime.extractor.pack
        assert pack.total_count() >= 3
        assert pack.pending_count() == 0  # confirmed via card click bee_confirm

    asyncio.run(_run())


def test_demo_dry_run_with_custom_transcript_and_exports(tmp_path: Path) -> None:
    summary = asyncio.run(
        run_demo(
            dry_run=True,
            transcripts=["明天上午11点在2号会议室和Bob sync，我今晚发周报，Bob only drinks oat latte."],
            out_dir=tmp_path,
            pause_seconds=0,
        )
    )
    assert summary["memory"]["total_count"] >= 3
    assert summary["archived_by_pinch"] >= 3
    assert "BEGIN:VEVENT" in summary["ics"]
    assert Path(summary["exported_files"]["ics"]).is_file()
    assert Path(summary["exported_files"]["digest"]).is_file()
