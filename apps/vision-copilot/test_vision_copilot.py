"""Tests for Vision Copilot (SQLite FTS5 memory store, <=40-char HUD, VLM adapter, Visor RPCs)."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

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


_vc_app = _load_local("vision_copilot_app", "app.py")
_vc_store = _load_local("vision_copilot_memory_store", "memory_store.py")

HUD_MAX_CHARS = _vc_app.HUD_MAX_CHARS
VisionAnalyzer = _vc_app.VisionAnalyzer
VisionCopilotService = _vc_app.VisionCopilotService
build_vision_layout = _vc_app.build_vision_layout
count_layout_chars = _vc_app.count_layout_chars
format_three_line_hud = _vc_app.format_three_line_hud
run_demo = _vc_app.run_demo
SpatialMemoryStore = _vc_store.SpatialMemoryStore


class FakeRpcVisor:
    """Minimal async Visor stub recording RPC calls."""

    def __init__(self, supported: set[str] | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._supported = supported or {
            "display.layout.show",
            "display.cards.set",
            "voice.speak",
            "camera.photo",
        }

    def supports(self, name: str) -> bool:
        return name in self._supported

    async def call(self, method: str, params=None):
        self.calls.append((method, params or {}))
        if method == "camera.photo":
            return {"id": "cap-001", "type": "photo"}
        return {}

    async def close(self) -> None:
        return None


def test_fts5_store_remember_and_natural_language_search(tmp_path: Path) -> None:
    db_file = tmp_path / "spatial.db"
    with SpatialMemoryStore(db_path=db_file) as store:
        store.remember("车钥匙", "玄关木托盘右侧", tags=["钥匙", "出门"], scene_context="玄关", epoch_ms=1000)
        store.remember(
            "示波器探头",
            "实验台蓝色收纳盒内",
            tags=["硬件", "示波器", "探头"],
            scene_context="实验室",
            epoch_ms=2000,
        )
        store.remember("Keychron Keyboard", "Desk mat center", tags=["keyboard", "hardware"], epoch_ms=3000)

        assert store.count() == 3

        key_hits = store.search("请问我的车钥匙在哪？")
        assert key_hits
        assert key_hits[0].object_name == "车钥匙"
        assert "玄关" in key_hits[0].location_clue

        probe_hits = store.search("示波器探头在哪")
        assert probe_hits
        assert probe_hits[0].object_name == "示波器探头"
        assert "蓝色收纳盒" in probe_hits[0].location_clue

        en_hits = store.search("where is my keyboard")
        assert en_hits
        assert en_hits[0].object_name == "Keychron Keyboard"

        latest = store.latest()
        assert latest is not None
        assert latest.object_name == "Keychron Keyboard"

        assert store.delete(key_hits[0].id) is True
        assert store.count() == 2


def test_hud_40_char_red_line_enforced_for_long_inputs() -> None:
    lines = format_three_line_hud(
        "◉ 非常长的精密高速差分示波器高压探头组件",
        "二楼东侧电子实验室三号工作台蓝色防静电收纳盒第二格",
        "已记忆 · 刚刚通过视觉模型确认完成归档",
    )
    assert len(lines) == 3
    assert sum(len(line) for line in lines) <= HUD_MAX_CHARS

    layout_dict = build_vision_layout(lines)
    assert count_layout_chars(layout_dict) <= HUD_MAX_CHARS
    assert layout_dict["root"]["background"] == "#000000"


def test_analyzer_priority_and_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    analyzer = VisionAnalyzer(ollama_host="http://127.0.0.1:59999")
    assert analyzer.active_provider() == "offline"

    res = analyzer.analyze_frame(b"fake-bytes", scene_hint="示波器探头 @ 二号台")
    assert res.provider == "offline"
    assert res.object_name == "示波器探头"
    assert "二号台" in res.location_clue
    assert sum(len(x) for x in res.summary_lines) <= HUD_MAX_CHARS

    # When OPENAI_API_KEY is present, provider priority selects openai; invalid key falls back cleanly
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-invalid")
    assert analyzer.active_provider() == "openai"
    monkeypatch.setattr(analyzer, "_call_openai", lambda *_: None)
    fallback_res = analyzer.analyze_frame(scene_hint="车钥匙")
    assert fallback_res.object_name == "车钥匙"
    assert fallback_res.provider == "offline"


def test_service_analyze_push_and_recall_with_mock_visor() -> None:
    async def _run() -> None:
        visor = FakeRpcVisor()
        with SpatialMemoryStore(":memory:") as store:
            svc = VisionCopilotService(store=store)
            _res, rec = await svc.analyze_and_remember(
                image_bytes=b"img-bytes",
                scene_hint="车钥匙 @ 玄关木托盘右侧",
                visor=visor,
                speak=True,
            )
            assert rec.object_name == "车钥匙"
            methods = [m for m, _ in visor.calls]
            assert "display.layout.show" in methods
            assert "display.cards.set" in methods
            assert "voice.speak" in methods

            layout_payload = next(p for m, p in visor.calls if m == "display.layout.show")
            assert count_layout_chars(layout_payload) <= HUD_MAX_CHARS

            visor.calls.clear()
            matches, recall_layout, recall_card = await svc.recall_and_push(
                "钥匙在哪", visor=visor, speak=True
            )
            assert matches and matches[0].object_name == "车钥匙"
            assert count_layout_chars(recall_layout) <= HUD_MAX_CHARS
            assert recall_card["id"] == "vision-recall"
            assert [m for m, _ in visor.calls] == [
                "display.layout.show",
                "display.cards.set",
                "voice.speak",
            ]

            # Not-found query also respects <=40 char rule
            visor.calls.clear()
            miss, miss_layout, _ = await svc.recall_and_push("航天飞机在哪", visor=visor, speak=False)
            assert miss == []
            assert count_layout_chars(miss_layout) <= HUD_MAX_CHARS

    asyncio.run(_run())


def test_demo_dry_run_end_to_end() -> None:
    summary = asyncio.run(run_demo(dry_run=True, pause_seconds=0))
    assert len(summary["remembered"]) == 3
    assert len(summary["recalls"]) == 2
    for item in summary["remembered"]:
        assert item["hud_chars"] <= HUD_MAX_CHARS
    for rec in summary["recalls"]:
        assert rec["matched"] is not None
        assert rec["hud_chars"] <= HUD_MAX_CHARS
