"""Vision Copilot: Egocentric object recognition & spatial FTS5 memory HUD for Meta Ray-Ban Display."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from visor_kit import VisorError, connect_adb, connect_fake, connect_network
from visor_kit import layout as vk_layout

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from memory_store import MemoryRecord, SpatialMemoryStore

HUD_MAX_CHARS = 40

# Phidias additive display palette (pure black = transparent on waveguide)
COLOR_BG = "#000000"
COLOR_IVORY = "#F4F1EA"
COLOR_TERRACOTTA = "#D95D39"
COLOR_GREEN = "#00E676"
COLOR_MUTED = "#9AA0A6"


@dataclass(slots=True)
class VisionResult:
    """Structured first-person object/scene analysis result."""

    object_name: str
    location_clue: str
    scene_context: str = ""
    tags: list[str] = field(default_factory=list)
    confidence: float = 0.94
    summary_lines: tuple[str, str, str] = ("", "", "")
    spoken_text: str = ""
    provider: str = "offline"


def count_layout_chars(node: dict[str, Any]) -> int:
    """Recursively count total characters across all `text` nodes in a visor_kit layout."""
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


def _truncate_text(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return text[:1]
    return text[: limit - 1] + "…"


def format_three_line_hud(
    line1: str,
    line2: str,
    line3: str,
    max_total_chars: int = HUD_MAX_CHARS,
) -> tuple[str, str, str]:
    """Format exactly 3 high-contrast HUD lines whose combined length is <= max_total_chars (default 40)."""
    l1 = re.sub(r"\s+", " ", line1).strip() or "识物"
    l2 = re.sub(r"\s+", " ", line2).strip() or "位置未知"
    l3 = re.sub(r"\s+", " ", line3).strip() or "已记录"

    if len(l1) + len(l2) + len(l3) <= max_total_chars:
        return (l1, l2, l3)

    # Budget allocation: prioritize Line 1 (object) & Line 2 (location), keep Line 3 concise
    b1 = min(len(l1), max(8, int(max_total_chars * 0.35)))
    b2 = min(len(l2), max(10, int(max_total_chars * 0.40)))
    b3 = max(4, max_total_chars - b1 - b2)

    if b1 + b2 + b3 > max_total_chars:
        b3 = max(0, max_total_chars - b1 - b2)

    out1 = _truncate_text(l1, b1)
    rem = max_total_chars - len(out1)
    out2 = _truncate_text(l2, min(b2, rem))
    rem = max_total_chars - len(out1) - len(out2)
    out3 = _truncate_text(l3, rem)
    return (out1, out2, out3)


def build_vision_layout(
    lines: tuple[str, str, str],
    accent: str = COLOR_TERRACOTTA,
) -> dict[str, Any]:
    """Build a Phidias-style 3-line <=40-char layout for `display.layout.show`."""
    l1, l2, l3 = format_three_line_hud(*lines, max_total_chars=HUD_MAX_CHARS)
    built = vk_layout.layout(
        vk_layout.text(l1, style="heading", color=accent, max_lines=1),
        vk_layout.text(l2, style="title", color=COLOR_IVORY, max_lines=1),
        vk_layout.text(l3, style="meta", color=COLOR_GREEN, max_lines=1),
        gap=14,
        padding=32,
        background=COLOR_BG,
    )
    assert count_layout_chars(built) <= HUD_MAX_CHARS, "HUD exceeded 40-char red line"
    return built


def build_vision_card(
    object_name: str,
    location_clue: str,
    timestamp_label: str,
    tags: list[str] | None = None,
    scene_context: str = "",
    card_id: str = "vision-copilot",
) -> dict[str, Any]:
    """Build a Briefing Card for `display.cards.set` with detail pages."""
    short_obj = _truncate_text(object_name, 16)
    short_loc = _truncate_text(location_clue, 20)
    tags_text = ", ".join(tags[:4]) if tags else "视觉记忆"
    return vk_layout.card(
        card_id,
        "识物记忆",
        vk_layout.header(short_obj, icon="eye"),
        vk_layout.stat(short_loc, timestamp_label),
        vk_layout.field("标签", _truncate_text(tags_text, 22)),
        icon="eye",
        pages=[
            vk_layout.page(
                vk_layout.header("空间详情", icon="eye"),
                vk_layout.field("物体", object_name),
                vk_layout.field("线索", location_clue),
                vk_layout.field("场景", scene_context or "第一视角"),
                vk_layout.field("时间", timestamp_label),
            ),
        ],
    )


class VisionAnalyzer:
    """Pluggable VLM/LLM adapter: OpenAI -> Anthropic -> Ollama -> Offline analyzer."""

    _OFFLINE_PRESETS: tuple[tuple[tuple[str, ...], tuple[str, str, str, list[str]]], ...] = (
        (
            ("钥匙", "key", "keys", "车钥匙"),
            ("车钥匙", "玄关木托盘右侧", "玄关桌面", ["钥匙", "日常", "出门"]),
        ),
        (
            ("示波器", "探头", "probe", "oscilloscope"),
            ("示波器探头", "实验台蓝色收纳盒内", "电子实验台", ["示波器", "探头", "硬件"]),
        ),
        (
            ("type-c", "usb", "线", "cable", "数据线"),
            ("Type-C 数据线", "显示器底座左侧线槽", "工作桌面", ["线缆", "Type-C", "配件"]),
        ),
        (
            ("眼镜", "glasses", "meta", "ray-ban", "眼镜盒"),
            ("Meta 眼镜盒", "书架第二层黑色支架旁", "书房书架", ["眼镜", "穿戴", "收纳"]),
        ),
        (
            ("万用表", "multimeter", "电表"),
            ("数字万用表", "工具墙左下角挂钩处", "维修区", ["万用表", "工具", "测量"]),
        ),
        (
            ("笔记", "notebook", "本子", "会议"),
            ("Mnesis 笔记本", "书桌台灯正前方", "书房工作台", ["笔记", "文档", "桌面"]),
        ),
    )

    def __init__(
        self,
        provider: str | None = None,
        ollama_host: str | None = None,
        ollama_model: str | None = None,
    ) -> None:
        self.explicit_provider = provider
        self.ollama_host = (ollama_host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = ollama_model or os.environ.get("OLLAMA_MODEL") or "llava"

    def active_provider(self) -> str:
        """Select highest-priority available provider."""
        if self.explicit_provider:
            return self.explicit_provider
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"
        if self._ollama_reachable():
            return "ollama"
        return "offline"

    def _ollama_reachable(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.ollama_host}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=0.5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def analyze_frame(
        self,
        image_bytes: bytes | None = None,
        scene_hint: str = "",
        image_path: str | Path | None = None,
    ) -> VisionResult:
        """Analyze an image frame / scene hint and produce a <=40-char 3-line HUD result."""
        raw_bytes = image_bytes
        if raw_bytes is None and image_path:
            p = Path(image_path)
            if p.is_file():
                raw_bytes = p.read_bytes()
            if not scene_hint:
                scene_hint = p.stem.replace("_", " ").replace("-", " ")

        provider = self.active_provider()
        if provider == "openai":
            res = self._call_openai(raw_bytes, scene_hint)
            if res is not None:
                return res
        elif provider == "anthropic":
            res = self._call_anthropic(raw_bytes, scene_hint)
            if res is not None:
                return res
        elif provider == "ollama":
            res = self._call_ollama(raw_bytes, scene_hint)
            if res is not None:
                return res

        return self._analyze_offline(raw_bytes, scene_hint)

    def _build_prompt(self, scene_hint: str) -> str:
        return (
            "你是佩戴在 Meta Ray-Ban Display 眼镜上的视觉识物助手。"
            "请识别画面中的关键物品及其空间位置线索，输出严格 JSON："
            '{"object_name":"物体名","location_clue":"简洁位置线索","scene_context":"场景",'
            '"tags":["标签1","标签2"]}。要求极简中文，object_name<=10字，location_clue<=14字。'
            f"附加场景线索：{scene_hint or '桌面日常视野'}"
        )

    def _parse_json_response(self, content: str, provider: str, fallback_hint: str) -> VisionResult | None:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        obj = str(data.get("object_name") or "").strip()
        loc = str(data.get("location_clue") or "").strip()
        if not obj or not loc:
            return None
        scene = str(data.get("scene_context") or fallback_hint or "第一视角").strip()
        tags = [str(t).strip() for t in (data.get("tags") or []) if str(t).strip()]
        if not tags:
            tags = [obj]
        lines = format_three_line_hud(f"◉ {obj}", loc, "已记忆 · 刚更新")
        return VisionResult(
            object_name=obj,
            location_clue=loc,
            scene_context=scene,
            tags=tags,
            confidence=0.93,
            summary_lines=lines,
            spoken_text=f"已记住{obj}在{loc}",
            provider=provider,
        )

    def _call_openai(self, image_bytes: bytes | None, scene_hint: str) -> VisionResult | None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return None
        model = os.environ.get("OPENAI_VISION_MODEL", "gpt-4o-mini")
        content: list[dict[str, Any]] = [{"type": "text", "text": self._build_prompt(scene_hint)}]
        if image_bytes:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 180,
            "temperature": 0.1,
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                text = body["choices"][0]["message"]["content"]
                return self._parse_json_response(text, "openai", scene_hint)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError, IndexError):
            return None

    def _call_anthropic(self, image_bytes: bytes | None, scene_hint: str) -> VisionResult | None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return None
        model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
        content: list[dict[str, Any]] = []
        if image_bytes:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                }
            )
        content.append({"type": "text", "text": self._build_prompt(scene_hint)})
        payload = {"model": model, "max_tokens": 200, "messages": [{"role": "user", "content": content}]}
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                text = body["content"][0]["text"]
                return self._parse_json_response(text, "anthropic", scene_hint)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError, IndexError):
            return None

    def _call_ollama(self, image_bytes: bytes | None, scene_hint: str) -> VisionResult | None:
        payload: dict[str, Any] = {
            "model": self.ollama_model,
            "prompt": self._build_prompt(scene_hint),
            "stream": False,
        }
        if image_bytes:
            payload["images"] = [base64.b64encode(image_bytes).decode("ascii")]
        req = urllib.request.Request(
            f"{self.ollama_host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return self._parse_json_response(body.get("response", ""), "ollama", scene_hint)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError):
            return None

    def _analyze_offline(self, image_bytes: bytes | None, scene_hint: str) -> VisionResult:
        hint = scene_hint.strip()
        low = hint.lower()

        for keywords, (obj, loc, ctx, tags) in self._OFFLINE_PRESETS:
            if any(k in low for k in keywords):
                # Prefer explicit location clue from hint if user supplied "在..." or "@..."
                custom_loc = _extract_inline_location(hint)
                final_loc = custom_loc or loc
                lines = format_three_line_hud(f"◉ {obj}", final_loc, "已记忆 · 离线视觉")
                return VisionResult(
                    object_name=obj,
                    location_clue=final_loc,
                    scene_context=ctx,
                    tags=list(tags),
                    confidence=0.94,
                    summary_lines=lines,
                    spoken_text=f"识别到{obj}，位于{final_loc}",
                    provider="offline",
                )

        if hint:
            # Parse generic "物体 @ 位置" or "物体 在 位置"
            m = re.split(r"\s*[@在]\s*", hint, maxsplit=1)
            if len(m) == 2 and m[0].strip() and m[1].strip():
                obj, loc = m[0].strip(), m[1].strip()
            else:
                obj = _truncate_text(hint, 12)
                loc = "当前视野前方桌面"
            lines = format_three_line_hud(f"◉ {obj}", loc, "已记忆 · 离线视觉")
            return VisionResult(
                object_name=obj,
                location_clue=loc,
                scene_context="第一视角抓拍",
                tags=[obj, "空间记忆"],
                confidence=0.89,
                summary_lines=lines,
                spoken_text=f"已记住{obj}，在{loc}",
                provider="offline",
            )

        # Pure image-bytes fallback (e.g. simulated frame without hint)
        byte_tag = f"{len(image_bytes)}B" if image_bytes else "模拟帧"
        obj = "工作台物品"
        loc = "桌面正中偏右区域"
        lines = format_three_line_hud(f"◉ {obj}", loc, f"已记忆 · {byte_tag}")
        return VisionResult(
            object_name=obj,
            location_clue=loc,
            scene_context="第一视角抓拍",
            tags=["桌面", "物品"],
            confidence=0.85,
            summary_lines=lines,
            spoken_text=f"已记录{obj}在{loc}",
            provider="offline",
        )


def _extract_inline_location(hint: str) -> str:
    m = re.search(r"(?:@|在|位于)\s*([^\n,，;；]+)", hint)
    return m.group(1).strip() if m else ""


async def connect_visor(
    port: int = 8099,
    transport: str = "fake",
    url: str | None = None,
    token: str | None = None,
    serial: str | None = None,
) -> Any:
    """Connect to Visor via fake, adb, or network transport."""
    if transport == "adb":
        return await connect_adb(serial=serial)
    if transport == "network":
        if not url or not token:
            raise ValueError("network transport requires --url and --token")
        return await connect_network(url, token)
    return await connect_fake(port=port)


async def push_hud_and_card(
    visor: Any,
    layout_dict: dict[str, Any],
    card_dict: dict[str, Any],
    speak_text: str | None = None,
) -> None:
    """Push layout, briefing card, and optional TTS speech to Visor."""
    if visor is None:
        return
    await visor.call("display.layout.show", layout_dict)
    await visor.call("display.cards.set", card_dict)
    if speak_text and visor.supports("voice.speak"):
        try:
            await visor.call("voice.speak", {"text": speak_text[:500]})
        except VisorError:
            pass


class VisionCopilotService:
    """Coordinates camera/frame ingestion, VLM analysis, FTS5 persistence, and Visor HUD output."""

    def __init__(
        self,
        store: SpatialMemoryStore,
        analyzer: VisionAnalyzer | None = None,
    ) -> None:
        self.store = store
        self.analyzer = analyzer or VisionAnalyzer()

    async def analyze_and_remember(
        self,
        image_bytes: bytes | None = None,
        scene_hint: str = "",
        image_path: str | Path | None = None,
        visor: Any = None,
        speak: bool = False,
    ) -> tuple[VisionResult, MemoryRecord]:
        """Analyze a frame, save to SQLite FTS5 memory, and push 3-line <=40-char HUD."""
        result = self.analyzer.analyze_frame(
            image_bytes=image_bytes,
            scene_hint=scene_hint,
            image_path=image_path,
        )
        record = self.store.remember(
            object_name=result.object_name,
            location_clue=result.location_clue,
            tags=result.tags,
            scene_context=result.scene_context,
            confidence=result.confidence,
        )
        layout_dict = build_vision_layout(result.summary_lines, accent=COLOR_TERRACOTTA)
        card_dict = build_vision_card(
            object_name=record.object_name,
            location_clue=record.location_clue,
            timestamp_label=record.short_time(),
            tags=record.tags,
            scene_context=record.scene_context,
        )
        await push_hud_and_card(
            visor,
            layout_dict,
            card_dict,
            speak_text=result.spoken_text if speak else None,
        )
        return result, record

    async def capture_and_remember(
        self,
        visor: Any,
        scene_hint: str = "",
        speak: bool = False,
    ) -> tuple[VisionResult, MemoryRecord]:
        """Trigger camera.photo on Visor (if supported) then analyze and remember."""
        if visor is not None and visor.supports("camera.photo"):
            try:
                capture = await visor.call("camera.photo", {"import": True})
                if not scene_hint and isinstance(capture, dict):
                    scene_hint = f"相机抓拍 {capture.get('id', '')}".strip()
            except VisorError:
                pass
        return await self.analyze_and_remember(scene_hint=scene_hint, visor=visor, speak=speak)

    async def recall_and_push(
        self,
        query: str,
        visor: Any = None,
        speak: bool = False,
        limit: int = 5,
    ) -> tuple[list[MemoryRecord], dict[str, Any], dict[str, Any]]:
        """Query spatial memory with natural language and display last-seen location on glasses."""
        matches = self.store.search(query, limit=limit)
        if matches:
            top = matches[0]
            lines = format_three_line_hud(
                f"📍 {top.object_name}",
                top.location_clue,
                f"记忆于 {top.short_time()}",
            )
            layout_dict = build_vision_layout(lines, accent=COLOR_GREEN)
            card_dict = build_vision_card(
                object_name=top.object_name,
                location_clue=top.location_clue,
                timestamp_label=f"上次见 {top.short_time()}",
                tags=top.tags,
                scene_context=top.scene_context,
                card_id="vision-recall",
            )
            spoken = f"{top.object_name}上次见于{top.location_clue}"
        else:
            lines = format_three_line_hud(
                "🔍 未找到记录",
                _truncate_text(query, 14),
                "请先拍下该物品",
            )
            layout_dict = build_vision_layout(lines, accent=COLOR_TERRACOTTA)
            card_dict = build_vision_card(
                object_name="未找到记录",
                location_clue=query,
                timestamp_label="无历史记忆",
                tags=["检索"],
                card_id="vision-recall",
            )
            spoken = f"记忆库中没有找到{query}"

        await push_hud_and_card(
            visor,
            layout_dict,
            card_dict,
            speak_text=spoken if speak else None,
        )
        return matches, layout_dict, card_dict


async def run_demo(
    port: int = 8099,
    transport: str = "fake",
    db_path: str | Path = ":memory:",
    speak: bool = False,
    dry_run: bool = False,
    pause_seconds: float = 0.6,
) -> dict[str, Any]:
    """Run Vision Copilot end-to-end demo: simulated frames -> FTS5 store -> recall HUD."""
    demo_frames = [
        b"SIMULATED_JPEG_FRAME_01_KEYS",
        b"SIMULATED_JPEG_FRAME_02_SCOPE",
        b"SIMULATED_JPEG_FRAME_03_CABLE",
    ]
    demo_hints = [
        "车钥匙 @ 玄关木托盘右侧",
        "示波器探头 @ 实验台蓝色收纳盒内",
        "Type-C 数据线 @ 显示器底座左侧线槽",
    ]
    demo_queries = ["示波器探头在哪", "钥匙在哪"]

    visor = None
    if not dry_run:
        visor = await connect_visor(port=port, transport=transport)

    results_summary: list[dict[str, Any]] = []
    recalls_summary: list[dict[str, Any]] = []

    try:
        with SpatialMemoryStore(db_path=db_path) as store:
            service = VisionCopilotService(store=store)
            for frame, hint in zip(demo_frames, demo_hints):
                res, rec = await service.analyze_and_remember(
                    image_bytes=frame,
                    scene_hint=hint,
                    visor=visor,
                    speak=speak,
                )
                results_summary.append(
                    {
                        "id": rec.id,
                        "object": rec.object_name,
                        "location": rec.location_clue,
                        "hud_lines": list(res.summary_lines),
                        "hud_chars": sum(len(x) for x in res.summary_lines),
                        "provider": res.provider,
                    }
                )
                if not dry_run and pause_seconds > 0:
                    await asyncio.sleep(pause_seconds)

            for query in demo_queries:
                matches, layout_dict, _ = await service.recall_and_push(
                    query=query,
                    visor=visor,
                    speak=speak,
                )
                recalls_summary.append(
                    {
                        "query": query,
                        "matched": matches[0].object_name if matches else None,
                        "location": matches[0].location_clue if matches else None,
                        "hud_chars": count_layout_chars(layout_dict),
                    }
                )
                if not dry_run and pause_seconds > 0:
                    await asyncio.sleep(pause_seconds)
    finally:
        if visor is not None:
            await visor.close()

    return {
        "remembered": results_summary,
        "recalls": recalls_summary,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vision Copilot for Meta Ray-Ban Display")
    parser.add_argument("--demo", action="store_true", help="Run simulated frame & recall demo")
    parser.add_argument("--port", type=int, default=8099, help="FakeVisor port (default: 8099)")
    parser.add_argument("--transport", choices=["fake", "adb", "network"], default="fake")
    parser.add_argument("--url", default=None, help="Visor network WebSocket URL")
    parser.add_argument("--token", default=None, help="Visor network token")
    parser.add_argument("--serial", default=None, help="ADB device serial")
    parser.add_argument("--db", default="/tmp/mnesis_vision_memory.db", help="SQLite FTS5 DB path")
    parser.add_argument("--image", default=None, help="Path to an image frame to analyze")
    parser.add_argument("--scene", default="", help="Scene/object hint for analysis")
    parser.add_argument("--query", default=None, help="Query stored spatial memory")
    parser.add_argument("--capture", action="store_true", help="Trigger camera.photo before analysis")
    parser.add_argument("--speak", action="store_true", help="Also speak result via voice.speak")
    parser.add_argument("--dry-run", action="store_true", help="Run without connecting to Visor")
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> None:
    if args.demo:
        summary = await run_demo(
            port=args.port,
            transport=args.transport,
            db_path=":memory:" if args.dry_run else args.db,
            speak=args.speak,
            dry_run=args.dry_run,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    visor = None if args.dry_run else await connect_visor(
        port=args.port,
        transport=args.transport,
        url=args.url,
        token=args.token,
        serial=args.serial,
    )
    try:
        with SpatialMemoryStore(db_path=args.db) as store:
            service = VisionCopilotService(store=store)
            if args.query:
                matches, layout_dict, _ = await service.recall_and_push(
                    query=args.query, visor=visor, speak=args.speak
                )
                print(
                    json.dumps(
                        {
                            "query": args.query,
                            "matches": [
                                {"object": m.object_name, "location": m.location_clue, "time": m.timestamp}
                                for m in matches
                            ],
                            "hud_chars": count_layout_chars(layout_dict),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                if args.capture and visor is not None:
                    res, rec = await service.capture_and_remember(
                        visor=visor, scene_hint=args.scene, speak=args.speak
                    )
                else:
                    res, rec = await service.analyze_and_remember(
                        image_path=args.image, scene_hint=args.scene, visor=visor, speak=args.speak
                    )
                print(
                    json.dumps(
                        {
                            "id": rec.id,
                            "object": rec.object_name,
                            "location": rec.location_clue,
                            "hud_lines": list(res.summary_lines),
                            "provider": res.provider,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
    finally:
        if visor is not None:
            await visor.close()


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
