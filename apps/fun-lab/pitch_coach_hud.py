"""Pitch Coach HUD: roadshow teleprompter & real-time WPM + filler word coach."""

from __future__ import annotations

import asyncio
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from visor_kit import VisorError
from visor_kit import layout as vk_layout

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from stage_midi_hud import (
    COLOR_AMBER,
    COLOR_BG,
    COLOR_GREEN,
    COLOR_IVORY,
    COLOR_TERRACOTTA,
    HUD_MAX_CHARS,
    clamp_hud_lines,
    count_layout_chars,
    safe_buzz,
)

_ZH_FILLERS = ("那个", "然后", "就是", "其实", "怎么说", "对吧", "嗯")
_EN_FILLERS = ("um", "uh", "like", "you know", "basically", "actually", "literally")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_EN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")


@dataclass(slots=True)
class PitchMetrics:
    """Real-time roadshow speech pace & filler metrics."""

    wpm: int
    pace_label: str  # 偏慢 | 节奏稳 | 偏快
    filler_count: int
    top_filler: str = ""
    next_cue: str = ""
    coach_tip: str = ""
    alert_needed: bool = False
    word_units: int = 0
    elapsed_seconds: float = 0.0
    fillers_found: list[str] = field(default_factory=list)


def count_speech_units(text: str) -> int:
    """Count bilingual speech units: each English word + each CJK character."""
    en_words = len(_EN_WORD_RE.findall(text))
    zh_chars = len(_CJK_CHAR_RE.findall(text))
    return en_words + zh_chars


def detect_fillers(text: str) -> list[str]:
    """Detect Chinese and English filler words (口头禅)."""
    found: list[str] = []
    low = text.lower()
    for f in _ZH_FILLERS:
        hits = text.count(f)
        if hits > 0:
            found.extend([f] * hits)
    for f in _EN_FILLERS:
        matches = re.findall(rf"\b{re.escape(f)}\b", low)
        if matches:
            found.extend([f] * len(matches))
    return found


def evaluate_pace(wpm: int) -> str:
    if wpm < 100:
        return "偏慢"
    if wpm <= 165:
        return "节奏稳"
    return "偏快"


def build_pitch_hud(metrics: PitchMetrics) -> dict[str, Any]:
    """Build <=40-char roadshow pace/filler/next-cue HUD for `display.layout.show`."""
    accent = COLOR_TERRACOTTA if metrics.alert_needed else COLOR_GREEN
    line1 = f"🎤 {metrics.wpm} WPM · {metrics.pace_label}"
    if metrics.filler_count > 0 and metrics.top_filler:
        line2 = f"口头禅 {metrics.filler_count} ({metrics.top_filler})"
    else:
        line2 = metrics.coach_tip or "表达清晰无口头禅"
    line3 = f"下句: {metrics.next_cue or '总结北极星指标'}"
    l1, l2, l3 = clamp_hud_lines(line1, line2, line3, max_chars=HUD_MAX_CHARS)
    built = vk_layout.layout(
        vk_layout.text(l1, style="heading", color=accent, max_lines=1),
        vk_layout.text(l2, style="title", color=COLOR_AMBER if metrics.filler_count else COLOR_IVORY, max_lines=1),
        vk_layout.text(l3, style="meta", color=COLOR_IVORY, max_lines=1),
        gap=12,
        padding=32,
        background=COLOR_BG,
    )
    assert count_layout_chars(built) <= HUD_MAX_CHARS
    return built


def build_pitch_card(metrics: PitchMetrics, total_turns: int) -> dict[str, Any]:
    """Build Briefing Card for roadshow coaching stats."""
    return vk_layout.card(
        "fun-pitch",
        "路演教练 HUD",
        vk_layout.header("Pitch Coach", icon="speech_bubble"),
        vk_layout.stat(f"{metrics.wpm} WPM", metrics.pace_label),
        vk_layout.field("口头禅", f"{metrics.filler_count} 次"),
        vk_layout.field("轮次", str(total_turns)),
        icon="speech_bubble",
        pages=[
            vk_layout.page(
                vk_layout.header("实时建议", icon="light_bulb"),
                vk_layout.text(metrics.coach_tip or "保持当前语速与停顿节奏", style="body"),
                vk_layout.field("下句提词", metrics.next_cue or "Q&A"),
            ),
        ],
    )


class PitchCoachHud:
    """Real-time roadshow teleprompter & WPM / filler coach."""

    def __init__(self, script_lines: list[str] | None = None) -> None:
        self.script_lines = script_lines or [
            "Mnesis EgoWear 让记忆留在镜片里",
            "零原始音频留存，40字单屏一眼读完",
            "结合 Neural Band 捏合确认所有待办",
        ]
        self.cursor = 0
        self.total_units = 0
        self.total_seconds = 0.0
        self.total_fillers: list[str] = []
        self.turns = 0

    def _next_script_cue(self) -> str:
        if not self.script_lines:
            return ""
        cue = self.script_lines[min(self.cursor, len(self.script_lines) - 1)]
        if self.cursor + 1 < len(self.script_lines):
            self.cursor += 1
        return cue

    def analyze_utterance(self, text: str, duration_seconds: float) -> PitchMetrics:
        """Compute rolling and instant WPM, filler hits, and coach tips."""
        dur = max(1.0, float(duration_seconds))
        units = count_speech_units(text)
        self.turns += 1
        self.total_units += units
        self.total_seconds += dur

        instant_wpm = round((units / dur) * 60.0)
        fillers = detect_fillers(text)
        self.total_fillers.extend(fillers)

        pace = evaluate_pace(instant_wpm)
        top_filler = ""
        if fillers:
            top_filler = max(set(fillers), key=fillers.count)

        alert = instant_wpm > 175 or len(fillers) >= 2
        if instant_wpm > 175:
            tip = "语速过快，请停顿半秒"
        elif instant_wpm < 100:
            tip = "语速偏慢，增强重音"
        elif fillers:
            tip = f"减少口头禅“{top_filler}”"
        else:
            tip = self._optional_llm_tip(instant_wpm, fillers) or "语速精准，继续保持"

        return PitchMetrics(
            wpm=instant_wpm,
            pace_label=pace,
            filler_count=len(self.total_fillers),
            top_filler=top_filler,
            next_cue=self._next_script_cue(),
            coach_tip=tip,
            alert_needed=alert,
            word_units=units,
            elapsed_seconds=dur,
            fillers_found=fillers,
        )

    @staticmethod
    def _optional_llm_tip(wpm: int, fillers: list[str]) -> str | None:
        # Fast non-blocking check: only hit local Ollama if explicitly requested via PITCH_COACH_OLLAMA=1
        if os.environ.get("PITCH_COACH_OLLAMA") != "1":
            return None
        try:
            import json

            host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            req = urllib.request.Request(
                f"{host}/api/generate",
                data=json.dumps(
                    {
                        "model": os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
                        "prompt": f"用不超过12个中文字给出路演语速建议：WPM={wpm}, 口头禅={fillers}",
                        "stream": False,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                txt = json.loads(resp.read().decode("utf-8")).get("response", "").strip()
                return txt[:16] if txt else None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError):
            return None

    async def push_script_prompter(self, visor: Any) -> None:
        if visor is None or not visor.supports("display.prompter.show"):
            return
        try:
            await visor.call(
                "display.prompter.show",
                {
                    "text": "\n".join(self.script_lines),
                    "style": {"sizeSp": 35.0, "speed": 32.0, "paged": False, "followVoice": True},
                },
            )
        except VisorError:
            pass

    async def process_turn(
        self,
        text: str,
        duration_seconds: float,
        visor: Any = None,
    ) -> tuple[PitchMetrics, dict[str, Any]]:
        metrics = self.analyze_utterance(text, duration_seconds)
        layout_dict = build_pitch_hud(metrics)
        card_dict = build_pitch_card(metrics, self.turns)
        if visor is not None:
            await visor.call("display.layout.show", layout_dict)
            await visor.call("display.cards.set", card_dict)
            if metrics.alert_needed:
                await safe_buzz(visor, duration_ms=140, strength=200)
        return metrics, layout_dict


_DEMO_PITCH_TURNS: list[tuple[str, float]] = [
    ("大家好今天我展示 Mnesis 眼镜端侧记忆系统，全程无需掏手机。", 11.0),
    ("那个然后其实我们发现就是日常对话里的待办和日程经常被遗忘，um you know 很可惜。", 7.2),
    ("通过六十赫兹肌电手环捏合确认所有重要事项即刻安全归档完成。", 10.5),
]


async def run_pitch_demo(
    visor: Any = None,
    script_lines: list[str] | None = None,
    dry_run: bool = False,
    pause_seconds: float = 0.5,
) -> dict[str, Any]:
    """Run roadshow teleprompter + real-time WPM/filler coach demo."""
    coach = PitchCoachHud(script_lines=script_lines)
    await coach.push_script_prompter(visor)
    turn_results: list[dict[str, Any]] = []

    for text, dur in _DEMO_PITCH_TURNS:
        metrics, layout_dict = await coach.process_turn(text, dur, visor=visor)
        turn_results.append(
            {
                "wpm": metrics.wpm,
                "pace_label": metrics.pace_label,
                "filler_count": metrics.filler_count,
                "fillers_found": metrics.fillers_found,
                "alert_needed": metrics.alert_needed,
                "hud_chars": count_layout_chars(layout_dict),
            }
        )
        if not dry_run and visor is not None and pause_seconds > 0:
            await asyncio.sleep(pause_seconds)

    return {
        "mode": "pitch",
        "turns": turn_results,
        "total_fillers": len(coach.total_fillers),
    }
