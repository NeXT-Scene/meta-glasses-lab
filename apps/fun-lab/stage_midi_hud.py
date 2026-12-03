"""Stage MIDI HUD: probe CoreMIDI / Keystation / MPK Mini / FLOW 8 and drive <=40-char chord/BPM/lyric HUD."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_LOGGER = logging.getLogger(__name__)

from visor_kit import VisorError
from visor_kit import layout as vk_layout

HUD_MAX_CHARS = 40
COLOR_BG = "#000000"
COLOR_IVORY = "#F4F1EA"
COLOR_TERRACOTTA = "#D95D39"
COLOR_GREEN = "#00E676"
COLOR_BLUE = "#4DA3FF"
COLOR_AMBER = "#FFB020"

_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

_CHORD_INTERVALS: tuple[tuple[frozenset[int], str], ...] = (
    (frozenset({0, 4, 7, 11}), "maj7"),
    (frozenset({0, 3, 7, 10}), "m7"),
    (frozenset({0, 4, 7, 10}), "7"),
    (frozenset({0, 3, 6, 10}), "m7b5"),
    (frozenset({0, 4, 7}), ""),
    (frozenset({0, 3, 7}), "m"),
    (frozenset({0, 5, 7}), "sus4"),
    (frozenset({0, 2, 7}), "sus2"),
    (frozenset({0, 3, 6}), "dim"),
)

_KNOWN_HARDWARE_SIGNATURES: tuple[tuple[str, str, str], ...] = (
    ("keystation", "M-Audio", "controller"),
    ("mpk mini", "AKAI", "controller"),
    ("akai", "AKAI", "controller"),
    ("flow 8", "Behringer", "mixer"),
    ("behringer", "Behringer", "mixer"),
    ("coremidi", "Apple CoreMIDI", "coremidi"),
    ("iac driver", "Apple CoreMIDI", "coremidi"),
    ("midi", "Generic MIDI", "controller"),
)


def count_layout_chars(node: dict[str, Any]) -> int:
    """Recursively count characters across all `text` nodes in a visor_kit layout."""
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


def clamp_hud_lines(
    line1: str,
    line2: str,
    line3: str,
    max_chars: int = HUD_MAX_CHARS,
) -> tuple[str, str, str]:
    """Ensure 3 HUD lines total <= max_chars (default 40)."""
    l1 = re.sub(r"\s+", " ", line1).strip() or "HUD"
    l2 = re.sub(r"\s+", " ", line2).strip() or "就绪"
    l3 = re.sub(r"\s+", " ", line3).strip() or "Meta Display"
    if len(l1) + len(l2) + len(l3) <= max_chars:
        return (l1, l2, l3)
    b1 = min(len(l1), max(8, int(max_chars * 0.34)))
    b2 = min(len(l2), max(10, int(max_chars * 0.38)))
    out1 = _trim(l1, b1)
    out2 = _trim(l2, min(b2, max_chars - len(out1)))
    out3 = _trim(l3, max(0, max_chars - len(out1) - len(out2)))
    return (out1, out2, out3)


async def safe_buzz(visor: Any, duration_ms: int = 80, strength: int = 180) -> bool:
    """Safely trigger Neural Band haptic feedback."""
    if visor is None:
        return False
    if hasattr(visor, "supports") and not visor.supports("band.buzz"):
        return False
    try:
        await visor.call("band.buzz", {"durationMs": duration_ms, "strength": strength})
        return True
    except VisorError:
        return False


@dataclass(slots=True)
class MidiDeviceInfo:
    """Detected local CoreMIDI / USB MIDI / Audio interface."""

    name: str
    vendor: str
    kind: str  # controller | mixer | coremidi | virtual
    source: str  # mido | system_profiler | simulated


@dataclass(slots=True)
class StageCue:
    """One bar/section of live stage performance HUD state."""

    chord: str
    next_chord: str
    bpm: int
    beat: int  # 1..4
    lyric_cue: str
    section: str = "Verse"


def detect_chord(midi_notes: Sequence[int]) -> str:
    """Identify chord symbol from MIDI note numbers (e.g. [57, 60, 64, 67] -> 'Am7')."""
    if not midi_notes:
        return "--"
    pcs = sorted({int(n) % 12 for n in midi_notes})
    if len(pcs) == 1:
        return _NOTE_NAMES[pcs[0]]

    # Test lowest note first as root, then remaining pitch classes
    ordered_roots = [int(min(midi_notes)) % 12] + [p for p in pcs if p != int(min(midi_notes)) % 12]
    for root in ordered_roots:
        intervals = frozenset((p - root) % 12 for p in pcs)
        for template, suffix in _CHORD_INTERVALS:
            if intervals == template:
                return f"{_NOTE_NAMES[root]}{suffix}"
    return _NOTE_NAMES[ordered_roots[0]]


def _match_signature(name: str) -> tuple[str, str] | None:
    low = name.lower()
    for needle, vendor, kind in _KNOWN_HARDWARE_SIGNATURES:
        if needle in low:
            return vendor, kind
    return None


def _walk_profiler_items(node: Any, out: list[str]) -> None:
    if isinstance(node, dict):
        name = node.get("_name")
        if isinstance(name, str) and name.strip():
            out.append(name.strip())
        for val in node.values():
            _walk_profiler_items(val, out)
    elif isinstance(node, list):
        for item in node:
            _walk_profiler_items(item, out)


def probe_midi_devices(run_system_probe: bool = True) -> list[MidiDeviceInfo]:
    """Probe CoreMIDI, mido ports, and USB/Audio devices (Keystation, MPK Mini, FLOW 8)."""
    devices: list[MidiDeviceInfo] = []
    seen_names: set[str] = set()

    def _add(name: str, vendor: str, kind: str, source: str) -> None:
        key = name.strip().lower()
        if key and key not in seen_names:
            seen_names.add(key)
            devices.append(MidiDeviceInfo(name=name.strip(), vendor=vendor, kind=kind, source=source))

    # 1. Optional mido backend (CoreMIDI / rtmidi)
    if importlib.util.find_spec("mido") is not None:
        try:
            import mido  # type: ignore

            for port_name in mido.get_input_names():
                sig = _match_signature(port_name)
                vendor, kind = sig if sig else ("CoreMIDI", "coremidi")
                _add(port_name, vendor, kind, "mido")
        except (ImportError, OSError, RuntimeError) as exc:
            _LOGGER.debug("mido probe skipped: %s", exc)

    # 2. Native macOS USB + Audio probe for Keystation / MPK Mini / Behringer FLOW 8
    if run_system_probe and sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["system_profiler", "SPUSBDataType", "SPAudioDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                names: list[str] = []
                _walk_profiler_items(data, names)
                for n in names:
                    sig = _match_signature(n)
                    if sig:
                        _add(n, sig[0], sig[1], "system_profiler")
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError) as exc:
            _LOGGER.debug("system_profiler probe skipped: %s", exc)

    return devices


def build_stage_layout(cue: StageCue) -> dict[str, Any]:
    """Build <=40-char high-contrast stage chord/BPM/lyric HUD for `display.layout.show`."""
    dots = "".join("●" if i == cue.beat else "○" for i in range(1, 5))
    line1 = f"♫ {cue.chord} → {cue.next_chord}"
    line2 = f"{cue.bpm} BPM {dots}"
    line3 = cue.lyric_cue
    l1, l2, l3 = clamp_hud_lines(line1, line2, line3, max_chars=HUD_MAX_CHARS)
    built = vk_layout.layout(
        vk_layout.text(l1, style="heading", color=COLOR_TERRACOTTA, max_lines=1),
        vk_layout.text(l2, style="title", color=COLOR_BLUE, max_lines=1),
        vk_layout.text(l3, style="body", color=COLOR_IVORY, max_lines=1),
        gap=12,
        padding=32,
        background=COLOR_BG,
    )
    assert count_layout_chars(built) <= HUD_MAX_CHARS
    return built


def build_stage_card(cue: StageCue, devices: list[MidiDeviceInfo]) -> dict[str, Any]:
    """Build Briefing Card summarizing MIDI device status and current stage progression."""
    dev_label = devices[0].name if devices else "Keystation Mini [Sim]"
    return vk_layout.card(
        "fun-stage",
        "舞台提词 HUD",
        vk_layout.header("Stage MIDI HUD", icon="music_note"),
        vk_layout.stat(f"{cue.chord} · {cue.bpm}", f"下小节 {cue.next_chord}"),
        vk_layout.field("MIDI", _trim(dev_label, 20)),
        icon="music_note",
        pages=[
            vk_layout.page(
                vk_layout.header("设备探测", icon="headphones"),
                *(
                    [vk_layout.field(d.vendor, _trim(d.name, 18)) for d in devices[:3]]
                    if devices
                    else [vk_layout.text("未接实体MIDI，使用演示序列", style="meta")]
                ),
            ),
            vk_layout.page(
                vk_layout.header(cue.section, icon="music_note"),
                vk_layout.text(cue.lyric_cue, style="body"),
            ),
        ],
    )


_DEMO_SONG: list[tuple[list[int], str, int, int, str, str]] = [
    ([57, 60, 64, 67], "Fmaj7", 118, 1, "夜色落入舞台微光", "Verse 1"),
    ([65, 69, 72, 76], "C", 118, 2, "指尖触键信号点亮", "Verse 1"),
    ([60, 64, 67], "G", 118, 3, "镜片悬浮和弦节拍", "Chorus"),
    ([67, 71, 74], "Am7", 118, 4, "全速推进不用翻谱", "Chorus"),
]


class StageMidiHud:
    """Live & demo stage teleprompter + MIDI chord/BPM HUD engine."""

    def __init__(self, devices: list[MidiDeviceInfo] | None = None) -> None:
        self.devices = devices if devices is not None else probe_midi_devices()
        self.active_notes: set[int] = set()

    def cue_from_notes(
        self,
        notes: Sequence[int],
        next_chord: str = "C",
        bpm: int = 120,
        beat: int = 1,
        lyric_cue: str = "准备切入副歌",
        section: str = "Live",
    ) -> StageCue:
        return StageCue(
            chord=detect_chord(notes),
            next_chord=next_chord,
            bpm=bpm,
            beat=max(1, min(4, beat)),
            lyric_cue=lyric_cue,
            section=section,
        )

    async def push_cue(self, visor: Any, cue: StageCue, push_prompter: bool = False) -> dict[str, Any]:
        layout_dict = build_stage_layout(cue)
        card_dict = build_stage_card(cue, self.devices)
        if visor is not None:
            await visor.call("display.layout.show", layout_dict)
            await visor.call("display.cards.set", card_dict)
            if push_prompter and visor.supports("display.prompter.show"):
                await visor.call(
                    "display.prompter.show",
                    {
                        "text": f"[{cue.section}] {cue.chord} -> {cue.next_chord}\n{cue.lyric_cue}",
                        "style": {"sizeSp": 36.0, "speed": 30.0, "paged": True, "followVoice": False},
                    },
                )
        return layout_dict


async def run_stage_demo(
    visor: Any = None,
    dry_run: bool = False,
    pause_seconds: float = 0.5,
) -> dict[str, Any]:
    """Probe MIDI devices and step through a 4-bar stage chord/BPM/lyric HUD sequence."""
    hud = StageMidiHud()
    pushed: list[dict[str, Any]] = []
    for idx, (notes, next_chord, bpm, beat, lyric, section) in enumerate(_DEMO_SONG):
        cue = hud.cue_from_notes(
            notes=notes,
            next_chord=next_chord,
            bpm=bpm,
            beat=beat,
            lyric_cue=lyric,
            section=section,
        )
        layout_dict = await hud.push_cue(visor, cue, push_prompter=(idx == 0))
        if beat == 1:
            await safe_buzz(visor, duration_ms=50, strength=140)
        pushed.append(
            {
                "chord": cue.chord,
                "next_chord": cue.next_chord,
                "bpm": cue.bpm,
                "beat": cue.beat,
                "lyric_cue": cue.lyric_cue,
                "hud_chars": count_layout_chars(layout_dict),
            }
        )
        if not dry_run and visor is not None and pause_seconds > 0:
            await asyncio.sleep(pause_seconds)

    return {
        "mode": "stage",
        "detected_devices": [
            {"name": d.name, "vendor": d.vendor, "kind": d.kind, "source": d.source}
            for d in hud.devices
        ],
        "cues": pushed,
    }
