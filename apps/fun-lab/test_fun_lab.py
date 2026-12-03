"""Tests for Fun Lab (Stage MIDI HUD, Pitch Coach HUD, sEMG Focus & Reflex, unified CLI)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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


_fun_app = _load_local("fun_lab_app", "app.py")
import pitch_coach_hud
import semg_focus_reflex
import stage_midi_hud

run_mode = _fun_app.run_mode
PitchCoachHud = pitch_coach_hud.PitchCoachHud
build_pitch_hud = pitch_coach_hud.build_pitch_hud
count_speech_units = pitch_coach_hud.count_speech_units
detect_fillers = pitch_coach_hud.detect_fillers
run_pitch_demo = pitch_coach_hud.run_pitch_demo

BreathingPomodoro = semg_focus_reflex.BreathingPomodoro
GestureReflexCalibrator = semg_focus_reflex.GestureReflexCalibrator
ReflexTrial = semg_focus_reflex.ReflexTrial
build_breathing_layout = semg_focus_reflex.build_breathing_layout
run_focus_demo = semg_focus_reflex.run_focus_demo

HUD_MAX_CHARS = stage_midi_hud.HUD_MAX_CHARS
StageMidiHud = stage_midi_hud.StageMidiHud
build_stage_layout = stage_midi_hud.build_stage_layout
count_layout_chars = stage_midi_hud.count_layout_chars
detect_chord = stage_midi_hud.detect_chord
probe_midi_devices = stage_midi_hud.probe_midi_devices
run_stage_demo = stage_midi_hud.run_stage_demo


class FakeStream:
    def __init__(self, items: list[dict]) -> None:
        self._items = list(items)
        self._idx = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._idx >= len(self._items):
            raise StopAsyncIteration
        v = self._items[self._idx]
        self._idx += 1
        return v


class FakeFunVisor:
    def __init__(self, gestures: list[dict] | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._gestures = gestures or []
        self._supported = {
            "display.layout.show",
            "display.cards.set",
            "display.prompter.show",
            "band.buzz",
            "band.gestures",
        }

    def supports(self, name: str) -> bool:
        return name in self._supported

    async def call(self, method: str, params=None):
        self.calls.append((method, params or {}))
        return {}

    async def subscribe(self, topic: str, params=None):
        if topic == "band.gestures":
            stream = FakeStream(self._gestures)
            async for item in stream:
                yield item

    async def close(self) -> None:
        return None


def test_stage_chord_detection_probe_and_40_char_hud(monkeypatch) -> None:
    assert detect_chord([60, 64, 67]) == "C"
    assert detect_chord([57, 60, 64, 67]) == "Am7"
    assert detect_chord([65, 69, 72, 76]) == "Fmaj7"
    assert detect_chord([67, 71, 74]) == "G"

    # Mock system_profiler JSON output for Keystation / MPK Mini / FLOW 8
    fake_profiler = json.dumps(
        {
            "SPUSBDataType": [
                {"_name": "Keystation Mini 32 MK3"},
                {"_name": "MPK mini 3"},
            ],
            "SPAudioDataType": [{"_name": "Behringer FLOW 8"}],
        }
    )
    monkeypatch.setattr(
        "stage_midi_hud.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=fake_profiler),
    )
    monkeypatch.setattr("stage_midi_hud.sys.platform", "darwin")
    devices = probe_midi_devices(run_system_probe=True)
    names = [d.name for d in devices]
    assert "Keystation Mini 32 MK3" in names
    assert "MPK mini 3" in names
    assert "Behringer FLOW 8" in names

    hud = StageMidiHud(devices=devices)
    cue = hud.cue_from_notes([57, 60, 64, 67], next_chord="Fmaj7", bpm=124, beat=2, lyric_cue="这是一段非常长需要被自动裁剪的舞台歌词提词文本")
    layout_dict = build_stage_layout(cue)
    assert count_layout_chars(layout_dict) <= HUD_MAX_CHARS


def test_stage_demo_pushes_hud_cards_and_prompter() -> None:
    async def _run() -> None:
        visor = FakeFunVisor()
        out = await run_stage_demo(visor=visor, dry_run=False, pause_seconds=0)
        assert out["mode"] == "stage"
        assert len(out["cues"]) == 4
        assert all(c["hud_chars"] <= HUD_MAX_CHARS for c in out["cues"])
        methods = [m for m, _ in visor.calls]
        assert "display.layout.show" in methods
        assert "display.cards.set" in methods
        assert "display.prompter.show" in methods

    asyncio.run(_run())


def test_pitch_coach_wpm_fillers_and_alert() -> None:
    text = "那个然后就是 um we actually ship Mnesis right now"
    fillers = detect_fillers(text)
    assert "那个" in fillers
    assert "然后" in fillers
    assert "um" in fillers
    assert count_speech_units(text) >= 10

    coach = PitchCoachHud()
    metrics = coach.analyze_utterance("那个然后就是其实我们今天把速度拉到非常快而且几乎没有停顿", duration_seconds=6.0)
    assert metrics.wpm > 175
    assert metrics.alert_needed is True
    hud_layout = build_pitch_hud(metrics)
    assert count_layout_chars(hud_layout) <= HUD_MAX_CHARS

    async def _run() -> None:
        visor = FakeFunVisor()
        out = await run_pitch_demo(visor=visor, dry_run=False, pause_seconds=0)
        assert out["mode"] == "pitch"
        assert out["total_fillers"] >= 3
        assert all(t["hud_chars"] <= HUD_MAX_CHARS for t in out["turns"])
        assert any(m == "band.buzz" for m, _ in visor.calls)
        assert any(m == "display.prompter.show" for m, _ in visor.calls)

    asyncio.run(_run())


def test_semg_focus_pomodoro_and_reflex_calibration() -> None:
    pomodoro = BreathingPomodoro(focus_minutes=25)
    step = pomodoro.build_step(cycle_index=1, phase_idx=0, elapsed_sec=20)
    assert step.phase == "吸气"
    layout_dict = build_breathing_layout(step)
    assert count_layout_chars(layout_dict) <= HUD_MAX_CHARS

    calibrator = GestureReflexCalibrator()
    summary = calibrator.summarize(
        [
            ReflexTrial(1, "index", "tap", 180.0),
            ReflexTrial(2, "index", "tap", 210.0),
            ReflexTrial(3, "index", "tap", 195.0),
        ]
    )
    assert summary.best_ms == 180.0
    assert summary.grade == "S 神经反射"

    async def _run() -> None:
        visor = FakeFunVisor(gestures=[{"finger": "index", "action": "tap"}])
        trial = await calibrator.run_live_trial(visor, trial_index=1, timeout_seconds=1.0)
        assert trial is not None
        assert trial.finger == "index"

        visor.calls.clear()
        out = await run_focus_demo(visor=visor, trials_count=3, dry_run=False, pause_seconds=0)
        assert out["mode"] == "focus"
        assert out["final_hud_chars"] <= HUD_MAX_CHARS
        assert all(b["hud_chars"] <= HUD_MAX_CHARS for b in out["breathing_steps"])
        assert any(m == "display.cards.set" for m, _ in visor.calls)

    asyncio.run(_run())


def test_unified_app_run_mode_dry_run() -> None:
    for mode in ("stage", "pitch", "focus"):
        res = asyncio.run(run_mode(mode=mode, dry_run=True, pause_seconds=0))
        assert res["mode"] == mode
