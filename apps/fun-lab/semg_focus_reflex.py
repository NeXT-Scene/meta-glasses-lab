"""sEMG Focus & Reflex: Neural Band breathing Pomodoro timer & gesture reaction-time calibration."""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from visor_kit import layout as vk_layout

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from stage_midi_hud import (
    COLOR_AMBER,
    COLOR_BG,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_IVORY,
    COLOR_TERRACOTTA,
    HUD_MAX_CHARS,
    clamp_hud_lines,
    count_layout_chars,
    safe_buzz,
)


@dataclass(slots=True)
class BreathingState:
    phase: str  # 吸气 | 屏息 | 呼气
    phase_seconds: int
    cycle_index: int
    remaining_focus_sec: int
    progress_fraction: float


@dataclass(slots=True)
class ReflexTrial:
    trial_index: int
    finger: str
    action: str
    reaction_ms: float


@dataclass(slots=True)
class ReflexSummary:
    trials: list[ReflexTrial]
    mean_ms: float
    best_ms: float
    worst_ms: float
    jitter_ms: float
    grade: str


def build_breathing_layout(state: BreathingState) -> dict[str, Any]:
    """Build <=40-char breathing Pomodoro HUD with progress bar."""
    mins, secs = divmod(max(0, state.remaining_focus_sec), 60)
    line1 = f"🧘 专注 {mins:02d}:{secs:02d}"
    line2 = f"{state.phase} {state.phase_seconds}s · 稳心率"
    line3 = f"第{state.cycle_index}轮 {int(state.progress_fraction * 100)}%"
    l1, l2, l3 = clamp_hud_lines(line1, line2, line3, max_chars=HUD_MAX_CHARS)

    phase_color = COLOR_BLUE if state.phase == "吸气" else COLOR_AMBER if state.phase == "屏息" else COLOR_GREEN
    built = vk_layout.layout(
        vk_layout.text(l1, style="heading", color=COLOR_IVORY, max_lines=1),
        vk_layout.text(l2, style="title", color=phase_color, max_lines=1),
        vk_layout.progress(state.progress_fraction, color=phase_color),
        vk_layout.text(l3, style="meta", color=COLOR_IVORY, max_lines=1),
        gap=12,
        padding=32,
        background=COLOR_BG,
    )
    assert count_layout_chars(built) <= HUD_MAX_CHARS
    return built


def build_reflex_layout(
    title: str,
    metric: str,
    hint: str,
    accent: str = COLOR_TERRACOTTA,
) -> dict[str, Any]:
    """Build <=40-char gesture reflex calibration HUD."""
    l1, l2, l3 = clamp_hud_lines(title, metric, hint, max_chars=HUD_MAX_CHARS)
    built = vk_layout.layout(
        vk_layout.text(l1, style="heading", color=accent, max_lines=1),
        vk_layout.text(l2, style="title", color=COLOR_IVORY, max_lines=1),
        vk_layout.text(l3, style="meta", color=COLOR_GREEN, max_lines=1),
        gap=12,
        padding=32,
        background=COLOR_BG,
    )
    assert count_layout_chars(built) <= HUD_MAX_CHARS
    return built


def build_focus_card(
    breathing: BreathingState,
    reflex: ReflexSummary | None = None,
) -> dict[str, Any]:
    """Build Briefing Card for Neural Band Pomodoro & Reflex calibration."""
    mins, secs = divmod(max(0, breathing.remaining_focus_sec), 60)
    reflex_val = f"{int(reflex.mean_ms)} ms" if reflex else "待标定"
    grade_val = reflex.grade if reflex else "未测试"

    return vk_layout.card(
        "fun-focus",
        "sEMG 专注反射",
        vk_layout.header("Focus & Reflex", icon="heart"),
        vk_layout.stat(f"{mins:02d}:{secs:02d}", f"{breathing.phase} · {grade_val}"),
        vk_layout.progress(breathing.progress_fraction, color=COLOR_BLUE),
        vk_layout.field("平均反应", reflex_val),
        icon="heart",
        pages=[
            vk_layout.page(
                vk_layout.header("标定详情", icon="clock"),
                vk_layout.field("评级", grade_val),
                vk_layout.field("最快", f"{int(reflex.best_ms)} ms" if reflex else "--"),
                vk_layout.field("抖动", f"{reflex.jitter_ms:.1f} ms" if reflex else "--"),
            ),
        ],
    )


class BreathingPomodoro:
    """Guided box-breathing Pomodoro session with haptic phase cues."""

    def __init__(self, focus_minutes: int = 25, pattern: tuple[tuple[str, int], ...] | None = None) -> None:
        self.total_focus_sec = focus_minutes * 60
        self.pattern = pattern or (("吸气", 4), ("屏息", 4), ("呼气", 4))

    def build_step(self, cycle_index: int, phase_idx: int, elapsed_sec: int) -> BreathingState:
        phase, sec = self.pattern[phase_idx % len(self.pattern)]
        remaining = max(0, self.total_focus_sec - elapsed_sec)
        fraction = min(1.0, max(0.05, (phase_idx + 1) / len(self.pattern)))
        return BreathingState(
            phase=phase,
            phase_seconds=sec,
            cycle_index=cycle_index,
            remaining_focus_sec=remaining,
            progress_fraction=fraction,
        )

    async def push_step(self, visor: Any, state: BreathingState) -> dict[str, Any]:
        layout_dict = build_breathing_layout(state)
        if visor is not None:
            await visor.call("display.layout.show", layout_dict)
            await safe_buzz(visor, duration_ms=55, strength=130)
        return layout_dict


class GestureReflexCalibrator:
    """Measures Neural Band pinch/tap reaction latency after haptic + visual cue."""

    @staticmethod
    def grade_latency(mean_ms: float) -> str:
        if mean_ms < 220:
            return "S 神经反射"
        if mean_ms < 320:
            return "A 敏捷"
        return "B 稳健"

    def summarize(self, trials: list[ReflexTrial]) -> ReflexSummary:
        if not trials:
            return ReflexSummary(trials=[], mean_ms=0.0, best_ms=0.0, worst_ms=0.0, jitter_ms=0.0, grade="--")
        latencies = [t.reaction_ms for t in trials]
        mean_ms = statistics.mean(latencies)
        jitter = statistics.pstdev(latencies) if len(latencies) > 1 else 0.0
        return ReflexSummary(
            trials=trials,
            mean_ms=round(mean_ms, 1),
            best_ms=round(min(latencies), 1),
            worst_ms=round(max(latencies), 1),
            jitter_ms=round(jitter, 1),
            grade=self.grade_latency(mean_ms),
        )

    async def run_live_trial(
        self,
        visor: Any,
        trial_index: int,
        target_finger: str = "index",
        timeout_seconds: float = 4.0,
    ) -> ReflexTrial | None:
        """Flash cue + buzz, then wait for matching `band.gestures` event."""
        cue_layout = build_reflex_layout(
            f"⚡ 标定 #{trial_index}",
            "立即食指捏合!",
            "测 sEMG 反应延迟",
            accent=COLOR_TERRACOTTA,
        )
        await visor.call("display.layout.show", cue_layout)
        await safe_buzz(visor, duration_ms=90, strength=220)
        start = time.perf_counter()

        async def _wait_gesture() -> dict[str, Any]:
            async for g in visor.subscribe("band.gestures"):
                if str(g.get("finger", "")).lower() == target_finger:
                    return g
            return {}

        try:
            g = await asyncio.wait_for(_wait_gesture(), timeout=timeout_seconds)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ReflexTrial(
                trial_index=trial_index,
                finger=str(g.get("finger", target_finger)),
                action=str(g.get("derived") or g.get("action") or "tap"),
                reaction_ms=round(elapsed_ms, 1),
            )
        except TimeoutError:
            return None


async def run_focus_demo(
    visor: Any = None,
    trials_count: int = 3,
    dry_run: bool = False,
    pause_seconds: float = 0.4,
) -> dict[str, Any]:
    """Run breathing Pomodoro phases + Neural Band gesture reflex calibration demo."""
    pomodoro = BreathingPomodoro(focus_minutes=25)
    calibrator = GestureReflexCalibrator()
    breathing_logs: list[dict[str, Any]] = []

    last_state = pomodoro.build_step(1, 0, 0)
    for idx in range(3):
        state = pomodoro.build_step(cycle_index=1, phase_idx=idx, elapsed_sec=idx * 4)
        last_state = state
        layout_dict = await pomodoro.push_step(visor, state)
        breathing_logs.append(
            {
                "phase": state.phase,
                "seconds": state.phase_seconds,
                "hud_chars": count_layout_chars(layout_dict),
            }
        )
        if not dry_run and visor is not None and pause_seconds > 0:
            await asyncio.sleep(pause_seconds)

    simulated_latencies = [184.0, 196.0, 178.0, 205.0, 190.0]
    trials: list[ReflexTrial] = []
    for i in range(max(1, trials_count)):
        cue_layout = build_reflex_layout(
            f"⚡ 标定 #{i + 1}",
            "立即食指捏合!",
            "测 sEMG 反应延迟",
            accent=COLOR_TERRACOTTA,
        )
        if visor is not None:
            await visor.call("display.layout.show", cue_layout)
            await safe_buzz(visor, duration_ms=80, strength=210)
            if not dry_run and pause_seconds > 0:
                await asyncio.sleep(pause_seconds * 0.5)

        lat = simulated_latencies[i % len(simulated_latencies)]
        trials.append(ReflexTrial(trial_index=i + 1, finger="index", action="tap", reaction_ms=lat))

    summary = calibrator.summarize(trials)
    final_layout = build_reflex_layout(
        f"✓ {summary.grade}",
        f"均值 {int(summary.mean_ms)}ms · 最快 {int(summary.best_ms)}",
        f"抖动 {summary.jitter_ms:.1f}ms",
        accent=COLOR_GREEN,
    )
    final_card = build_focus_card(last_state, summary)
    if visor is not None:
        await visor.call("display.layout.show", final_layout)
        await visor.call("display.cards.set", final_card)

    return {
        "mode": "focus",
        "breathing_steps": breathing_logs,
        "reflex": {
            "mean_ms": summary.mean_ms,
            "best_ms": summary.best_ms,
            "worst_ms": summary.worst_ms,
            "jitter_ms": summary.jitter_ms,
            "grade": summary.grade,
            "trials": [
                {"trial": t.trial_index, "finger": t.finger, "action": t.action, "reaction_ms": t.reaction_ms}
                for t in summary.trials
            ],
        },
        "final_hud_chars": count_layout_chars(final_layout),
    }
