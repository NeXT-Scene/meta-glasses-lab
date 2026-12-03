"""Fun Lab unified CLI & orchestrator: stage (MIDI HUD), pitch (WPM/filler coach), focus (sEMG reflex)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from visor_kit import connect_adb, connect_fake, connect_network

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from pitch_coach_hud import PitchCoachHud, run_pitch_demo
from semg_focus_reflex import GestureReflexCalibrator, run_focus_demo
from stage_midi_hud import run_stage_demo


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


async def run_mode(
    mode: str,
    port: int = 8099,
    transport: str = "fake",
    url: str | None = None,
    token: str | None = None,
    serial: str | None = None,
    dry_run: bool = False,
    script_lines: list[str] | None = None,
    trials: int = 3,
    pause_seconds: float = 0.45,
) -> dict[str, Any]:
    """Run one of Fun Lab's three modes (`stage` | `pitch` | `focus`)."""
    visor = None if dry_run else await connect_visor(
        port=port, transport=transport, url=url, token=token, serial=serial
    )
    try:
        if mode == "stage":
            return await run_stage_demo(visor=visor, dry_run=dry_run, pause_seconds=pause_seconds)
        if mode == "pitch":
            return await run_pitch_demo(
                visor=visor,
                script_lines=script_lines,
                dry_run=dry_run,
                pause_seconds=pause_seconds,
            )
        if mode == "focus":
            return await run_focus_demo(
                visor=visor,
                trials_count=trials,
                dry_run=dry_run,
                pause_seconds=pause_seconds,
            )
        raise ValueError(f"Unsupported mode: {mode}")
    finally:
        if visor is not None:
            await visor.close()


async def run_live_pitch(visor: Any, script_lines: list[str] | None = None) -> None:
    """Listen to `voice.transcripts` and coach WPM & filler words in real time."""
    coach = PitchCoachHud(script_lines=script_lines)
    await coach.push_script_prompter(visor)
    if not visor.supports("voice.transcripts"):
        return
    last_ts = None
    async for item in visor.subscribe("voice.transcripts", {"partials": False}):
        if item.get("partial"):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        now_ms = item.get("time")
        dur = 5.0 if last_ts is None or not now_ms else max(1.5, (now_ms - last_ts) / 1000.0)
        last_ts = now_ms
        await coach.process_turn(text, dur, visor=visor)


async def run_live_reflex(visor: Any, trials: int = 3) -> dict[str, Any]:
    """Run live `band.gestures` reflex calibration against real Neural Band / FakeVisor."""
    calibrator = GestureReflexCalibrator()
    results = []
    for i in range(1, trials + 1):
        res = await calibrator.run_live_trial(visor, trial_index=i)
        if res is not None:
            results.append(res)
    summary = calibrator.summarize(results)
    return {
        "mode": "focus-live",
        "mean_ms": summary.mean_ms,
        "best_ms": summary.best_ms,
        "grade": summary.grade,
        "trials": len(results),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fun Lab: Stage MIDI, Pitch Coach, sEMG Focus Reflex")
    parser.add_argument("--mode", choices=["stage", "pitch", "focus"], required=True)
    parser.add_argument("--demo", action="store_true", help="Run interactive demo sequence")
    parser.add_argument("--live", action="store_true", help="Run live stream listener where supported")
    parser.add_argument("--port", type=int, default=8099, help="FakeVisor port (default: 8099)")
    parser.add_argument("--transport", choices=["fake", "adb", "network"], default="fake")
    parser.add_argument("--url", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--script", action="append", default=[], help="Pitch teleprompter line")
    parser.add_argument("--trials", type=int, default=3, help="Reflex calibration trial count")
    parser.add_argument("--dry-run", action="store_true", help="Run without connecting to Visor")
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> None:
    if args.live and not args.dry_run:
        visor = await connect_visor(
            port=args.port,
            transport=args.transport,
            url=args.url,
            token=args.token,
            serial=args.serial,
        )
        try:
            if args.mode == "pitch":
                await run_live_pitch(visor, script_lines=args.script or None)
                return
            if args.mode == "focus":
                out = await run_live_reflex(visor, trials=args.trials)
                print(json.dumps(out, ensure_ascii=False, indent=2))
                return
        finally:
            await visor.close()

    summary = await run_mode(
        mode=args.mode,
        port=args.port,
        transport=args.transport,
        url=args.url,
        token=args.token,
        serial=args.serial,
        dry_run=args.dry_run,
        script_lines=args.script or None,
        trials=args.trials,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
