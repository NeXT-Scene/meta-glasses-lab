"""Unit and integration tests for apps/robotics-cockpit."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parents[1]
VDK_PY = ROOT_DIR / "repos" / "visor-kit" / "clients" / "python"
for _p in (str(APP_DIR), str(ROOT_DIR), str(VDK_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_local(module_alias: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_alias, APP_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_alias] = mod
    spec.loader.exec_module(mod)
    return mod


from visor_kit.layout import MAX_CARD_BYTES, RED

_sim = _load_local("robotics_cockpit_telemetry_sim", "telemetry_sim.py")
_app = _load_local("robotics_cockpit_app", "app.py")

HUD_MAX_CHARS = _app.HUD_MAX_CHARS
apply_blind_gesture = _app.apply_blind_gesture
build_cockpit_card = _app.build_cockpit_card
build_cockpit_hud = _app.build_cockpit_hud
count_layout_chars = _app.count_layout_chars
push_cockpit_snapshot = _app.push_cockpit_snapshot
validate_card_size = _app.validate_card_size
validate_hud_layout = _app.validate_hud_layout

DUAL_ARM_DOF = _sim.DUAL_ARM_DOF
EPISODE_IDLE = _sim.EPISODE_IDLE
EPISODE_RECORDING = _sim.EPISODE_RECORDING
EPISODE_REVIEW = _sim.EPISODE_REVIEW
G2_MAX = _sim.G2_MAX
AirbotDualArmSimulator = _sim.AirbotDualArmSimulator
EpisodeStateMachine = _sim.EpisodeStateMachine
RosbridgeTelemetryAdapter = _sim.RosbridgeTelemetryAdapter


class FakeRpcVisor:
    """In-memory Visor RPC stub recording all method calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((method, params or {}))
        return {}


def test_episode_state_machine_blind_gestures() -> None:
    t = [100.0]
    ep = EpisodeStateMachine(clock=lambda: t[0])

    assert ep.state == EPISODE_IDLE
    assert ep.handle_gesture("thumb", "left") == "ignored"

    # Pinch starts recording
    assert ep.handle_gesture("index", "tap") == "started"
    assert ep.state == EPISODE_RECORDING
    assert ep.episode_index == 1

    t[0] += 5.5
    # Pinch stops recording into review
    assert ep.handle_gesture("index", "click") == "pending_review"
    assert ep.state == EPISODE_REVIEW
    assert ep.duration_s == 5.5

    # Swipe right saves
    assert ep.handle_gesture("thumb", "right") == "saved"
    assert ep.state == EPISODE_IDLE
    assert ep.saved_count == 1
    assert ep.discarded_count == 0

    # Second episode: start -> stop -> swipe left discards
    assert ep.handle_gesture("index", "tap") == "started"
    t[0] += 3.0
    assert ep.handle_gesture("index", "tap") == "pending_review"
    assert ep.handle_gesture("thumb", "left") == "discarded"
    assert ep.state == EPISODE_IDLE
    assert ep.saved_count == 1
    assert ep.discarded_count == 1
    assert len(ep.records) == 2


def test_simulator_dual_arm_12dof_and_overload() -> None:
    sim = AirbotDualArmSimulator()
    snap = sim.step(0.1)
    payload = snap.to_dict()

    assert payload["dof"] == DUAL_ARM_DOF == 12
    assert len(snap.left.positions_rad) == 6
    assert len(snap.right.positions_rad) == 6
    assert 0.0 <= snap.left.gripper_m <= G2_MAX
    assert 0.0 <= snap.right.gripper_norm <= 1.0
    assert not snap.has_overload

    # Inject torque overload on left arm joint3 (index 2)
    sim.inject_overload(arm="left", joint_index=2, torque_nm=22.4)
    snap_over = sim.step(0.1)
    assert snap_over.has_overload
    assert snap_over.primary_alert is not None
    assert snap_over.primary_alert.arm == "left"
    assert snap_over.primary_alert.joint_name == "joint3"
    assert snap_over.primary_alert.reason == "torque_overload"
    assert snap_over.primary_alert.value == 22.4

    # Thermal overload on right arm
    sim.clear_overload()
    sim.inject_overload(arm="right", joint_index=4, torque_nm=2.0, temp_c=81.5)
    snap_hot = sim.step(0.1)
    assert snap_hot.has_overload
    assert snap_hot.primary_alert is not None
    assert snap_hot.primary_alert.reason == "over_temp"


def test_rosbridge_adapter_parses_joint_state_and_episode() -> None:
    adapter = RosbridgeTelemetryAdapter("ws://127.0.0.1:9090")
    adapter.ingest_rosbridge_message(
        json.dumps(
            {
                "op": "publish",
                "topic": RosbridgeTelemetryAdapter.EPISODE_TOPIC,
                "msg": {"state": EPISODE_RECORDING},
            }
        )
    )
    snap = adapter.ingest_rosbridge_message(
        {
            "op": "publish",
            "topic": RosbridgeTelemetryAdapter.LEFT_TOPIC,
            "msg": {
                "name": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "g2_joint"],
                "position": [0.1, -0.5, 0.9, 0.0, 0.2, 0.1, 0.036],
                "velocity": [0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                "effort": [2.0, 3.0, 19.5, 1.0, 1.0, 0.5, 0.0],
                "temperature": [42.0, 43.0, 48.0, 41.0, 40.0, 39.0],
            },
        }
    )
    assert snap.source == "rosbridge"
    assert snap.episode.state == EPISODE_RECORDING
    assert snap.has_overload
    assert snap.primary_alert is not None
    assert snap.primary_alert.joint_name == "joint3"


def test_hud_char_limit_and_card_size_across_all_states() -> None:
    sim = AirbotDualArmSimulator()

    # IDLE
    snap_idle = sim.step(0.1)
    hud_idle = build_cockpit_hud(snap_idle)
    card_idle = build_cockpit_card(snap_idle)
    assert validate_hud_layout(hud_idle) <= HUD_MAX_CHARS
    assert validate_card_size(card_idle) < MAX_CARD_BYTES

    # RECORDING
    sim.episode.start()
    snap_rec = sim.step(0.2)
    hud_rec = build_cockpit_hud(snap_rec)
    assert count_layout_chars(hud_rec) <= HUD_MAX_CHARS

    # REVIEW
    sim.episode.stop_for_review()
    snap_rev = sim.step(0.2)
    hud_rev = build_cockpit_hud(snap_rev)
    assert count_layout_chars(hud_rev) <= HUD_MAX_CHARS

    # OVERLOAD (red alert)
    sim.inject_overload(arm="left", joint_index=2, torque_nm=24.8)
    snap_err = sim.step(0.2)
    hud_err = build_cockpit_hud(snap_err)
    assert count_layout_chars(hud_err) <= HUD_MAX_CHARS
    first_text = hud_err["root"]["children"][0]["children"][0]
    assert first_text["color"] == RED

    card_err = build_cockpit_card(snap_err)
    assert validate_card_size(card_err) < MAX_CARD_BYTES
    assert "detail" in card_err


def test_async_push_overload_and_gesture_haptics() -> None:
    async def scenario() -> None:
        visor = FakeRpcVisor()
        sim = AirbotDualArmSimulator()

        outcome = await apply_blind_gesture(visor, sim, "index", "tap")
        assert outcome == "started"
        assert visor.calls[-1][0] == "band.buzz"

        sim.inject_overload(arm="right", joint_index=1, torque_nm=21.0)
        snap = sim.step(0.2)
        summary = await push_cockpit_snapshot(visor, snap, notify_overload=True)
        assert summary["hud_chars"] <= HUD_MAX_CHARS

        methods = [m for m, _ in visor.calls]
        assert "display.cards.set" in methods
        assert "display.layout.show" in methods
        assert "notify.post" in methods
        assert "voice.speak" in methods
        assert methods.count("band.buzz") >= 2

    asyncio.run(scenario())
