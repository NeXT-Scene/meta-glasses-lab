"""AIRBOT Play dual-arm telemetry simulator, episode state machine, and rosbridge adapter.

Mirrors the joint layout and safety bounds of ``airbot-quest-teleop``
(``airbot_lerobot_bridge.embodiment`` and ``airbot_quest_bridge.episode``):
- Two 6-DoF revolute arms (left, right) + G2 prismatic grippers (0..0.072 m)
- Joint temperatures, torques, velocities, limit margins, and overload detection
- Blind-operation LeRobot Episode state machine (IDLE -> RECORDING -> REVIEW -> IDLE)
- Optional WebSocket rosbridge v2 JSON adapter for live ROS2 telemetry
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

# ---- AIRBOT Play canonical constants (aligned with airbot_lerobot_bridge.embodiment) ----

EMBODIMENT_ID = "airbot_play"
ARM_JOINT_NAMES: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
GRIPPER_JOINT_NAME = "g2_joint"
ARM_DOF = 6
DUAL_ARM_DOF = 12  # 6 DoF left + 6 DoF right

JOINT_MIN: tuple[float, ...] = (-3.1416, -2.9671, -0.087266, -3.0107, -1.7628, -3.0107)
JOINT_MAX: tuple[float, ...] = (2.0944, 0.17453, 3.1416, 3.0107, 1.7628, 3.0107)

G2_MIN = 0.0
G2_MAX = 0.072

# Default torque (Nm) and thermal (°C) safety thresholds per arm joint (J1-J3 larger actuators, J4-J6 wrist)
DEFAULT_TORQUE_LIMITS_NM: tuple[float, ...] = (18.0, 18.0, 18.0, 8.0, 8.0, 8.0)
DEFAULT_TEMP_WARN_C = 65.0
DEFAULT_TEMP_CRIT_C = 75.0
DEFAULT_LIMIT_MARGIN_RAD = 0.08

# Episode states
EPISODE_IDLE = "idle"
EPISODE_RECORDING = "recording"
EPISODE_REVIEW = "review"


@dataclass
class ArmTelemetry:
    """Single AIRBOT Play arm + G2 gripper telemetry snapshot."""

    arm: str  # "left" | "right"
    positions_rad: list[float]
    velocities_rad_s: list[float]
    torques_nm: list[float]
    temperatures_c: list[float]
    gripper_m: float
    gripper_norm: float

    @property
    def max_torque_nm(self) -> float:
        return max((abs(t) for t in self.torques_nm), default=0.0)

    @property
    def peak_torque_joint(self) -> str:
        if not self.torques_nm:
            return ARM_JOINT_NAMES[0]
        idx = max(range(len(self.torques_nm)), key=lambda i: abs(self.torques_nm[i]))
        return ARM_JOINT_NAMES[idx]

    @property
    def max_temp_c(self) -> float:
        return max(self.temperatures_c, default=0.0)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["max_torque_nm"] = round(self.max_torque_nm, 2)
        data["max_temp_c"] = round(self.max_temp_c, 1)
        data["peak_torque_joint"] = self.peak_torque_joint
        return data


@dataclass
class OverloadAlert:
    """Safety alert generated when torque, temperature, or joint limits are exceeded."""

    arm: str
    joint_name: str
    reason: str  # "torque_overload" | "over_temp" | "joint_limit"
    value: float
    threshold: float
    unit: str
    timestamp: float = field(default_factory=time.time)

    @property
    def arm_label_cn(self) -> str:
        return "左臂" if self.arm == "left" else "右臂"

    @property
    def short_joint(self) -> str:
        if self.joint_name.startswith("joint"):
            return f"J{self.joint_name[5:]}"
        return self.joint_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeSnapshot:
    """Current LeRobot episode recording status."""

    state: str  # "idle" | "recording" | "review"
    episode_index: int
    duration_s: float
    saved_count: int
    discarded_count: int
    last_action: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DualArmTelemetry:
    """Combined dual-arm telemetry, episode status, and active overload alerts."""

    left: ArmTelemetry
    right: ArmTelemetry
    episode: EpisodeSnapshot
    alerts: list[OverloadAlert]
    torque_history: list[float]
    temp_history: list[float]
    timestamp: float
    source: str = "simulator"  # "simulator" | "rosbridge"

    @property
    def has_overload(self) -> bool:
        return len(self.alerts) > 0

    @property
    def primary_alert(self) -> OverloadAlert | None:
        return self.alerts[0] if self.alerts else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "embodiment_id": EMBODIMENT_ID,
            "dof": DUAL_ARM_DOF,
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "episode": self.episode.to_dict(),
            "alerts": [a.to_dict() for a in self.alerts],
            "torque_history": [round(v, 2) for v in self.torque_history],
            "temp_history": [round(v, 1) for v in self.temp_history],
            "timestamp": self.timestamp,
            "source": self.source,
        }


def normalize_gripper(opening_m: float) -> float:
    """Map G2 gripper opening (0..0.072 m) to [0, 1]."""
    span = G2_MAX - G2_MIN
    if span <= 0:
        return 0.0
    return min(1.0, max(0.0, (opening_m - G2_MIN) / span))


def check_arm_safety(
    arm: ArmTelemetry,
    torque_limits: Sequence[float] = DEFAULT_TORQUE_LIMITS_NM,
    temp_crit_c: float = DEFAULT_TEMP_CRIT_C,
    limit_margin_rad: float = DEFAULT_LIMIT_MARGIN_RAD,
) -> list[OverloadAlert]:
    """Evaluate torque overload, over-temperature, and joint-limit violations for one arm."""
    alerts: list[OverloadAlert] = []
    for idx, jname in enumerate(ARM_JOINT_NAMES):
        torque = abs(arm.torques_nm[idx]) if idx < len(arm.torques_nm) else 0.0
        t_limit = torque_limits[idx] if idx < len(torque_limits) else torque_limits[-1]
        if torque >= t_limit:
            alerts.append(
                OverloadAlert(
                    arm=arm.arm,
                    joint_name=jname,
                    reason="torque_overload",
                    value=round(torque, 2),
                    threshold=t_limit,
                    unit="Nm",
                )
            )
            continue

        temp = arm.temperatures_c[idx] if idx < len(arm.temperatures_c) else 0.0
        if temp >= temp_crit_c:
            alerts.append(
                OverloadAlert(
                    arm=arm.arm,
                    joint_name=jname,
                    reason="over_temp",
                    value=round(temp, 1),
                    threshold=temp_crit_c,
                    unit="°C",
                )
            )
            continue

        pos = arm.positions_rad[idx] if idx < len(arm.positions_rad) else 0.0
        # Neutral-aware check for joint3 whose resting 0.0 is near lower limit -0.087
        lower_protected = not (abs(0.0 - JOINT_MIN[idx]) < 0.15)
        violated_lower = lower_protected and (pos < JOINT_MIN[idx] + limit_margin_rad)
        violated_upper = pos > JOINT_MAX[idx] - limit_margin_rad
        if violated_lower or violated_upper:
            bound = JOINT_MIN[idx] if violated_lower else JOINT_MAX[idx]
            alerts.append(
                OverloadAlert(
                    arm=arm.arm,
                    joint_name=jname,
                    reason="joint_limit",
                    value=round(pos, 3),
                    threshold=round(bound, 3),
                    unit="rad",
                )
            )
    return alerts


class EpisodeStateMachine:
    """Blind-operation LeRobot episode recorder controlled by Neural Band gestures.

    Transitions:
        IDLE      --[pinch / start]--> RECORDING
        RECORDING --[pinch / stop]-->  REVIEW
        REVIEW    --[swipe_right / save / pinch]--> IDLE (saved_count += 1)
        REVIEW    --[swipe_left / discard]-->       IDLE (discarded_count += 1)
    """

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self.state: str = EPISODE_IDLE
        self.episode_index: int = 0
        self.saved_count: int = 0
        self.discarded_count: int = 0
        self.last_action: str | None = None
        self._start_ts: float | None = None
        self._stop_ts: float | None = None
        self.records: list[dict[str, Any]] = []

    @property
    def duration_s(self) -> float:
        if self._start_ts is None:
            return 0.0
        end = self._stop_ts if self._stop_ts is not None else self._clock()
        return max(0.0, end - self._start_ts)

    def start(self) -> str:
        """Start recording a new episode if IDLE."""
        if self.state != EPISODE_IDLE:
            return "ignored"
        self.episode_index += 1
        self._start_ts = self._clock()
        self._stop_ts = None
        self.state = EPISODE_RECORDING
        self.last_action = "started"
        return "started"

    def stop_for_review(self) -> str:
        """Stop an active recording and enter REVIEW for save/discard confirmation."""
        if self.state != EPISODE_RECORDING:
            return "ignored"
        self._stop_ts = self._clock()
        self.state = EPISODE_REVIEW
        self.last_action = "pending_review"
        return "pending_review"

    def save(self) -> str:
        """Persist the reviewed episode and return to IDLE."""
        if self.state != EPISODE_REVIEW:
            return "ignored"
        self.saved_count += 1
        self.records.append(
            {
                "episode_index": self.episode_index,
                "outcome": "saved",
                "duration_s": round(self.duration_s, 2),
            }
        )
        self.state = EPISODE_IDLE
        self.last_action = "saved"
        return "saved"

    def discard(self) -> str:
        """Discard the reviewed episode and return to IDLE."""
        if self.state != EPISODE_REVIEW:
            return "ignored"
        self.discarded_count += 1
        self.records.append(
            {
                "episode_index": self.episode_index,
                "outcome": "discarded",
                "duration_s": round(self.duration_s, 2),
            }
        )
        self.state = EPISODE_IDLE
        self.last_action = "discarded"
        return "discarded"

    def handle_gesture(self, finger: str, action: str, derived: str | None = None) -> str:
        """Map a VDK ``band.gestures`` or ``glasses.inputs`` event to an episode transition.

        Pinch (``index`` tap/click or ``select``): starts or stops recording; in REVIEW confirms save.
        Swipe right (``thumb`` right or ``swipe_forward``): saves reviewed episode.
        Swipe left (``thumb`` left or ``swipe_backward``): discards reviewed episode.
        """
        eff = (derived or action or "").lower()
        finger_l = (finger or "").lower()

        is_pinch = (finger_l == "index" and eff in ("tap", "click", "press", "double_tap")) or eff in (
            "select",
            "enter",
        )
        is_right = (finger_l == "thumb" and eff == "right") or eff in ("swipe_forward", "right")
        is_left = (finger_l == "thumb" and eff == "left") or eff in ("swipe_backward", "left")

        if self.state == EPISODE_IDLE and is_pinch:
            return self.start()
        if self.state == EPISODE_RECORDING and is_pinch:
            return self.stop_for_review()
        if self.state == EPISODE_REVIEW:
            if is_right or is_pinch:
                return self.save()
            if is_left:
                return self.discard()
        return "ignored"

    def snapshot(self) -> EpisodeSnapshot:
        return EpisodeSnapshot(
            state=self.state,
            episode_index=self.episode_index,
            duration_s=round(self.duration_s, 1),
            saved_count=self.saved_count,
            discarded_count=self.discarded_count,
            last_action=self.last_action,
        )


class AirbotDualArmSimulator:
    """High-fidelity AIRBOT Play dual-arm simulator with fault injection."""

    def __init__(
        self,
        clock: Callable[[], float] | None = None,
        history_len: int = 16,
    ) -> None:
        self._clock = clock or time.monotonic
        self._t0 = self._clock()
        self._step_count = 0
        self._history_len = max(4, history_len)
        self.episode = EpisodeStateMachine(clock=self._clock)
        self._fault: tuple[str, int, float, float | None] | None = None
        self._torque_history: list[float] = []
        self._temp_history: list[float] = []

    def inject_overload(
        self,
        arm: str = "left",
        joint_index: int = 2,
        torque_nm: float = 22.4,
        temp_c: float | None = None,
    ) -> None:
        """Inject a joint torque/thermal overload on the chosen arm and joint (0..5)."""
        if arm not in ("left", "right"):
            raise ValueError(f"Invalid arm {arm!r}; expected 'left' or 'right'")
        if not 0 <= joint_index < ARM_DOF:
            raise ValueError(f"Invalid joint_index {joint_index}; expected 0..5")
        self._fault = (arm, joint_index, float(torque_nm), temp_c)

    def clear_overload(self) -> None:
        """Clear any injected fault."""
        self._fault = None

    def _build_arm(self, arm: str, phase_offset: float, elapsed: float) -> ArmTelemetry:
        # Smooth natural teleop trajectory well inside JOINT_MIN..JOINT_MAX
        t = elapsed + phase_offset
        positions = [
            0.35 * math.sin(0.6 * t),
            -0.65 + 0.25 * math.cos(0.5 * t),
            0.85 + 0.30 * math.sin(0.7 * t),
            0.20 * math.cos(0.9 * t),
            0.30 * math.sin(0.8 * t),
            0.40 * math.cos(0.4 * t),
        ]
        velocities = [
            0.21 * math.cos(0.6 * t),
            -0.125 * math.sin(0.5 * t),
            0.21 * math.cos(0.7 * t),
            -0.18 * math.sin(0.9 * t),
            0.24 * math.cos(0.8 * t),
            -0.16 * math.sin(0.4 * t),
        ]
        # Normal operating torques (Nm)
        base_torques = [3.2, 4.8, 3.6, 1.4, 1.1, 0.7]
        torques = [
            round(base_torques[i] + 0.9 * abs(math.sin(0.7 * t + i * 0.5)), 2)
            for i in range(ARM_DOF)
        ]
        # Motor winding temperatures slowly rise from 38°C to ~45°C
        warmup = min(8.0, self._step_count * 0.25)
        temps = [round(38.0 + warmup + (i % 3) * 1.4, 1) for i in range(ARM_DOF)]

        if self._fault is not None and self._fault[0] == arm:
            _, j_idx, f_torque, f_temp = self._fault
            torques[j_idx] = round(f_torque, 2)
            if f_temp is not None:
                temps[j_idx] = round(f_temp, 1)

        gripper_m = round(0.036 + 0.028 * math.sin(0.5 * t), 4)
        gripper_m = min(G2_MAX, max(G2_MIN, gripper_m))
        return ArmTelemetry(
            arm=arm,
            positions_rad=[round(p, 4) for p in positions],
            velocities_rad_s=[round(v, 4) for v in velocities],
            torques_nm=torques,
            temperatures_c=temps,
            gripper_m=gripper_m,
            gripper_norm=round(normalize_gripper(gripper_m), 3),
        )

    def step(self, dt: float = 0.0) -> DualArmTelemetry:
        """Advance simulation by one tick (optional synthetic dt) and return DualArmTelemetry."""
        self._step_count += 1
        elapsed = (self._clock() - self._t0) + self._step_count * max(0.05, dt)
        left = self._build_arm("left", 0.0, elapsed)
        right = self._build_arm("right", 1.3, elapsed)

        alerts = check_arm_safety(left) + check_arm_safety(right)
        peak_torque = max(left.max_torque_nm, right.max_torque_nm)
        peak_temp = max(left.max_temp_c, right.max_temp_c)

        self._torque_history.append(round(peak_torque, 2))
        self._temp_history.append(round(peak_temp, 1))
        if len(self._torque_history) > self._history_len:
            self._torque_history = self._torque_history[-self._history_len :]
        if len(self._temp_history) > self._history_len:
            self._temp_history = self._temp_history[-self._history_len :]

        return DualArmTelemetry(
            left=left,
            right=right,
            episode=self.episode.snapshot(),
            alerts=alerts,
            torque_history=list(self._torque_history),
            temp_history=list(self._temp_history),
            timestamp=time.time(),
            source="simulator",
        )


class RosbridgeTelemetryAdapter:
    """Optional rosbridge v2 WebSocket adapter for live AIRBOT Play + LeRobot topics."""

    LEFT_TOPIC = "/airbot_play/left/joint_states"
    RIGHT_TOPIC = "/airbot_play/right/joint_states"
    EPISODE_TOPIC = "/lerobot/episode_state"

    def __init__(self, ws_url: str, fallback_sim: AirbotDualArmSimulator | None = None) -> None:
        self.ws_url = ws_url
        self._sim = fallback_sim or AirbotDualArmSimulator()
        self._last = self._sim.step()
        self._left_msg: dict[str, Any] | None = None
        self._right_msg: dict[str, Any] | None = None

    @staticmethod
    def _parse_joint_state(arm: str, msg: dict[str, Any], default: ArmTelemetry) -> ArmTelemetry:
        names = list(msg.get("name") or [])
        pos = list(msg.get("position") or [])
        vel = list(msg.get("velocity") or [])
        eff = list(msg.get("effort") or [])
        temps = list(msg.get("temperature") or [])

        by_name = {n: i for i, n in enumerate(names)}
        positions = list(default.positions_rad)
        velocities = list(default.velocities_rad_s)
        torques = list(default.torques_nm)
        temperatures = list(default.temperatures_c)

        for j_idx, jname in enumerate(ARM_JOINT_NAMES):
            src_idx = by_name.get(jname, j_idx if j_idx < len(pos) else None)
            if src_idx is None:
                continue
            if src_idx < len(pos):
                positions[j_idx] = float(pos[src_idx])
            if src_idx < len(vel):
                velocities[j_idx] = float(vel[src_idx])
            if src_idx < len(eff):
                torques[j_idx] = float(eff[src_idx])
            if src_idx < len(temps):
                temperatures[j_idx] = float(temps[src_idx])

        g_idx = by_name.get(GRIPPER_JOINT_NAME)
        gripper_m = default.gripper_m
        if g_idx is not None and g_idx < len(pos):
            gripper_m = min(G2_MAX, max(G2_MIN, float(pos[g_idx])))

        return ArmTelemetry(
            arm=arm,
            positions_rad=positions,
            velocities_rad_s=velocities,
            torques_nm=torques,
            temperatures_c=temperatures,
            gripper_m=gripper_m,
            gripper_norm=round(normalize_gripper(gripper_m), 3),
        )

    def ingest_rosbridge_message(self, raw: str | dict[str, Any]) -> DualArmTelemetry:
        """Parse a rosbridge v2 JSON packet and return updated DualArmTelemetry."""
        packet = json.loads(raw) if isinstance(raw, str) else raw
        topic = packet.get("topic", "")
        msg = packet.get("msg") or {}

        if topic == self.LEFT_TOPIC:
            self._left_msg = msg
        elif topic == self.RIGHT_TOPIC:
            self._right_msg = msg
        elif topic == self.EPISODE_TOPIC:
            state = msg.get("state")
            if state == EPISODE_RECORDING and self._sim.episode.state == EPISODE_IDLE:
                self._sim.episode.start()
            elif state == EPISODE_REVIEW and self._sim.episode.state == EPISODE_RECORDING:
                self._sim.episode.stop_for_review()
            elif state == "saved" and self._sim.episode.state == EPISODE_REVIEW:
                self._sim.episode.save()
            elif state == "discarded" and self._sim.episode.state == EPISODE_REVIEW:
                self._sim.episode.discard()

        base = self._sim.step()
        left = (
            self._parse_joint_state("left", self._left_msg, base.left)
            if self._left_msg is not None
            else base.left
        )
        right = (
            self._parse_joint_state("right", self._right_msg, base.right)
            if self._right_msg is not None
            else base.right
        )
        alerts = check_arm_safety(left) + check_arm_safety(right)
        self._last = DualArmTelemetry(
            left=left,
            right=right,
            episode=self._sim.episode.snapshot(),
            alerts=alerts,
            torque_history=base.torque_history,
            temp_history=base.temp_history,
            timestamp=time.time(),
            source="rosbridge",
        )
        return self._last

    async def stream(self, max_messages: int | None = None):
        """Connect to rosbridge WebSocket and yield DualArmTelemetry snapshots."""
        from websockets.asyncio.client import connect

        async with connect(self.ws_url) as ws:
            for topic in (self.LEFT_TOPIC, self.RIGHT_TOPIC, self.EPISODE_TOPIC):
                await ws.send(json.dumps({"op": "subscribe", "topic": topic}))
            count = 0
            async for raw in ws:
                yield self.ingest_rosbridge_message(raw)
                count += 1
                if max_messages is not None and count >= max_messages:
                    break
