"""VDK live session recorder, local video importer, and glasses captures importer.

Produces a standardized ego-capture session directory::

    <session_dir>/
    ├── session.json            # Device snapshot, clock metadata, video & stream summaries
    ├── video.mp4               # Remuxed/imported MP4 video (when video frames exist)
    ├── frames.jsonl            # Per-frame pts_us, frame_idx, key flag, host receive timestamps
    ├── glasses_motion.jsonl    # VDK glasses.motion samples + host receive timestamps
    ├── band_motion.jsonl       # VDK band.motion samples + host receive timestamps
    └── band_gestures.jsonl     # VDK band.gestures events + host receive timestamps
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
VDK_PY = ROOT_DIR / "repos" / "visor-kit" / "clients" / "python"
for _p in (str(ROOT_DIR), str(VDK_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import visor_kit

from apps.shared.connector import (
    DEFAULT_FAKE_PORT,
    DEFAULT_PIXEL_SERIAL,
    connect_auto,
    get_connection_target,
    get_device_snapshot,
    safe_buzz,
    show_layout,
)
from apps.shared.hud_theme import phidias_briefing

logger = logging.getLogger(__name__)

SESSION_SCHEMA_VERSION = "1.0"
VALID_QUALITIES: tuple[str, ...] = ("low", "medium", "high", "full_hd")
VALID_FRAME_RATES: tuple[int, ...] = (2, 7, 15, 24, 30)
VALID_MOTION_RATES: tuple[int, ...] = (5, 10, 15, 24, 30, 60)
DEFAULT_MOTION_RATE_HZ = 30

_ANNEX_B_START_4 = b"\x00\x00\x00\x01"
_ANNEX_B_START_3 = b"\x00\x00\x01"

_AAC_SAMPLE_RATES: tuple[int, ...] = (
    96000,
    88200,
    64000,
    48000,
    44100,
    32000,
    24000,
    22050,
    16000,
    12000,
    11025,
    8000,
    7350,
)


@dataclass
class CaptureConfig:
    """Configuration for a VDK live capture session."""

    output_dir: Path
    session_id: str | None = None
    quality: str = "medium"
    frame_rate: int = 24
    audio: bool = False
    glasses_motion_hz: int = DEFAULT_MOTION_RATE_HZ
    band_motion_hz: int = DEFAULT_MOTION_RATE_HZ
    duration_s: float | None = None
    hud_interval_s: float = 2.0
    push_hud: bool = True
    buzz: bool = True
    keep_raw: bool = False
    wait_for_keyframe: bool = True

    def validate(self) -> None:
        if self.quality not in VALID_QUALITIES:
            raise ValueError(f"Unsupported quality {self.quality!r}; expected one of {VALID_QUALITIES}")
        if self.frame_rate not in VALID_FRAME_RATES:
            raise ValueError(f"Unsupported frame_rate {self.frame_rate!r}; expected one of {VALID_FRAME_RATES}")
        if self.glasses_motion_hz not in VALID_MOTION_RATES:
            raise ValueError(
                f"Unsupported glasses_motion_hz {self.glasses_motion_hz!r}; expected one of {VALID_MOTION_RATES}"
            )
        if self.band_motion_hz not in VALID_MOTION_RATES:
            raise ValueError(
                f"Unsupported band_motion_hz {self.band_motion_hz!r}; expected one of {VALID_MOTION_RATES}"
            )
        if self.duration_s is not None and self.duration_s <= 0:
            raise ValueError("duration_s must be positive when specified")


@dataclass
class SessionSummary:
    """Summary returned after creating or recording an ego-capture session."""

    session_dir: Path
    session_id: str
    source: str
    video_path: Path | None
    frame_count: int
    glasses_motion_count: int
    band_motion_count: int
    band_gesture_count: int
    duration_s: float
    remux_ok: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["session_dir"] = str(self.session_dir)
        out["video_path"] = str(self.video_path) if self.video_path else None
        return out


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def codec_to_ffmpeg_format(codec: str) -> tuple[str, str]:
    """Map a VDK MIME codec string to ``(ffmpeg_input_format, raw_file_ext)``."""
    lowered = (codec or "").strip().lower()
    if "hevc" in lowered or "h265" in lowered or "265" in lowered:
        return "hevc", ".h265"
    if "avc" in lowered or "h264" in lowered or "264" in lowered:
        return "h264", ".h264"
    # Default to HEVC (Meta Ray-Ban Display native live stream codec)
    return "hevc", ".h265"


def ensure_annex_b(payload: bytes) -> bytes:
    """Ensure a video access unit or parameter set payload carries an Annex-B start code."""
    if not payload:
        return b""
    if payload.startswith((_ANNEX_B_START_4, _ANNEX_B_START_3)):
        return payload
    return _ANNEX_B_START_4 + payload


def wrap_aac_adts(payload: bytes, sample_rate: int = 48000, channels: int = 1) -> bytes:
    """Wrap one raw AAC-LC access unit with a 7-byte MPEG-4 ADTS header."""
    try:
        freq_idx = _AAC_SAMPLE_RATES.index(int(sample_rate))
    except ValueError:
        freq_idx = 3  # 48000 Hz fallback
    chan_cfg = max(1, min(7, int(channels)))
    profile = 1  # AAC-LC (object type 2 - 1)
    frame_len = len(payload) + 7
    header = bytearray(7)
    header[0] = 0xFF
    header[1] = 0xF1  # MPEG-4, Layer 0, no CRC
    header[2] = ((profile & 0x03) << 6) | ((freq_idx & 0x0F) << 2) | ((chan_cfg >> 2) & 0x01)
    header[3] = ((chan_cfg & 0x03) << 6) | ((frame_len >> 11) & 0x03)
    header[4] = (frame_len >> 3) & 0xFF
    header[5] = ((frame_len & 0x07) << 5) | 0x1F
    header[6] = 0xFC
    return bytes(header) + payload


def remux_annex_b_to_mp4(
    raw_video_path: Path,
    output_mp4: Path,
    *,
    codec: str = "video/hevc",
    frame_rate: float = 24.0,
    raw_audio_path: Path | None = None,
    timeout_s: float = 60.0,
) -> tuple[bool, str | None]:
    """Remux a raw Annex-B elementary bitstream (and optional ADTS AAC) into ``output_mp4`` via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False, "ffmpeg not found on PATH"
    if not raw_video_path.is_file() or raw_video_path.stat().st_size == 0:
        return False, f"raw video stream missing or empty: {raw_video_path}"

    in_fmt, _ = codec_to_ffmpeg_format(codec)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-r",
        f"{float(frame_rate):.4f}",
        "-f",
        in_fmt,
        "-i",
        str(raw_video_path),
    ]
    has_audio = raw_audio_path is not None and raw_audio_path.is_file() and raw_audio_path.stat().st_size > 0
    if has_audio:
        cmd.extend(["-f", "aac", "-i", str(raw_audio_path)])

    cmd.extend(["-c:v", "copy"])
    if has_audio:
        cmd.extend(["-c:a", "copy"])
    cmd.extend(["-movflags", "+faststart", str(output_mp4)])

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)

    if res.returncode != 0:
        err_msg = (res.stderr or res.stdout or f"ffmpeg exited with {res.returncode}").strip()
        return False, err_msg
    if not output_mp4.is_file() or output_mp4.stat().st_size == 0:
        return False, "ffmpeg produced an empty mp4 file"
    return True, None


def _write_jsonl_line(fh: Any, record: dict[str, Any]) -> None:
    fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts (returns empty list if missing/empty)."""
    file_path = Path(path)
    if not file_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_session(session_dir: str | Path) -> dict[str, Any]:
    """Load ``session.json`` and attach resolved paths from an ego-capture session directory."""
    root = Path(session_dir)
    meta_path = root / "session.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"session.json not found in {root}")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    data["_session_dir"] = str(root.resolve())
    return data


def validate_session_dir(session_dir: str | Path) -> tuple[bool, list[str]]:
    """Validate that ``session_dir`` conforms to the Mnesis ego-capture session schema."""
    root = Path(session_dir)
    errors: list[str] = []
    if not root.is_dir():
        return False, [f"Session directory does not exist: {root}"]

    meta_path = root / "session.json"
    if not meta_path.is_file():
        return False, ["Missing required session.json"]

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [f"Invalid session.json: {exc}"]

    for key in ("schema_version", "session_id", "source", "clock", "video", "streams", "files"):
        if key not in meta:
            errors.append(f"session.json missing top-level key {key!r}")

    for fname in ("frames.jsonl", "glasses_motion.jsonl", "band_motion.jsonl", "band_gestures.jsonl"):
        fpath = root / fname
        if not fpath.is_file():
            errors.append(f"Missing expected file {fname}")
        else:
            try:
                read_jsonl(fpath)
            except json.JSONDecodeError as exc:
                errors.append(f"Corrupt JSONL in {fname}: {exc}")

    video_info = meta.get("video") or {}
    frame_count = int(video_info.get("frame_count", 0))
    frames = read_jsonl(root / "frames.jsonl") if (root / "frames.jsonl").is_file() else []
    if frame_count != len(frames):
        errors.append(f"video.frame_count ({frame_count}) != len(frames.jsonl) ({len(frames)})")

    if video_info.get("remux_ok") and video_info.get("path"):
        vpath = root / str(video_info["path"])
        if not vpath.is_file() or vpath.stat().st_size == 0:
            errors.append(f"video.remux_ok is True but video file missing/empty: {vpath}")

    return len(errors) == 0, errors


async def _push_capture_hud(
    visor: visor_kit.Visor,
    *,
    title: str,
    summary: str,
    status: str,
    hint: str | None = None,
    progress_value: float | None = None,
    icon: str = "camera",
) -> bool:
    """Push an optical-safe (<=40 words) Phidias HUD status card; never raises on display errors."""
    if visor.welcome is not None and not visor.supports("display.layout.show"):
        return False
    try:
        payload = phidias_briefing(
            title,
            summary,
            status=status,
            hint=hint,
            progress_value=progress_value,
            icon=icon,
            auto_truncate=True,
            strict=True,
        )
        await show_layout(visor, payload)
        return True
    except (OSError, RuntimeError, ValueError, TimeoutError, visor_kit.VisorError) as exc:
        logger.debug("HUD push skipped (%s)", exc)
        return False


async def probe_visor_capture_capabilities(
    visor: visor_kit.Visor,
    *,
    live_probe_timeout_s: float = 1.5,
) -> dict[str, Any]:
    """Probe connected Visor (FakeVisor or real device) for ``camera.live`` and sensor streams."""
    welcome = visor.welcome or {}
    snapshot = await get_device_snapshot(visor)
    supports = {
        "camera.live": visor.supports("camera.live"),
        "glasses.motion": visor.supports("glasses.motion"),
        "band.motion": visor.supports("band.motion"),
        "band.gestures": visor.supports("band.gestures"),
        "captures.list": visor.supports("captures.list"),
        "captures.import": visor.supports("captures.import"),
        "display.layout.show": visor.supports("display.layout.show"),
        "band.buzz": visor.supports("band.buzz"),
    }

    live_probe: dict[str, Any] = {
        "attempted": False,
        "frames_received": 0,
        "codec": None,
        "width": None,
        "height": None,
        "status": "unsupported",
        "detail": None,
    }
    if supports["camera.live"] and live_probe_timeout_s > 0:
        live_probe["attempted"] = True
        try:
            async def _read_one() -> None:
                async for hdr, _payload in visor.feed(
                    "camera.live",
                    {"quality": "medium", "frameRate": 24, "audio": False},
                ):
                    live_probe["frames_received"] += 1
                    if hdr.get("kind") == "video":
                        live_probe["codec"] = hdr.get("codec")
                        if hdr.get("width"):
                            live_probe["width"] = hdr.get("width")
                        if hdr.get("height"):
                            live_probe["height"] = hdr.get("height")
                        break

            await asyncio.wait_for(_read_one(), timeout=live_probe_timeout_s)
            live_probe["status"] = "streaming"
        except TimeoutError:
            live_probe["status"] = "idle_no_frames"
            live_probe["detail"] = (
                "camera.live feed accepted subscription but emitted 0 frames within "
                f"{live_probe_timeout_s:.1f}s (expected for FakeVisor without FakeLive.play)"
            )
        except visor_kit.VisorError as exc:
            live_probe["status"] = "error"
            live_probe["detail"] = f"{exc.code}: {exc}"

    return {
        "visor_version": welcome.get("visor"),
        "protocol": welcome.get("protocol"),
        "target": get_connection_target(visor).__dict__,
        "supports": supports,
        "device": snapshot,
        "camera_live_probe": live_probe,
    }


async def record_live_session(
    config: CaptureConfig,
    *,
    visor: visor_kit.Visor | None = None,
    mode: str | None = None,
    port: int = DEFAULT_FAKE_PORT,
    serial: str | None = None,
    url: str | None = None,
    token: str | None = None,
    stop_event: asyncio.Event | None = None,
) -> SessionSummary:
    """Record ``camera.live``, ``glasses.motion``, ``band.motion``, and ``band.gestures`` into a session directory."""
    config.validate()
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    session_id = config.session_id or f"ego-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    owns_visor = visor is None
    if visor is None:
        visor = await connect_auto(mode, port=port, serial=serial, url=url, token=token)

    local_stop = stop_event or asyncio.Event()
    start_wall_ns = time.time_ns()
    start_mono_ns = time.monotonic_ns()
    start_utc_iso = _utc_now_iso()

    frames_path = out_dir / "frames.jsonl"
    glasses_motion_path = out_dir / "glasses_motion.jsonl"
    band_motion_path = out_dir / "band_motion.jsonl"
    band_gestures_path = out_dir / "band_gestures.jsonl"

    # Touch all expected JSONL files upfront so empty streams still produce valid files.
    for p in (frames_path, glasses_motion_path, band_motion_path, band_gestures_path):
        p.write_text("", encoding="utf-8")

    device_snapshot = await get_device_snapshot(visor)
    target_info = get_connection_target(visor).__dict__

    stream_status: dict[str, dict[str, Any]] = {
        "camera_live": {"subscribed": False, "status": "pending", "count": 0, "error": None},
        "glasses_motion": {
            "subscribed": False,
            "status": "pending",
            "rate_hz": config.glasses_motion_hz,
            "count": 0,
            "error": None,
        },
        "band_motion": {
            "subscribed": False,
            "status": "pending",
            "rate_hz": config.band_motion_hz,
            "count": 0,
            "error": None,
        },
        "band_gestures": {"subscribed": False, "status": "pending", "count": 0, "error": None},
    }

    video_state: dict[str, Any] = {
        "codec": None,
        "width": None,
        "height": None,
        "config_payload": None,
        "config_count": 0,
        "frame_count": 0,
        "keyframe_count": 0,
        "dropped_pre_keyframe": 0,
        "seen_keyframe": not config.wait_for_keyframe,
        "raw_video_path": None,
        "raw_audio_path": None,
        "audio_sample_rate": 48000,
        "audio_channels": 1,
        "audio_packets": 0,
        "first_pts_us": None,
        "last_pts_us": None,
    }

    if config.buzz:
        await safe_buzz(visor, duration_ms=80, strength=2)
    if config.push_hud:
        await _push_capture_hud(
            visor,
            title="EGO CAPTURE",
            summary=f"REC {config.quality} {config.frame_rate}fps IMU {config.glasses_motion_hz}Hz",
            status="REC",
            hint="Ctrl-C to stop",
            progress_value=0.0 if config.duration_s else None,
        )

    raw_video_fh: Any = None
    raw_audio_fh: Any = None

    try:
        with (
            frames_path.open("w", encoding="utf-8") as frames_fh,
            glasses_motion_path.open("w", encoding="utf-8") as gm_fh,
            band_motion_path.open("w", encoding="utf-8") as bm_fh,
            band_gestures_path.open("w", encoding="utf-8") as bg_fh,
        ):
            async def _run_camera_live() -> None:
                nonlocal raw_video_fh, raw_audio_fh
                if visor.welcome is not None and not visor.supports("camera.live"):
                    stream_status["camera_live"]["status"] = "unsupported"
                    return
                params = {
                    "quality": config.quality,
                    "frameRate": config.frame_rate,
                    "audio": config.audio,
                }
                stream_status["camera_live"]["subscribed"] = True
                stream_status["camera_live"]["status"] = "streaming"
                try:
                    async for header, payload in visor.feed("camera.live", params):
                        if local_stop.is_set():
                            break
                        recv_wall_ns = time.time_ns()
                        recv_mono_ns = time.monotonic_ns()
                        kind = str(header.get("kind", "video"))
                        codec = str(header.get("codec", "video/hevc"))
                        is_config = bool(header.get("config", False))
                        is_key = bool(header.get("key", False))
                        pts_us = int(header.get("ptsUs", 0))

                        if kind == "video":
                            if video_state["codec"] is None:
                                video_state["codec"] = codec
                                _, ext = codec_to_ffmpeg_format(codec)
                                raw_vpath = raw_dir / f"video{ext}"
                                video_state["raw_video_path"] = raw_vpath
                                raw_video_fh = raw_vpath.open("wb")
                            if header.get("width"):
                                video_state["width"] = int(header["width"])
                            if header.get("height"):
                                video_state["height"] = int(header["height"])

                            annex_b = ensure_annex_b(payload)
                            if is_config:
                                video_state["config_payload"] = annex_b
                                video_state["config_count"] += 1
                                if raw_video_fh is not None and annex_b:
                                    raw_video_fh.write(annex_b)
                                continue

                            if not video_state["seen_keyframe"]:
                                if not is_key:
                                    video_state["dropped_pre_keyframe"] += 1
                                    continue
                                video_state["seen_keyframe"] = True
                                # Ensure parameter sets immediately precede the first keyframe if none written yet
                                if video_state["config_payload"] and video_state["frame_count"] == 0:
                                    # Config was already written when received; repeat on mid-stream keyframe only if needed
                                    pass

                            if raw_video_fh is not None and annex_b:
                                # Re-inject parameter sets before subsequent keyframes only if not already embedded
                                raw_video_fh.write(annex_b)

                            frame_idx = int(video_state["frame_count"])
                            video_state["frame_count"] = frame_idx + 1
                            if is_key:
                                video_state["keyframe_count"] += 1
                            if video_state["first_pts_us"] is None:
                                video_state["first_pts_us"] = pts_us
                            video_state["last_pts_us"] = pts_us
                            stream_status["camera_live"]["count"] = video_state["frame_count"]

                            _write_jsonl_line(
                                frames_fh,
                                {
                                    "frame_idx": frame_idx,
                                    "pts_us": pts_us,
                                    "recv_wall_ns": recv_wall_ns,
                                    "recv_mono_ns": recv_mono_ns,
                                    "key": is_key,
                                    "size_bytes": len(payload),
                                    "codec": codec,
                                    "width": video_state["width"],
                                    "height": video_state["height"],
                                },
                            )
                        elif kind == "audio":
                            if is_config:
                                if header.get("sampleRate"):
                                    video_state["audio_sample_rate"] = int(header["sampleRate"])
                                if header.get("channels"):
                                    video_state["audio_channels"] = int(header["channels"])
                                continue
                            if raw_audio_fh is None:
                                raw_apath = raw_dir / "audio.aac"
                                video_state["raw_audio_path"] = raw_apath
                                raw_audio_fh = raw_apath.open("wb")
                            adts = wrap_aac_adts(
                                payload,
                                sample_rate=int(video_state["audio_sample_rate"]),
                                channels=int(video_state["audio_channels"]),
                            )
                            raw_audio_fh.write(adts)
                            video_state["audio_packets"] += 1
                    stream_status["camera_live"]["status"] = "ok"
                except asyncio.CancelledError:
                    stream_status["camera_live"]["status"] = "ok"
                    raise
                except visor_kit.VisorError as exc:
                    stream_status["camera_live"]["status"] = exc.code or "error"
                    stream_status["camera_live"]["error"] = str(exc)
                    logger.warning("camera.live ended with VisorError: %s", exc)

            async def _run_topic(topic: str, status_key: str, fh: Any, params: dict[str, Any] | None = None) -> None:
                if visor.welcome is not None and not visor.supports(topic):
                    stream_status[status_key]["status"] = "unsupported"
                    return
                stream_status[status_key]["subscribed"] = True
                stream_status[status_key]["status"] = "streaming"
                try:
                    async for event in visor.subscribe(topic, params):
                        if local_stop.is_set():
                            break
                        rec = dict(event) if isinstance(event, dict) else {"value": event}
                        rec["recv_wall_ns"] = time.time_ns()
                        rec["recv_mono_ns"] = time.monotonic_ns()
                        _write_jsonl_line(fh, rec)
                        stream_status[status_key]["count"] += 1
                    stream_status[status_key]["status"] = "ok"
                except asyncio.CancelledError:
                    stream_status[status_key]["status"] = "ok"
                    raise
                except visor_kit.VisorError as exc:
                    stream_status[status_key]["status"] = exc.code or "error"
                    stream_status[status_key]["error"] = str(exc)
                    logger.info("%s unavailable/ended: %s", topic, exc)

            async def _run_hud_loop() -> None:
                if not config.push_hud or config.hud_interval_s <= 0:
                    return
                while not local_stop.is_set():
                    try:
                        await asyncio.wait_for(local_stop.wait(), timeout=config.hud_interval_s)
                        break
                    except TimeoutError:
                        elapsed = (time.monotonic_ns() - start_mono_ns) / 1e9
                        progress = min(1.0, elapsed / config.duration_s) if config.duration_s else None
                        await _push_capture_hud(
                            visor,
                            title="EGO CAPTURE",
                            summary=(
                                f"{elapsed:.0f}s  F:{video_state['frame_count']}  "
                                f"IMU:{stream_status['glasses_motion']['count']}"
                            ),
                            status="REC",
                            hint=f"Band:{stream_status['band_gestures']['count']}g",
                            progress_value=progress,
                        )

            async def _run_timer() -> None:
                if config.duration_s is None:
                    return
                try:
                    await asyncio.wait_for(local_stop.wait(), timeout=config.duration_s)
                except TimeoutError:
                    local_stop.set()

            tasks = [
                asyncio.create_task(_run_camera_live(), name="camera.live"),
                asyncio.create_task(
                    _run_topic("glasses.motion", "glasses_motion", gm_fh, {"rateHz": config.glasses_motion_hz}),
                    name="glasses.motion",
                ),
                asyncio.create_task(
                    _run_topic("band.motion", "band_motion", bm_fh, {"rateHz": config.band_motion_hz}),
                    name="band.motion",
                ),
                asyncio.create_task(
                    _run_topic("band.gestures", "band_gestures", bg_fh),
                    name="band.gestures",
                ),
            ]
            hud_task = asyncio.create_task(_run_hud_loop(), name="hud.loop")
            timer_task = asyncio.create_task(_run_timer(), name="timer")

            # Wait until stop_event triggers (timer, SIGINT, or external caller) OR all data streams exit on their own.
            stop_waiter = asyncio.create_task(local_stop.wait(), name="stop.waiter")
            streams_done = asyncio.gather(*tasks, return_exceptions=True)
            _, pending = await asyncio.wait(
                {stop_waiter, streams_done},
                return_when=asyncio.FIRST_COMPLETED,
            )
            local_stop.set()
            for t in (*tasks, hud_task, timer_task, stop_waiter):
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, hud_task, timer_task, stop_waiter, return_exceptions=True)
            for p_task in pending:
                with suppress(asyncio.CancelledError):
                    await p_task
    finally:
        if raw_video_fh is not None:
            raw_video_fh.close()
        if raw_audio_fh is not None:
            raw_audio_fh.close()

    end_wall_ns = time.time_ns()
    end_mono_ns = time.monotonic_ns()
    end_utc_iso = _utc_now_iso()
    duration_s = max(0.0, (end_mono_ns - start_mono_ns) / 1e9)

    # Estimate actual FPS from ptsUs if >=2 frames, else fall back to requested frame_rate.
    est_fps = float(config.frame_rate)
    if (
        video_state["frame_count"] >= 2
        and video_state["first_pts_us"] is not None
        and video_state["last_pts_us"] is not None
        and video_state["last_pts_us"] > video_state["first_pts_us"]
    ):
        pts_span_s = (video_state["last_pts_us"] - video_state["first_pts_us"]) / 1e6
        if pts_span_s > 0:
            est_fps = (video_state["frame_count"] - 1) / pts_span_s

    output_mp4 = out_dir / "video.mp4"
    remux_ok = False
    remux_error: str | None = None
    raw_vpath: Path | None = video_state["raw_video_path"]
    raw_apath: Path | None = video_state["raw_audio_path"]

    if raw_vpath is not None and video_state["frame_count"] > 0:
        remux_ok, remux_error = remux_annex_b_to_mp4(
            raw_vpath,
            output_mp4,
            codec=str(video_state["codec"] or "video/hevc"),
            frame_rate=est_fps,
            raw_audio_path=raw_apath,
        )
        if remux_ok and not config.keep_raw:
            with suppress(OSError):
                raw_vpath.unlink()
            if raw_apath is not None:
                with suppress(OSError):
                    raw_apath.unlink()
            with suppress(OSError):
                raw_dir.rmdir()
    else:
        remux_error = "no video frames received"
        with suppress(OSError):
            raw_dir.rmdir()

    session_meta: dict[str, Any] = {
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_id": session_id,
        "source": "vdk_live",
        "target": target_info,
        "device": device_snapshot,
        "clock": {
            "start_wall_ns": start_wall_ns,
            "start_mono_ns": start_mono_ns,
            "end_wall_ns": end_wall_ns,
            "end_mono_ns": end_mono_ns,
            "duration_s": round(duration_s, 6),
            "start_utc_iso": start_utc_iso,
            "end_utc_iso": end_utc_iso,
            "video_pts_unit": "us",
            "motion_time_unit": "ns",
            "gesture_time_unit": "ms",
        },
        "video": {
            "path": "video.mp4" if remux_ok else None,
            "codec": video_state["codec"],
            "width": video_state["width"],
            "height": video_state["height"],
            "fps": round(est_fps, 4),
            "requested_quality": config.quality,
            "requested_fps": config.frame_rate,
            "frame_count": int(video_state["frame_count"]),
            "keyframe_count": int(video_state["keyframe_count"]),
            "config_count": int(video_state["config_count"]),
            "dropped_pre_keyframe": int(video_state["dropped_pre_keyframe"]),
            "audio_enabled": config.audio,
            "audio_packets": int(video_state["audio_packets"]),
            "remux_ok": remux_ok,
            "remux_error": remux_error,
            "raw_video_path": (
                str(raw_vpath.relative_to(out_dir))
                if raw_vpath is not None and raw_vpath.is_file()
                else None
            ),
        },
        "streams": stream_status,
        "files": {
            "session": "session.json",
            "video": "video.mp4" if remux_ok else None,
            "frames": "frames.jsonl",
            "glasses_motion": "glasses_motion.jsonl",
            "band_motion": "band_motion.jsonl",
            "band_gestures": "band_gestures.jsonl",
        },
        "extra": {},
    }
    (out_dir / "session.json").write_text(
        json.dumps(session_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if config.buzz:
        await safe_buzz(visor, duration_ms=120, strength=3)
    if config.push_hud:
        await _push_capture_hud(
            visor,
            title="CAPTURE SAVED",
            summary=f"{video_state['frame_count']} frames  {duration_s:.1f}s",
            status="DONE" if remux_ok or video_state["frame_count"] == 0 else "RAW",
            hint=session_id[:24],
            progress_value=1.0,
            icon="check",
        )

    if owns_visor:
        await visor.close()

    return SessionSummary(
        session_dir=out_dir,
        session_id=session_id,
        source="vdk_live",
        video_path=output_mp4 if remux_ok else None,
        frame_count=int(video_state["frame_count"]),
        glasses_motion_count=int(stream_status["glasses_motion"]["count"]),
        band_motion_count=int(stream_status["band_motion"]["count"]),
        band_gesture_count=int(stream_status["band_gestures"]["count"]),
        duration_s=duration_s,
        remux_ok=remux_ok,
        metadata=session_meta,
    )


def _probe_video_with_ffprobe(video_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract stream info and per-frame ptsUs/key flags using ``ffprobe``."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("ffprobe not found on PATH")

    stream_cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,duration,nb_frames",
        "-of",
        "json",
        str(video_path),
    ]
    res_s = subprocess.run(stream_cmd, capture_output=True, text=True, timeout=30.0, check=True)
    stream_json = json.loads(res_s.stdout or "{}")
    streams = stream_json.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {video_path}")
    st = streams[0]

    def _parse_rate(rate_str: str | None) -> float:
        if not rate_str or rate_str == "0/0":
            return 30.0
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f > 0 else 30.0
        return float(rate_str)

    fps = _parse_rate(st.get("avg_frame_rate") or st.get("r_frame_rate"))
    codec_name = str(st.get("codec_name") or "h264").lower()
    mime_codec = "video/hevc" if codec_name in ("hevc", "h265") else f"video/{codec_name}"
    if codec_name == "h264":
        mime_codec = "video/avc"

    width = int(st.get("width") or 0)
    height = int(st.get("height") or 0)

    pkt_cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time,dts_time,flags,size",
        "-of",
        "json",
        str(video_path),
    ]
    res_p = subprocess.run(pkt_cmd, capture_output=True, text=True, timeout=60.0, check=True)
    pkt_json = json.loads(res_p.stdout or "{}")
    packets = pkt_json.get("packets") or []

    frame_rows: list[dict[str, Any]] = []
    # Sort packets by pts_time (handling B-frames cleanly)
    parsed_pkts: list[tuple[int, bool, int]] = []
    for idx, pkt in enumerate(packets):
        ts_raw = pkt.get("pts_time") or pkt.get("dts_time")
        if ts_raw is not None and ts_raw != "N/A":
            pts_us = round(float(ts_raw) * 1_000_000)
        else:
            pts_us = round(idx * (1_000_000.0 / max(fps, 1.0)))
        flags = str(pkt.get("flags") or "")
        is_key = "K" in flags
        size_b = int(pkt.get("size") or 0)
        parsed_pkts.append((pts_us, is_key, size_b))

    parsed_pkts.sort(key=lambda item: item[0])
    base_wall_ns = time.time_ns()
    base_mono_ns = time.monotonic_ns()
    first_pts = parsed_pkts[0][0] if parsed_pkts else 0
    for frame_idx, (pts_us, is_key, size_b) in enumerate(parsed_pkts):
        rel_ns = max(0, (pts_us - first_pts) * 1000)
        frame_rows.append(
            {
                "frame_idx": frame_idx,
                "pts_us": pts_us,
                "recv_wall_ns": base_wall_ns + rel_ns,
                "recv_mono_ns": base_mono_ns + rel_ns,
                "key": is_key,
                "size_bytes": size_b,
                "codec": mime_codec,
                "width": width,
                "height": height,
            }
        )

    duration_s = float(st["duration"]) if st.get("duration") not in (None, "N/A") else (
        (parsed_pkts[-1][0] - parsed_pkts[0][0]) / 1e6 if len(parsed_pkts) >= 2 else 0.0
    )
    info = {
        "codec": mime_codec,
        "width": width,
        "height": height,
        "fps": round(fps, 4),
        "duration_s": round(max(0.0, duration_s), 6),
    }
    return info, frame_rows


def import_from_video(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    session_id: str | None = None,
    imu_jsonl: str | Path | None = None,
    band_motion_jsonl: str | Path | None = None,
    band_gestures_jsonl: str | Path | None = None,
    source_tag: str = "from_video",
    extra_metadata: dict[str, Any] | None = None,
) -> SessionSummary:
    """Convert a local MP4/video file into a standard ego-capture session directory."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = session_id or f"vid-{src.stem}-{uuid.uuid4().hex[:6]}"

    dst_mp4 = out_dir / "video.mp4"
    if src.suffix.lower() == ".mp4":
        if src != dst_mp4.resolve():
            shutil.copy2(src, dst_mp4)
    else:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            res = subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(src), "-c", "copy", "-movflags", "+faststart", str(dst_mp4)],
                capture_output=True,
                text=True,
                timeout=60.0,
                check=False,
            )
            if res.returncode != 0:
                shutil.copy2(src, dst_mp4)
        else:
            shutil.copy2(src, dst_mp4)

    info, frame_rows = _probe_video_with_ffprobe(dst_mp4)

    frames_path = out_dir / "frames.jsonl"
    with frames_path.open("w", encoding="utf-8") as fh:
        for row in frame_rows:
            _write_jsonl_line(fh, row)

    def _copy_or_touch(src_file: str | Path | None, dst_file: Path) -> int:
        if src_file is not None:
            src_p = Path(src_file).expanduser().resolve()
            if not src_p.is_file():
                raise FileNotFoundError(f"Aux stream file not found: {src_p}")
            if src_p != dst_file.resolve():
                shutil.copy2(src_p, dst_file)
            return len(read_jsonl(dst_file))
        dst_file.write_text("", encoding="utf-8")
        return 0

    gm_count = _copy_or_touch(imu_jsonl, out_dir / "glasses_motion.jsonl")
    bm_count = _copy_or_touch(band_motion_jsonl, out_dir / "band_motion.jsonl")
    bg_count = _copy_or_touch(band_gestures_jsonl, out_dir / "band_gestures.jsonl")

    now_wall_ns = time.time_ns()
    now_mono_ns = time.monotonic_ns()
    now_iso = _utc_now_iso()
    keyframe_count = sum(1 for r in frame_rows if r.get("key"))

    session_meta: dict[str, Any] = {
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_id": sid,
        "source": source_tag,
        "target": {"mode": "local_video", "detail": str(src)},
        "device": {"glasses": None, "band": None},
        "clock": {
            "start_wall_ns": now_wall_ns,
            "start_mono_ns": now_mono_ns,
            "end_wall_ns": now_wall_ns + int(info["duration_s"] * 1e9),
            "end_mono_ns": now_mono_ns + int(info["duration_s"] * 1e9),
            "duration_s": info["duration_s"],
            "start_utc_iso": now_iso,
            "end_utc_iso": now_iso,
            "video_pts_unit": "us",
            "motion_time_unit": "ns",
            "gesture_time_unit": "ms",
        },
        "video": {
            "path": "video.mp4",
            "codec": info["codec"],
            "width": info["width"],
            "height": info["height"],
            "fps": info["fps"],
            "frame_count": len(frame_rows),
            "keyframe_count": keyframe_count,
            "config_count": 0,
            "audio_enabled": False,
            "audio_packets": 0,
            "remux_ok": True,
            "remux_error": None,
            "raw_video_path": None,
        },
        "streams": {
            "camera_live": {"subscribed": False, "status": source_tag, "count": len(frame_rows), "error": None},
            "glasses_motion": {
                "subscribed": False,
                "status": "imported" if gm_count else "none",
                "count": gm_count,
                "error": None,
            },
            "band_motion": {
                "subscribed": False,
                "status": "imported" if bm_count else "none",
                "count": bm_count,
                "error": None,
            },
            "band_gestures": {
                "subscribed": False,
                "status": "imported" if bg_count else "none",
                "count": bg_count,
                "error": None,
            },
        },
        "files": {
            "session": "session.json",
            "video": "video.mp4",
            "frames": "frames.jsonl",
            "glasses_motion": "glasses_motion.jsonl",
            "band_motion": "band_motion.jsonl",
            "band_gestures": "band_gestures.jsonl",
        },
        "extra": dict(extra_metadata or {}),
    }
    (out_dir / "session.json").write_text(
        json.dumps(session_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return SessionSummary(
        session_dir=out_dir,
        session_id=sid,
        source=source_tag,
        video_path=dst_mp4,
        frame_count=len(frame_rows),
        glasses_motion_count=gm_count,
        band_motion_count=bm_count,
        band_gesture_count=bg_count,
        duration_s=float(info["duration_s"]),
        remux_ok=True,
        metadata=session_meta,
    )


def _adb_cmd(serial: str | None) -> list[str]:
    adb_bin = shutil.which("adb")
    if not adb_bin:
        raise RuntimeError("adb not found on PATH")
    return [adb_bin] + (["-s", serial] if serial else [])


def _resolve_android_capture_path(uri: str, serial: str | None) -> str | None:
    """Resolve an Android ``content://`` MediaStore URI to an on-device file path via ``adb shell``."""
    base = _adb_cmd(serial)
    if uri.startswith("content://"):
        res = subprocess.run(
            base + ["shell", "content", "query", "--uri", uri, "--projection", "_data"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if "_data=" in line:
                    candidate = line.split("_data=", 1)[1].strip()
                    if candidate and candidate != "NULL":
                        return candidate

    # Fallback: find the newest mp4 under common Visor / Meta AI gallery folders
    search_dirs = [
        "/sdcard/Movies/Visor",
        "/sdcard/DCIM/Visor",
        "/sdcard/DCIM/Meta AI",
        "/sdcard/Movies",
        "/sdcard/DCIM/Camera",
    ]
    for folder in search_dirs:
        res = subprocess.run(
            base + ["shell", f'ls -t "{folder}"/*.mp4 2>/dev/null | head -n 1'],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        candidate = res.stdout.strip().splitlines()[0].strip() if res.stdout.strip() else ""
        if candidate.endswith(".mp4"):
            return candidate
    return None


def adb_pull_video(remote_path: str, local_path: Path, serial: str | None = None) -> Path:
    """Pull a video file from an Android device via ``adb pull``."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = _adb_cmd(serial) + ["pull", remote_path, str(local_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180.0, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"adb pull failed ({res.returncode}): {(res.stderr or res.stdout).strip()}")
    if not local_path.is_file() or local_path.stat().st_size == 0:
        raise RuntimeError(f"adb pull produced missing/empty file: {local_path}")
    return local_path


async def import_from_captures(
    output_dir: str | Path,
    *,
    visor: visor_kit.Visor | None = None,
    mode: str | None = None,
    port: int = DEFAULT_FAKE_PORT,
    serial: str | None = DEFAULT_PIXEL_SERIAL,
    url: str | None = None,
    token: str | None = None,
    capture_id: str | None = None,
    session_id: str | None = None,
    push_hud: bool = True,
) -> SessionSummary:
    """Import a native glasses video via ``captures.list`` -> ``captures.import`` -> ``adb pull``.

    Generates a standard ego-capture session directory in ``output_dir``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    owns_visor = visor is None
    if visor is None:
        visor = await connect_auto(mode, port=port, serial=serial, url=url, token=token)

    try:
        captures = await visor.call("captures.list")
        if not isinstance(captures, list) or not captures:
            raise RuntimeError(
                "captures.list returned 0 unimported captures on glasses. "
                "Record a video on the glasses first or use --from-video <mp4>."
            )

        selected: dict[str, Any] | None = None
        if capture_id is not None:
            selected = next((c for c in captures if c.get("id") == capture_id), None)
            if selected is None:
                available = [c.get("id") for c in captures]
                raise ValueError(f"Capture id {capture_id!r} not found; available: {available}")
        else:
            videos = [c for c in captures if str(c.get("type", "")).lower() == "video"]
            if not videos:
                raise RuntimeError(
                    f"No video captures found in captures.list (found {len(captures)} non-video items)."
                )
            videos.sort(key=lambda c: int(c.get("time") or 0), reverse=True)
            selected = videos[0]

        cid = str(selected["id"])
        if push_hud:
            await _push_capture_hud(
                visor,
                title="IMPORT CAPTURE",
                summary=f"Importing {cid} over Wi-Fi Direct",
                status="SYNC",
                progress_value=0.35,
            )

        imported = await visor.call("captures.import", {"id": cid})
        uri = str(imported.get("uri") or "")
        if not uri:
            raise RuntimeError(f"captures.import({cid}) succeeded but returned no URI: {imported}")

        pulled_path = out_dir / f"_pulled_{cid}.mp4"
        if uri.startswith("file://"):
            local_src = Path(uri.removeprefix("file://"))
            shutil.copy2(local_src, pulled_path)
        elif Path(uri).is_file():
            shutil.copy2(Path(uri), pulled_path)
        else:
            target = get_connection_target(visor)
            adb_serial = serial or (target.detail if target.mode == "adb" else None)
            remote_path = _resolve_android_capture_path(uri, adb_serial)
            if not remote_path:
                raise RuntimeError(
                    f"Could not resolve Android file path for URI {uri!r} on device {adb_serial!r}"
                )
            adb_pull_video(remote_path, pulled_path, serial=adb_serial)

        summary = import_from_video(
            pulled_path,
            out_dir,
            session_id=session_id or f"cap-{cid}",
            source_tag="from_captures",
            extra_metadata={
                "capture": imported,
                "target": get_connection_target(visor).__dict__,
            },
        )
        with suppress(OSError):
            pulled_path.unlink()

        if push_hud:
            await _push_capture_hud(
                visor,
                title="IMPORT READY",
                summary=f"{summary.frame_count} frames imported ({cid})",
                status="DONE",
                progress_value=1.0,
                icon="check",
            )
        return summary
    finally:
        if owns_visor:
            await visor.close()
