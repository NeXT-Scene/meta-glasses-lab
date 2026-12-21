"""Mission Control FastAPI server for Mnesis EgoWear OS.

Aggregates hardware diagnostics, triggers the five showcase apps against
FakeVisor (:8099) or physical ADB/network Visor targets, runs live Mnesis Bee
transcript extraction, simulates robotics overload and 4DGS viewpoint steps,
and mounts the Phidias Design Showcase at /design-showcase.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from visor_kit import VisorError
from visor_kit.layout import (
    RED,
    card,
    chart,
    column,
    header,
    layout,
    progress,
    stat,
    text,
)
from visor_kit.layout import (
    field as layout_field,
)

LOGGER = logging.getLogger("mission_control")

REPO_ROOT = Path(__file__).resolve().parents[2]
APPS_DIR = REPO_ROOT / "apps"
STATIC_DIR = Path(__file__).resolve().parent / "static"
DESIGN_SHOWCASE_DIR = APPS_DIR / "design-showcase"
DEFAULT_VISOR_PORT = int(os.environ.get("VISOR_PORT", "8099"))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.spatial_ai.server import app as spatial_app  # noqa: E402


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------


class TargetRequest(BaseModel):
    """Target connection configuration for Visor RPC pushes."""

    target: Literal["fake", "adb", "network"] = "fake"
    port: int = Field(default=DEFAULT_VISOR_PORT, ge=1, le=65535)
    serial: str | None = None
    url: str | None = None
    token: str | None = None
    mode: str | None = None


class BeeIngestRequest(TargetRequest):
    """Request payload for real-time Mnesis Bee transcript ingestion."""

    text: str = Field(..., min_length=1, description="Chinese or English conversation transcript")
    mute: bool = False
    push_to_glasses: bool = True


class RoboticsOverloadRequest(TargetRequest):
    """Request payload for triggering a robotics joint overload alert."""

    arm: str = "right"
    joint: str = "J3"
    torque_nm: float = 18.6
    temp_c: float = 74.2


class GsplatStepRequest(TargetRequest):
    """Request payload for advancing a 4DGS spherical scan sector."""

    sharpness: float = Field(default=142.0, ge=0.0)
    angular_velocity_dps: float = Field(default=18.5, ge=0.0)
    reset: bool = False


class DisplayPushRequest(TargetRequest):
    """Request payload for instant text/card/prompter/notify push to Meta Display."""

    text: str = Field(..., min_length=1, description="Content to push to Display")
    title: str | None = None
    channel: Literal["hud", "prompter", "card", "notify"] = "hud"
    speak: bool = False
    buzz: bool = True


class LocalMpsRunRequest(TargetRequest):
    """Request payload for launching an offline Local MPS reconstruction job."""

    source_type: Literal["tum", "session", "video"] = "tum"
    tum_sequence: str | None = "freiburg1_desk"
    session_dir: str | None = None
    video_path: str | None = None
    imu_path: str | None = None
    backend: Literal["auto", "da3", "colmap", "hybrid", "da3-base+pycolmap_ba", "pi3", "mapanything"] = "auto"
    stride: int = Field(default=8, ge=1, le=60)
    max_frames: int = Field(default=120, ge=5, le=600)
    no_hands: bool = False
    no_blur: bool = False
    output_dir: str | None = None
    push_to_glasses: bool = True


# ---------------------------------------------------------------------------
# Dynamic Module Loader (bridges hyphenated app directories cleanly)
# ---------------------------------------------------------------------------


def _load_app_module(app_dir_name: str, module_name: str = "app") -> Any | None:
    """Load a Python module from apps/<app_dir_name>/<module_name>.py if present."""
    app_dir = APPS_DIR / app_dir_name
    target_file = app_dir / f"{module_name}.py"
    if not target_file.is_file():
        return None
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    qual_name = f"_mc_{app_dir_name.replace('-', '_')}_{module_name}"
    if qual_name in sys.modules:
        return sys.modules[qual_name]
    spec = importlib.util.spec_from_file_location(qual_name, target_file)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[qual_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Visor Connection Helper (uses apps.shared.connector when available)
# ---------------------------------------------------------------------------


async def connect_visor(req: TargetRequest) -> Any:
    """Connect to Visor via shared connector or visor_kit fallback."""
    try:
        from apps.shared.connector import connect_auto  # type: ignore

        return await connect_auto(
            mode=req.target,
            port=req.port,
            serial=req.serial,
            url=req.url,
            token=req.token,
        )
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        LOGGER.debug("Falling back to direct visor_kit connector: %s", exc)
        import visor_kit

        if req.target == "adb":
            return await visor_kit.connect_adb(req.serial)
        if req.target == "network":
            if not req.url or not req.token:
                raise ValueError("network target requires url and token")
            return await visor_kit.connect_network(req.url, req.token)
        return await visor_kit.connect_fake(req.port)


async def _safe_visor_call(visor: Any, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Invoke a Visor RPC method and capture structured result or error."""
    try:
        res = await visor.call(method, params or {})
        return {"method": method, "ok": True, "result": res}
    except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
        return {"method": method, "ok": False, "error": str(exc)}


def _truncate_hud_line(text_val: str, limit: int = 40) -> str:
    """Ensure HUD text respects the <=40 character optical design rule."""
    clean = " ".join(text_val.split())
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)] + "…"


# ---------------------------------------------------------------------------
# Stateful Demo Simulators (for robotics-overload & gsplat-step continuity)
# ---------------------------------------------------------------------------


@dataclass
class LocalMpsJob:
    """Tracks an asynchronous Local MPS subprocess job."""

    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    backend: str
    source_label: str
    output_dir: str
    command: list[str]
    target_req: TargetRequest
    push_to_glasses: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    finished_at: str | None = None
    returncode: int | None = None
    rrd_path: str | None = None
    ate_rmse_m: float | None = None
    point_count: int | None = None
    frame_count: int | None = None
    hand_frame_count: int | None = None
    validation_ok: bool | None = None
    summary: dict[str, Any] | None = None
    error: str | None = None
    glasses_push: dict[str, Any] | None = None
    task: asyncio.Task[None] | None = None


@dataclass
class MissionState:
    """In-memory mission control telemetry for interactive demos."""

    gsplat_sector_idx: int = 0
    gsplat_visited: set[int] = field(default_factory=set)
    robotics_overload_count: int = 0
    last_push: dict[str, Any] | None = None
    local_mps_jobs: dict[str, LocalMpsJob] = field(default_factory=dict)


STATE = MissionState()

PERCEPTION_PYTHON = REPO_ROOT / ".venv-perception" / "bin" / "python"
LOCAL_MPS_APP = APPS_DIR / "local-mps" / "app.py"
LOCAL_MPS_STAGE_MARKERS: tuple[tuple[str, str], ...] = (
    ("ingest", "cache/ingest.json"),
    ("calib", "cache/calib.json"),
    ("geometry", "cache/geometry_meta.json"),
    ("scale_gravity", "cache/scale_gravity.json"),
    ("points", "cache/points_summary.json"),
    ("sync", "cache/sync.json"),
    ("hands", "cache/hands_summary.json"),
    ("privacy", "cache/privacy.json"),
    ("export_aria", "mps/slam/closed_loop_trajectory.csv"),
    ("pat_verify", "cache/pat_verify.json"),
    ("rerun_rrd", "local_mps.rrd"),
)


def _inspect_local_mps_stages(output_dir: str, status: str) -> dict[str, Any]:
    """Infer Local MPS stage completion from per-stage cache artifacts."""
    out = Path(output_dir)
    completed: list[str] = []
    for stage_name, rel_marker in LOCAL_MPS_STAGE_MARKERS:
        if (out / rel_marker).exists():
            completed.append(stage_name)
    total = len(LOCAL_MPS_STAGE_MARKERS)
    if status == "succeeded":
        current = "done"
        pct = 100
    elif status == "failed":
        current = completed[-1] if completed else "failed"
        pct = round(len(completed) / total * 100)
    elif status == "queued":
        current = "queued"
        pct = 0
    else:
        remaining = [name for name, _ in LOCAL_MPS_STAGE_MARKERS if name not in completed]
        current = remaining[0] if remaining else "finalizing"
        pct = round(len(completed) / total * 100)
    return {
        "completed": completed,
        "completed_count": len(completed),
        "total": total,
        "current": current,
        "progress_pct": pct,
    }


def _build_local_mps_command(req: LocalMpsRunRequest, output_dir: str) -> tuple[list[str], str]:
    """Build subprocess argv for apps/local-mps/app.py."""
    python_bin = str(PERCEPTION_PYTHON if PERCEPTION_PYTHON.is_file() else Path(sys.executable))
    cmd = [python_bin, str(LOCAL_MPS_APP)]
    if req.source_type == "tum":
        seq = (req.tum_sequence or "freiburg1_desk").strip()
        cmd.extend(["--tum", seq])
        label = f"TUM:{seq}"
    elif req.source_type == "session":
        if not req.session_dir or not req.session_dir.strip():
            raise HTTPException(status_code=422, detail="session_dir is required when source_type='session'")
        cmd.extend(["--session", req.session_dir.strip()])
        label = f"session:{Path(req.session_dir.strip()).name}"
    else:
        if not req.video_path or not req.video_path.strip():
            raise HTTPException(status_code=422, detail="video_path is required when source_type='video'")
        cmd.extend(["--video", req.video_path.strip()])
        if req.imu_path and req.imu_path.strip():
            cmd.extend(["--imu", req.imu_path.strip()])
        label = f"video:{Path(req.video_path.strip()).name}"

    cmd.extend(
        [
            "--output-dir",
            output_dir,
            "--backend",
            req.backend,
            "--stride",
            str(req.stride),
            "--max-frames",
            str(req.max_frames),
        ]
    )
    if req.no_hands:
        cmd.append("--no-hands")
    if req.no_blur:
        cmd.append("--no-blur")
    return cmd, label


def _local_mps_subprocess_env() -> dict[str, str]:
    """Return environment with KMP_DUPLICATE_LIB_OK and mnesis-models cache roots."""
    models_cache = str(Path.home() / ".cache" / "mnesis-models")
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["HF_HOME"] = models_cache
    env["TORCH_HOME"] = models_cache
    return env


def _parse_local_mps_stdout(stdout_text: str) -> dict[str, Any] | None:
    """Extract JSON summary printed by apps/local-mps/app.py from stdout."""
    text_s = stdout_text.strip()
    if not text_s:
        return None
    try:
        parsed = json.loads(text_s)
        if isinstance(parsed, dict):
            return parsed.get("summary") if isinstance(parsed.get("summary"), dict) else parsed
    except json.JSONDecodeError:
        pass
    # Fallback: locate last JSON object block in mixed log stdout
    idx = text_s.rfind('{"summary"')
    if idx != -1:
        try:
            parsed = json.loads(text_s[idx:])
            if isinstance(parsed, dict) and isinstance(parsed.get("summary"), dict):
                return parsed["summary"]
        except json.JSONDecodeError:
            pass
    return None


async def _push_local_mps_result(job: LocalMpsJob) -> dict[str, Any]:
    """Push <=40-char completion HUD & Briefing Card to the selected Visor target."""
    if not job.push_to_glasses:
        return {"pushed": False, "skipped": True}
    try:
        visor = await connect_visor(job.target_req)
    except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
        return {"pushed": False, "error": str(exc)}

    calls: list[dict[str, Any]] = []
    try:
        if job.status == "succeeded":
            ate_part = f"ATE {job.ate_rmse_m:.2f}m" if job.ate_rmse_m is not None else "Tier-2"
            pts_str = str(job.point_count or 0)
            frames_str = str(job.frame_count or 0)
            line1 = _truncate_hud_line(f"Local MPS · {ate_part}", 22)
            line2 = _truncate_hud_line(f"{frames_str}帧 · {pts_str}点", 16)
            line3 = "PAT就绪 .rrd已出" if job.rrd_path else "重建完成"
            calls.append(
                await _safe_visor_call(
                    visor,
                    "display.cards.set",
                    card(
                        "local-mps",
                        "Local MPS",
                        header("Local MPS 完成", icon="sparkles"),
                        stat(ate_part, f"{frames_str} 帧 · {pts_str} 点"),
                        progress(1.0, color="#009914"),
                        layout_field("后端", job.backend),
                        icon="sparkles",
                    ),
                )
            )
            calls.append(
                await _safe_visor_call(
                    visor,
                    "display.layout.show",
                    layout(
                        column(
                            text(line1, style="title", color="#D8794F", max_lines=1),
                            text(line2, style="heading", color="#F4F0E7", max_lines=1),
                            text(line3, style="meta", color="#009914", max_lines=1),
                            gap=12,
                            padding=24,
                        )
                    ),
                )
            )
            calls.append(await _safe_visor_call(visor, "band.buzz", {"durationMs": 120, "strength": 180}))
        else:
            calls.append(
                await _safe_visor_call(
                    visor,
                    "display.layout.show",
                    layout(
                        column(
                            text("Local MPS 失败", style="title", color=RED, max_lines=1),
                            text(_truncate_hud_line(job.error or "执行异常", 22), style="heading", color="#F4F0E7", max_lines=1),
                            text("请查看中控日志", style="meta", color="#857C6E", max_lines=1),
                            gap=12,
                            padding=24,
                        )
                    ),
                )
            )
            calls.append(await _safe_visor_call(visor, "band.buzz", {"durationMs": 220, "strength": 220}))
        return {"pushed": True, "calls": calls}
    finally:
        await visor.close()


async def _execute_local_mps_job(job: LocalMpsJob) -> None:
    """Run Local MPS subprocess asynchronously and update job status + Visor push."""
    job.status = "running"
    try:
        proc = await asyncio.create_subprocess_exec(
            *job.command,
            cwd=str(REPO_ROOT),
            env=_local_mps_subprocess_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        stdout_s = stdout_b.decode("utf-8", errors="replace")
        stderr_s = stderr_b.decode("utf-8", errors="replace")
        job.returncode = proc.returncode
        if proc.returncode == 0:
            summary = _parse_local_mps_stdout(stdout_s) or {}
            job.summary = summary
            job.backend = str(summary.get("backend_used") or job.backend)
            job.rrd_path = summary.get("rrd_path")
            if not job.rrd_path and (Path(job.output_dir) / "local_mps.rrd").is_file():
                job.rrd_path = str(Path(job.output_dir) / "local_mps.rrd")
            job.ate_rmse_m = summary.get("tum_ate_rmse_m")
            job.point_count = summary.get("point_count")
            job.frame_count = summary.get("frame_count")
            job.hand_frame_count = summary.get("hand_frame_count")
            job.validation_ok = summary.get("validation_ok")
            job.status = "succeeded"
        else:
            err_tail = (stderr_s.strip() or stdout_s.strip() or f"exit code {proc.returncode}")[-500:]
            job.error = err_tail
            job.status = "failed"
    except (OSError, ValueError, RuntimeError) as exc:
        job.error = str(exc)
        job.status = "failed"
    finally:
        job.finished_at = datetime.now(UTC).isoformat()
        job.glasses_push = await _push_local_mps_result(job)


def _serialize_local_mps_job(job: LocalMpsJob) -> dict[str, Any]:
    """Serialize a LocalMpsJob with live stage progress for API responses."""
    return {
        "ok": job.status != "failed",
        "job_id": job.job_id,
        "status": job.status,
        "backend": job.backend,
        "source": job.source_label,
        "output_dir": job.output_dir,
        "rrd_path": job.rrd_path,
        "ate_rmse_m": job.ate_rmse_m,
        "point_count": job.point_count,
        "frame_count": job.frame_count,
        "hand_frame_count": job.hand_frame_count,
        "validation_ok": job.validation_ok,
        "stages": _inspect_local_mps_stages(job.output_dir, job.status),
        "error": job.error,
        "glasses_push": job.glasses_push,
        "created_at": job.created_at,
        "finished_at": job.finished_at,
    }


# ---------------------------------------------------------------------------
# Hardware & Service Probes
# ---------------------------------------------------------------------------


def _probe_http(url: str, timeout: float = 1.2) -> dict[str, Any]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {"online": resp.status == 200, "status_code": resp.status, "url": url}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"online": False, "error": str(exc), "url": url}


def _probe_adb() -> dict[str, Any]:
    adb_bin = shutil.which("adb")
    if not adb_bin:
        sdk_adb = Path.home() / "Library/Android/sdk/platform-tools/adb"
        if sdk_adb.is_file():
            adb_bin = str(sdk_adb)
    if not adb_bin:
        return {"available": False, "adb_bin": None, "devices": [], "error": "adb not found"}
    try:
        out = subprocess.run(
            [adb_bin, "devices", "-l"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        devices = []
        for line in out.stdout.splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            devices.append({"serial": parts[0], "state": parts[1] if len(parts) > 1 else "unknown", "raw": line})
        return {"available": True, "adb_bin": adb_bin, "devices": devices}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "adb_bin": adb_bin, "devices": [], "error": str(exc)}


def _probe_visor_adb_ready(adb_info: dict[str, Any]) -> dict[str, Any]:
    """Check whether a connected ADB phone has Visor installed and developer socket listening."""
    devices = [d for d in (adb_info.get("devices") or []) if d.get("state") == "device"]
    adb_bin = adb_info.get("adb_bin")
    preferred = next((d["serial"] for d in devices if d.get("serial") == "3A231FDJG0008A"), None)
    serial = preferred or (devices[0]["serial"] if devices else None)

    if not adb_bin or not serial:
        return {
            "ready": False,
            "device_connected": False,
            "serial": None,
            "visor_installed": False,
            "developer_mode_listening": False,
            "status_label": "未检测到已授权的 Pixel 8 Pro ADB 设备",
            "guidance": "请用 USB 数据线连接 Pixel 8 Pro 并允许 USB 调试，或使用 FakeVisor (:8099)。",
        }

    visor_installed = False
    dev_listening = False
    try:
        pkg = subprocess.run(
            [adb_bin, "-s", serial, "shell", "pm", "list", "packages", "com.macedonga.visor"],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        visor_installed = "com.macedonga.visor" in (pkg.stdout or "")
    except (OSError, subprocess.SubprocessError) as exc:
        LOGGER.debug("ADB pm check failed: %s", exc)

    if visor_installed:
        try:
            sock = subprocess.run(
                [adb_bin, "-s", serial, "shell", "grep", "-a", "visor-kit", "/proc/net/unix"],
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
            dev_listening = "visor-kit" in (sock.stdout or "")
        except (OSError, subprocess.SubprocessError) as exc:
            LOGGER.debug("ADB socket check failed: %s", exc)

    ready = bool(serial and visor_installed and dev_listening)
    if ready:
        label = "真机就绪：发送即现眼镜镜片"
        guidance = f"已检测到 {serial} 上 Visor Developer mode (localabstract:visor-kit) 正在监听。"
    elif visor_installed:
        label = "Visor 未开启 Developer mode"
        guidance = "请在 Pixel 8 Pro 打开 Visor → 登录配对 → 设置 → 高级 → 开启 Developer mode"
    else:
        label = "Pixel 8 Pro 未安装 Visor"
        guidance = "请先向 Pixel 8 Pro 安装 Visor Release APK，再打开配对并开启 Developer mode。"

    return {
        "ready": ready,
        "device_connected": True,
        "serial": serial,
        "visor_installed": visor_installed,
        "developer_mode_listening": dev_listening,
        "status_label": label,
        "guidance": guidance,
    }


def _probe_ollama() -> dict[str, Any]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name") for m in payload.get("models", [])]
            return {"online": True, "models": models}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"online": False, "models": [], "error": str(exc)}


def _probe_midi() -> dict[str, Any]:
    """Probe local CoreMIDI / USB audio & camera devices on macOS."""
    if sys.platform != "darwin":
        return {"available": False, "audio_devices": [], "relevant_usb": [], "note": "non-macOS host"}
    keywords = ("midi", "keystation", "mpk", "m-audio", "akai", "roland", "korg", "novation", "flow", "brio", "pixel", "meta", "ray-ban", "oakley")
    audio_names: list[str] = []
    relevant_hits: list[str] = []

    def _add_hit(name: str) -> None:
        clean = name.strip()
        if clean and clean not in relevant_hits:
            relevant_hits.append(clean)

    try:
        proc = subprocess.run(
            ["system_profiler", "SPAudioDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            for section in data.get("SPAudioDataType", []):
                for item in section.get("_items", []):
                    name = str(item.get("_name") or "").strip()
                    if name:
                        audio_names.append(name)
                        if any(k in name.lower() for k in keywords):
                            _add_hit(name)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        LOGGER.debug("SPAudioDataType probe failed: %s", exc)

    try:
        ioreg = subprocess.run(
            ["ioreg", "-p", "IOUSB", "-l", "-w", "0"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if ioreg.returncode == 0 and ioreg.stdout:
            current: dict[str, str] = {}
            usb_entries: list[dict[str, str]] = []
            for line in ioreg.stdout.splitlines():
                if "+-o " in line:
                    if current.get("product") or current.get("vendor"):
                        usb_entries.append(current)
                    current = {}
                for key, field_name in (('"USB Product Name"', "product"), ('"USB Vendor Name"', "vendor")):
                    if f"{key} =" in line:
                        current[field_name] = line.split("=", 1)[1].strip().strip('"')
            if current.get("product") or current.get("vendor"):
                usb_entries.append(current)
            for entry in usb_entries:
                combined = f"{entry.get('vendor', '')} {entry.get('product', '')}".strip()
                if combined and any(k in combined.lower() for k in keywords):
                    _add_hit(combined)
    except (OSError, subprocess.SubprocessError) as exc:
        LOGGER.debug("ioreg IOUSB probe failed: %s", exc)

    return {"available": True, "audio_devices": audio_names, "relevant_usb": relevant_hits}


def _load_doctor_report() -> dict[str, Any] | None:
    """Invoke tools/doctor.py run_all_checks() if available."""
    doctor_path = REPO_ROOT / "tools" / "doctor.py"
    if not doctor_path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("_mc_tools_doctor", doctor_path)
        if spec is None or spec.loader is None:
            return None
        doctor_mod = sys.modules.get("_mc_tools_doctor")
        if doctor_mod is None:
            doctor_mod = importlib.util.module_from_spec(spec)
            sys.modules["_mc_tools_doctor"] = doctor_mod
            spec.loader.exec_module(doctor_mod)
        for fn_name in ("run_all_checks", "run_diagnostics", "collect_diagnostics", "diagnose"):
            fn = getattr(doctor_mod, fn_name, None)
            if callable(fn):
                res = fn()
                if isinstance(res, dict):
                    return res
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        LOGGER.debug("tools.doctor unavailable: %s", exc)
    return None


async def _collect_status(port: int = DEFAULT_VISOR_PORT) -> dict[str, Any]:
    """Aggregate hardware, FakeVisor, glasses.status, Ollama, and MIDI diagnostics."""
    display_url = f"http://127.0.0.1:{port}/display"
    fake_http, adb_info, ollama_info, midi_info, doctor_report = await asyncio.gather(
        asyncio.to_thread(_probe_http, display_url),
        asyncio.to_thread(_probe_adb),
        asyncio.to_thread(_probe_ollama),
        asyncio.to_thread(_probe_midi),
        asyncio.to_thread(_load_doctor_report),
    )

    glasses_status: dict[str, Any] | None = None
    visor_rpc_ok = False
    visor_error: str | None = None
    if fake_http.get("online"):
        try:
            visor = await asyncio.wait_for(connect_visor(TargetRequest(target="fake", port=port)), timeout=2.5)
            try:
                glasses_status = await asyncio.wait_for(visor.call("glasses.status"), timeout=2.0)
                visor_rpc_ok = True
            finally:
                await visor.close()
        except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
            visor_error = str(exc)

    visor_adb_ready = await asyncio.to_thread(_probe_visor_adb_ready, adb_info)
    adb_glasses_status: dict[str, Any] | None = None
    if visor_adb_ready.get("ready") and visor_adb_ready.get("serial"):
        try:
            adb_visor = await asyncio.wait_for(
                connect_visor(TargetRequest(target="adb", serial=visor_adb_ready["serial"])),
                timeout=2.5,
            )
            try:
                adb_glasses_status = await asyncio.wait_for(adb_visor.call("glasses.status"), timeout=2.0)
            finally:
                await adb_visor.close()
        except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
            LOGGER.debug("ADB glasses.status probe skipped: %s", exc)

    apps_available = {
        name: (APPS_DIR / name / "app.py").is_file()
        for name in ("robotics-cockpit", "gsplat-scanner", "vision-copilot", "mnesis-bee", "fun-lab")
    }

    return {
        "ok": True,
        "timestamp": datetime.now(UTC).isoformat(),
        "fake_visor": {
            "port": port,
            "display_url": display_url,
            "http_online": bool(fake_http.get("online")),
            "rpc_online": visor_rpc_ok,
            "error": visor_error or fake_http.get("error"),
        },
        "glasses_status": glasses_status,
        "adb_glasses_status": adb_glasses_status,
        "adb": adb_info,
        "visor_adb_ready": visor_adb_ready,
        "ollama": ollama_info,
        "midi_usb": midi_info,
        "apps_available": apps_available,
        "design_showcase_ready": (DESIGN_SHOWCASE_DIR / "index.html").is_file(),
        "doctor_report": doctor_report,
    }


# ---------------------------------------------------------------------------
# App Dispatchers & Service Adapters
# ---------------------------------------------------------------------------


SUPPORTED_APPS = ("robotics-cockpit", "gsplat-scanner", "vision-copilot", "mnesis-bee", "fun-lab")


async def _run_app_demo(app_name: str, req: TargetRequest) -> dict[str, Any]:
    """Run one of the 5 demo apps against Visor, preferring real app CLIs/modules."""
    if app_name not in SUPPORTED_APPS:
        raise HTTPException(status_code=404, detail=f"Unknown app: {app_name}")

    app_mod = _load_app_module(app_name, "app")

    # Prefer executing the real app CLI `--demo` on fake/adb/network when present
    app_py = APPS_DIR / app_name / "app.py"
    if app_mod is not None and app_py.is_file():
        cmd = [sys.executable, str(app_py), "--demo", "--port", str(req.port)]
        if app_name in ("robotics-cockpit", "gsplat-scanner"):
            if req.target == "adb":
                cmd.extend(["--adb", req.serial] if req.serial else ["--adb"])
            elif req.target == "network" and req.url:
                cmd.extend(["--network", req.url])
                if req.token:
                    cmd.extend(["--token", req.token])
        else:
            cmd.extend(["--transport", req.target])
            if req.target == "adb" and req.serial:
                cmd.extend(["--serial", req.serial])
            elif req.target == "network" and req.url:
                cmd.extend(["--url", req.url])
                if req.token:
                    cmd.extend(["--token", req.token])
        if app_name == "fun-lab":
            cmd.extend(["--mode", req.mode or "stage"])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(REPO_ROOT),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=15.0)
        except TimeoutError as exc:
            proc.kill()
            await proc.communicate()
            raise HTTPException(status_code=504, detail=f"{app_name} demo timed out") from exc
        stdout_s = stdout_b.decode("utf-8", errors="replace").strip()
        stderr_s = stderr_b.decode("utf-8", errors="replace").strip()
        if proc.returncode == 0:
            payload = {
                "app": app_name,
                "via": "cli",
                "returncode": proc.returncode,
                "stdout": stdout_s[-2000:],
            }
            STATE.last_push = payload
            return {"ok": True, **payload}
        raise HTTPException(
            status_code=502,
            detail=f"{app_name} failed (code {proc.returncode}): {stderr_s or stdout_s}",
        )

    # Built-in visor_kit Phidias adapter fallback when an app module isn't present
    return await _fallback_push_app_demo(app_name, req)


async def _fallback_push_app_demo(app_name: str, req: TargetRequest) -> dict[str, Any]:
    """Push Phidias-compliant Briefing card + 600x600 HUD layout directly via visor_kit."""
    specs: dict[str, dict[str, Any]] = {
        "robotics-cockpit": {
            "id": "robotics-cockpit",
            "title": "AIRBOT 双臂遥操",
            "icon": "activity",
            "hud": [
                text("AIRBOT · EPISODE #12", style="title", color="#D8794F", max_lines=1),
                text("REC 00:42 · J3 62% 正常", style="heading", color="#F4F0E7", max_lines=1),
                text("捏合启停 · 左右滑存弃", style="meta", color="#857C6E", max_lines=1),
            ],
            "card": card(
                "robotics-cockpit",
                "AIRBOT 遥操",
                header("AIRBOT 双臂状态", icon="activity"),
                stat("62%", "峰值关节负载"),
                progress(0.62, color="#D8794F"),
                layout_field("Episode", "#12 · 录制中"),
                icon="activity",
            ),
            "buzz": "short",
        },
        "gsplat-scanner": {
            "id": "gsplat-scanner",
            "title": "4DGS 空间扫描",
            "icon": "camera",
            "hud": [
                text("4DGS · 14/36 扇区", style="title", color="#D8794F", max_lines=1),
                text("建议右移 +15° 补扫", style="heading", color="#F4F0E7", max_lines=1),
                text("清晰度 142 · 角速正常", style="meta", color="#857C6E", max_lines=1),
            ],
            "card": card(
                "gsplat-scanner",
                "4DGS 扫描",
                header("36 扇区球面覆盖", icon="camera"),
                stat("39%", "14 / 36 扇区"),
                progress(14 / 36, color="#36545C"),
                chart([72, 85, 91, 88, 94]),
                icon="camera",
            ),
            "buzz": "short",
        },
        "vision-copilot": {
            "id": "vision-copilot",
            "title": "第一视角识物",
            "icon": "eye",
            "hud": [
                text("VISION · 空间记忆", style="title", color="#D8794F", max_lines=1),
                text("示波器探头 · 10x", style="heading", color="#F4F0E7", max_lines=1),
                text("工作台右侧 · 2m 前", style="meta", color="#F4F0E7", max_lines=1),
            ],
            "card": card(
                "vision-copilot",
                "空间识物",
                header("第一视角识别", icon="eye"),
                layout_field("目标", "示波器探头 10x"),
                layout_field("位置", "实验台右侧抽屉"),
                icon="eye",
            ),
            "buzz": None,
        },
        "mnesis-bee": {
            "id": "mnesis-bee",
            "title": "Mnesis Bee 记忆",
            "icon": "bell",
            "hud": [
                text("BEE · 主动记忆", style="title", color="#D8794F", max_lines=1),
                text("周四 15:00 评审", style="heading", color="#F4F0E7", max_lines=1),
                text("捏合确认归档 · 零录音", style="meta", color="#857C6E", max_lines=1),
            ],
            "card": card(
                "mnesis-bee",
                "Bee 记忆",
                header("对话主动提炼", icon="bell"),
                layout_field("日程", "周四 15:00 设计评审"),
                layout_field("待办", "同步 AIRBOT 权重"),
                icon="bell",
            ),
            "buzz": "short",
        },
        "fun-lab": {
            "id": "fun-lab",
            "title": f"Fun Lab · {req.mode or 'stage'}",
            "icon": "music",
            "hud": [
                text("STAGE MIDI · 118 BPM", style="title", color="#D8794F", max_lines=1),
                text("Cmaj7 → Am7 → Fmaj7", style="heading", color="#F4F0E7", max_lines=1),
                text("副歌第 3 拍切入", style="meta", color="#857C6E", max_lines=1),
            ],
            "card": card(
                "fun-lab",
                "舞台提词 HUD",
                header("CoreMIDI 舞台节拍", icon="music"),
                stat("118 BPM", "FLOW 8 · Cmaj7"),
                layout_field("模式", req.mode or "stage"),
                icon="music",
            ),
            "buzz": "short",
        },
    }

    spec = specs[app_name]
    try:
        visor = await connect_visor(req)
    except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Cannot connect to Visor ({req.target}): {exc}") from exc

    calls: list[dict[str, Any]] = []
    try:
        calls.append(await _safe_visor_call(visor, "display.cards.set", spec["card"]))
        calls.append(
            await _safe_visor_call(
                visor,
                "display.layout.show",
                layout(column(*spec["hud"], gap=12, padding=24)),
            )
        )
        if spec.get("buzz"):
            calls.append(await _safe_visor_call(visor, "band.buzz", {"durationMs": 120, "strength": 180}))
    finally:
        await visor.close()

    payload = {"app": app_name, "via": "mission-control-adapter", "rpc_calls": calls}
    STATE.last_push = payload
    return {"ok": True, **payload}


# ---------------------------------------------------------------------------
# Mnesis Bee Extractor Adapter
# ---------------------------------------------------------------------------


def _fallback_extract_bee(transcript: str) -> dict[str, Any]:
    """Zero-dependency bilingual extractor fallback aligned with Mnesis Bee schema."""
    lines = [ln.strip() for ln in re.split(r"[\n。！？!?]+", transcript) if ln.strip()]
    todos: list[dict[str, str]] = []
    events: list[dict[str, str]] = []
    recommendations: list[dict[str, str]] = []
    people: list[dict[str, str]] = []

    todo_kw = ("记得", "别忘", "待办", "todo", "remind", "send", "准备", "同步", "买", "check", "update")
    event_kw = ("周", "明天", "后天", "点", "会议", "评审", "dinner", "meeting", "tomorrow", "friday", "pm", "am", ":")
    rec_kw = ("推荐", "书", "论文", "paper", "book", "耳机", "相机", "传感器", "probe", "recommend", "不错", "好用")
    person_kw = ("喜欢", "偏好", "过敏", "不喝", "prefer", "likes", "allergic", "drinks")

    for seg in lines:
        low = seg.lower()
        if any(k in low for k in todo_kw):
            todos.append({"task": seg, "priority": "high" if "一定" in seg or "urgent" in low else "normal"})
        if any(k in low for k in event_kw):
            events.append({"title": seg[:48], "when": "待确认时间", "location": "待定"})
        if any(k in low for k in rec_kw):
            recommendations.append({"item": seg[:48], "category": "好物/资料"})
        if any(k in low for k in person_kw):
            people.append({"note": seg, "tag": "preference"})

    if not any((todos, events, recommendations, people)) and lines:
        todos.append({"task": lines[0], "priority": "normal"})

    now_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    ics_blocks = []
    for idx, ev in enumerate(events or [{"title": "Mnesis Bee 跟进事项", "when": "2026-12-03T10:00:00Z"}], start=1):
        summary = ev.get("title", "Mnesis Event").replace("\n", " ")
        ics_blocks.append(
            "\r\n".join(
                [
                    "BEGIN:VCALENDAR",
                    "VERSION:2.0",
                    "PRODID:-//Mnesis Labs//Mnesis Bee//EN",
                    "BEGIN:VEVENT",
                    f"UID:mnesis-bee-{idx}-{now_stamp}@mnesis.local",
                    f"DTSTAMP:{now_stamp}",
                    f"DTSTART:{now_stamp}",
                    f"SUMMARY:{summary}",
                    "END:VEVENT",
                    "END:VCALENDAR",
                ]
            )
        )

    digest_lines = [
        "# Mnesis Bee Daily Memory Digest",
        "- 原始音频留存: **0 bytes (Ephemeral)**",
        f"- 待办事项 ({len(todos)}): " + ("; ".join(t["task"] for t in todos) or "无"),
        f"- 日程邀约 ({len(events)}): " + ("; ".join(e["title"] for e in events) or "无"),
        f"- 好物雷达 ({len(recommendations)}): " + ("; ".join(r["item"] for r in recommendations) or "无"),
        f"- 人物记忆 ({len(people)}): " + ("; ".join(p["note"] for p in people) or "无"),
    ]
    return {
        "ephemeral_audio_bytes": 0,
        "todos": todos,
        "events": events,
        "ics": ics_blocks[0] if ics_blocks else "",
        "recommendations": recommendations,
        "people": people,
        "daily_digest_md": "\n".join(digest_lines),
    }


def _extract_bee_memories(transcript: str) -> tuple[dict[str, Any], str]:
    """Use apps/mnesis-bee/extractor.py when available, else fallback cleanly."""
    ext_mod = _load_app_module("mnesis-bee", "extractor")
    if ext_mod is not None:
        streaming_cls = getattr(ext_mod, "StreamingMemoryExtractor", None)
        if streaming_cls is not None:
            try:
                inst = streaming_cls()
                pack = inst.ingest_transcript(transcript)
                data = pack.to_dict()
                gen_ics = getattr(ext_mod, "generate_ics", None)
                gen_digest = getattr(ext_mod, "generate_daily_digest", None)
                if callable(gen_ics):
                    data["ics"] = gen_ics(pack.events)
                if callable(gen_digest):
                    data["daily_digest_md"] = gen_digest(pack)
                # Normalize contacts -> people alias for Mission Control UI
                data["people"] = data.get("contacts") or []
                return data, f"mnesis-bee.extractor:StreamingMemoryExtractor({pack.provider})"
            except (TypeError, ValueError, RuntimeError, AttributeError) as exc:
                LOGGER.debug("StreamingMemoryExtractor failed: %s", exc)

        for cls_name in ("BeeExtractor", "MemoryExtractor", "MnesisBeeExtractor"):
            cls = getattr(ext_mod, cls_name, None)
            if cls is not None:
                try:
                    inst = cls()
                    for m_name in ("extract", "ingest", "process", "analyze"):
                        m = getattr(inst, m_name, None)
                        if callable(m):
                            res = m(transcript)
                            if hasattr(res, "model_dump"):
                                res = res.model_dump()
                            elif hasattr(res, "__dict__") and not isinstance(res, dict):
                                res = dict(res.__dict__)
                            if isinstance(res, dict):
                                return res, f"mnesis-bee.extractor:{cls_name}.{m_name}"
                except (TypeError, ValueError, RuntimeError, AttributeError) as exc:
                    LOGGER.debug("Extractor class %s failed: %s", cls_name, exc)

    return _fallback_extract_bee(transcript), "mission-control-fallback"


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------


app = FastAPI(
    title="Mnesis Mission Control",
    description="Full-stack control center for Meta Ray-Ban Display & EgoWear OS demos.",
    version="0.1.0",
)

app.mount("/spatial", spatial_app)

app.mount(
    "/design-showcase",
    StaticFiles(directory=str(DESIGN_SHOWCASE_DIR), html=True, check_dir=False),
    name="design-showcase",
)


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    """Serve the Phidias Mission Control web console."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="static/index.html missing")
    return FileResponse(index_file)


@app.get("/api/status")
async def api_status(port: int = DEFAULT_VISOR_PORT) -> JSONResponse:
    """Aggregate hardware diagnostics (USB/ADB/FakeVisor/glasses.status/Ollama/MIDI)."""
    status = await _collect_status(port=port)
    return JSONResponse(status)


@app.post("/api/apps/{app_name}/demo")
async def api_run_app_demo(app_name: str, req: TargetRequest | None = None) -> JSONResponse:
    """Trigger one of the 5 demo apps and push HUD/Briefing card to Visor."""
    body = req or TargetRequest()
    result = await _run_app_demo(app_name, body)
    return JSONResponse(result)


@app.post("/api/display/push")
async def api_display_push(req: DisplayPushRequest) -> JSONResponse:
    """Push instant text directly to Meta Display HUD, prompter, Briefing card, or notification."""
    clean_text = " ".join(req.text.split())
    clean_title = " ".join((req.title or "").split())
    total_chars = len(clean_text) + len(clean_title)
    over_40 = total_chars > 40
    clipped = False
    warning: str | None = None

    try:
        visor = await connect_visor(req)
    except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Cannot connect to Visor ({req.target}): {exc}") from exc

    calls: list[dict[str, Any]] = []
    hud_chars = total_chars
    try:
        if req.channel == "hud":
            title_line = _truncate_hud_line(clean_title or "MNESIS · 即时直投", 14)
            body_budget = max(8, 40 - len(title_line) - 6)
            if len(clean_text) > body_budget:
                clipped = True
                warning = "HUD 单屏限 40 字，已自动裁剪正文（长文本建议改选 prompter 提词器通道）。"
            body_line = _truncate_hud_line(clean_text, body_budget)
            meta_line = "真机直投" if req.target != "fake" else "模拟直投"
            hud_chars = len(title_line) + len(body_line) + len(meta_line)
            calls.append(
                await _safe_visor_call(
                    visor,
                    "display.layout.show",
                    layout(
                        column(
                            text(title_line, style="title", color="#D8794F", max_lines=1),
                            text(body_line, style="heading", color="#F4F0E7", max_lines=2),
                            text(meta_line, style="meta", color="#857C6E", max_lines=1),
                            gap=12,
                            padding=24,
                        )
                    ),
                )
            )
        elif req.channel == "prompter":
            prompter_text = f"{clean_title}\n\n{req.text.strip()}" if clean_title else req.text.strip()
            calls.append(await _safe_visor_call(visor, "display.prompter.show", {"text": prompter_text}))
        elif req.channel == "card":
            card_title = clean_title or "Mnesis 即时卡片"
            calls.append(
                await _safe_visor_call(
                    visor,
                    "display.cards.set",
                    card(
                        "mc-instant-card",
                        card_title,
                        header(card_title, icon="bell"),
                        text(clean_text, style="body", max_lines=5),
                        layout_field("目标", req.target.upper()),
                        icon="bell",
                    ),
                )
            )
        else:
            calls.append(
                await _safe_visor_call(
                    visor,
                    "notify.post",
                    {
                        "id": "mc-instant-notify",
                        "title": clean_title or "Mnesis 即时通知",
                        "text": clean_text,
                    },
                )
            )

        if req.speak:
            calls.append(await _safe_visor_call(visor, "voice.speak", {"text": clean_text}))
        if req.buzz:
            calls.append(await _safe_visor_call(visor, "band.buzz", {"durationMs": 120, "strength": 180}))
    finally:
        await visor.close()

    return JSONResponse(
        {
            "ok": True,
            "target": req.target,
            "channel": req.channel,
            "title": clean_title or None,
            "text": clean_text,
            "char_count": total_chars,
            "hud_chars": hud_chars,
            "over_40_chars": over_40,
            "clipped": clipped,
            "warning": warning,
            "rpc_calls": calls,
        }
    )


@app.post("/api/local-mps/run")
async def api_local_mps_run(req: LocalMpsRunRequest | None = None) -> JSONResponse:
    """Launch an asynchronous Local MPS perception pipeline job in .venv-perception."""
    body = req or LocalMpsRunRequest()
    job_id = uuid.uuid4().hex[:10]
    output_dir = (body.output_dir or f"/tmp/mnesis_local_mps_job_{job_id}").strip()
    cmd, source_label = _build_local_mps_command(body, output_dir)

    job = LocalMpsJob(
        job_id=job_id,
        status="queued",
        backend=body.backend,
        source_label=source_label,
        output_dir=output_dir,
        command=cmd,
        target_req=TargetRequest(
            target=body.target,
            port=body.port,
            serial=body.serial,
            url=body.url,
            token=body.token,
        ),
        push_to_glasses=body.push_to_glasses,
    )
    STATE.local_mps_jobs[job_id] = job
    job.task = asyncio.create_task(_execute_local_mps_job(job))
    return JSONResponse(_serialize_local_mps_job(job))


@app.get("/api/local-mps/status/{job_id}")
async def api_local_mps_status(job_id: str) -> JSONResponse:
    """Return live status, stage progress, metrics, and .rrd path for a Local MPS job."""
    job = STATE.local_mps_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown Local MPS job: {job_id}")
    return JSONResponse(_serialize_local_mps_job(job))


@app.post("/api/bee/ingest")
async def api_bee_ingest(req: BeeIngestRequest) -> JSONResponse:
    """Ingest bilingual conversation text into Mnesis Bee and push reminder card."""
    if req.mute:
        return JSONResponse(
            {
                "ok": True,
                "muted": True,
                "ephemeral_audio_bytes": 0,
                "message": "Mute Zone 已开启：对话未抽取、零落盘。",
                "extracted": {"todos": [], "events": [], "recommendations": [], "people": [], "ics": ""},
            }
        )

    extracted, engine = await asyncio.to_thread(_extract_bee_memories, req.text)

    todos = extracted.get("todos") or extracted.get("tasks") or []
    events = extracted.get("events") or extracted.get("calendar_events") or []
    recommendations = extracted.get("recommendations") or extracted.get("items") or extracted.get("radar") or []
    people = (
        extracted.get("people")
        or extracted.get("contacts")
        or extracted.get("crm")
        or extracted.get("person_memories")
        or []
    )
    ics_text = extracted.get("ics") or extracted.get("ics_content") or ""

    if not ics_text and events:
        ics_text = _fallback_extract_bee(req.text)["ics"]

    summary_line = "已归档记忆"
    if todos:
        t0 = todos[0]
        summary_line = (t0.get("title") or t0.get("task") or str(t0)) if isinstance(t0, dict) else str(t0)
    elif events:
        e0 = events[0]
        summary_line = (e0.get("title") or str(e0)) if isinstance(e0, dict) else str(e0)
    elif recommendations:
        r0 = recommendations[0]
        summary_line = (r0.get("name") or r0.get("item") or str(r0)) if isinstance(r0, dict) else str(r0)
    elif people:
        p0 = people[0]
        summary_line = (
            f"{p0.get('person', '')}: {p0.get('preference', '')}".strip(": ")
            if isinstance(p0, dict)
            else str(p0)
        )

    glasses_push: dict[str, Any] = {"pushed": False}
    if req.push_to_glasses:
        try:
            visor = await connect_visor(req)
            try:
                hud_headline = _truncate_hud_line(summary_line, 24)
                hud_meta = _truncate_hud_line(
                    f"待办{len(todos)} 日程{len(events)} 好物{len(recommendations)}", 30
                )
                calls = [
                    await _safe_visor_call(
                        visor,
                        "display.cards.set",
                        card(
                            "mnesis-bee-live",
                            "Mnesis Bee 提醒",
                            header("Bee 实时记忆抽取", icon="bell"),
                            layout_field("摘要", _truncate_hud_line(summary_line, 20)),
                            layout_field("待办/日程", f"{len(todos)} 项 / {len(events)} 条"),
                            icon="bell",
                        ),
                    ),
                    await _safe_visor_call(
                        visor,
                        "display.layout.show",
                        layout(
                            column(
                                text("BEE · 记忆捕获", style="title", color="#D8794F", max_lines=1),
                                text(hud_headline, style="heading", color="#F4F0E7", max_lines=1),
                                text(hud_meta, style="meta", color="#857C6E", max_lines=1),
                                gap=12,
                                padding=24,
                            )
                        ),
                    ),
                    await _safe_visor_call(visor, "band.buzz", {"durationMs": 120, "strength": 180}),
                ]
                glasses_push = {"pushed": True, "calls": calls}
            finally:
                await visor.close()
        except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
            glasses_push = {"pushed": False, "error": str(exc)}

    return JSONResponse(
        {
            "ok": True,
            "muted": False,
            "engine": engine,
            "ephemeral_audio_bytes": 0,
            "extracted": {
                **extracted,
                "todos": todos,
                "events": events,
                "recommendations": recommendations,
                "people": people,
                "ics": ics_text,
            },
            "glasses_push": glasses_push,
        }
    )


@app.post("/api/robotics/overload")
async def api_robotics_overload(req: RoboticsOverloadRequest | None = None) -> JSONResponse:
    """Trigger robotic arm joint overload alert on Visor HUD + notify + voice + buzz."""
    body = req or RoboticsOverloadRequest()
    STATE.robotics_overload_count += 1

    # Delegate to real robotics-cockpit module when loaded on fake target
    rob_mod = _load_app_module("robotics-cockpit", "app")
    trig_fn = getattr(rob_mod, "trigger_overload_demo", None) if rob_mod is not None else None
    if callable(trig_fn) and body.target == "fake":
        joint_idx = 2
        if body.joint.upper().startswith("J") and body.joint[1:].isdigit():
            joint_idx = max(0, min(5, int(body.joint[1:]) - 1))
        try:
            res = await trig_fn(
                port=body.port,
                arm=body.arm,
                joint_index=joint_idx,
                torque_nm=body.torque_nm,
            )
            return JSONResponse(
                {
                    "ok": True,
                    "via": "robotics-cockpit.app:trigger_overload_demo",
                    "overload_count": STATE.robotics_overload_count,
                    "arm": body.arm,
                    "joint": body.joint,
                    "torque_nm": body.torque_nm,
                    "temp_c": body.temp_c,
                    "result": res,
                }
            )
        except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail=f"Robotics overload failed: {exc}") from exc

    hud_line_1 = _truncate_hud_line(f"WARN {body.arm.upper()} {body.joint} OVERLOAD", 28)
    hud_line_2 = _truncate_hud_line(f"{body.torque_nm:.1f} Nm · {body.temp_c:.1f}°C", 28)
    hud_line_3 = _truncate_hud_line("捏合急停 · 保持安全距离", 28)

    try:
        visor = await connect_visor(body)
    except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Cannot connect to Visor ({body.target}): {exc}") from exc

    calls: list[dict[str, Any]] = []
    try:
        calls.append(
            await _safe_visor_call(
                visor,
                "display.layout.show",
                layout(
                    column(
                        text(hud_line_1, style="title", color=RED, max_lines=1),
                        text(hud_line_2, style="heading", color="#F4F0E7", max_lines=1),
                        text(hud_line_3, style="meta", color="#D8794F", max_lines=1),
                        gap=12,
                        padding=24,
                    )
                ),
            )
        )
        calls.append(
            await _safe_visor_call(
                visor,
                "display.cards.set",
                card(
                    "robotics-overload",
                    "机械臂过载告警",
                    header(f"AIRBOT {body.joint} 过载", icon="alert"),
                    stat(f"{body.torque_nm:.1f} Nm", f"温度 {body.temp_c:.1f}°C"),
                    progress(min(1.0, body.torque_nm / 20.0), color=RED),
                    layout_field("触发次数", str(STATE.robotics_overload_count)),
                    icon="alert",
                ),
            )
        )
        calls.append(
            await _safe_visor_call(
                visor,
                "notify.post",
                {
                    "id": "robotics-overload",
                    "title": f"AIRBOT {body.joint} 过载",
                    "text": f"力矩 {body.torque_nm:.1f}Nm / 温度 {body.temp_c:.1f}°C",
                },
            )
        )
        calls.append(
            await _safe_visor_call(
                visor,
                "voice.speak",
                {"text": f"Warning, {body.arm} arm joint {body.joint} overload at {body.torque_nm:.1f} newton meters."},
            )
        )
        calls.append(await _safe_visor_call(visor, "band.buzz", {"durationMs": 280, "strength": 240}))
    finally:
        await visor.close()

    return JSONResponse(
        {
            "ok": True,
            "overload_count": STATE.robotics_overload_count,
            "arm": body.arm,
            "joint": body.joint,
            "torque_nm": body.torque_nm,
            "temp_c": body.temp_c,
            "rpc_calls": calls,
        }
    )


@app.post("/api/gsplat/step")
async def api_gsplat_step(req: GsplatStepRequest | None = None) -> JSONResponse:
    """Advance one 36-sector spherical scan checkpoint and push 4DGS HUD + card."""
    body = req or GsplatStepRequest()
    if body.reset:
        STATE.gsplat_visited.clear()
        STATE.gsplat_sector_idx = 0

    sector = STATE.gsplat_sector_idx % 36
    STATE.gsplat_visited.add(sector)
    STATE.gsplat_sector_idx = (sector + 1) % 36

    ring = sector // 12  # 0: low (-20°), 1: eye (0°), 2: high (+25°)
    az_deg = (sector % 12) * 30
    next_sector = STATE.gsplat_sector_idx
    next_az_deg = (next_sector % 12) * 30
    next_ring_name = ("仰角", "平视", "俯角")[next_sector // 12]
    coverage = len(STATE.gsplat_visited) / 36.0
    overspeed = body.angular_velocity_dps > 45.0

    hud_title = _truncate_hud_line(f"4DGS · {len(STATE.gsplat_visited)}/36 扇区", 26)
    hud_guide = _truncate_hud_line(
        "请减速! 角速度过高" if overspeed else f"下一视角: {next_ring_name} {next_az_deg}°",
        26,
    )
    hud_meta = _truncate_hud_line(f"清晰度 {body.sharpness:.0f} · 覆盖 {coverage * 100:.0f}%", 28)

    try:
        visor = await connect_visor(body)
    except (VisorError, OSError, TimeoutError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Cannot connect to Visor ({body.target}): {exc}") from exc

    calls: list[dict[str, Any]] = []
    try:
        calls.append(
            await _safe_visor_call(
                visor,
                "display.layout.show",
                layout(
                    column(
                        text(hud_title, style="title", color="#D8794F", max_lines=1),
                        text(hud_guide, style="heading", color=RED if overspeed else "#F4F0E7", max_lines=1),
                        text(hud_meta, style="meta", color="#857C6E", max_lines=1),
                        gap=12,
                        padding=24,
                    )
                ),
            )
        )
        calls.append(
            await _safe_visor_call(
                visor,
                "display.cards.set",
                card(
                    "gsplat-scanner",
                    "4DGS 扫描进度",
                    header("36 扇区高斯采集", icon="camera"),
                    stat(f"{coverage * 100:.0f}%", f"{len(STATE.gsplat_visited)} / 36 扇区完成"),
                    progress(coverage, color="#36545C"),
                    chart([min(100, 55 + i * 3) for i in range(max(3, min(8, len(STATE.gsplat_visited))))]),
                    layout_field("下一目标", f"{next_ring_name} {next_az_deg}°"),
                    icon="camera",
                ),
            )
        )
        if overspeed:
            calls.append(await _safe_visor_call(visor, "band.buzz", {"durationMs": 220, "strength": 220}))
        else:
            calls.append(await _safe_visor_call(visor, "band.buzz", {"durationMs": 90, "strength": 140}))
    finally:
        await visor.close()

    return JSONResponse(
        {
            "ok": True,
            "sector": sector,
            "ring": ring,
            "azimuth_deg": az_deg,
            "visited_count": len(STATE.gsplat_visited),
            "total_sectors": 36,
            "coverage_pct": round(coverage * 100, 1),
            "next_best_view": f"{next_ring_name} {next_az_deg}°",
            "overspeed_warning": overspeed,
            "rpc_calls": calls,
        }
    )
