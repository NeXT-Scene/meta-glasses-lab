"""Dual-mode Visor connector for Mnesis EgoWear apps.

Supports:
- ``fake``: FakeVisor simulator via ``visor_kit.connect_fake(port=8099)``
- ``adb``: Pixel 8 Pro / Android phone via ``visor_kit.connect_adb(serial)``
- ``network``: Visor LAN Network Door via ``visor_kit.connect_network(url, token)``
- ``auto``: Intelligent selection (explicit network -> ready ADB device -> FakeVisor :8099)
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

import visor_kit

logger = logging.getLogger(__name__)

DEFAULT_FAKE_PORT = 8099
DEFAULT_PIXEL_SERIAL = "3A231FDJG0008A"
VALID_MODES = ("auto", "fake", "adb", "network")


@dataclass(frozen=True)
class ConnectionTarget:
    """Resolved connection parameters for a Visor session."""

    mode: str
    detail: str


def _find_ready_adb_serial(preferred_serial: str | None = None) -> str | None:
    """Return an online ADB serial if a device in ``device`` state is attached."""
    adb_bin = shutil.which("adb")
    if not adb_bin:
        return None
    try:
        res = subprocess.run(
            [adb_bin, "devices"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None

    ready_serials: list[str] = []
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            ready_serials.append(parts[0])

    if not ready_serials:
        return None
    if preferred_serial and preferred_serial in ready_serials:
        return preferred_serial
    if DEFAULT_PIXEL_SERIAL in ready_serials:
        return DEFAULT_PIXEL_SERIAL
    return ready_serials[0]


def _run_adb(adb_bin: str, serial: str | None, args: list[str], timeout: float = 2.5) -> tuple[int, str]:
    cmd = [adb_bin] + (["-s", serial] if serial else []) + args
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return res.returncode, res.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""


def probe_adb_visor_status(preferred_serial: str | None = None) -> dict[str, Any]:
    """Inspect connected ADB device, Visor APK state, Meta AI state, and paired Meta Bluetooth devices."""
    adb_bin = shutil.which("adb")
    serial = _find_ready_adb_serial(preferred_serial)
    info: dict[str, Any] = {
        "adb_available": bool(adb_bin),
        "adb_connected": bool(serial),
        "serial": serial,
        "visor_installed": False,
        "visor_version": None,
        "visor_version_code": None,
        "visor_debuggable": None,
        "visor_listening": False,
        "stella_installed": False,
        "stella_running": False,
        "paired_meta_devices": [],
    }
    if not adb_bin or not serial:
        return info

    rc_v, out_v = _run_adb(adb_bin, serial, ["shell", "dumpsys", "package", "com.macedonga.visor"])
    if rc_v == 0 and "Package [com.macedonga.visor]" in out_v:
        info["visor_installed"] = True
        for line in out_v.splitlines():
            stripped = line.strip()
            if stripped.startswith("versionName="):
                info["visor_version"] = stripped.split("=", 1)[1].strip()
            elif stripped.startswith("versionCode="):
                code_part = stripped.split("=", 1)[1].split()[0]
                info["visor_version_code"] = int(code_part) if code_part.isdigit() else code_part
            elif stripped.startswith("pkgFlags="):
                info["visor_debuggable"] = "DEBUGGABLE" in stripped

    rc_u, out_u = _run_adb(adb_bin, serial, ["shell", "cat", "/proc/net/unix"])
    if rc_u == 0 and "@visor-kit" in out_u:
        info["visor_listening"] = True

    rc_sp, out_sp = _run_adb(adb_bin, serial, ["shell", "pm", "list", "packages", "com.facebook.stella"])
    if rc_sp == 0 and "com.facebook.stella" in out_sp:
        info["stella_installed"] = True
        rc_pid, out_pid = _run_adb(adb_bin, serial, ["shell", "pidof", "com.facebook.stella"])
        info["stella_running"] = rc_pid == 0 and bool(out_pid.strip())

    rc_bt, out_bt = _run_adb(adb_bin, serial, ["shell", "dumpsys", "bluetooth_manager"], timeout=3.5)
    if rc_bt == 0 and out_bt:
        seen_names: set[str] = set()
        for line in out_bt.splitlines():
            if "Meta RB Display" in line or "Meta Band" in line:
                for label in ("Meta RB Display", "Meta Band"):
                    if label in line:
                        idx = line.find(label)
                        name = line[idx:].strip().strip('"')
                        if "]" in name:
                            name = name.split("]", 1)[0].strip()
                        if '"' in name:
                            name = name.split('"', 1)[0].strip()
                        if name and name not in seen_names:
                            seen_names.add(name)
                            info["paired_meta_devices"].append(
                                {
                                    "name": name,
                                    "le_acl_connected": "LE:Y" in line or "le_enc_key_size:16" in line,
                                }
                            )
    return info


async def connect_auto(
    mode: str | None = None,
    *,
    port: int | None = None,
    serial: str | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 5.0,
) -> visor_kit.Visor:
    """Connect to Visor in ``auto``, ``fake``, ``adb``, or ``network`` mode.

    Environment fallbacks:
    - ``VISOR_MODE`` (default: ``auto``)
    - ``VISOR_FAKE_PORT`` (default: ``8099``)
    - ``VISOR_ADB_SERIAL``
    - ``VISOR_NETWORK_URL`` & ``VISOR_NETWORK_TOKEN``
    """
    resolved_mode = (mode or os.environ.get("VISOR_MODE") or "auto").strip().lower()
    if resolved_mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {resolved_mode!r}; expected one of {VALID_MODES}")

    resolved_port = port if port is not None else int(os.environ.get("VISOR_FAKE_PORT", DEFAULT_FAKE_PORT))
    resolved_serial = serial or os.environ.get("VISOR_ADB_SERIAL")
    resolved_url = url or os.environ.get("VISOR_NETWORK_URL")
    resolved_token = token or os.environ.get("VISOR_NETWORK_TOKEN")

    if resolved_mode == "fake":
        visor = await asyncio.wait_for(visor_kit.connect_fake(resolved_port), timeout=timeout)
        visor._mnesis_target = ConnectionTarget("fake", f"ws://127.0.0.1:{resolved_port}/rpc")  # type: ignore[attr-defined]
        return visor

    if resolved_mode == "adb":
        status = probe_adb_visor_status(resolved_serial)
        if status["adb_connected"] and not status["visor_listening"]:
            raise RuntimeError(
                f"Visor Developer mode is not listening on {status['serial']} "
                "(open Visor -> log in to Meta -> Settings -> Advanced -> Developer mode)"
            )
        visor = await asyncio.wait_for(visor_kit.connect_adb(resolved_serial or status["serial"]), timeout=timeout)
        visor._mnesis_target = ConnectionTarget("adb", resolved_serial or status["serial"] or "default-adb")  # type: ignore[attr-defined]
        return visor

    if resolved_mode == "network":
        if not resolved_url or not resolved_token:
            raise ValueError("network mode requires both `url` and `token` (or VISOR_NETWORK_URL / VISOR_NETWORK_TOKEN)")
        visor = await asyncio.wait_for(visor_kit.connect_network(resolved_url, resolved_token), timeout=timeout)
        visor._mnesis_target = ConnectionTarget("network", resolved_url)  # type: ignore[attr-defined]
        return visor

    # auto mode: explicit network creds -> ready ADB device -> FakeVisor(:8099)
    if resolved_url and resolved_token:
        try:
            visor = await asyncio.wait_for(visor_kit.connect_network(resolved_url, resolved_token), timeout=timeout)
            visor._mnesis_target = ConnectionTarget("network", resolved_url)  # type: ignore[attr-defined]
            return visor
        except (OSError, TimeoutError, visor_kit.VisorError) as exc:
            logger.debug("Network Door auto-connect failed (%s), falling back", exc)

    if ready_serial := _find_ready_adb_serial(resolved_serial):
        adb_status = probe_adb_visor_status(ready_serial)
        if adb_status["visor_listening"]:
            try:
                visor = await asyncio.wait_for(visor_kit.connect_adb(ready_serial), timeout=timeout)
                visor._mnesis_target = ConnectionTarget("adb", ready_serial)  # type: ignore[attr-defined]
                return visor
            except (OSError, TimeoutError, subprocess.SubprocessError, visor_kit.VisorError) as exc:
                logger.debug("ADB auto-connect failed (%s), falling back to FakeVisor", exc)
        else:
            logger.debug("ADB device %s online but @visor-kit not listening; using FakeVisor :%s", ready_serial, resolved_port)

    visor = await asyncio.wait_for(visor_kit.connect_fake(resolved_port), timeout=timeout)
    visor._mnesis_target = ConnectionTarget("fake", f"ws://127.0.0.1:{resolved_port}/rpc")  # type: ignore[attr-defined]
    return visor


def get_connection_target(visor: visor_kit.Visor) -> ConnectionTarget:
    """Return metadata describing how `visor` was connected."""
    target = getattr(visor, "_mnesis_target", None)
    if isinstance(target, ConnectionTarget):
        return target
    return ConnectionTarget("unknown", "custom-visor")


async def get_device_snapshot(visor: visor_kit.Visor) -> dict[str, Any]:
    """Query glasses and band status safely, tolerating scope-restricted connections."""
    snapshot: dict[str, Any] = {
        "target": get_connection_target(visor).__dict__,
        "glasses": None,
        "band": None,
    }
    for key, method in (("glasses", "glasses.status"), ("band", "band.status")):
        if visor.welcome is not None and not visor.supports(method):
            continue
        try:
            snapshot[key] = await visor.call(method)
        except visor_kit.VisorError as exc:
            snapshot[key] = {"error": exc.code, "message": str(exc)}
    return snapshot


async def safe_buzz(visor: visor_kit.Visor, *, duration_ms: int = 80, strength: int = 2) -> bool:
    """Trigger Neural Band haptic buzz if available; returns True if sent."""
    if visor.welcome is not None and not visor.supports("band.buzz"):
        return False
    try:
        await visor.call("band.buzz", {"durationMs": duration_ms, "strength": strength})
        return True
    except visor_kit.VisorError:
        return False


async def show_layout(visor: visor_kit.Visor, layout_payload: dict[str, Any]) -> Any:
    """Push a ``display.layout.show`` payload to the glasses Display."""
    return await visor.call("display.layout.show", layout_payload)


async def set_card(visor: visor_kit.Visor, card_payload: dict[str, Any]) -> Any:
    """Push or update a Briefing card via ``display.cards.set``."""
    return await visor.call("display.cards.set", card_payload)
