#!/usr/bin/env python3
"""Environment & hardware diagnostic tool for Meta Ray-Ban Display (greatwhite).

Checks:
1. Project .venv & visor_kit[network] / dev dependencies
2. Java 17+ & Visor CLI binary
3. FakeVisor daemon (:8099) & default VDK port (:7333)
4. ADB & Pixel 8 Pro (3A231FDJG0008A) USB / Wireless ADB + Visor APK
5. Retail greatwhite USB-C behavior explanation & connection paths
6. Local USB / MIDI / Behringer FLOW 8 / Logitech BRIO peripherals
7. Local Ollama service & installed models + Mac LAN IP for 600x600 Web App

Usage:
    .venv/bin/python tools/doctor.py
    .venv/bin/python tools/doctor.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
PERCEPTION_PYTHON = REPO_ROOT / ".venv-perception" / "bin" / "python"
MODELS_CACHE_DIR = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "mnesis-models"))
DATASETS_CACHE_DIR = Path(os.environ.get("MNESIS_DATASETS_DIR") or (Path.home() / ".cache" / "mnesis-datasets"))
VISOR_CLI = (
    REPO_ROOT
    / "repos"
    / "visor-kit"
    / "tools"
    / "cli"
    / "build"
    / "install"
    / "visor"
    / "bin"
    / "visor"
)
PIXEL_SERIAL = "3A231FDJG0008A"
FAKE_PORT = 8099
NETWORK_DOOR_PORT = 7333

GREATWHITE_EXPLANATION = (
    "Retail Meta Ray-Ban Display (codename: greatwhite, Qualcomm Aurora / Android 14 "
    "with release-keys) locks down its USB/pogo interface via QFPROM fuses, AVB, "
    "TrustZone, SELinux, and a retail USB gadget policy. Connecting greatwhite to a Mac "
    "over Type-C negotiates power (charging) ONLY — it does NOT expose ADB, USB mass "
    "storage, or DisplayPort Alt-Mode video. Always connect via: "
    "(1) Pixel 8 Pro (3A231FDJG0008A) running Visor over USB/Wireless ADB (connect_adb), "
    "(2) Visor LAN Network Door on :7333 (connect_network), "
    "(3) Glasses Browser 600x600 Web App over LAN Wi-Fi, or "
    "(4) FakeVisor (:8099) on Mac."
)


@dataclass
class CheckResult:
    name: str
    status: str  # OK | WARN | FAIL | INFO
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


def _run(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)


def _http_get_json(url: str, timeout: float = 1.5) -> tuple[int | None, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return int(resp.status), json.loads(body)
            except ValueError:
                return int(resp.status), body[:200]
    except urllib.error.HTTPError as err:
        return int(err.code), None
    except (urllib.error.URLError, TimeoutError, OSError):
        return None, None


def check_venv_packages() -> CheckResult:
    py = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
    mods = [
        "visor_kit",
        "websockets",
        "fastapi",
        "uvicorn",
        "httpx",
        "PIL",
        "numpy",
        "pydantic",
        "pytest",
        "pytest_asyncio",
    ]
    probe = (
        "import importlib.util, json; "
        f"mods={mods!r}; "
        "res={m: (importlib.util.find_spec(m) is not None) for m in mods}; "
        "print(json.dumps(res))"
    )
    rc, out, err = _run([py, "-c", probe])
    if rc != 0:
        return CheckResult("python_venv", "FAIL", f"Failed inspecting {py}: {err}")
    found = json.loads(out)
    missing = [m for m, ok in found.items() if not ok]
    ruff_ok = bool(shutil.which("ruff") or (REPO_ROOT / ".venv" / "bin" / "ruff").is_file())
    if not ruff_ok:
        missing.append("ruff")
    if missing:
        return CheckResult(
            "python_venv",
            "FAIL",
            f"Missing packages in .venv: {', '.join(missing)}",
            {"python": py, "packages": found, "ruff": ruff_ok},
        )
    return CheckResult(
        "python_venv",
        "OK",
        f".venv ready ({len(mods)} modules + ruff verified)",
        {"python": py, "packages": found, "ruff": ruff_ok},
    )


def check_java_and_visor() -> CheckResult:
    java_candidates = [
        os.environ.get("JAVA_HOME", ""),
        "/opt/homebrew/opt/openjdk@17",
        "/opt/homebrew/opt/openjdk@21",
        "/usr/local/opt/openjdk@17",
    ]
    java_home = next(
        (c for c in java_candidates if c and (Path(c) / "bin" / "java").is_file()),
        None,
    )
    cli_ok = VISOR_CLI.is_file()
    if java_home and cli_ok:
        return CheckResult(
            "java_visor_cli",
            "OK",
            f"Java ready ({java_home}) & visor CLI built",
            {"java_home": java_home, "visor_cli": str(VISOR_CLI)},
        )
    issues = []
    if not java_home:
        issues.append("JAVA_HOME/openjdk@17 not detected")
    if not cli_ok:
        issues.append(f"visor CLI missing at {VISOR_CLI}")
    return CheckResult(
        "java_visor_cli",
        "WARN",
        "; ".join(issues),
        {"java_home": java_home, "visor_cli": str(VISOR_CLI), "cli_exists": cli_ok},
    )


def check_fake_visor() -> CheckResult:
    code_8099, _ = _http_get_json(f"http://127.0.0.1:{FAKE_PORT}/display")
    code_7333, _ = _http_get_json(f"http://127.0.0.1:{NETWORK_DOOR_PORT}/display")
    pid_file = Path("/tmp/mnesis_fake_visor.pid")
    pid = pid_file.read_text(encoding="utf-8").strip() if pid_file.is_file() else None
    if code_8099 == 200:
        return CheckResult(
            "fake_visor",
            "OK",
            f"FakeVisor online at http://127.0.0.1:{FAKE_PORT}/display (HTTP 200, pid={pid or 'external'})",
            {
                "port_8099_http": code_8099,
                "port_7333_http": code_7333,
                "pid": pid,
                "rpc_url": f"ws://127.0.0.1:{FAKE_PORT}/rpc",
            },
        )
    return CheckResult(
        "fake_visor",
        "WARN",
        "FakeVisor :8099 not responding (run `make fake-start` or `tools/fake_visor_daemon.py start`)",
        {"port_8099_http": code_8099, "port_7333_http": code_7333, "pid": pid},
    )


def _parse_bt_meta_devices(adb_bin: str, serial: str) -> list[dict[str, Any]]:
    rc_bt, out_bt, _ = _run([adb_bin, "-s", serial, "shell", "dumpsys", "bluetooth_manager"], timeout=6.0)
    if rc_bt != 0 or not out_bt:
        return []
    devices: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in out_bt.splitlines():
        if "Meta RB Display" not in line and "Meta Band" not in line:
            continue
        for prefix in ("Meta RB Display", "Meta Band"):
            if prefix in line:
                name = line[line.find(prefix) :].strip().strip('"')
                if "]" in name:
                    name = name.split("]", 1)[0].strip()
                if '"' in name:
                    name = name.split('"', 1)[0].strip()
                if name and name not in seen:
                    seen.add(name)
                    devices.append(
                        {
                            "name": name,
                            "le_acl_connected": "LE:Y" in line or "le_enc_key_size:16" in line,
                            "bredr_acl_connected": "BR/EDR:Y" in line,
                        }
                    )
    return devices


def _parse_package_info(adb_bin: str, serial: str, package: str) -> dict[str, Any]:
    rc, out, _ = _run([adb_bin, "-s", serial, "shell", "dumpsys", "package", package], timeout=5.0)
    if rc != 0 or f"Package [{package}]" not in out:
        return {"installed": False}
    info: dict[str, Any] = {"installed": True, "version_name": None, "version_code": None, "debuggable": False}
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("versionName="):
            info["version_name"] = s.split("=", 1)[1].strip()
        elif s.startswith("versionCode="):
            code = s.split("=", 1)[1].split()[0]
            info["version_code"] = int(code) if code.isdigit() else code
        elif s.startswith("pkgFlags="):
            info["debuggable"] = "DEBUGGABLE" in s
    return info


def check_adb_and_pixel() -> CheckResult:
    adb_bin = shutil.which("adb")
    if not adb_bin:
        return CheckResult("adb_pixel", "WARN", "adb not found in PATH")
    rc, out, err = _run([adb_bin, "devices", "-l"])
    if rc != 0:
        return CheckResult("adb_pixel", "WARN", f"adb devices failed: {err}")

    devices: list[dict[str, str]] = []
    for line in out.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        serial = parts[0]
        state = parts[1] if len(parts) > 1 else "unknown"
        devices.append({"serial": serial, "state": state, "raw": line})

    pixel = next((d for d in devices if d["serial"] == PIXEL_SERIAL), None)
    wireless_pixels = [d for d in devices if ":" in d["serial"] and "husky" in d["raw"]]
    active_target = pixel or (wireless_pixels[0] if wireless_pixels else None)

    if not active_target or active_target["state"] != "device":
        return CheckResult(
            "adb_pixel",
            "INFO",
            (
                f"Pixel 8 Pro ({PIXEL_SERIAL}) not connected via USB/Wireless ADB right now; "
                "use FakeVisor (:8099) or connect Pixel 8 Pro / LAN Network Door (:7333)"
            ),
            {"devices": devices, "expected_serial": PIXEL_SERIAL},
        )

    serial = active_target["serial"]
    visor_pkg = _parse_package_info(adb_bin, serial, "com.macedonga.visor")
    stella_pkg = _parse_package_info(adb_bin, serial, "com.facebook.stella")
    rc_pid, out_pid, _ = _run([adb_bin, "-s", serial, "shell", "pidof", "com.facebook.stella"])
    stella_running = rc_pid == 0 and bool(out_pid.strip())

    rc_unix, out_unix, _ = _run([adb_bin, "-s", serial, "shell", "cat", "/proc/net/unix"])
    visor_socket_listening = rc_unix == 0 and "@visor-kit" in out_unix

    visor_cli_status = None
    if VISOR_CLI.is_file():
        env_java = os.environ.copy()
        for candidate in ("/opt/homebrew/opt/openjdk@17", "/opt/homebrew/opt/openjdk@21"):
            if (Path(candidate) / "bin" / "java").is_file():
                env_java["JAVA_HOME"] = candidate
                env_java["PATH"] = f"{candidate}/bin:{env_java.get('PATH', '')}"
                break
        try:
            res_cli = subprocess.run(
                [str(VISOR_CLI), "-s", serial, "status"],
                env=env_java,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            visor_cli_status = (res_cli.stdout or res_cli.stderr).strip()
        except (OSError, subprocess.TimeoutExpired):
            pass

    bt_meta = _parse_bt_meta_devices(adb_bin, serial)
    bt_desc = ", ".join(
        f"{d['name']} ({'LE-online' if d['le_acl_connected'] else 'paired'})" for d in bt_meta
    ) or "none paired"

    visor_ver = visor_pkg.get("version_name") or "not installed"
    visor_build = "debug" if visor_pkg.get("debuggable") else "release"
    stella_state = (
        f"RUNNING (pid={out_pid.strip()})" if stella_running else ("installed/idle" if stella_pkg.get("installed") else "not installed")
    )

    if visor_socket_listening:
        status = "OK"
        summary = (
            f"Pixel 8 Pro ({serial}) online | Visor {visor_ver} ({visor_build}) LISTENING | "
            f"Meta BT: {bt_desc} | Meta AI: {stella_state}"
        )
    else:
        status = "WARN"
        mutex_note = (
            " (Meta AI com.facebook.stella holds session; single-session mutual exclusion applies)"
            if stella_running
            else ""
        )
        summary = (
            f"Pixel 8 Pro ({serial}) online | Visor {visor_ver} ({visor_build}) NOT listening | "
            f"Meta BT: {bt_desc} | Meta AI: {stella_state}{mutex_note}"
        )

    return CheckResult(
        "adb_pixel",
        status,
        summary,
        {
            "serial": serial,
            "devices": devices,
            "visor": visor_pkg,
            "visor_socket_listening": visor_socket_listening,
            "visor_cli_status": visor_cli_status,
            "stella": {**stella_pkg, "running": stella_running, "pid": out_pid.strip() or None},
            "meta_bluetooth_devices": bt_meta,
            "single_session_note": (
                "Official Meta AI (com.facebook.stella) and Visor cannot hold the active glasses "
                "session at the same time. Open Visor -> Settings -> Advanced -> Developer mode "
                "for VDK/ADB control, or keep Meta AI active for official DAT SDK apps."
            ),
        },
    )


def _parse_ioreg_usb() -> list[dict[str, str]]:
    if sys.platform != "darwin":
        return []
    rc, out, _ = _run(["ioreg", "-p", "IOUSB", "-l", "-w", "0"], timeout=8.0)
    if rc != 0 or not out:
        return []

    devices: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in out.splitlines():
        if "+-o " in line:
            if current.get("product") or current.get("vendor"):
                devices.append(current)
            current = {"node": line.split("+-o ", 1)[1].split("  ", 1)[0].strip()}
        for key, field_name in (
            ('"USB Product Name"', "product"),
            ('"USB Vendor Name"', "vendor"),
            ('"idVendor"', "idVendor"),
            ('"idProduct"', "idProduct"),
        ):
            if f"{key} =" in line:
                val = line.split("=", 1)[1].strip().strip('"')
                current[field_name] = val
    if current.get("product") or current.get("vendor"):
        devices.append(current)
    return devices


def _parse_audio_devices() -> list[dict[str, Any]]:
    if sys.platform != "darwin":
        return []
    rc, out, _ = _run(["system_profiler", "SPAudioDataType", "-json"], timeout=8.0)
    if rc != 0 or not out:
        return []
    try:
        data = json.loads(out)
    except ValueError:
        return []
    devices: list[dict[str, Any]] = []
    for section in data.get("SPAudioDataType", []):
        for item in section.get("_items", []):
            devices.append(
                {
                    "name": item.get("_name"),
                    "manufacturer": item.get("coreaudio_device_manufacturer"),
                    "transport": item.get("coreaudio_device_transport"),
                    "input_channels": item.get("coreaudio_device_input"),
                    "output_channels": item.get("coreaudio_device_output"),
                    "sample_rate": item.get("coreaudio_device_srate"),
                }
            )
    return devices


def check_peripherals() -> CheckResult:
    usb_devices = _parse_ioreg_usb()
    audio_devices = _parse_audio_devices()

    usb_names = [f"{d.get('vendor', '?')} {d.get('product', '?')}".strip() for d in usb_devices]
    audio_names = [str(d.get("name", "")) for d in audio_devices]

    flow8 = any("FLOW 8" in n for n in usb_names + audio_names)
    brio = any("BRIO" in n.upper() for n in usb_names + audio_names)
    midi_hits = [
        n
        for n in usb_names
        if any(k in n.lower() for k in ("keystation", "mpk", "midi", "m-audio", "akai", "roland", "korg", "novation"))
    ]
    meta_usb = [n for n in usb_names if any(k in n.lower() for k in ("meta", "ray-ban", "greatwhite", "luxottica"))]

    parts = [
        f"FLOW 8: {'detected' if flow8 else 'not detected'}",
        f"Logitech BRIO: {'detected' if brio else 'not detected'}",
        f"MIDI: {', '.join(midi_hits) if midi_hits else 'none detected'}",
    ]
    if meta_usb:
        parts.append(f"Meta USB: {', '.join(meta_usb)} (power/charge only)")

    return CheckResult(
        "usb_midi_audio",
        "OK" if (flow8 or brio or midi_hits) else "INFO",
        " | ".join(parts),
        {
            "flow8": flow8,
            "brio": brio,
            "midi_devices": midi_hits,
            "meta_usb_devices": meta_usb,
            "usb_devices": usb_devices,
            "audio_devices": audio_devices,
        },
    )


def check_ollama() -> CheckResult:
    ollama_bin = shutil.which("ollama")
    status_code, payload = _http_get_json("http://127.0.0.1:11434/api/tags", timeout=1.5)
    if status_code == 200 and isinstance(payload, dict):
        models = [m.get("name", "") for m in payload.get("models", [])]
        vision_models = [
            m
            for m in models
            if any(k in m.lower() for k in ("vl", "vision", "llava", "minicpm", "moondream", "gemma3"))
        ]
        if models:
            return CheckResult(
                "ollama",
                "OK",
                f"Ollama online with {len(models)} model(s): {', '.join(models[:5])}",
                {"binary": ollama_bin, "models": models, "vision_models": vision_models},
            )
        return CheckResult(
            "ollama",
            "WARN",
            "Ollama service running on :11434 but 0 models pulled (OfflineFallbackProvider active; run `ollama pull qwen2.5vl:7b`)",
            {"binary": ollama_bin, "models": [], "vision_models": []},
        )
    return CheckResult(
        "ollama",
        "WARN",
        f"Ollama not reachable at http://127.0.0.1:11434 (binary={'found' if ollama_bin else 'missing'}); OfflineFallbackProvider active",
        {"binary": ollama_bin, "http_status": status_code},
    )


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


def check_disk_and_caches() -> CheckResult:
    usage = shutil.disk_usage(Path.home())
    free_gb = usage.free / (1024**3)
    models_bytes = _dir_size_bytes(MODELS_CACHE_DIR)
    models_mb = models_bytes / (1024**2)
    tum_root = DATASETS_CACHE_DIR / "tum"
    tum_seqs = [
        name
        for name in ("rgbd_dataset_freiburg1_desk", "rgbd_dataset_freiburg2_xyz")
        if (tum_root / name / "rgb.txt").is_file()
    ]

    if free_gb < 10.0:
        status = "FAIL"
    elif free_gb < 15.0:
        status = "WARN"
    else:
        status = "OK"

    summary = (
        f"Free disk: {free_gb:.1f} GiB | mnesis-models: {models_mb:.1f} MiB | "
        f"TUM sequences: {', '.join(tum_seqs) if tum_seqs else 'none cached'}"
    )
    return CheckResult(
        "disk_and_caches",
        status,
        summary,
        {
            "free_gb": round(free_gb, 2),
            "models_cache_dir": str(MODELS_CACHE_DIR),
            "models_cache_bytes": models_bytes,
            "datasets_cache_dir": str(DATASETS_CACHE_DIR),
            "tum_sequences": tum_seqs,
        },
    )


def check_perception_venv() -> CheckResult:
    if not PERCEPTION_PYTHON.is_file():
        return CheckResult(
            "perception_venv",
            "WARN",
            ".venv-perception not created yet (run `bash tools/setup_perception.sh`)",
            {"python": str(PERCEPTION_PYTHON), "exists": False},
        )
    mods = [
        "torch",
        "torchvision",
        "cv2",
        "av",
        "pycolmap",
        "mediapipe",
        "rerun",
        "evo",
        "projectaria_tools",
        "huggingface_hub",
        "scipy",
        "PIL",
        "visor_kit",
    ]
    probe = (
        "import importlib, json; "
        f"mods={mods!r}; "
        "res={}; errs={}; "
        "\nfor m in mods:\n"
        "  try:\n"
        "    importlib.import_module(m); res[m]=True\n"
        "  except Exception as e:\n"
        "    res[m]=False; errs[m]=str(e)\n"
        "mps = False\n"
        "if res.get('torch'):\n"
        "  import torch; mps = bool(torch.backends.mps.is_available())\n"
        "print(json.dumps({'imports': res, 'errors': errs, 'mps_available': mps}))"
    )
    probe_env = os.environ.copy()
    probe_env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        res = subprocess.run(
            [str(PERCEPTION_PYTHON), "-c", probe],
            env=probe_env,
            capture_output=True,
            text=True,
            timeout=25.0,
            check=False,
        )
        rc, out, err = res.returncode, res.stdout.strip(), res.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        rc, out, err = 1, "", str(exc)
    if rc != 0:
        return CheckResult("perception_venv", "FAIL", f"Failed probing .venv-perception: {err}")
    data = json.loads(out)
    missing = [m for m, ok in data["imports"].items() if not ok]
    mps_ok = bool(data.get("mps_available"))
    if missing:
        return CheckResult(
            "perception_venv",
            "WARN",
            f".venv-perception missing: {', '.join(missing)} (MPS={mps_ok})",
            {"python": str(PERCEPTION_PYTHON), **data},
        )
    return CheckResult(
        "perception_venv",
        "OK" if mps_ok else "WARN",
        f".venv-perception ready ({len(mods)} modules verified, PyTorch MPS={mps_ok})",
        {"python": str(PERCEPTION_PYTHON), **data},
    )


def check_lan_ip() -> CheckResult:
    lan_ip = None
    if sys.platform == "darwin":
        for iface in ("en0", "en1"):
            rc, out, _ = _run(["ipconfig", "getifaddr", iface])
            if rc == 0 and re.match(r"^\d+\.\d+\.\d+\.\d+$", out):
                lan_ip = out
                break
    return CheckResult(
        "lan_network",
        "INFO",
        f"Mac LAN IP: {lan_ip or 'unavailable'} (use for 600x600 Web App on glasses browser)",
        {"lan_ip": lan_ip, "network_door_default": f"ws://<pixel-ip>:{NETWORK_DOOR_PORT}/rpc"},
    )


def run_all_checks() -> dict[str, Any]:
    checks = [
        check_venv_packages(),
        check_perception_venv(),
        check_disk_and_caches(),
        check_java_and_visor(),
        check_fake_visor(),
        check_adb_and_pixel(),
        check_peripherals(),
        check_ollama(),
        check_lan_ip(),
    ]
    has_fail = any(c.status == "FAIL" for c in checks)
    return {
        "ok": not has_fail,
        "greatwhite_diagnosis": GREATWHITE_EXPLANATION,
        "checks": [asdict(c) for c in checks],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mnesis Meta Ray-Ban Display environment & hardware doctor.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON report.")
    args = parser.parse_args()

    report = run_all_checks()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ok"] else 1

    print("=== Mnesis EgoWear Lab — Environment & Hardware Doctor ===\n")
    for item in report["checks"]:
        badge = f"[{item['status']:4s}]"
        print(f"{badge} {item['name']}: {item['summary']}")

    print("\n--- Why retail greatwhite Type-C to Mac only charges ---")
    print(GREATWHITE_EXPLANATION)
    print("\nRecommended quick actions:")
    print("  1. No-phone simulator : .venv/bin/python tools/fake_visor_daemon.py start --port 8099")
    print("  2. Real device (USB)  : adb -s 3A231FDJG0008A devices && connect_adb('3A231FDJG0008A')")
    print("  3. Real device (LAN)  : Enable Network Door in Visor -> connect_network('ws://<ip>:7333/rpc', token)")
    print("  4. Glasses Web App    : Serve 600x600 HTML on Mac LAN IP and open in glasses browser")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
