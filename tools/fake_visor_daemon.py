#!/usr/bin/env python3
"""Persistent PTY daemon manager for FakeVisor (`visor fake --port 8099`).

`visor fake` runs an interactive REPL and exits immediately when stdin hits EOF
(e.g. when backgrounded with a pipe or /dev/null). This script spawns a detached
supervisor process that allocates a real pseudo-terminal via `pty.openpty()`,
keeps the PTY master open and drained to `/tmp/mnesis_fake_visor.log`, and waits
until `http://127.0.0.1:<port>/display` returns HTTP 200.

Usage:
    python tools/fake_visor_daemon.py start [--port 8099]
    python tools/fake_visor_daemon.py stop [--port 8099]
    python tools/fake_visor_daemon.py status [--port 8099]
"""

from __future__ import annotations

import argparse
import json
import os
import pty
import select
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VISOR_BIN = (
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

PID_FILE = Path("/tmp/mnesis_fake_visor.pid")
META_FILE = Path("/tmp/mnesis_fake_visor.meta.json")
LOG_FILE = Path("/tmp/mnesis_fake_visor.log")
DEFAULT_PORT = 8099


def find_java_home() -> str | None:
    """Locate a working Java 17+ installation on macOS or Linux."""
    candidates: list[str] = []
    if env_home := os.environ.get("JAVA_HOME"):
        candidates.append(env_home)
    candidates.extend(
        [
            "/opt/homebrew/opt/openjdk@17",
            "/opt/homebrew/opt/openjdk@21",
            "/opt/homebrew/opt/openjdk",
            "/usr/local/opt/openjdk@17",
            "/usr/local/opt/openjdk@21",
        ]
    )
    for candidate in candidates:
        java_bin = Path(candidate) / "bin" / "java"
        if java_bin.is_file():
            return str(Path(candidate))
    if sys.platform == "darwin" and Path("/usr/libexec/java_home").is_file():
        res = subprocess.run(
            ["/usr/libexec/java_home", "-v", "17+"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    return None


def is_pid_alive(pid: int) -> bool:
    """Return True if process `pid` exists and is not a zombie."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # Check zombie state on POSIX via ps
    res = subprocess.run(
        ["ps", "-p", str(pid), "-o", "stat="],
        capture_output=True,
        text=True,
        check=False,
    )
    stat = res.stdout.strip()
    return bool(stat) and not stat.startswith("Z")


def read_pid() -> int | None:
    if not PID_FILE.is_file():
        return None
    try:
        return int(PID_FILE.read_text(encoding="utf-8").strip())
    except ValueError:
        return None


def read_meta() -> dict:
    if not META_FILE.is_file():
        return {}
    try:
        return json.loads(META_FILE.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}


def check_display_http(port: int, timeout: float = 1.5) -> int | None:
    """Return HTTP status code for `/display` or None if unreachable."""
    url = f"http://127.0.0.1:{port}/display"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as err:
        return int(err.code)
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def cleanup_state_files() -> None:
    for path in (PID_FILE, META_FILE):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _serve(port: int) -> int:
    """Supervisor entrypoint: hold PTY master open and stream child output to log."""
    if not VISOR_BIN.is_file():
        LOG_FILE.write_text(f"visor binary not found: {VISOR_BIN}\n", encoding="utf-8")
        return 1

    env = os.environ.copy()
    if java_home := find_java_home():
        env["JAVA_HOME"] = java_home
        env["PATH"] = f"{java_home}/bin:{env.get('PATH', '')}"
    env.setdefault("TERM", "xterm-256color")

    master_fd, slave_fd = pty.openpty()
    with open(LOG_FILE, "a", encoding="utf-8", errors="replace") as log_handle:
        log_handle.write(f"\n=== Starting FakeVisor on port {port} (pid={os.getpid()}) ===\n")
        log_handle.flush()

        child = subprocess.Popen(
            [str(VISOR_BIN), "fake", "--port", str(port)],
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            env=env,
            cwd=str(REPO_ROOT),
            close_fds=True,
        )
        os.close(slave_fd)

        PID_FILE.write_text(f"{os.getpid()}\n", encoding="utf-8")
        META_FILE.write_text(
            json.dumps(
                {
                    "supervisor_pid": os.getpid(),
                    "child_pid": child.pid,
                    "port": port,
                    "started_at": time.time(),
                    "display_url": f"http://127.0.0.1:{port}/display",
                    "rpc_url": f"ws://127.0.0.1:{port}/rpc",
                    "mcp_url": f"http://127.0.0.1:{port}/mcp",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        stopping = False

        def _handle_signal(signum: int, _frame: object) -> None:
            nonlocal stopping
            stopping = True
            log_handle.write(f"\n=== Received signal {signum}, stopping child {child.pid} ===\n")
            log_handle.flush()
            if child.poll() is None:
                child.terminate()

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        try:
            while True:
                rlist, _, _ = select.select([master_fd], [], [], 0.25)
                if master_fd in rlist:
                    try:
                        data = os.read(master_fd, 4096)
                    except OSError:
                        data = b""
                    if data:
                        log_handle.write(data.decode("utf-8", errors="replace"))
                        log_handle.flush()
                    elif child.poll() is not None:
                        break

                rc = child.poll()
                if rc is not None:
                    while True:
                        rlist2, _, _ = select.select([master_fd], [], [], 0.05)
                        if not rlist2:
                            break
                        try:
                            tail = os.read(master_fd, 4096)
                        except OSError:
                            break
                        if not tail:
                            break
                        log_handle.write(tail.decode("utf-8", errors="replace"))
                        log_handle.flush()
                    log_handle.write(f"\n=== FakeVisor exited with code {rc} ===\n")
                    log_handle.flush()
                    return rc if not stopping else 0

                if stopping:
                    deadline = time.monotonic() + 3.0
                    while child.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.1)
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=2.0)
                    return 0
        finally:
            try:
                os.close(master_fd)
            except OSError:
                pass
            cleanup_state_files()


def cmd_start(port: int, timeout: float = 20.0) -> int:
    if not VISOR_BIN.is_file():
        print(f"ERROR: visor CLI not found at {VISOR_BIN}", file=sys.stderr)
        return 1
    if find_java_home() is None and shutil.which("java") is None:
        print("ERROR: Java 17+ not found (set JAVA_HOME or install openjdk@17)", file=sys.stderr)
        return 1

    existing_pid = read_pid()
    if existing_pid and is_pid_alive(existing_pid):
        status = check_display_http(port)
        if status == 200:
            print(f"FakeVisor already running (pid={existing_pid}, http://127.0.0.1:{port}/display -> 200)")
            return 0
        print(f"Found stale/unhealthy daemon pid={existing_pid}, restarting...")
        cmd_stop(port)
    elif check_display_http(port) == 200:
        print(f"Port {port} is already serving /display (200 OK) outside daemon pidfile.")
        return 0
    else:
        cleanup_state_files()

    # Clear old log header or keep append; reset if huge (>5MB)
    if LOG_FILE.exists() and LOG_FILE.stat().st_size > 5 * 1024 * 1024:
        LOG_FILE.write_text("", encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "_serve", "--port", str(port)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            print("ERROR: FakeVisor supervisor exited prematurely.", file=sys.stderr)
            if LOG_FILE.is_file():
                print(LOG_FILE.read_text(encoding="utf-8", errors="replace")[-1500:], file=sys.stderr)
            return 1
        code = check_display_http(port, timeout=1.0)
        if code == 200:
            meta = read_meta()
            print(
                f"FakeVisor started: pid={meta.get('supervisor_pid', proc.pid)}, "
                f"child_pid={meta.get('child_pid')}, "
                f"display=http://127.0.0.1:{port}/display (HTTP 200)"
            )
            return 0
        time.sleep(0.25)

    print(f"ERROR: Timed out waiting for http://127.0.0.1:{port}/display", file=sys.stderr)
    if LOG_FILE.is_file():
        print(LOG_FILE.read_text(encoding="utf-8", errors="replace")[-1500:], file=sys.stderr)
    cmd_stop(port)
    return 1


def cmd_stop(port: int) -> int:
    pid = read_pid()
    meta = read_meta()
    child_pid = meta.get("child_pid")

    if not pid and not child_pid:
        print("FakeVisor daemon is not running (no PID file).")
        cleanup_state_files()
        return 0

    targets = [p for p in (pid, child_pid) if isinstance(p, int) and is_pid_alive(p)]
    if not targets:
        print("FakeVisor daemon is already stopped (cleaned stale PID file).")
        cleanup_state_files()
        return 0

    for target in targets:
        try:
            os.kill(target, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not any(is_pid_alive(t) for t in targets):
            break
        time.sleep(0.1)

    for target in targets:
        if is_pid_alive(target):
            try:
                os.kill(target, signal.SIGKILL)
            except OSError:
                pass

    cleanup_state_files()
    print(f"FakeVisor stopped (port={port}).")
    return 0


def cmd_status(port: int) -> int:
    pid = read_pid()
    meta = read_meta()
    effective_port = int(meta.get("port", port))
    alive = bool(pid and is_pid_alive(pid))
    http_code = check_display_http(effective_port)
    healthy = alive and http_code == 200

    info = {
        "running": alive,
        "healthy": healthy,
        "pid": pid,
        "child_pid": meta.get("child_pid"),
        "port": effective_port,
        "http_status": http_code,
        "display_url": f"http://127.0.0.1:{effective_port}/display",
        "rpc_url": f"ws://127.0.0.1:{effective_port}/rpc",
        "mcp_url": f"http://127.0.0.1:{effective_port}/mcp",
        "log_file": str(LOG_FILE),
        "pid_file": str(PID_FILE),
    }
    print(json.dumps(info, indent=2))
    return 0 if healthy else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage persistent FakeVisor PTY daemon.")
    parser.add_argument("action", choices=["start", "stop", "status", "_serve"])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="FakeVisor port (default: 8099)")
    args = parser.parse_args()

    if args.action == "_serve":
        return _serve(args.port)
    if args.action == "start":
        return cmd_start(args.port)
    if args.action == "stop":
        return cmd_stop(args.port)
    if args.action == "status":
        return cmd_status(args.port)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
