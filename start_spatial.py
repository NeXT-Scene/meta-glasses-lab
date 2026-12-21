"""Start the local Spatial AI app with its own Python environment."""

import argparse
import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv-spatial"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
DEPS = ROOT / "apps/spatial_ai/requirements.txt"


def main():
    if sys.version_info < (3, 11):  # noqa: UP036 - launcher also runs on old system Python
        sys.exit("Please use Python 3.11 or newer (3.12 recommended).")
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--check", action="store_true", help="Test inference and exit")
    parser.add_argument(
        "--install", action="store_true", help="Refresh dependencies and assets only"
    )
    args = parser.parse_args()
    marker = ENV / ".spatial-version"
    digest = hashlib.sha256(DEPS.read_bytes()).hexdigest()
    if (
        not PYTHON.exists()
        or args.install
        or not marker.exists()
        or marker.read_text() != digest
    ):
        if not PYTHON.exists():
            venv.create(ENV, with_pip=True)
        subprocess.run(
            [PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "-r", DEPS],
            check=True,
        )
        subprocess.run([PYTHON, "-m", "pip", "check"], check=True)
        marker.write_text(digest)
    subprocess.run([PYTHON, "-m", "apps.spatial_ai.assets"], check=True)
    if args.install:
        return
    if args.check:
        os.execv(str(PYTHON), [str(PYTHON), "-m", "apps.spatial_ai.smoke"])
    kit = ROOT / "repos/visor-kit/clients/python"
    if kit.is_dir():
        os.environ["PYTHONPATH"] = (
            str(kit) + os.pathsep + os.environ.get("PYTHONPATH", "")
        )
    os.execv(
        str(PYTHON),
        [
            str(PYTHON),
            "-m",
            "uvicorn",
            "apps.spatial_ai.server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--ws-max-size",
            "2100000",
        ],
    )


if __name__ == "__main__":
    main()
