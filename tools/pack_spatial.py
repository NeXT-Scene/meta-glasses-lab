"""Build the local test ZIP from a prepared checkout. Run as python -m tools.pack_spatial."""

import argparse
import hashlib
import urllib.request
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from apps.spatial_ai.assets import FILES, prepare

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "Mnesis-Spatial-AI/"
LICENSES = {
    "YOLOX": (
        "https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/0.1.1rc0/LICENSE",
        "577c03d505ec80f667ebf96ebd0cc4f6825c817ca1088ee348c48aaabd51bd92",
    ),
    "MiDaS": (
        "https://raw.githubusercontent.com/isl-org/MiDaS/v2_1/LICENSE",
        "99ec0b9f9bcc9234b649787b8f03b07dbece95764b7879e1e72fb76cb0f96876",
    ),
}


def package(output: Path):
    app = ROOT / "apps/spatial_ai"
    kit = ROOT / "repos/visor-kit"
    if not (kit / "LICENSE").is_file():
        raise FileNotFoundError("Run git submodule update --init repos/visor-kit")
    prepare()
    notices = {}
    for name, (url, sha) in LICENSES.items():
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"License checksum mismatch for {name}")
        notices[name] = data
    files = [
        ROOT / "start_spatial.py",
        ROOT / "apps/__init__.py",
        *sorted(app.glob("*.py")),
        app / "requirements.txt",
        *(app / "ui" / name for name in ("index.html", "app.js", "style.css")),
        *(app / "models" / name for name in FILES),
        *(
            kit / "clients/python/visor_kit" / name
            for name in ("__init__.py", "layout.py")
        ),
    ]
    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, PREFIX + file.relative_to(ROOT).as_posix())
        archive.write(app / "README.md", PREFIX + "README.md")
        archive.write(kit / "LICENSE", PREFIX + "licenses/Visor-Kit.txt")
        for name, data in notices.items():
            archive.writestr(PREFIX + f"licenses/{name}.txt", data)
    with ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Invalid archive member: {bad}")
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output ZIP outside the checkout")
    package(parser.parse_args().output)
