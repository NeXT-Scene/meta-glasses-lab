"""Fetch pinned assets once. Inference never downloads anything."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "models"
DATA = (
    "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/"
)
FILES = {
    "yolox_tiny.onnx": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
        "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    ),
    "model-small.onnx": (
        "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx",
        "2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58",
    ),
    "coffee.png": (
        DATA + "coffee.png",
        "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7",
    ),
    "chelsea.png": (
        DATA + "chelsea.png",
        "596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb",
    ),
}


def verified(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def prepare():
    ROOT.mkdir(exist_ok=True)
    for name, (url, digest) in FILES.items():
        dest = ROOT / name
        if not verified(dest, digest):
            print("Downloading", name, flush=True)
            with tempfile.TemporaryDirectory(dir=ROOT) as temp:
                file = Path(temp) / name
                with (
                    urllib.request.urlopen(url, timeout=90) as source,
                    file.open("wb") as output,
                ):
                    shutil.copyfileobj(source, output)
                if not verified(file, digest):
                    raise ValueError(f"SHA256 mismatch: {name}")
                file.replace(dest)
        print("OK", name)


if __name__ == "__main__":
    prepare()
