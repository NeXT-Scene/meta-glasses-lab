"""Model smoke test with real JPEG inputs, no browser or phone required."""

import io

from PIL import Image

from .assets import ROOT
from .scene import Scene
from .vision import analyze


def check():
    scene = Scene()
    tick = 0
    for name, label in (("coffee", "杯子"), ("chelsea", "猫")):
        buf = io.BytesIO()
        with Image.open(ROOT / (name + ".png")) as image:
            image.convert("RGB").save(buf, "JPEG", quality=89)
        detections, heat = analyze(buf.getvalue(), True)
        if not heat or len(heat) != 4096 or max(heat) - min(heat) < 100:
            raise RuntimeError("Relative depth check failed")
        scene.update(detections, label, tick)
        tick += 0.1
        result = scene.update(detections, label, tick)
        if not result["hint"].startswith(label):
            raise RuntimeError(f"Detection failed on {name}")
        print("OK", name, result["hint"], "depth 64x64")
        tick += 0.1


if __name__ == "__main__":
    check()
