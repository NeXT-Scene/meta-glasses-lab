"""Exercise a local Spatial AI server using Chromium, synthetic camera and optional FakeVisor."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

SAMPLE = Path(__file__).resolve().parents[1] / "apps/spatial_ai/models/coffee.png"


def check(url, fake, video):
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=shutil.which("chromium"),
            headless=True,
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        )
        page = browser.new_page(viewport={"width": 1320, "height": 940})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url)
        expect.set_options(timeout=15000)
        page.click("#start")
        expect(page.locator("#items")).to_contain_text("杯子")
        page.fill("#question", "杯子在哪里？")
        page.press("#question", "Enter")
        expect(page.locator("#target")).to_have_value("42")
        page.check("#overlay")
        expect(page.locator("#legend")).to_be_visible()
        page.click("#chelsea")
        page.click("#start")
        expect(page.locator("#items")).to_contain_text("猫")
        expect(page.locator("#hint")).to_contain_text("上次看到")
        page.click("#clear")
        expect(page.locator("#hint")).to_contain_text("寻找杯子")
        page.click("[data-source=file]")
        page.select_option("#target", "0")
        page.set_input_files("#file", video)
        page.click("#start")
        expect(page.locator("#items")).to_contain_text("杯子")
        expect(page.locator("#stats")).to_contain_text("fps")
        page.uncheck("#depth")
        expect(page.locator("#legend")).to_be_hidden()
        page.click("[data-source=camera]")
        page.click("#start")
        expect(page.locator("#stats")).to_contain_text("fps")
        page.click("[data-source=sample]")
        if fake:
            page.select_option("#output", "fake")
            page.click("#start")
            expect(page.locator("#sync")).to_contain_text("已投送")
            page.click("#start")
        page.set_viewport_size({"width": 390, "height": 844})
        if page.evaluate("document.body.scrollWidth > innerWidth"):
            raise AssertionError("Horizontal overflow at 390px")
        if errors:
            raise AssertionError(errors)
        browser.close()
        print("Browser checks passed", url, "FakeVisor" if fake else "screen only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mission", action="store_true", help="Test Mission Control on 8765"
    )
    parser.add_argument(
        "--fake", action="store_true", help="Also send a HUD to FakeVisor"
    )
    args = parser.parse_args()
    base = (
        "http://127.0.0.1:8765/spatial/" if args.mission else "http://127.0.0.1:8770/"
    )
    with tempfile.TemporaryDirectory() as folder:
        clip = Path(folder) / "coffee.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-loop",
                "1",
                "-i",
                SAMPLE,
                "-t",
                "8",
                "-r",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                clip,
            ],
            check=True,
        )
        check(base, args.fake, clip)
