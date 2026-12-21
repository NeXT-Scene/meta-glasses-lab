"""Local perception tests. Model and video checks run with the optional spatial dependencies."""

import asyncio
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from . import server
from .bridge import Decoder, Hud
from .scene import Scene
from .vision import LABELS, decode_frame

CUP = {"name": "杯子", "box": [0.1, 0.1, 0.3, 0.7], "score": 0.8, "near": 0.85}
SPOON = {"name": "勺子", "box": [0.4, 0.3, 0.56, 0.6], "score": 0.65, "near": 0.1}
ORIGIN = {"host": "127.0.0.1:8770", "origin": "http://127.0.0.1:8770"}


def test_hold_confirm_then_drop():
    tracker = Scene()
    pair = [CUP, SPOON]
    assert not tracker.update(pair, "勺子", 0)["hint"]
    result = tracker.update(pair, "勺子", 0.1)
    assert result["hint"] == "勺子在杯子右侧 · 可能更远"
    assert tracker.update(pair[::-1], "勺子", 0.2)["focus"] == result["focus"]
    assert not tracker.update([CUP], "勺子", 0.3)["hint"]
    assert not tracker.update(pair, "杯子", 1.5)["items"]


def test_duplicate_instances_and_background():
    tracker = Scene()
    items = [
        CUP,
        dict(CUP, box=[0.75, 0.4, 0.93, 0.8]),
        dict(SPOON, name="餐桌", box=[0, 0, 1, 1]),
    ]
    tracker.update(items, None, 0)
    stable = tracker.update(items, None, 0.1)["items"]
    assert len({s["id"] for s in stable}) == 3
    assert stable[0]["hint"] == "杯子在画面左侧"
    assert stable[1]["hint"] == "杯子在画面右侧"


def test_hud_cleanup():
    pytest.importorskip("visor_kit")
    calls = []

    class Display:
        async def call(self, method, params=None):
            calls.append(method)

    async def send():
        hud = Hud(Display())
        for hint in ("杯子在左侧", "杯子在左侧", "", ""):
            await hud.show(hint)

    asyncio.run(send())
    assert calls == ["display.layout.show", "display.layout.close"]


def test_socket(monkeypatch):
    monkeypatch.setattr(server, "config", lambda: {"ready": True, "adb": False})
    monkeypatch.setattr(server, "analyze", lambda raw, depth: ([CUP], None))
    with (
        TestClient(server.app) as client,
        client.websocket_connect("/live", headers=ORIGIN) as ws,
    ):
        ws.send_json({"source": "local", "output": "screen"})
        assert ws.receive_json()["ready"]
        for expected in ("", "杯子在画面左侧"):
            ws.send_bytes(bytes([LABELS.index("杯子") + 1, 0]))
            assert ws.receive_json()["hint"] == expected
        ws.send_bytes(bytes([255, 0]))
        assert "error" in ws.receive_json()


def test_denied_origin_and_unconfigured_device(monkeypatch):
    monkeypatch.delenv("SPATIAL_ADB_SERIAL", raising=False)
    with TestClient(server.app) as client:
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/live", headers={**ORIGIN, "origin": "http://other.test"}
            ),
        ):
            pytest.fail("Cross-origin request accepted")
        with client.websocket_connect("/live", headers=ORIGIN) as ws:
            ws.send_json({"source": "adb", "output": "screen"})
            assert "SPATIAL_ADB_SERIAL" in ws.receive_json()["error"]


def test_bad_frame():
    with pytest.raises(ValueError):
        decode_frame(b"x" * 2_000_001)
    with pytest.raises(OSError):
        decode_frame(b"not a jpeg")


@pytest.mark.parametrize("codec", ["h264", "hevc"])
def test_video_decoder(codec):
    av = pytest.importorskip("av")
    from fractions import Fraction

    ctx = av.CodecContext.create(codec, "w")
    ctx.width = 160
    ctx.height = 120
    ctx.pix_fmt = "yuv420p"
    ctx.time_base = Fraction(1, 15)
    ctx.options = {
        "preset": "ultrafast",
        "tune": "zerolatency",
        "x265-params": "log-level=error:pools=1",
    }
    decoder = Decoder()
    frames = []
    for i in range(8):
        img = Image.new("RGB", (160, 120), "red")
        frame = av.VideoFrame.from_image(img).reformat(format="yuv420p")
        frame.pts = i
        for packet in ctx.encode(frame):
            raw = decoder.consume({"kind": "video", "codec": codec}, bytes(packet))
            if raw:
                frames.append(Image.open(io.BytesIO(raw)))
    assert len(frames) >= 3
    assert frames[-1].getpixel((80, 60))[0] > 200


def test_real_models():
    pytest.importorskip("onnxruntime")
    if not server.config()["ready"]:
        pytest.skip("Run python -m apps.spatial_ai.assets to install local models")
    from .smoke import check

    check()
