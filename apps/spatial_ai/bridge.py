"""Optional Visor camera and HUD. Decode in order, queue only the newest decoded image."""

import asyncio
import io
import time
from contextlib import suppress


class Decoder:
    def __init__(self):
        self.codec = None

    def consume(self, header, data):
        if header.get("kind", "video") != "video" or not data:
            return None
        if self.codec is None:
            import av

            mime = header.get("codec", "video/hevc").lower()
            name = "h264" if "avc" in mime or "264" in mime else "hevc"
            self.codec = av.CodecContext.create(name, "r")
            self.codec.thread_count = 1
        if not data.startswith((b"\0\0\1", b"\0\0\0\1")):
            data = b"\0\0\0\1" + data
        latest = None
        for packet in self.codec.parse(data):
            for frame in self.codec.decode(packet):
                latest = frame
        if latest is None:
            return None
        im = latest.to_image()
        im.thumbnail((800, 800))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return buf.getvalue()


async def camera(visor, queue):
    decoder = Decoder()
    try:
        async for header, data in visor.feed(
            "camera.live", {"quality": "medium", "frameRate": 24, "audio": False}
        ):
            received = time.monotonic()
            frame = await asyncio.to_thread(decoder.consume, header, data)
            if frame:
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait((received, frame))
    finally:
        if queue.full():
            queue.get_nowait()
        queue.put_nowait(None)


class Hud:
    def __init__(self, visor):
        self.visor = visor
        self.shown = ""
        self.last = -100

    async def show(self, hint):
        if not self.visor or hint == self.shown:
            return
        now = time.monotonic()
        if hint and now - self.last < 0.65:
            if self.shown:
                await self.show("")
            return
        if hint:
            from visor_kit.layout import layout, text

            body = layout(
                text("空间助手", style="title", color="#D8794F"),
                text(hint[:34], style="heading", color="#F4F0E7", max_lines=2),
                padding=36,
                gap=16,
            )
            await asyncio.wait_for(self.visor.call("display.layout.show", body), 2)
            self.last = now
        else:
            await asyncio.wait_for(self.visor.call("display.layout.close"), 2)
        self.shown = hint


async def close_bridge(task, hud, visor):
    if task:
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(task, 2)
    if visor:
        with suppress(Exception):
            await hud.show("")
        with suppress(Exception):
            await asyncio.wait_for(visor.close(), 2)
