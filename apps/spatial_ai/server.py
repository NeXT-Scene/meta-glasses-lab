"""Local Spatial AI console, standalone or mounted by Mission Control."""

import asyncio
import base64
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .assets import FILES, ROOT
from .bridge import Hud, camera, close_bridge
from .scene import Scene
from .vision import LABELS, analyze

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/ui", StaticFiles(directory=Path(__file__).parent / "ui", html=True))
logger = logging.getLogger(__name__)


@app.get("/")
def home():
    return RedirectResponse("ui/")


@app.get("/sample/{name}")
def sample(name: str):
    from fastapi import HTTPException

    if name not in ("coffee", "chelsea") or not (ROOT / f"{name}.png").is_file():
        raise HTTPException(404, "请先运行模型准备脚本")
    return FileResponse(ROOT / f"{name}.png")


@app.get("/config")
def config():
    return {
        "labels": LABELS,
        "ready": all((ROOT / f).is_file() for f in FILES),
        "adb": bool(os.getenv("SPATIAL_ADB_SERIAL")),
    }


async def connect(mode):
    if mode == "screen":
        return None
    import visor_kit

    if mode == "adb":
        return await visor_kit.connect_adb(os.environ["SPATIAL_ADB_SERIAL"])
    return await visor_kit.connect_fake(int(os.getenv("VISOR_PORT", "8099")))


@app.websocket("/live")
async def live(ws: WebSocket):
    host = ws.headers.get("host", "")
    if (
        host.split(":")[0] not in ("127.0.0.1", "localhost")
        or ws.headers.get("origin") != f"http://{host}"
    ):
        await ws.close(code=1008)
        return
    await ws.accept()
    visor = task = None
    hud = Hud(None)
    queue = asyncio.Queue(maxsize=1)
    try:
        opts = await asyncio.wait_for(ws.receive_json(), 8)
        source = opts["source"]
        mode = opts["output"]
        if source not in ("local", "adb") or mode not in ("screen", "fake", "adb"):
            raise ValueError("未知设备类型")
        if source == "adb" and mode == "fake":
            raise ValueError("眼镜输入请选择本机预览或 ADB 输出")
        if "adb" in (source, mode) and not config()["adb"]:
            raise ValueError("请设置 SPATIAL_ADB_SERIAL 后重启")
        if not config()["ready"]:
            raise ValueError("缺少模型，请运行 python -m apps.spatial_ai.assets")
        visor = await asyncio.wait_for(connect("adb" if source == "adb" else mode), 6)
        hud = Hud(visor if mode != "screen" else None)
        if source == "adb":
            if not visor.supports("camera.live"):
                raise ValueError("Visor 未提供 camera.live")
            task = asyncio.create_task(camera(visor, queue))
        await ws.send_json({"ready": True})
        scene = Scene()
        while True:
            try:
                request = await asyncio.wait_for(ws.receive_bytes(), 1.5)
            except TimeoutError:
                await hud.show("")
                continue
            # Two byte prefix: target (0=auto, 1..80=COCO), relative-depth switch.
            if len(request) < 2 or request[0] > len(LABELS) or request[1] > 1:
                raise ValueError("无效的帧设置")
            target = LABELS[request[0] - 1] if request[0] else None
            if task:
                sample = await asyncio.wait_for(
                    queue.get(), 6 if scene.last_time is None else 1.5
                )
                if sample is None:
                    await task
                    raise ValueError("眼镜视频流已结束")
                received, raw = sample
            else:
                received, raw = time.monotonic(), request[2:]
            start = time.perf_counter()
            items, heat = await asyncio.to_thread(analyze, raw, bool(request[1]))
            now = time.monotonic()
            if now - received > 1.0:
                items, heat = [], None
            result = scene.update(items, target, now)
            result.update(ms=round((time.perf_counter() - start) * 1000), heat=heat)
            if task:
                result["jpeg"] = base64.b64encode(raw).decode("ascii")
            await hud.show(result["hint"])
            result["sent"] = hud.shown
            await ws.send_json(result)
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001 - isolate SDK errors to this session
        logger.warning("Spatial session stopped: %s", exc)
        if isinstance(exc, ValueError):
            reason = str(exc)
        elif isinstance(exc, ImportError):
            reason = "请安装空间助手依赖，镜片连接另需 visor-kit"
        else:
            reason = "连接或推理失败，请检查终端日志、Visor 状态及相机权限"
        try:
            await ws.send_json({"error": reason})
            await ws.close()
        except (RuntimeError, OSError):
            pass
    finally:
        await close_bridge(task, hud, visor)
