"""CPU detection and within-frame ordinal depth. No frame storage."""

import io
from functools import lru_cache

import numpy as np
from PIL import Image

from .assets import ROOT

LABELS = [
    "人",
    "自行车",
    "汽车",
    "摩托车",
    "飞机",
    "公交车",
    "火车",
    "卡车",
    "船",
    "红绿灯",
    "消防栓",
    "停车标志",
    "停车计时器",
    "长椅",
    "鸟",
    "猫",
    "狗",
    "马",
    "羊",
    "牛",
    "大象",
    "熊",
    "斑马",
    "长颈鹿",
    "背包",
    "雨伞",
    "手提包",
    "领带",
    "行李箱",
    "飞盘",
    "滑雪板",
    "单板滑雪板",
    "球",
    "风筝",
    "棒球棒",
    "棒球手套",
    "滑板",
    "冲浪板",
    "网球拍",
    "瓶子",
    "酒杯",
    "杯子",
    "叉子",
    "刀",
    "勺子",
    "碗",
    "香蕉",
    "苹果",
    "三明治",
    "橙子",
    "西兰花",
    "胡萝卜",
    "热狗",
    "披萨",
    "甜甜圈",
    "蛋糕",
    "椅子",
    "沙发",
    "盆栽",
    "床",
    "餐桌",
    "马桶",
    "电视",
    "笔记本电脑",
    "鼠标",
    "遥控器",
    "键盘",
    "手机",
    "微波炉",
    "烤箱",
    "烤面包机",
    "水槽",
    "冰箱",
    "书",
    "时钟",
    "花瓶",
    "剪刀",
    "泰迪熊",
    "吹风机",
    "牙刷",
]


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = sum((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b)) - x * y
    return x * y / max(1e-8, union)


def decode_frame(raw):
    if not raw or len(raw) > 2_000_000:
        raise ValueError("图像过大或为空")
    with Image.open(io.BytesIO(raw), formats=["JPEG"]) as im:
        if min(im.size) < 16 or max(im.size) > 1920:
            raise ValueError("图像尺寸超限")
        return im.convert("RGB")


@lru_cache(maxsize=2)
def session(name):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 3
    settings.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(ROOT / name), settings, providers=["CPUExecutionProvider"]
    )


def detect(image, threshold=0.38):
    scale = 416 / max(image.size)
    w, h = [max(1, int(n * scale)) for n in image.size]
    pixels = np.full((416, 416, 3), 114, dtype=np.float32)
    pixels[:h, :w] = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR))[
        :, :, ::-1
    ]
    data = pixels.transpose(2, 0, 1)[None]
    preds = session("yolox_tiny.onnx").run(None, {"images": data})[0][0]
    scores = preds[:, 4] * preds[:, 5:].max(axis=1)
    result = []
    # YOLOX export leaves the three feature pyramid grids undecoded.
    for idx in np.argsort(-scores):
        if scores[idx] < threshold or len(result) >= 16:
            break
        p = preds[idx]
        name = LABELS[int(p[5:].argmax())]
        offset = int(idx)
        for stride in (8, 16, 32):
            side = 416 // stride
            if offset < side * side:
                break
            offset -= side * side
        center = (p[:2] + [offset % side, offset // side]) * stride
        half = np.exp(p[2:4]) * stride / 2
        box = (
            np.clip(np.concatenate((center - half, center + half)) / [w, h, w, h], 0, 1)
            .round(4)
            .tolist()
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if any(d["name"] == name and iou(d["box"], box) > 0.45 for d in result):
            continue
        result.append({"name": name, "score": round(float(scores[idx]), 3), "box": box})
    return result


def depth_map(image):
    rgb = (
        np.asarray(image.resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32)
        / 255
    )
    data = ((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32)
    z = session("model-small.onnx").run(None, {"0": data.transpose(2, 0, 1)[None]})[0][
        0
    ]
    lo, hi = np.percentile(z, [3, 97])
    if not np.isfinite([lo, hi]).all() or hi - lo < 1e-5:
        return None
    return np.clip((z - lo) / (hi - lo), 0, 1)


def analyze(raw, depth):
    image = decode_frame(raw)
    items = detect(image)
    heat = None
    if depth:
        z = depth_map(image)
        if z is not None:
            heat = np.rint(z[::4, ::4] * 255).astype(np.uint8).flatten().tolist()
            for item in items:
                x, y, r, b = np.rint(np.array(item["box"]) * 256).astype(int)
                dx, dy = (r - x) // 4, (b - y) // 4
                patch = z[y + dy : b - dy, x + dx : r - dx]
                if patch.size >= 25 and np.std(patch) < 0.2:
                    item["near"] = round(float(np.median(patch)), 2)
    return items, heat
