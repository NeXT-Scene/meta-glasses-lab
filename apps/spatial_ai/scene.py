"""Short lived 2-D tracks, and cautious, frame-relative observations."""

from .vision import iou


def center(item):
    x, y, r, b = item["box"]
    return (x + r) / 2, (y + b) / 2


def covers_scene(item):
    x, y, r, b = item["box"]
    return (r - x) * (b - y) > 0.68


def describe(item, others):
    x, y = center(item)
    where = "左侧" if x < 0.36 else "右侧" if x > 0.64 else "中央"
    hint = f"{item['name']}在画面{where}"
    if covers_scene(item):
        return hint
    candidates = [
        o
        for o in others
        if not covers_scene(o)
        and o["name"] != item["name"]
        and abs(center(o)[0] - x) > 0.11
    ]
    if candidates:
        ref = min(
            candidates,
            key=lambda o: sum((a - b) ** 2 for a, b in zip(center(o), (x, y))),
        )
        side = "左侧" if x < center(ref)[0] else "右侧"
        hint = f"{item['name']}在{ref['name']}{side}"
        if "near" in item and "near" in ref and abs(item["near"] - ref["near"]) > 0.24:
            hint += " · 可能更近" if item["near"] > ref["near"] else " · 可能更远"
    return hint


class Scene:
    def __init__(self):
        self.previous = []
        self.serial = 0
        self.focus = None
        self.last_time = None

    def update(self, detections, target, now):
        if self.last_time is not None and now - self.last_time > 1:
            self.previous = []
        self.last_time = now
        available = self.previous.copy()
        current = []
        for det in detections:
            matches = [p for p in available if p["name"] == det["name"]]
            old = max(matches, key=lambda p: iou(p["box"], det["box"]), default=None)
            if old and iou(old["box"], det["box"]) > 0.3:
                available.remove(old)
                track = dict(det, id=old["id"], hits=old["hits"] + 1)
                track["box"] = [
                    round(0.7 * x + 0.3 * y, 4) for x, y in zip(det["box"], old["box"])
                ]
            else:
                self.serial += 1
                track = dict(det, id=self.serial, hits=1)
            current.append(track)
        self.previous = current
        stable = [d for d in current if d["hits"] >= 2]
        for d in stable:
            d["hint"] = describe(d, stable)
        seen = [d for d in stable if not target or d["name"] == target]
        best = next(
            (o for o in seen if o["id"] == self.focus), seen[0] if seen else None
        )
        self.focus = best["id"] if best else None
        return {
            "items": stable,
            "focus": self.focus,
            "hint": best["hint"] if best else "",
        }
