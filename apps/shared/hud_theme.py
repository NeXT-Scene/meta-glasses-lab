"""Phidias × Meta Ray-Ban Display (600x600 additive HUD) theme & validators.

Adapts Mnesis Phidias design tokens (`#F4F0E7` cream, `#D8794F` terra-bright,
`#36545C` Aegean, φ = 1.618 rhythm, 8-point grid) for optical waveguide
displays where pure black (`#000000`) renders optically transparent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from visor_kit import layout as vk

# --- Display Optical Geometry & Design Redlines ---
DISPLAY_SIZE = 600
SAFE_MARGIN_RATIO = 0.08
SAFE_MARGIN_PX = 48  # 8% of 600px
PHI = 1.618
MIN_FONT_PX = 24
MAX_WORDS_PER_SCREEN = 40

# --- Phidias Additive Palette (Pure black = transparent) ---
BG_TRANSPARENT = "#000000"
CREAM = "#F4F0E7"
PAPER = "#FBF9F3"
INK_PRIMARY = CREAM
INK_SECONDARY = "#A39B8B"
TERRA_BRIGHT = "#D8794F"
ACCENT_TERRA = TERRA_BRIGHT
AEGEAN_DEEP = "#36545C"
AEGEAN_BRIGHT = "#5B8A96"
ACCENT_AEGEAN = AEGEAN_BRIGHT
TRACK_DARK = "#211D17"
GREEN = "#30D158"
AMBER = "#F5A623"
RED = "#E5484D"

# Token regex: counts each CJK ideograph as 1 unit and each ASCII/Latin word as 1 unit.
_WORD_TOKEN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]|[A-Za-z0-9]+(?:[._:-][A-Za-z0-9]+)*")


class HudConstraintError(ValueError):
    """Raised when a HUD layout violates Phidias optical readability redlines."""


@dataclass(frozen=True)
class HudValidationResult:
    """Structured result from validating a HUD layout or Briefing card."""

    ok: bool
    word_count: int
    max_words: int
    byte_size: int
    max_bytes: int
    violations: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)


def count_hud_words(text: str) -> int:
    """Count readable word units in mixed Chinese/English HUD copy.

    Each CJK character counts as 1 unit; each contiguous alphanumeric/Latin token
    counts as 1 word. Punctuation and whitespace do not consume budget.
    """
    if not text:
        return 0
    return len(_WORD_TOKEN_RE.findall(text))


def truncate_for_hud(text: str, max_words: int = MAX_WORDS_PER_SCREEN) -> str:
    """Trim ``text`` so ``count_hud_words(result) <= max_words``, appending ``…`` if clipped."""
    if max_words <= 0:
        return ""
    if count_hud_words(text) <= max_words:
        return text.strip()

    matches = list(_WORD_TOKEN_RE.finditer(text))
    cutoff = matches[max_words - 1].end()
    clipped = text[:cutoff].rstrip(" ,.;:!?，。；：！？")
    return f"{clipped}…"


def extract_layout_texts(node: Any) -> list[str]:
    """Collect all user-visible text strings inside a ``visor_kit.layout`` node tree."""
    collected: list[str] = []

    def _walk(item: Any) -> None:
        if isinstance(item, dict):
            node_type = item.get("type")
            if node_type in ("text", "button") and isinstance(item.get("text"), str):
                collected.append(item["text"])
            if isinstance(item.get("toast"), str) and item["toast"]:
                pass  # toast is transient feedback, not main screen copy
            for key in ("root", "children"):
                if key in item:
                    _walk(item[key])
        elif isinstance(item, list):
            for child in item:
                _walk(child)

    _walk(node)
    return collected


def _check_single_screen(
    screen_node: Any,
    label: str,
    max_words: int,
    min_margin_px: int,
) -> tuple[int, list[str], list[str]]:
    texts = extract_layout_texts(screen_node)
    words = sum(count_hud_words(t) for t in texts)
    violations: list[str] = []
    if words > max_words:
        violations.append(f"{label}: {words} words exceeds limit of {max_words}")

    root = screen_node.get("root") if isinstance(screen_node, dict) and "root" in screen_node else screen_node
    if isinstance(root, dict) and "padding" in root:
        padding = root["padding"]
        if isinstance(padding, (int, float)) and padding < min_margin_px:
            violations.append(f"{label}: root padding {padding}px < {min_margin_px}px (8% safe margin)")
    return words, texts, violations


def validate_hud_layout(
    payload: dict[str, Any],
    *,
    max_words: int = MAX_WORDS_PER_SCREEN,
    min_margin_px: int = SAFE_MARGIN_PX,
    strict: bool = False,
) -> HudValidationResult:
    """Validate a ``display.layout.show`` or ``display.cards.set`` payload against HUD redlines."""
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    byte_size = len(encoded)
    violations: list[str] = []
    all_texts: list[str] = []
    peak_words = 0

    if byte_size > vk.MAX_CARD_BYTES:
        violations.append(f"Payload size {byte_size} bytes exceeds MAX_CARD_BYTES ({vk.MAX_CARD_BYTES})")

    if "layout" in payload and isinstance(payload["layout"], dict):
        # Briefing card: validate primary face and each detail page separately
        words, texts, v = _check_single_screen(payload["layout"], "card.layout", max_words, min_margin_px)
        peak_words = max(peak_words, words)
        all_texts.extend(texts)
        violations.extend(v)

        detail = payload.get("detail")
        if isinstance(detail, dict):
            root = detail.get("root", {})
            children = root.get("children", []) if isinstance(root, dict) else []
            pager_node = next(
                (c for c in children if isinstance(c, dict) and c.get("type") == "pager"),
                None,
            )
            if pager_node and isinstance(pager_node.get("children"), list):
                for idx, page_node in enumerate(pager_node["children"], start=1):
                    pw, pt, pv = _check_single_screen(
                        page_node,
                        f"card.detail.page[{idx}]",
                        max_words,
                        min_margin_px,
                    )
                    peak_words = max(peak_words, pw)
                    all_texts.extend(pt)
                    violations.extend(pv)
            else:
                dw, dt, dv = _check_single_screen(detail, "card.detail", max_words, min_margin_px)
                peak_words = max(peak_words, dw)
                all_texts.extend(dt)
                violations.extend(dv)
    else:
        words, texts, v = _check_single_screen(payload, "layout", max_words, min_margin_px)
        peak_words = words
        all_texts.extend(texts)
        violations.extend(v)

    result = HudValidationResult(
        ok=not violations,
        word_count=peak_words,
        max_words=max_words,
        byte_size=byte_size,
        max_bytes=vk.MAX_CARD_BYTES,
        violations=violations,
        texts=all_texts,
    )
    if strict and not result.ok:
        raise HudConstraintError("; ".join(violations))
    return result


def phidias_layout(
    *children: dict[str, Any],
    padding: int = SAFE_MARGIN_PX,
    gap: int = 16,
    background: str = BG_TRANSPARENT,
    **fields: Any,
) -> dict[str, Any]:
    """Build a ``display.layout.show`` payload with 8% (48px) safe margin and pure-black ground."""
    return vk.layout(*children, padding=padding, gap=gap, background=background, **fields)


def phidias_header(
    title: str,
    *,
    badge: str | None = None,
    icon: str | None = None,
    accent: str = TERRA_BRIGHT,
) -> dict[str, Any]:
    """Build a high-contrast Phidias HUD header row."""
    left_items: list[dict[str, Any]] = []
    if icon:
        left_items.append(vk.icon(icon, size=24, color=accent))
    left_items.append(vk.text(title, style="title", color=CREAM, max_lines=1, shrink=1.0))

    if badge:
        return vk.row(
            vk.row(*left_items, gap=8, cross_align="center", shrink=1.0),
            vk.text(badge, style="meta", color=accent, max_lines=1, align="end"),
            align="space_between",
            cross_align="center",
            gap=12,
        )
    return vk.row(*left_items, gap=8, cross_align="center")


def phidias_metric(
    value: str,
    label: str,
    *,
    delta: str | None = None,
    rising: bool = True,
) -> dict[str, Any]:
    """Build a large optical metric block with optional delta indicator."""
    nodes: list[dict[str, Any]] = [
        vk.text(value, style="heading", color=CREAM, max_lines=1),
        vk.text(label, style="meta", color=INK_SECONDARY, max_lines=1),
    ]
    if delta is not None:
        nodes.append(vk.change(delta, rising=rising))
    return vk.column(*nodes, gap=4)


def phidias_status_pill(label: str, *, color: str = TERRA_BRIGHT) -> dict[str, Any]:
    """Build a restrained status indicator row (Phidias rejects loud pill bubbles)."""
    return vk.row(
        vk.icon("dot", size=12, color=color),
        vk.text(label, style="meta", color=color, max_lines=1),
        gap=8,
        cross_align="center",
    )


def phidias_progress(fraction: float, *, color: str = TERRA_BRIGHT) -> dict[str, Any]:
    """Build a terracotta-accented progress bar over warm dark track."""
    filled = min(1.0, max(0.0, float(fraction)))
    return vk.row(
        vk.row(grow=filled, background=color),
        vk.row(grow=1.0 - filled),
        height=8,
        background=TRACK_DARK,
        cross_align="stretch",
    )


def phidias_briefing(
    title: str,
    summary: str,
    *,
    status: str | None = None,
    hint: str | None = None,
    progress_value: float | None = None,
    icon: str = "sparkles",
    auto_truncate: bool = True,
    strict: bool = False,
) -> dict[str, Any]:
    """Build a compliant single-screen Phidias HUD briefing layout (<=40 words)."""
    reserved_words = (
        count_hud_words(title)
        + (count_hud_words(status) if status else 0)
        + (count_hud_words(hint) if hint else 0)
    )
    body_budget = max(1, MAX_WORDS_PER_SCREEN - reserved_words)
    body_text = truncate_for_hud(summary, body_budget) if auto_truncate else summary

    children: list[dict[str, Any]] = [
        phidias_header(title, badge=status, icon=icon),
        vk.text(body_text, style="body", color=CREAM, max_lines=4),
    ]
    if progress_value is not None:
        children.append(phidias_progress(progress_value))
    if hint:
        children.append(vk.text(hint, style="meta", color=INK_SECONDARY, max_lines=1))

    built = phidias_layout(*children)
    if strict:
        validate_hud_layout(built, strict=True)
    return built


def phidias_card(
    id: str,
    name: str,
    *children: dict[str, Any],
    icon: str = "bell",
    detail: list[dict[str, Any]] | None = None,
    pages: list[dict[str, Any]] | None = None,
    strict: bool = False,
    **fields: Any,
) -> dict[str, Any]:
    """Build a Phidias-styled ``display.cards.set`` Briefing card."""
    fields.setdefault("padding", SAFE_MARGIN_PX)
    fields.setdefault("gap", 12)
    built = vk.card(id, name, *children, icon=icon, detail=detail, pages=pages, **fields)
    if strict:
        validate_hud_layout(built, strict=True)
    return built
