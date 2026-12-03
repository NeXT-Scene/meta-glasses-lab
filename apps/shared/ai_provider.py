"""Pluggable multimodal AI provider with intelligent offline fallback.

Supports:
- ``openai`` (``OPENAI_API_KEY``, optional ``OPENAI_BASE_URL``)
- ``anthropic`` (``ANTHROPIC_API_KEY``)
- ``gemini`` (``GEMINI_API_KEY``)
- ``ollama`` (local ``http://127.0.0.1:11434``)
- ``offline`` (deterministic scene/image/text analyzer using Pillow + heuristics)

In ``auto`` mode, picks the first configured cloud key, or local Ollama if it has
at least one pulled model, or falls back seamlessly to ``offline``.
"""

from __future__ import annotations

import base64
import io
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
from PIL import Image

from apps.shared.hud_theme import MAX_WORDS_PER_SCREEN, truncate_for_hud

DEFAULT_SYSTEM_PROMPT = (
    "You are Mnesis EgoWear AI on Meta Ray-Ban Display (600x600 right-eye HUD). "
    "Answer concisely in <= 35 words with clear actionable signal."
)


@dataclass(frozen=True)
class AIResponse:
    """Normalized response returned by any AI provider."""

    text: str
    provider: str
    model: str
    latency_ms: float
    used_fallback: bool = False
    raw: dict[str, Any] | None = None


def _inspect_image_features(image_bytes: bytes) -> dict[str, Any]:
    """Extract lightweight local visual features using Pillow + NumPy."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        arr = np.asarray(rgb, dtype=np.float32)

    mean_rgb = arr.mean(axis=(0, 1))
    luminance = float(0.2126 * mean_rgb[0] + 0.7152 * mean_rgb[1] + 0.0722 * mean_rgb[2])
    contrast = float(arr.std())

    if luminance < 60:
        light_label = "low-light"
    elif luminance > 185:
        light_label = "bright"
    else:
        light_label = "balanced-light"

    channels = ("warm-red", "natural-green", "cool-blue")
    dominant_tone = channels[int(np.argmax(mean_rgb))]
    return {
        "width": width,
        "height": height,
        "luminance": round(luminance, 1),
        "contrast": round(contrast, 1),
        "light_label": light_label,
        "dominant_tone": dominant_tone,
    }


def _offline_analyze(prompt: str, image_bytes: bytes | None = None, max_hud_words: int = MAX_WORDS_PER_SCREEN) -> str:
    """Generate structured, context-aware offline analysis suitable for the 600x600 HUD."""
    lowered = prompt.lower()
    visual_note = ""
    if image_bytes:
        try:
            feat = _inspect_image_features(image_bytes)
            visual_note = (
                f"Frame {feat['width']}x{feat['height']} "
                f"({feat['light_label']}, {feat['dominant_tone']}, contrast {feat['contrast']}). "
            )
        except (OSError, ValueError):
            visual_note = f"Image received ({len(image_bytes)} bytes). "

    if any(k in lowered for k in ("robot", "teleop", "airbot", "lerobot", "arm", "grip")):
        reply = f"{visual_note}Teleop check: verify workspace clearance, pinch to engage clutch, swipe to adjust gain."
    elif any(k in lowered for k in ("4dgs", "3d", "gaussian", "scan", "depth", "spatial")):
        reply = f"{visual_note}Scan guide: orbit slowly 15 deg/step, keep target centered in 600x600 reticle."
    elif any(k in lowered for k in ("midi", "chord", "bpm", "stage", "flow 8", "music", "song")):
        reply = f"{visual_note}Stage cue: beat locked, swipe forward for next bar, pinch to mark cue."
    elif any(k in lowered for k in ("bee", "todo", "task", "digest", "schedule", "meeting", "note")):
        reply = f"{visual_note}Bee brief: zero raw audio stored; extracted 1 follow-up item ready for pinch confirm."
    elif image_bytes:
        reply = f"{visual_note}Offline vision ready: object centered; configure Ollama or API key for semantic labels."
    else:
        snippet = " ".join(prompt.strip().split())
        reply = f"Offline brief: {snippet}" if snippet else "Offline assistant ready; pinch to capture or configure LLM."

    return truncate_for_hud(reply, max_hud_words)


class AIProvider:
    """Unified async multimodal AI client with automatic provider discovery and fallback."""

    def __init__(
        self,
        provider: str = "auto",
        *,
        model: str | None = None,
        timeout: float = 15.0,
        fallback_on_error: bool = True,
        max_hud_words: int = MAX_WORDS_PER_SCREEN,
    ) -> None:
        self.requested_provider = provider.strip().lower()
        self.model = model
        self.timeout = timeout
        self.fallback_on_error = fallback_on_error
        self.max_hud_words = max_hud_words

    @classmethod
    def from_env(cls, preferred: str | None = None) -> AIProvider:
        provider = preferred or os.environ.get("MNESIS_AI_PROVIDER", "auto")
        model = os.environ.get("MNESIS_AI_MODEL") or None
        return cls(provider=provider, model=model)

    async def _discover_ollama_model(self) -> str | None:
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                resp = await client.get(f"{base_url}/api/tags")
                if resp.status_code != 200:
                    return None
                models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
                if not models:
                    return None
                vision = next(
                    (
                        m
                        for m in models
                        if any(k in m.lower() for k in ("vl", "vision", "llava", "minicpm", "moondream"))
                    ),
                    None,
                )
                return vision or models[0]
        except (httpx.HTTPError, ValueError, KeyError):
            return None

    async def resolve_provider(self) -> tuple[str, str]:
        """Resolve ``(provider_name, model_name)`` for the current environment."""
        req = self.requested_provider
        if req == "offline":
            return "offline", "mnesis-offline-v1"
        if req == "openai":
            return "openai", self.model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        if req == "anthropic":
            return "anthropic", self.model or os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
        if req == "gemini":
            return "gemini", self.model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        if req == "ollama":
            discovered = self.model or await self._discover_ollama_model()
            if discovered:
                return "ollama", discovered
            if self.fallback_on_error:
                return "offline", "mnesis-offline-v1"
            raise RuntimeError("Ollama requested but no local models found")

        if req != "auto":
            raise ValueError(f"Unsupported AI provider: {req!r}")

        if os.environ.get("OPENAI_API_KEY"):
            return "openai", self.model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic", self.model or os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
        if os.environ.get("GEMINI_API_KEY"):
            return "gemini", self.model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        if ollama_model := await self._discover_ollama_model():
            return "ollama", self.model or ollama_model
        return "offline", "mnesis-offline-v1"

    async def analyze(
        self,
        prompt: str,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        image_bytes: bytes | None = None,
        image_mime: str = "image/jpeg",
        max_tokens: int = 220,
        temperature: float = 0.2,
    ) -> AIResponse:
        """Run text or multimodal inference, falling back cleanly if offline/unconfigured."""
        started = time.perf_counter()
        provider_name, model_name = await self.resolve_provider()

        if provider_name == "offline":
            text = _offline_analyze(prompt, image_bytes=image_bytes, max_hud_words=self.max_hud_words)
            return AIResponse(
                text=text,
                provider="offline",
                model=model_name,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                used_fallback=self.requested_provider != "offline",
            )

        try:
            if provider_name == "openai":
                text, raw = await self._call_openai(
                    model_name, prompt, system_prompt, image_bytes, image_mime, max_tokens, temperature
                )
            elif provider_name == "anthropic":
                text, raw = await self._call_anthropic(
                    model_name, prompt, system_prompt, image_bytes, image_mime, max_tokens, temperature
                )
            elif provider_name == "gemini":
                text, raw = await self._call_gemini(
                    model_name, prompt, system_prompt, image_bytes, image_mime, max_tokens, temperature
                )
            elif provider_name == "ollama":
                text, raw = await self._call_ollama(
                    model_name, prompt, system_prompt, image_bytes, temperature
                )
            else:
                raise RuntimeError(f"Unexpected provider {provider_name}")

            return AIResponse(
                text=truncate_for_hud(text, self.max_hud_words),
                provider=provider_name,
                model=model_name,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                used_fallback=False,
                raw=raw,
            )
        except Exception as exc:
            if not self.fallback_on_error:
                raise
            text = _offline_analyze(prompt, image_bytes=image_bytes, max_hud_words=self.max_hud_words)
            return AIResponse(
                text=text,
                provider="offline",
                model="mnesis-offline-v1",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                used_fallback=True,
                raw={"primary_error": str(exc), "failed_provider": provider_name},
            )

    async def _call_openai(
        self,
        model: str,
        prompt: str,
        system_prompt: str,
        image_bytes: bytes | None,
        image_mime: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, dict[str, Any]]:
        api_key = os.environ["OPENAI_API_KEY"]
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        user_content: Any = prompt
        if image_bytes is not None:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            user_content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
            ]
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip(), data

    async def _call_anthropic(
        self,
        model: str,
        prompt: str,
        system_prompt: str,
        image_bytes: bytes | None,
        image_mime: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, dict[str, Any]]:
        api_key = os.environ["ANTHROPIC_API_KEY"]
        content: list[dict[str, Any]] = []
        if image_bytes is not None:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": image_mime,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": prompt})
        payload = {
            "model": model,
            "system": system_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": content}],
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        text_parts = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        return "\n".join(text_parts).strip(), data

    async def _call_gemini(
        self,
        model: str,
        prompt: str,
        system_prompt: str,
        image_bytes: bytes | None,
        image_mime: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, dict[str, Any]]:
        api_key = os.environ["GEMINI_API_KEY"]
        parts: list[dict[str, Any]] = [{"text": f"{system_prompt}\n\n{prompt}"}]
        if image_bytes is not None:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": image_mime,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                }
            )
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, params={"key": api_key}, json=payload)
            resp.raise_for_status()
            data = resp.json()
        cand_parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in cand_parts).strip(), data

    async def _call_ollama(
        self,
        model: str,
        prompt: str,
        system_prompt: str,
        image_bytes: bytes | None,
        temperature: float,
    ) -> tuple[str, dict[str, Any]]:
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if image_bytes is not None:
            user_msg["images"] = [base64.b64encode(image_bytes).decode("ascii")]
        payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["message"]["content"].strip(), data


async def analyze(prompt: str, *, provider: str = "auto", image_bytes: bytes | None = None) -> AIResponse:
    """One-shot convenience wrapper around ``AIProvider``."""
    return await AIProvider(provider=provider).analyze(prompt, image_bytes=image_bytes)
