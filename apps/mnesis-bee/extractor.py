"""Mnesis Bee streaming conversation extractor: zero raw audio on disk, bilingual 4-pillar memory & .ics/.md export."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
import uuid
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

_ZH_WEEKDAY_MAP = {
    "一": 0,
    "二": 1,
    "三": 2,
    "四": 3,
    "五": 4,
    "六": 5,
    "日": 6,
    "天": 6,
}

_EN_WEEKDAY_MAP = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


@dataclass(slots=True)
class TranscriptTurn:
    """Ephemeral in-memory speech or assistant turn (zero audio persisted)."""

    speaker: str
    text: str
    timestamp: datetime = field(default_factory=lambda: datetime.now().astimezone())
    source: str = "voice.transcripts"


@dataclass(slots=True)
class TodoItem:
    id: str
    title: str
    owner: str = "我"
    due_hint: str = ""
    priority: str = "normal"
    archived: bool = False
    source_text: str = ""


@dataclass(slots=True)
class CalendarEvent:
    id: str
    title: str
    start_dt: datetime
    end_dt: datetime
    location: str = ""
    attendees: list[str] = field(default_factory=list)
    archived: bool = False
    source_text: str = ""


@dataclass(slots=True)
class RecommendationItem:
    id: str
    kind: str  # book | paper | hardware | tool
    name: str
    context: str = ""
    source_speaker: str = ""
    archived: bool = False


@dataclass(slots=True)
class ContactPreference:
    id: str
    person: str
    preference: str
    category: str = "general"  # drink | food | schedule | comms | general
    archived: bool = False
    source_text: str = ""


@dataclass(slots=True)
class BeeMemoryPack:
    """Aggregated 4-category extracted memory state."""

    todos: list[TodoItem] = field(default_factory=list)
    events: list[CalendarEvent] = field(default_factory=list)
    recommendations: list[RecommendationItem] = field(default_factory=list)
    contacts: list[ContactPreference] = field(default_factory=list)
    provider: str = "offline"
    ephemeral_audio_policy: str = "zero_disk"

    def total_count(self) -> int:
        return len(self.todos) + len(self.events) + len(self.recommendations) + len(self.contacts)

    def pending_count(self) -> int:
        return sum(
            1
            for group in (self.todos, self.events, self.recommendations, self.contacts)
            for item in group
            if not item.archived
        )

    def archive_pending(self) -> int:
        count = 0
        for group in (self.todos, self.events, self.recommendations, self.contacts):
            for item in group:
                if not item.archived:
                    item.archived = True
                    count += 1
        return count

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "ephemeral_audio_policy": self.ephemeral_audio_policy,
            "total_count": self.total_count(),
            "pending_count": self.pending_count(),
            "todos": [
                {
                    "id": t.id,
                    "title": t.title,
                    "owner": t.owner,
                    "due_hint": t.due_hint,
                    "priority": t.priority,
                    "archived": t.archived,
                }
                for t in self.todos
            ],
            "events": [
                {
                    "id": e.id,
                    "title": e.title,
                    "start": e.start_dt.isoformat(),
                    "end": e.end_dt.isoformat(),
                    "location": e.location,
                    "attendees": e.attendees,
                    "archived": e.archived,
                }
                for e in self.events
            ],
            "recommendations": [
                {
                    "id": r.id,
                    "kind": r.kind,
                    "name": r.name,
                    "context": r.context,
                    "source_speaker": r.source_speaker,
                    "archived": r.archived,
                }
                for r in self.recommendations
            ],
            "contacts": [
                {
                    "id": c.id,
                    "person": c.person,
                    "preference": c.preference,
                    "category": c.category,
                    "archived": c.archived,
                }
                for c in self.contacts
            ],
        }


def _stable_id(prefix: str, key: str) -> str:
    return f"{prefix}-{uuid.uuid5(uuid.NAMESPACE_DNS, key.strip().lower()).hex[:8]}"


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"[。！？!?;\n]+", text)
    return [p.strip() for p in parts if p.strip()]


def _parse_relative_datetime(clause: str, ref: datetime) -> datetime | None:
    """Parse bilingual date/time expressions relative to `ref`."""
    low = clause.lower()

    # Explicit YYYY-MM-DD HH:MM
    iso_m = re.search(r"(\d{4}-\d{2}-\d{2})(?:[ T](\d{1,2}):(\d{2}))?", clause)
    if iso_m:
        base_d = datetime.fromisoformat(iso_m.group(1)).date()
        hour = int(iso_m.group(2) or 10)
        minute = int(iso_m.group(3) or 0)
        return datetime(base_d.year, base_d.month, base_d.day, hour, minute, tzinfo=ref.tzinfo)

    day_offset: int | None = None
    if "后天" in clause or "day after tomorrow" in low:
        day_offset = 2
    elif "明天" in clause or "tomorrow" in low:
        day_offset = 1
    elif "今天" in clause or "今晚" in clause or "today" in low or "tonight" in low:
        day_offset = 0
    else:
        zh_wk = re.search(r"(?:下)?周([一二三四五六日天])", clause)
        if zh_wk:
            target = _ZH_WEEKDAY_MAP[zh_wk.group(1)]
            delta = (target - ref.weekday()) % 7
            if "下周" in clause and delta <= 0:
                delta += 7
            elif delta == 0:
                delta = 7
            day_offset = delta
        else:
            for name, wd in _EN_WEEKDAY_MAP.items():
                if name in low:
                    delta = (wd - ref.weekday()) % 7
                    if f"next {name}" in low or delta == 0:
                        delta = delta + 7 if delta == 0 else delta
                    day_offset = delta
                    break

    # Extract time of day
    hour: int | None = None
    minute = 0

    zh_time = re.search(r"(上午|早上|中午|下午|晚上|今晚)?\s*(\d{1,2})\s*[点:：]\s*(\d{1,2}|半)?", clause)
    en_time = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b|\bat\s+(\d{1,2}):(\d{2})\b", low)

    if zh_time and (zh_time.group(1) or zh_time.group(3) or "点" in zh_time.group(0)):
        period = zh_time.group(1) or ""
        h = int(zh_time.group(2))
        m_raw = zh_time.group(3)
        minute = 30 if m_raw == "半" else int(m_raw or 0)
        if (period in ("下午", "晚上", "今晚") and h < 12) or (period == "中午" and h < 11):
            h += 12
        hour = h
    elif en_time:
        if en_time.group(1):
            h = int(en_time.group(1))
            minute = int(en_time.group(2) or 0)
            ampm = en_time.group(3)
            if ampm == "pm" and h < 12:
                h += 12
            elif ampm == "am" and h == 12:
                h = 0
            hour = h
        else:
            hour = int(en_time.group(4))
            minute = int(en_time.group(5))

    if day_offset is None and hour is None:
        return None

    target_date = (ref + timedelta(days=day_offset or 0)).date()
    final_hour = hour if hour is not None else 10
    return datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        min(23, final_hour),
        min(59, minute),
        tzinfo=ref.tzinfo,
    )


class StreamingMemoryExtractor:
    """Zero-disk streaming dialogue extractor with pluggable OpenAI/Anthropic/Ollama + offline engine."""

    _HARDWARE_KEYWORDS = (
        "Behringer FLOW 8",
        "FLOW 8",
        "Keystation",
        "MPK Mini",
        "Keychron",
        "Meta Ray-Ban",
        "Neural Band",
        "AirPods",
        "Raspberry Pi",
        "Jetson",
        "AIRBOT",
        "LeRobot",
        "Sony",
        "Shure",
        "示波器",
        "机械键盘",
        "声卡",
        "调音台",
        "麦克风",
    )

    _TODO_ZH_RE = re.compile(
        r"(?:我|咱|我们|待会|回头|记得|别忘了|一定|需要|答应|负责|todo[:：]?|待办[:：]?)"
        r".{1,45}?(?:发|寄|写|整理|提交|准备|确认|同步|更新|回复|买|预订|修理|测试|完成|归档|send|finish|prepare|review|book)",
        re.IGNORECASE,
    )
    _TODO_EN_RE = re.compile(
        r"\b(?:i'll|i will|i need to|we should|remember to|don't forget to|todo:|action item:|let me)\s+([^,.!?;\n]{4,80})",
        re.IGNORECASE,
    )
    _EVENT_HINT_RE = re.compile(
        r"(?:开会|对齐|复盘|路演|见面|吃饭|午餐|晚餐|咖啡|会议|约在|日程|meeting|sync|call|lunch|dinner|coffee|demo|review)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        provider: str | None = None,
        max_buffer_turns: int = 64,
        ollama_host: str | None = None,
        ollama_model: str | None = None,
    ) -> None:
        self.explicit_provider = provider
        self.ollama_host = (ollama_host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = ollama_model or os.environ.get("OLLAMA_MODEL") or "qwen2.5:7b"
        self.ephemeral_audio_policy = "zero_disk"
        # Rolling in-memory text buffer only; raw audio is never accepted or persisted
        self._turn_buffer: deque[TranscriptTurn] = deque(maxlen=max_buffer_turns)
        self.pack = BeeMemoryPack()
        self._seen_keys: set[str] = set()

    @property
    def buffered_turns(self) -> list[TranscriptTurn]:
        return list(self._turn_buffer)

    def purge_transcript_buffer(self) -> None:
        """Explicitly wipe transient in-memory transcript turns."""
        self._turn_buffer.clear()

    def active_provider(self) -> str:
        if self.explicit_provider:
            return self.explicit_provider
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"
        if self._ollama_reachable():
            return "ollama"
        return "offline"

    def _ollama_reachable(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.ollama_host}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=0.5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def ingest_transcript(
        self,
        transcript: str,
        speaker: str = "对话",
        timestamp: datetime | None = None,
        source: str = "cli",
    ) -> BeeMemoryPack:
        """Parse a multi-line or single-utterance bilingual transcript and return newly extracted items."""
        lines = [ln.strip() for ln in transcript.splitlines() if ln.strip()]
        delta = BeeMemoryPack(provider=self.active_provider())
        ref_time = timestamp or datetime.now().astimezone()

        for raw in lines:
            spk = speaker
            text = raw
            spk_match = re.match(r"^([A-Za-z0-9_\u4e00-\u9fff]{1,16})\s*[:：]\s*(.+)$", raw)
            if spk_match:
                spk = spk_match.group(1).strip()
                text = spk_match.group(2).strip()
            turn = TranscriptTurn(speaker=spk, text=text, timestamp=ref_time, source=source)
            sub = self.ingest_turn(turn)
            delta.todos.extend(sub.todos)
            delta.events.extend(sub.events)
            delta.recommendations.extend(sub.recommendations)
            delta.contacts.extend(sub.contacts)
            delta.provider = sub.provider

        return delta

    def ingest_turn(self, turn: TranscriptTurn) -> BeeMemoryPack:
        """Process one streaming turn in-memory and merge deduplicated extractions into `self.pack`."""
        self._turn_buffer.append(turn)
        provider = self.active_provider()
        extracted: BeeMemoryPack | None = None

        if provider == "openai":
            extracted = self._extract_with_openai(turn)
        elif provider == "anthropic":
            extracted = self._extract_with_anthropic(turn)
        elif provider == "ollama":
            extracted = self._extract_with_ollama(turn)

        if extracted is None:
            extracted = self._extract_offline(turn)

        delta = BeeMemoryPack(provider=extracted.provider)
        for todo in extracted.todos:
            key = f"todo:{todo.title.lower()}"
            if key not in self._seen_keys:
                self._seen_keys.add(key)
                self.pack.todos.append(todo)
                delta.todos.append(todo)
        for ev in extracted.events:
            key = f"event:{ev.title.lower()}:{ev.start_dt.isoformat(timespec='minutes')}"
            if key not in self._seen_keys:
                self._seen_keys.add(key)
                self.pack.events.append(ev)
                delta.events.append(ev)
        for rec in extracted.recommendations:
            key = f"rec:{rec.kind}:{rec.name.lower()}"
            if key not in self._seen_keys:
                self._seen_keys.add(key)
                self.pack.recommendations.append(rec)
                delta.recommendations.append(rec)
        for crm in extracted.contacts:
            key = f"crm:{crm.person.lower()}:{crm.preference.lower()}"
            if key not in self._seen_keys:
                self._seen_keys.add(key)
                self.pack.contacts.append(crm)
                delta.contacts.append(crm)

        self.pack.provider = extracted.provider
        return delta

    def _build_llm_prompt(self, turn: TranscriptTurn) -> str:
        return (
            "你是 Mnesis Bee 对话记忆抽取器（零原始音频留存）。请从以下对话中抽取 JSON："
            '{"todos":[{"title":"","owner":"","due_hint":"","priority":"high|normal"}],'
            '"events":[{"title":"","start_iso":"","duration_min":60,"location":"","attendees":[]}],'
            '"recommendations":[{"kind":"book|paper|hardware|tool","name":"","context":""}],'
            '"contacts":[{"person":"","preference":"","category":"drink|food|schedule|comms|general"}]}。'
            f"当前时间：{turn.timestamp.isoformat()}。说话人：{turn.speaker}。内容：{turn.text}"
        )

    def _parse_llm_json(self, content: str, provider: str, turn: TranscriptTurn) -> BeeMemoryPack | None:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None

        pack = BeeMemoryPack(provider=provider)
        for item in data.get("todos") or []:
            title = str(item.get("title") or "").strip()
            if title:
                pack.todos.append(
                    TodoItem(
                        id=_stable_id("todo", title),
                        title=title,
                        owner=str(item.get("owner") or turn.speaker),
                        due_hint=str(item.get("due_hint") or ""),
                        priority=str(item.get("priority") or "normal"),
                        source_text=turn.text,
                    )
                )
        for item in data.get("events") or []:
            title = str(item.get("title") or "").strip()
            start_iso = str(item.get("start_iso") or "").strip()
            if title and start_iso:
                try:
                    start_dt = datetime.fromisoformat(start_iso)
                    if start_dt.tzinfo is None:
                        start_dt = start_dt.replace(tzinfo=turn.timestamp.tzinfo)
                    dur = int(item.get("duration_min") or 60)
                    pack.events.append(
                        CalendarEvent(
                            id=_stable_id("evt", f"{title}:{start_dt.isoformat()}"),
                            title=title,
                            start_dt=start_dt,
                            end_dt=start_dt + timedelta(minutes=dur),
                            location=str(item.get("location") or ""),
                            attendees=[str(a) for a in (item.get("attendees") or [])],
                            source_text=turn.text,
                        )
                    )
                except ValueError:
                    pass
        for item in data.get("recommendations") or []:
            name = str(item.get("name") or "").strip()
            if name:
                pack.recommendations.append(
                    RecommendationItem(
                        id=_stable_id("rec", name),
                        kind=str(item.get("kind") or "tool"),
                        name=name,
                        context=str(item.get("context") or ""),
                        source_speaker=turn.speaker,
                    )
                )
        for item in data.get("contacts") or []:
            person = str(item.get("person") or "").strip()
            pref = str(item.get("preference") or "").strip()
            if person and pref:
                pack.contacts.append(
                    ContactPreference(
                        id=_stable_id("crm", f"{person}:{pref}"),
                        person=person,
                        preference=pref,
                        category=str(item.get("category") or "general"),
                        source_text=turn.text,
                    )
                )
        return pack

    def _extract_with_openai(self, turn: TranscriptTurn) -> BeeMemoryPack | None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return None
        payload = {
            "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            "messages": [{"role": "user", "content": self._build_llm_prompt(turn)}],
            "temperature": 0.1,
            "max_tokens": 500,
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return self._parse_llm_json(body["choices"][0]["message"]["content"], "openai", turn)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError, IndexError):
            return None

    def _extract_with_anthropic(self, turn: TranscriptTurn) -> BeeMemoryPack | None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return None
        payload = {
            "model": os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
            "max_tokens": 500,
            "messages": [{"role": "user", "content": self._build_llm_prompt(turn)}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return self._parse_llm_json(body["content"][0]["text"], "anthropic", turn)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError, IndexError):
            return None

    def _extract_with_ollama(self, turn: TranscriptTurn) -> BeeMemoryPack | None:
        payload = {"model": self.ollama_model, "prompt": self._build_llm_prompt(turn), "stream": False}
        req = urllib.request.Request(
            f"{self.ollama_host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return self._parse_llm_json(body.get("response", ""), "ollama", turn)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError):
            return None

    def _extract_offline(self, turn: TranscriptTurn) -> BeeMemoryPack:
        pack = BeeMemoryPack(provider="offline")
        for sent in _split_sentences(turn.text):
            self._extract_todos_from_sentence(sent, turn, pack)
            self._extract_events_from_sentence(sent, turn, pack)
            self._extract_recommendations_from_sentence(sent, turn, pack)
            self._extract_contacts_from_sentence(sent, turn, pack)
        return pack

    def _extract_todos_from_sentence(self, sent: str, turn: TranscriptTurn, pack: BeeMemoryPack) -> None:
        due = _extract_due_hint(sent)
        priority = "high" if any(k in sent.lower() for k in ("紧急", "今天", "立刻", "asap", "urgent", "today")) else "normal"

        # Explicit "待办：..." or "Todo: ..."
        explicit = re.match(r"^(?:待办|行动项|todo|action item)\s*[:：]\s*(.+)$", sent, re.IGNORECASE)
        if explicit:
            title = explicit.group(1).strip()
            pack.todos.append(
                TodoItem(
                    id=_stable_id("todo", title),
                    title=title,
                    owner=turn.speaker,
                    due_hint=due,
                    priority=priority,
                    source_text=sent,
                )
            )
            return

        en_m = self._TODO_EN_RE.search(sent)
        if en_m:
            title = en_m.group(1).strip()
            # Avoid duplicating pure social scheduling sentences unless action-oriented
            if not (re.match(r"^(?:see you|meet)\b", title.lower()) and self._EVENT_HINT_RE.search(sent)):
                pack.todos.append(
                    TodoItem(
                        id=_stable_id("todo", title),
                        title=title,
                        owner=turn.speaker,
                        due_hint=due,
                        priority=priority,
                        source_text=sent,
                    )
                )
            return

        if self._TODO_ZH_RE.search(sent):
            clean = re.sub(r"^(?:好的|没问题|对了|嗯)[,，\s]*", "", sent).strip()
            pack.todos.append(
                TodoItem(
                    id=_stable_id("todo", clean),
                    title=clean,
                    owner=turn.speaker,
                    due_hint=due,
                    priority=priority,
                    source_text=sent,
                )
            )

    def _extract_events_from_sentence(self, sent: str, turn: TranscriptTurn, pack: BeeMemoryPack) -> None:
        dt = _parse_relative_datetime(sent, turn.timestamp)
        if dt is None:
            return
        if not self._EVENT_HINT_RE.search(sent) and "点" not in sent and not re.search(r"\b(am|pm)\b", sent.lower()):
            return
        # Avoid false-positive event creation for pure todo without meeting/invite cues
        if self._TODO_ZH_RE.search(sent) and not self._EVENT_HINT_RE.search(sent):
            return

        loc = ""
        loc_m = re.search(r"(?:在|地点[:：]?|@)\s*([A-Za-z0-9\u4e00-\u9fff\-_]{2,16}?)(?=[和与，,。；;\s]|$)", sent)
        if loc_m:
            loc = loc_m.group(1).strip()
        else:
            en_loc = re.search(r"\b(?:in|at|on)\s+(Room\s+\w+|Zoom|Meet|Teams|[A-Z][a-z]+\s+Cafe)\b", sent)
            if en_loc:
                loc = en_loc.group(1).strip()

        attendees: list[str] = []
        for m in re.finditer(r"(?:和|与|with)\s*([A-Z][a-z]{1,15}|[\u4e00-\u9fff]{1,3}(?:总|工|姐|哥|老师)|[\u4e00-\u9fff]{2,3})", sent):
            name = m.group(1).strip()
            if name not in attendees and name not in ("大家", "我们"):
                attendees.append(name)

        title = _derive_event_title(sent, attendees)
        pack.events.append(
            CalendarEvent(
                id=_stable_id("evt", f"{title}:{dt.isoformat(timespec='minutes')}"),
                title=title,
                start_dt=dt,
                end_dt=dt + timedelta(hours=1),
                location=loc,
                attendees=attendees,
                source_text=sent,
            )
        )

    def _extract_recommendations_from_sentence(self, sent: str, turn: TranscriptTurn, pack: BeeMemoryPack) -> None:
        # Quoted books / papers 《...》 or "..."
        for m in re.finditer(r"《([^》]{2,50})》", sent):
            name = m.group(1).strip()
            kind = "paper" if any(k in sent.lower() for k in ("论文", "paper", "arxiv")) else "book"
            pack.recommendations.append(
                RecommendationItem(
                    id=_stable_id("rec", f"{kind}:{name}"),
                    kind=kind,
                    name=name,
                    context=sent,
                    source_speaker=turn.speaker,
                )
            )

        # English book / paper / tool recommendations
        en_rec = re.search(
            r"(?:check out|recommend(?:ing)?|read|paper(?: called)?|book(?: called)?)\s+[\"“]?([A-Z][A-Za-z0-9\-\s:+]{2,40})[\"”]?",
            sent,
        )
        if en_rec:
            name = en_rec.group(1).strip(" .,:;")
            low = sent.lower()
            kind = "paper" if "paper" in low or "arxiv" in low else "book" if "book" in low or "read" in low else "tool"
            pack.recommendations.append(
                RecommendationItem(
                    id=_stable_id("rec", f"{kind}:{name}"),
                    kind=kind,
                    name=name,
                    context=sent,
                    source_speaker=turn.speaker,
                )
            )

        # Hardware radar (skip shorter aliases if a longer hardware keyword already matched)
        matched_hw: list[str] = []
        for hw in self._HARDWARE_KEYWORDS:
            if hw.lower() in sent.lower() and not any(hw.lower() in prev.lower() for prev in matched_hw):
                matched_hw.append(hw)
                pack.recommendations.append(
                    RecommendationItem(
                        id=_stable_id("rec", f"hardware:{hw}"),
                        kind="hardware",
                        name=hw,
                        context=sent,
                        source_speaker=turn.speaker,
                    )
                )

    def _extract_contacts_from_sentence(self, sent: str, turn: TranscriptTurn, pack: BeeMemoryPack) -> None:
        # Chinese preference patterns: "Alex 只喝燕麦拿铁", "张总不喜欢香菜", "林工偏好周五上午开会"
        zh_crm_re = re.compile(
            r"([A-Z][a-z]{1,15}|[\u4e00-\u9fff]{2,4}(?:总|工|姐|哥|老师)?)\s*"
            r"(只喝|爱喝|喜欢|不喜欢|不吃|忌口|偏好|习惯|对.{1,8}过敏|常用)\s*([^,，。；;]{2,30})"
        )
        for zh_crm in zh_crm_re.finditer(sent):
            person = zh_crm.group(1).strip()
            if person not in ("我", "我们", "大家", "今天", "明天"):
                pref = f"{zh_crm.group(2)}{zh_crm.group(3)}".strip()
                pack.contacts.append(
                    ContactPreference(
                        id=_stable_id("crm", f"{person}:{pref}"),
                        person=person,
                        preference=pref,
                        category=_classify_preference(pref),
                        source_text=sent,
                    )
                )

        # English preference patterns: "Sarah prefers async Slack updates", "Bob only drinks oat latte"
        en_crm_re = re.compile(
            r"\b([A-Z][a-z]{1,15})\s+(prefers|only drinks|drinks|likes|hates|is allergic to|uses)\s+([^,，.;!?]{2,40})"
        )
        for en_crm in en_crm_re.finditer(sent):
            person = en_crm.group(1).strip()
            pref = f"{en_crm.group(2)} {en_crm.group(3)}".strip()
            pack.contacts.append(
                ContactPreference(
                    id=_stable_id("crm", f"{person}:{pref}"),
                    person=person,
                    preference=pref,
                    category=_classify_preference(pref),
                    source_text=sent,
                )
            )


def _extract_due_hint(sent: str) -> str:
    m = re.search(
        r"(今天|今晚|明天|后天|下?周[一二三四五六日天]|本周|月底|today|tonight|tomorrow|by\s+(?:monday|tuesday|wednesday|thursday|friday|eod)|next\s+\w+)",
        sent,
        re.IGNORECASE,
    )
    return m.group(1) if m else ""


def _derive_event_title(sent: str, attendees: list[str]) -> str:
    for kw, label in (
        ("架构", "架构对齐会"),
        ("复盘", "项目复盘会"),
        ("路演", "路演排练"),
        ("sync", "Team Sync"),
        ("review", "Design Review"),
        ("demo", "Product Demo"),
        ("coffee", "Coffee Chat"),
        ("咖啡", "咖啡约见"),
        ("午餐", "工作午餐"),
    ):
        if kw in sent.lower():
            return f"{label} ({', '.join(attendees)})" if attendees else label
    cleaned = re.sub(r"\s+", " ", sent).strip()
    return cleaned[:24]


def _classify_preference(pref: str) -> str:
    low = pref.lower()
    if any(k in low for k in ("喝", "咖啡", "拿铁", "茶", "drink", "coffee", "latte", "tea")):
        return "drink"
    if any(k in low for k in ("吃", "香菜", "过敏", "忌口", "辣", "allergic", "food")):
        return "food"
    if any(k in low for k in ("上午", "下午", "周", "开会", "morning", "meeting")):
        return "schedule"
    if any(k in low for k in ("slack", "飞书", "微信", "async", "email")):
        return "comms"
    return "general"


def _ics_escape(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\n", "\\n")
    )


def generate_ics(events: Iterable[CalendarEvent], calendar_name: str = "Mnesis Bee") -> str:
    """Generate a standards-compliant RFC 5545 .ics calendar payload."""
    now_utc = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Mnesis EgoWear//Mnesis Bee//EN",
        f"X-WR-CALNAME:{_ics_escape(calendar_name)}",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
    ]
    for ev in events:
        dt_start = ev.start_dt.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        dt_end = ev.end_dt.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{ev.id}@mnesis-bee.local",
                f"DTSTAMP:{now_utc}",
                f"DTSTART:{dt_start}",
                f"DTEND:{dt_end}",
                f"SUMMARY:{_ics_escape(ev.title)}",
            ]
        )
        if ev.location:
            lines.append(f"LOCATION:{_ics_escape(ev.location)}")
        if ev.source_text or ev.attendees:
            desc_parts = []
            if ev.attendees:
                desc_parts.append("Attendees: " + ", ".join(ev.attendees))
            if ev.source_text:
                desc_parts.append("Context: " + ev.source_text)
            lines.append(f"DESCRIPTION:{_ics_escape(' | '.join(desc_parts))}")
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def export_ics(events: Iterable[CalendarEvent], output_path: str | Path) -> Path:
    """Write .ics calendar file to `output_path` and return its Path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_ics(events), encoding="utf-8")
    return path


def generate_daily_digest(pack: BeeMemoryPack, date_str: str | None = None) -> str:
    """Render a Markdown Daily Memory Digest across all 4 memory pillars."""
    day = date_str or datetime.now().astimezone().strftime("%Y-%m-%d")
    lines = [
        f"# Mnesis Bee Daily Memory Digest — {day}",
        "",
        f"> 隐私策略：`{pack.ephemeral_audio_policy}`（零原始音频落盘，仅保留结构化记忆） | 抽取引擎：`{pack.provider}`",
        "",
        f"- **待办承诺**：{len(pack.todos)} 项",
        f"- **日程邀约**：{len(pack.events)} 项（支持 `.ics` 一键导入日历）",
        f"- **好物/文献雷达**：{len(pack.recommendations)} 项",
        f"- **人物偏好 CRM**：{len(pack.contacts)} 项",
        "",
        "## ✅ To-Do 承诺待办",
        "",
    ]
    if pack.todos:
        for t in pack.todos:
            mark = "x" if t.archived else " "
            due = f" *(截止：{t.due_hint})*" if t.due_hint else ""
            lines.append(f"- [{mark}] **{t.title}** — 负责人：`{t.owner}`{due}")
    else:
        lines.append("- *暂无待办承诺*")

    lines.extend(["", "## 📅 日程邀约 (.ics Ready)", ""])
    if pack.events:
        for ev in pack.events:
            loc = f" @ {ev.location}" if ev.location else ""
            att = f" | 参与人：{', '.join(ev.attendees)}" if ev.attendees else ""
            lines.append(
                f"- **{ev.title}** — `{ev.start_dt.strftime('%Y-%m-%d %H:%M')}`{loc}{att}"
            )
    else:
        lines.append("- *暂无日程邀约*")

    lines.extend(["", "## 📡 书籍 / 论文 / 硬件好物雷达", ""])
    if pack.recommendations:
        for rec in pack.recommendations:
            lines.append(
                f"- `[{rec.kind}]` **{rec.name}** *(提及人：{rec.source_speaker})* — {rec.context}"
            )
    else:
        lines.append("- *暂无推荐条目*")

    lines.extend(["", "## 👤 人物偏好记忆 (CRM)", ""])
    if pack.contacts:
        lines.append("| 联系人 | 类别 | 偏好记忆 | 状态 |")
        lines.append("|---|---|---|---|")
        for c in pack.contacts:
            status = "已归档" if c.archived else "待确认"
            lines.append(f"| {c.person} | {c.category} | {c.preference} | {status} |")
    else:
        lines.append("- *暂无人物偏好记录*")

    lines.append("")
    return "\n".join(lines)
