"""SQLite FTS5 spatial object memory store for Vision Copilot."""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_WORD_RE = re.compile(r"[A-Za-z0-9_+-]+|[\u4e00-\u9fff\u3400-\u4dbf]+")

_ZH_STOP_PHRASES = (
    "请问",
    "帮我找一下",
    "帮我找",
    "找一下",
    "在哪里",
    "在哪儿",
    "在哪",
    "去哪了",
    "放哪了",
    "放在哪",
    "是什么",
    "我的",
    "那个",
    "这个",
    "一下",
    "吗",
    "呢",
    "啊",
    "？",
    "?",
)

_EN_STOP_WORDS = frozenset(
    {
        "where",
        "is",
        "are",
        "was",
        "were",
        "the",
        "my",
        "a",
        "an",
        "find",
        "locate",
        "did",
        "i",
        "put",
        "leave",
        "last",
        "saw",
        "see",
        "in",
        "on",
        "at",
        "for",
        "of",
        "to",
    }
)


def _tokenize_for_fts(text: str) -> str:
    """Build FTS5-friendly tokens combining English words with CJK unigrams and bigrams."""
    if not text:
        return ""
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        tok = tok.strip().lower()
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    for match in _WORD_RE.finditer(text):
        chunk = match.group(0)
        if _CJK_RE.search(chunk):
            _add(chunk)
            for i in range(len(chunk)):
                _add(chunk[i])
                if i + 1 < len(chunk):
                    _add(chunk[i : i + 2])
        else:
            _add(chunk)
    return " ".join(tokens)


def _extract_query_terms(query: str) -> list[str]:
    """Extract meaningful search terms from natural-language queries in ZH/EN."""
    cleaned = query.strip()
    for phrase in _ZH_STOP_PHRASES:
        cleaned = cleaned.replace(phrase, " ")

    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        t = term.strip().lower()
        if t and t not in seen:
            seen.add(t)
            terms.append(t)

    for match in _WORD_RE.finditer(cleaned):
        chunk = match.group(0)
        if _CJK_RE.search(chunk):
            if len(chunk) >= 2:
                _add(chunk)
                for i in range(len(chunk) - 1):
                    _add(chunk[i : i + 2])
            for ch in chunk:
                _add(ch)
        else:
            low = chunk.lower()
            if low not in _EN_STOP_WORDS and len(low) >= 1:
                _add(low)

    if not terms and query.strip():
        return [tok for tok in _tokenize_for_fts(query).split() if tok]
    return terms


@dataclass(slots=True)
class MemoryRecord:
    """One spatially anchored visual memory entry."""

    id: int
    object_name: str
    location_clue: str
    scene_context: str = ""
    tags: list[str] = field(default_factory=list)
    confidence: float = 0.95
    timestamp: str = ""
    epoch_ms: int = 0
    score: float = 0.0

    def short_time(self) -> str:
        """Return compact HH:MM timestamp for HUD display."""
        if not self.timestamp:
            return "刚刚"
        try:
            dt = datetime.fromisoformat(self.timestamp)
            return dt.astimezone().strftime("%H:%M")
        except ValueError:
            return self.timestamp[:5]


class SpatialMemoryStore:
    """SQLite FTS5 store for object names, spatial clues, tags, and natural-language recall."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                object_name TEXT NOT NULL,
                location_clue TEXT NOT NULL,
                scene_context TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL DEFAULT '',
                confidence REAL NOT NULL DEFAULT 0.95,
                timestamp TEXT NOT NULL,
                epoch_ms INTEGER NOT NULL,
                search_tokens TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                object_name,
                location_clue,
                scene_context,
                tags,
                search_tokens,
                content='memories',
                content_rowid='id',
                tokenize='unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, object_name, location_clue, scene_context, tags, search_tokens)
                VALUES (new.id, new.object_name, new.location_clue, new.scene_context, new.tags, new.search_tokens);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, object_name, location_clue, scene_context, tags, search_tokens)
                VALUES ('delete', old.id, old.object_name, old.location_clue, old.scene_context, old.tags, old.search_tokens);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, object_name, location_clue, scene_context, tags, search_tokens)
                VALUES ('delete', old.id, old.object_name, old.location_clue, old.scene_context, old.tags, old.search_tokens);
                INSERT INTO memories_fts(rowid, object_name, location_clue, scene_context, tags, search_tokens)
                VALUES (new.id, new.object_name, new.location_clue, new.scene_context, new.tags, new.search_tokens);
            END;
            """
        )
        self._conn.commit()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def remember(
        self,
        object_name: str,
        location_clue: str,
        tags: Iterable[str] | str | None = None,
        scene_context: str = "",
        confidence: float = 0.95,
        timestamp: str | None = None,
        epoch_ms: int | None = None,
    ) -> MemoryRecord:
        """Persist an object observation and index it in FTS5."""
        if not object_name.strip():
            raise ValueError("object_name cannot be empty")
        if not location_clue.strip():
            raise ValueError("location_clue cannot be empty")

        if tags is None:
            tag_list: list[str] = []
        elif isinstance(tags, str):
            tag_list = [t.strip() for t in re.split(r"[,，\s]+", tags) if t.strip()]
        else:
            tag_list = [str(t).strip() for t in tags if str(t).strip()]

        now_ms = epoch_ms if epoch_ms is not None else int(time.time() * 1000)
        ts = timestamp or datetime.now(UTC).isoformat(timespec="seconds")
        tags_str = ", ".join(tag_list)
        search_tokens = _tokenize_for_fts(
            f"{object_name} {location_clue} {scene_context} {tags_str}"
        )

        cur = self._conn.execute(
            """
            INSERT INTO memories (
                object_name, location_clue, scene_context, tags,
                confidence, timestamp, epoch_ms, search_tokens
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                object_name.strip(),
                location_clue.strip(),
                scene_context.strip(),
                tags_str,
                float(confidence),
                ts,
                now_ms,
                search_tokens,
            ),
        )
        self._conn.commit()
        row_id = int(cur.lastrowid)
        return MemoryRecord(
            id=row_id,
            object_name=object_name.strip(),
            location_clue=location_clue.strip(),
            scene_context=scene_context.strip(),
            tags=tag_list,
            confidence=float(confidence),
            timestamp=ts,
            epoch_ms=now_ms,
            score=1.0,
        )

    @staticmethod
    def _row_to_record(row: sqlite3.Row, score: float = 0.0) -> MemoryRecord:
        raw_tags = row["tags"] or ""
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        return MemoryRecord(
            id=int(row["id"]),
            object_name=row["object_name"],
            location_clue=row["location_clue"],
            scene_context=row["scene_context"],
            tags=tags,
            confidence=float(row["confidence"]),
            timestamp=row["timestamp"],
            epoch_ms=int(row["epoch_ms"]),
            score=float(score),
        )

    def search(self, query: str, limit: int = 5) -> list[MemoryRecord]:
        """Search spatial memories with natural-language ZH/EN query via SQLite FTS5."""
        terms = _extract_query_terms(query)
        if not terms:
            return self.list_recent(limit=limit)

        # Prefer matching longer/more specific terms via OR expression, ranked by BM25 + recency
        safe_terms = [t.replace('"', "") for t in terms if t.replace('"', "")]
        if not safe_terms:
            return self.list_recent(limit=limit)

        fts_expr = " OR ".join(f'"{t}"' for t in safe_terms[:16])
        rows = self._conn.execute(
            """
            SELECT m.*, bm25(memories_fts, 4.0, 2.5, 1.5, 2.0, 1.0) AS rank
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.rowid
            WHERE memories_fts MATCH ?
            ORDER BY rank ASC, m.epoch_ms DESC, m.id DESC
            LIMIT ?
            """,
            (fts_expr, max(limit * 3, 15)),
        ).fetchall()

        records: list[MemoryRecord] = []
        for row in rows:
            rec = self._row_to_record(row, score=-float(row["rank"]))
            # Boost exact object_name or multi-char overlap so compound queries rank accurately
            haystack = f"{rec.object_name} {rec.location_clue} {rec.scene_context} {' '.join(rec.tags)}".lower()
            overlap = sum(len(t) for t in safe_terms if t in haystack)
            object_hit = sum(len(t) * 3 for t in safe_terms if t in rec.object_name.lower())
            rec.score = rec.score + overlap + object_hit
            records.append(rec)

        records.sort(key=lambda r: (r.score, r.epoch_ms, r.id), reverse=True)
        if records:
            return records[:limit]

        # Fallback substring scan if FTS returned nothing for unusual punctuation/fragments
        all_rows = self._conn.execute(
            "SELECT * FROM memories ORDER BY epoch_ms DESC, id DESC LIMIT 200"
        ).fetchall()
        scored: list[MemoryRecord] = []
        for row in all_rows:
            rec = self._row_to_record(row)
            haystack = f"{rec.object_name} {rec.location_clue} {rec.scene_context} {' '.join(rec.tags)}".lower()
            hits = sum(len(t) for t in safe_terms if t in haystack)
            if hits > 0:
                rec.score = float(hits)
                scored.append(rec)
        scored.sort(key=lambda r: (r.score, r.epoch_ms, r.id), reverse=True)
        return scored[:limit]

    def latest(self, object_name: str | None = None) -> MemoryRecord | None:
        """Return the most recent observation, optionally filtered by object name."""
        if object_name:
            matches = self.search(object_name, limit=1)
            return matches[0] if matches else None
        row = self._conn.execute(
            "SELECT * FROM memories ORDER BY epoch_ms DESC, id DESC LIMIT 1"
        ).fetchone()
        return self._row_to_record(row) if row else None

    def list_recent(self, limit: int = 20) -> list[MemoryRecord]:
        """List recent spatial memory entries newest first."""
        rows = self._conn.execute(
            "SELECT * FROM memories ORDER BY epoch_ms DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def delete(self, record_id: int) -> bool:
        """Delete a memory entry by id."""
        cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (record_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()
        return int(row["c"]) if row else 0

    def clear(self) -> None:
        self._conn.execute("DELETE FROM memories")
        self._conn.commit()
