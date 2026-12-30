"""Local persistent memory for recent context and older recalled turns."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

__all__ = ["MemoryStore", "MemorySummary", "MemoryTurn", "Photo", "RuntimeSession"]


@dataclass(frozen=True)
class MemoryTurn:
    id: int
    episode_id: str
    user_text: str
    assistant_text: str
    created_at: float
    active: int = 1
    source: str = ""

    @property
    def in_room(self) -> bool:
        # Old unlabelled turns and local terminal sessions are private.
        return self.source in {"chat", "stt", "room_console", "room_mixed", "room_autonomous"}


@dataclass(frozen=True)
class MemorySummary:
    id: int
    start_turn_id: int
    end_turn_id: int
    text: str
    created_at: float


@dataclass(frozen=True)
class RuntimeSession:
    started_at: float
    last_seen_at: float
    stopped_at: float | None


@dataclass(frozen=True)
class Photo:
    """Only metadata. Read the image separately when a turn needs its pixels."""
    id: int
    title: str
    captured_at: str
    avatar_id: str = ""
    description: str = ""
    place: str = ""
    scene_key: bytes | None = field(default=None, repr=False)

    @property
    def caption(self) -> str:
        where = f"地点「{self.place}」" if self.place else ""
        detail = f" 当时观察到「{self.description}」" if self.description else ""
        return f"{where} 用户备注「{self.title}」{detail}".strip()

    @property
    def notice(self) -> str:
        subject = "你当时的 Avatar 外观" if self.avatar_id else "当时的画面"
        return (f"【历史照片 #{self.id}｜{self.captured_at}】{subject}。{self.caption}。"
                "仅供回忆，不能据此判断现在的场景、穿着或动作。")


_TERM_RE = re.compile(r"[a-z0-9_]{2,}|[\u3400-\u9fff]{2,}", re.IGNORECASE)
_FACT_REFERENCE_RE = re.compile(
    r"(?:\bfact[_ ]?id|(?<![a-z])id|编号|[#＃])\s*[=:：#]?\s*([0-9０-９]+)"
    r"|第\s*([0-9０-９]+)\s*(?:条|项)",
    re.IGNORECASE,
)
_PROFILE_FACT_KEYS = {
    "用户称呼": "用户称呼",
    "用户名字": "用户称呼",
    "user_name": "用户称呼",
    "用户身份说明": "用户身份说明",
    "用户身份": "用户身份说明",
    "user_identity": "用户身份说明",
}

BAI_PIN_LIMIT = 2


def fact_reference_ids(text: str) -> set[int]:
    return {
        int(match.group(1) or match.group(2))
        for match in _FACT_REFERENCE_RE.finditer(text)
        if len(match.group(1) or match.group(2)) <= 19
    }


def profile_fact_slot(key: str) -> str:
    base = re.split(r"[（(]", key, maxsplit=1)[0].strip().casefold()
    return _PROFILE_FACT_KEYS.get(base, "")


_COMMON_TERMS = {
    "你好",
    "什么",
    "怎么",
    "我们",
    "你是",
    "我是",
    "这个",
    "那个",
    "今天",
    "现在",
    "可以",
    "知道",
    "记得",
    "的吗",
    "了吗",
}


def _terms(text: str, *, width: int | None = None) -> set[str]:
    """Use whole Latin tokens and sliding Chinese phrases for direct mentions.

    Explicit searches keep short Chinese queries intact and accept numbers.
    """
    terms: set[str] = set()
    for value in _TERM_RE.findall(text.lower()):
        if value.isascii():
            if width is None or not value.isdigit():
                terms.add(value)
            continue
        size = width or (len(value) if len(value) <= 3 else 2)
        terms.update(value[i:i + size] for i in range(len(value) - size + 1))
    return terms - _COMMON_TERMS


def related_facts(
    query: str,
    facts: list[dict[str, object]],
    *,
    ignore: tuple[str, ...] = (),
) -> list[dict[str, object]]:
    """Rank direct mentions in the active snapshot, without searching old dialogue."""
    references = fact_reference_ids(query)
    if references:
        return [fact for fact in facts if fact["id"] in references]

    # Short names matter in titles. In free text require more overlap and
    # skip incidental mentions of the platform itself.
    names = " ".join(ignore)
    keys = _terms(query, width=2) - _terms(names, width=2)
    values = _terms(query, width=4) - _terms(names, width=4) - {"vrchat"}
    if not keys and not values:
        return []
    matches = []
    for fact in facts:
        key_hits = keys & _terms(str(fact["key"]), width=2)
        value_hits = values & _terms(str(fact["value"]), width=4)
        if key_hits or value_hits:
            rank = (len(key_hits), len(value_hits), fact["updated_at"])
            matches.append((rank, fact))
    matches.sort(key=lambda item: item[0], reverse=True)
    return [fact for _, fact in matches]


@lru_cache(maxsize=8)
def _recall_terms(query: str) -> tuple[str, ...]:
    return tuple(_terms(query))


def _recall_score(text: str, query: str) -> int:
    text = text.lower()
    tokens = None
    score = 0
    for term in _recall_terms(query):
        if term not in text:
            continue
        if term.isascii():
            # A handle can touch Chinese punctuation or text, but must not
            # match part of a longer handle. Tokenize only on candidate hits.
            if tokens is None:
                tokens = _TERM_RE.findall(text)
            count = tokens.count(term)
        else:
            count = text.count(term)
        score += min(count, 2) * len(term)
    return score


class MemoryStore:
    """SQLite archive with recent-window and lightweight lexical recall."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._session_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.create_function("recall_score", 2, _recall_score, deterministic=True)
        with self._lock, self._db:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_sessions (
                    session_id TEXT PRIMARY KEY,
                    started_at REAL NOT NULL,
                    last_seen_at REAL NOT NULL,
                    stopped_at REAL
                )
                """
            )
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id TEXT NOT NULL UNIQUE,
                    session_id TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            turn_columns = {
                str(row["name"])
                for row in self._db.execute("PRAGMA table_info(turns)")
            }
            for name, definition in (
                ("episode_id", "TEXT"),
                ("active", "INTEGER NOT NULL DEFAULT 1"),
                ("source", "TEXT NOT NULL DEFAULT ''"),
            ):
                if name not in turn_columns:
                    self._db.execute(
                        f"ALTER TABLE turns ADD COLUMN {name} {definition}"
                    )
            self._db.execute(
                """
                UPDATE turns
                SET episode_id = 'turn-' || id
                WHERE episode_id IS NULL OR episode_id = ''
                """
            )
            self._db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS turns_episode_idx "
                "ON turns(episode_id)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS turns_created_idx "
                "ON turns(created_at)"
            )
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL UNIQUE,
                    value TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'claim',
                    locked INTEGER NOT NULL DEFAULT 0,
                    active INTEGER NOT NULL DEFAULT 1,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    pinned_by TEXT NOT NULL DEFAULT '',
                    room_note TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            fact_columns = {
                str(row["name"])
                for row in self._db.execute("PRAGMA table_info(facts)")
            }
            for name, definition in (
                ("kind", "TEXT NOT NULL DEFAULT 'claim'"),
                ("locked", "INTEGER NOT NULL DEFAULT 0"),
                ("active", "INTEGER NOT NULL DEFAULT 1"),
                ("pinned", "INTEGER NOT NULL DEFAULT 0"),
                ("pinned_by", "TEXT NOT NULL DEFAULT ''"),
                ("room_note", "TEXT NOT NULL DEFAULT ''"),
            ):
                if name not in fact_columns:
                    self._db.execute(
                        f"ALTER TABLE facts ADD COLUMN {name} {definition}"
                    )
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS fact_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL,
                    action TEXT NOT NULL,
                    old_value TEXT,
                    new_value TEXT,
                    old_confidence REAL,
                    new_confidence REAL,
                    old_active INTEGER,
                    new_active INTEGER,
                    source TEXT NOT NULL,
                    basis TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS fact_versions_key_idx "
                "ON fact_versions(key, id)"
            )
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    start_turn_id INTEGER NOT NULL,
                    end_turn_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS self_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS open_threads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_key TEXT NOT NULL UNIQUE,
                    topic TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    last_turn_id INTEGER,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS summaries_created_idx "
                "ON summaries(created_at)"
            )
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS photos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    captured_at TEXT NOT NULL,
                    avatar_id TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    place TEXT NOT NULL DEFAULT '',
                    scene_key BLOB,
                    jpeg BLOB NOT NULL
                )"""
            )
            columns = {row["name"] for row in self._db.execute("PRAGMA table_info(photos)")}
            for column in ("description", "place"):
                if column not in columns:
                    self._db.execute(f"ALTER TABLE photos ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
            if "scene_key" not in columns:
                self._db.execute("ALTER TABLE photos ADD COLUMN scene_key BLOB")

    def save_photo(
        self, title: str, captured_at: str, jpeg: bytes, *, avatar_id: str = "", place: str = "",
        scene_key: bytes | None = None,
    ) -> Photo:
        title = " ".join(title.split())
        if not 1 <= len(title) <= 160:
            raise ValueError("照片说明需要 1～160 个字")
        if not jpeg or not captured_at:
            raise ValueError("缺少照片或拍摄时间")
        with self._lock, self._db:
            row = self._db.execute(
                "INSERT INTO photos(title, captured_at, avatar_id, place, scene_key, jpeg) VALUES (?, ?, ?, ?, ?, ?)",
                (title, captured_at, avatar_id, place, scene_key, jpeg),
            )
            return Photo(row.lastrowid, title, captured_at, avatar_id, place=place, scene_key=scene_key)

    def index_scene(self, number: int, key: bytes) -> bool:
        with self._lock, self._db:
            return self._db.execute(
                "UPDATE photos SET scene_key = ? WHERE id = ? AND avatar_id = '' AND scene_key IS NULL",
                (key, number),
            ).rowcount == 1

    def describe_photo(self, number: int, description: str) -> bool:
        """A delayed caption must never restore a deleted memory."""
        with self._lock, self._db:
            return self._db.execute(
                "UPDATE photos SET description = ? WHERE id = ? AND description = ''", (description, number)
            ).rowcount == 1

    def photos(self) -> list[Photo]:
        with self._lock:
            return [Photo(**row) for row in self._db.execute(
                "SELECT id, title, captured_at, avatar_id, description, place, scene_key FROM photos ORDER BY id DESC"
            )]

    def photo_image(self, number: int) -> bytes | None:
        with self._lock:
            row = self._db.execute("SELECT jpeg FROM photos WHERE id = ?", (number,)).fetchone()
            return row["jpeg"] if row else None

    def forget_photo(self, number: int) -> bool:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM photos WHERE id = ?", (number,)).rowcount == 1

    @property
    def session_id(self) -> str:
        return self._session_id

    def start_runtime(self, started_at: float) -> RuntimeSession | None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO runtime_sessions(session_id, started_at, last_seen_at) VALUES (?, ?, ?)",
                (self._session_id, started_at, started_at),
            )
            previous = self._db.execute(
                """
                SELECT started_at, last_seen_at, stopped_at
                FROM runtime_sessions
                WHERE session_id <> ? AND started_at <= ?
                ORDER BY started_at DESC, rowid DESC LIMIT 1
                """,
                (self._session_id, started_at),
            ).fetchone()
        return RuntimeSession(**dict(previous)) if previous is not None else None

    def mark_runtime(self, at: float, *, stopped: bool = False) -> None:
        with self._lock, self._db:
            self._write_runtime(self._db, at, stopped=stopped)

    def stop_runtime_from_console(self, at: float) -> None:
        # Windows runs the close handler on another thread and gives it a limited
        # time to finish. Don't wait for the dialogue connection's lock.
        with closing(sqlite3.connect(self.path, timeout=0.5)) as db, db:
            self._write_runtime(db, at, stopped=True)

    def _write_runtime(self, db: sqlite3.Connection, at: float, *, stopped: bool) -> None:
        db.execute(
            "UPDATE runtime_sessions SET last_seen_at = ?, stopped_at = ? "
            "WHERE session_id = ? AND stopped_at IS NULL",
            (at, at if stopped else None, self._session_id),
        )

    @staticmethod
    def new_episode_id() -> str:
        return f"ep_{uuid.uuid4().hex}"

    def add_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        episode_id: str | None = None,
        source: str = "console",
    ) -> int:
        now = time.time()
        clean_episode = (
            " ".join(episode_id.strip().split())
            if episode_id
            else self.new_episode_id()
        )
        if not clean_episode:
            clean_episode = self.new_episode_id()
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                INSERT INTO turns(
                    episode_id, session_id, user_text, assistant_text,
                    created_at, active, source
                )
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    clean_episode,
                    self._session_id,
                    user_text,
                    assistant_text,
                    now,
                    source,
                ),
            )
            return int(cursor.lastrowid)

    def recent(self, limit: int) -> list[MemoryTurn]:
        limit = max(1, int(limit))
        with self._lock:
            rows = self._db.execute(
                """
                SELECT id, episode_id, user_text, assistant_text,
                       created_at, active, source
                FROM turns
                WHERE active = 1
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        rows.reverse()
        return [MemoryTurn(**dict(row)) for row in rows]

    def get_episode(self, episode_id: str) -> MemoryTurn | None:
        clean_episode = " ".join(episode_id.strip().split())
        if not clean_episode:
            return None
        with self._lock:
            row = self._db.execute(
                """
                SELECT id, episode_id, user_text, assistant_text,
                       created_at, active, source
                FROM turns
                WHERE episode_id = ?
                """,
                (clean_episode,),
            ).fetchone()
        return MemoryTurn(**dict(row)) if row else None

    def latest_turn(self) -> MemoryTurn | None:
        with self._lock:
            row = self._db.execute(
                """
                SELECT id, episode_id, user_text, assistant_text,
                       created_at, active, source
                FROM turns
                WHERE active = 1
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
        return MemoryTurn(**dict(row)) if row else None

    def list_episodes(
        self,
        *,
        limit: int = 20,
        include_inactive: bool = False,
    ) -> list[MemoryTurn]:
        where = "" if include_inactive else "WHERE active = 1"
        with self._lock:
            rows = self._db.execute(
                f"""
                SELECT id, episode_id, user_text, assistant_text,
                       created_at, active, source
                FROM turns
                {where}
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [MemoryTurn(**dict(row)) for row in rows]

    def forget_episode(self, episode_id: str) -> bool:
        clean_episode = " ".join(episode_id.strip().split())
        if not clean_episode:
            return False
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                UPDATE turns
                SET active = 0
                WHERE episode_id = ? AND active = 1
                """,
                (clean_episode,),
            )
            return cursor.rowcount > 0

    def restore_episode(self, episode_id: str) -> bool:
        clean_episode = " ".join(episode_id.strip().split())
        if not clean_episode:
            return False
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                UPDATE turns
                SET active = 1
                WHERE episode_id = ? AND active = 0
                """,
                (clean_episode,),
            )
            return cursor.rowcount > 0

    def recall(
        self,
        query: str,
        *,
        exclude_ids: set[int] | None = None,
        limit: int = 8,
        max_chars: int = 6000,
    ) -> list[MemoryTurn]:
        if not _recall_terms(query):
            return []
        selected: list[MemoryTurn] = []
        used = 0
        with self._lock:
            rows = self._db.execute(
                """
                SELECT id, episode_id, user_text, assistant_text, created_at, active, source,
                       recall_score(user_text || char(10) || assistant_text, ?) AS score
                FROM turns WHERE active = 1 AND score > 0
                ORDER BY score DESC, created_at DESC, id DESC
                """,
                (query,),
            )
            for row in rows:
                if exclude_ids and row["id"] in exclude_ids:
                    continue
                item = MemoryTurn(*row[:-1])
                length = len(item.user_text) + len(item.assistant_text)
                if selected and used + length > max_chars:
                    continue
                selected.append(item)
                used += length
                if len(selected) >= max(1, limit):
                    break
        selected.reverse()
        return selected

    def remember(
        self,
        key: str,
        value: str,
        *,
        source: str = "conversation",
        confidence: float = 0.8,
        kind: str = "claim",
        locked: bool = False,
        basis: str = "",
        actor: str = "system",
        insert_only: bool = False,
        room_note: str = "",
    ) -> bool:
        now = time.time()
        clean_key = " ".join(key.strip().split())
        clean_value = " ".join(value.strip().split())
        if not clean_key or not clean_value:
            raise ValueError("memory fact key and value must not be empty")
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            current = self._db.execute(
                """
                SELECT value, confidence, active, locked
                FROM facts
                WHERE key = ?
                """,
                (clean_key,),
            ).fetchone()
            if current is not None and bool(current["locked"]) and actor != "admin":
                return False
            if insert_only and (current is not None or self.find_fact_by_name(clean_key)):
                return False
            clean_source = source.strip() or "conversation"
            new_confidence = max(0.0, min(1.0, confidence))
            clean_kind = " ".join(kind.strip().split()) or "claim"
            self._db.execute(
                """
                INSERT INTO facts(
                    key, value, source, confidence, kind, locked, active, room_note,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    source=excluded.source,
                    confidence=excluded.confidence,
                    kind=excluded.kind,
                    locked=CASE
                        WHEN facts.locked = 1 THEN 1
                        ELSE excluded.locked
                    END,
                    active=1,
                    room_note=excluded.room_note,
                    updated_at=excluded.updated_at
                """,
                (
                    clean_key,
                    clean_value,
                    clean_source,
                    new_confidence,
                    clean_kind,
                    1 if locked else 0,
                    " ".join(room_note.split()),
                    now,
                    now,
                ),
            )
            if current is not None or insert_only:
                self._record_fact_version(
                    clean_key,
                    "remember",
                    str(current["value"]) if current is not None else None,
                    clean_value,
                    float(current["confidence"]) if current is not None else None,
                    new_confidence,
                    int(current["active"]) if current is not None else None,
                    1,
                    clean_source,
                    basis,
                    now,
                )
            return True

    def list_facts(self, *, include_inactive: bool = False) -> list[dict[str, object]]:
        with self._lock:
            where = "" if include_inactive else "WHERE active = 1"
            rows = self._db.execute(
                f"""
                SELECT *
                FROM facts
                {where}
                ORDER BY updated_at ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def context_facts(self) -> list[dict[str, object]]:
        facts = sorted(
            self.list_facts(include_inactive=True),
            key=lambda fact: (not bool(fact["locked"]), int(fact["id"])),
        )
        selected = []
        slots: set[str] = set()
        for fact in facts:
            slot = profile_fact_slot(str(fact["key"]))
            if slot in slots:
                continue
            if slot:
                slots.add(slot)
            if fact["active"]:
                selected.append(fact)
        return selected

    def room_notes(self, query: str, *, ignore: tuple[str, ...] = (),
                   lookup: bool = False) -> tuple[list[str], list[str]]:
        """Rank only on the recollections themselves, never on private keys or values."""
        stable, recent = [], []
        for fact in sorted(self.context_facts(), key=lambda f: f["updated_at"], reverse=True):
            note = str(fact["room_note"]).strip()
            if not note:
                continue
            if fact["pinned"] or profile_fact_slot(str(fact["key"])):
                stable.append(note)
            else:
                recent.append(note)
        core = stable + recent[:2]
        if not query.strip() or fact_reference_ids(query):
            return core, []
        # Strip sentence-final particles before deciding whether a short
        # Chinese topic is a single term. Keep three-character phrases intact.
        query = re.sub(r"(?<=[\u3400-\u9fff]{2})[呢吗嘛吧呀啊呐]+(?=\W|$)", "", query)
        topics = " ".join(sorted(_terms(query) - _terms(" ".join(ignore))))
        if not topics:
            return core, []
        candidates = stable + recent if lookup else recent[2:]
        ranked = sorted(candidates, key=lambda text: _recall_score(text, topics), reverse=True)
        return core, [note for note in ranked[:3] if _recall_score(note, topics)]

    def upsert_thread(
        self,
        thread_key: str,
        topic: str,
        summary: str,
        *,
        last_turn_id: int | None = None,
    ) -> bool:
        clean_key = " ".join(thread_key.strip().split())
        clean_topic = " ".join(topic.strip().split())
        clean_summary = " ".join(summary.strip().split())
        if not clean_key or not clean_topic or not clean_summary:
            return False
        now = time.time()
        with self._lock, self._db:
            self._db.execute(
                """
                INSERT INTO open_threads(
                    thread_key, topic, summary, status,
                    last_turn_id, created_at, updated_at
                )
                VALUES (?, ?, ?, 'open', ?, ?, ?)
                ON CONFLICT(thread_key) DO UPDATE SET
                    topic=excluded.topic,
                    summary=excluded.summary,
                    status='open',
                    last_turn_id=excluded.last_turn_id,
                    updated_at=excluded.updated_at
                """,
                (
                    clean_key,
                    clean_topic,
                    clean_summary,
                    last_turn_id,
                    now,
                    now,
                ),
            )
        return True

    def close_thread(self, thread_key: str) -> bool:
        clean_key = " ".join(thread_key.strip().split())
        if not clean_key:
            return False
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                UPDATE open_threads
                SET status='closed', updated_at=?
                WHERE thread_key=? AND status='open'
                """,
                (time.time(), clean_key),
            )
            return cursor.rowcount > 0

    def list_threads(
        self,
        *,
        limit: int = 8,
        include_closed: bool = False,
    ) -> list[dict[str, object]]:
        where = "" if include_closed else "WHERE status = 'open'"
        with self._lock:
            rows = self._db.execute(
                f"""
                SELECT thread_key, topic, summary, status,
                       last_turn_id, created_at, updated_at
                FROM open_threads
                {where}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def search_threads(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[dict[str, object]]:
        rows = self.list_threads(limit=max(50, limit * 5))
        if not _recall_terms(query):
            return rows[: max(1, limit)]
        scored: list[tuple[int, dict[str, object]]] = []
        for row in rows:
            score = _recall_score(f"{row['thread_key']} {row['topic']} {row['summary']}", query)
            if score:
                scored.append((score, row))
        scored.sort(
            key=lambda item: (
                item[0],
                float(item[1]["updated_at"]),
            ),
            reverse=True,
        )
        return [row for _score, row in scored[: max(1, limit)]]

    def get_fact(
        self,
        key: str,
        *,
        include_inactive: bool = True,
    ) -> dict[str, object] | None:
        clean_key = " ".join(key.strip().split())
        with self._lock:
            where = "" if include_inactive else "AND active = 1"
            row = self._db.execute(
                f"""
                SELECT *
                FROM facts
                WHERE key = ? {where}
                """,
                (clean_key,),
            ).fetchone()
        return dict(row) if row else None

    def get_fact_by_id(
        self,
        fact_id: int | str,
        *,
        include_inactive: bool = False,
    ) -> dict[str, object] | None:
        try:
            numeric_id = int(fact_id)
        except (TypeError, ValueError):
            return None
        if not 0 < numeric_id < 2**63:
            return None
        with self._lock:
            where = "" if include_inactive else "AND active = 1"
            row = self._db.execute(
                f"""
                SELECT *
                FROM facts
                WHERE id = ? {where}
                """,
                (numeric_id,),
            ).fetchone()
        return dict(row) if row else None

    def set_fact_pin(
        self,
        fact_id: int,
        *,
        pinned: bool,
        by_user: bool,
        basis: str,
        replace_id: int | None = None,
    ) -> tuple[bool, str]:
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            fact = self.get_fact_by_id(fact_id)
            if fact is None:
                return False, f"找不到启用的事实 #{fact_id}"
            owner = "user" if by_user else "bai"
            label = f"#{fact_id}「{fact['key']}」"
            slot = profile_fact_slot(str(fact["key"]))
            if pinned and slot:
                primary = self.find_fact_by_name(str(fact["key"]))
                if primary is not None and primary["id"] != fact_id:
                    return False, f"{label} 有主要记录 #{primary['id']}，请按主要记录操作"
            if not by_user and (fact["locked"] or fact["pinned_by"] == "user"):
                return False, f"{label} 的常驻状态由用户管理"
            if not pinned:
                if not by_user and fact["pinned_by"] != "bai":
                    return False, f"{label} 不在你的自主常驻位里"
                self._write_fact_pin(fact, pinned=False, owner=owner, basis=basis)
                return True, f"{label} 已取消常驻。"
            if fact["pinned"] and (not by_user or fact["pinned_by"] == "user"):
                return True, f"{label} 已经是常驻记忆。"
            replaced = None
            if not by_user:
                value = str(fact["value"])
                if not basis.strip() or not 4 <= len(value) <= 240:
                    return False, "自主常驻需要一条简短事实和依据"
                occurrences = self._db.execute(
                    """
                    SELECT COUNT(DISTINCT user_text) FROM turns
                    WHERE active=1 AND instr(lower(user_text), lower(?)) > 0
                    """,
                    (value,),
                ).fetchone()[0]
                if occurrences < 2:
                    return False, "自主常驻需要至少两条不同的现场原话支持这项事实"
                owned = self._db.execute(
                    "SELECT id FROM facts WHERE active=1 AND pinned=1 AND pinned_by='bai'"
                ).fetchall()
                if len(owned) >= BAI_PIN_LIMIT:
                    if replace_id not in {row["id"] for row in owned}:
                        return False, f"{BAI_PIN_LIMIT} 个自主常驻位已满，请指定要替换的自主常驻编号"
                    replaced = self.get_fact_by_id(replace_id)
                    assert replaced is not None
                    self._write_fact_pin(replaced, pinned=False, owner=owner, basis=basis)
            self._write_fact_pin(fact, pinned=True, owner=owner, basis=basis)
            if replaced is not None:
                return True, f"{label} 已设为常驻，替换了 #{replaced['id']}「{replaced['key']}」。"
            return True, f"{label} 已设为常驻记忆。"

    def _write_fact_pin(
        self,
        fact: dict[str, object],
        *,
        pinned: bool,
        owner: str,
        basis: str,
    ) -> None:
        if bool(fact["pinned"]) == pinned and fact["pinned_by"] == owner:
            return
        now = time.time()
        self._db.execute(
            "UPDATE facts SET pinned=?, pinned_by=?, updated_at=? WHERE id=?",
            (int(pinned), owner, now, fact["id"]),
        )
        value = str(fact["value"])
        confidence = float(fact["confidence"])
        self._record_fact_version(
            str(fact["key"]), "pin" if pinned else "unpin", value, value,
            confidence, confidence, 1, 1, owner, basis, now,
        )

    def find_fact_by_name(self, key: str) -> dict[str, object] | None:
        slot = profile_fact_slot(key)
        folded_key = key.casefold()
        matches = []
        for fact in self.list_facts(include_inactive=True):
            existing_key = str(fact["key"])
            if existing_key.casefold() == folded_key or (slot and profile_fact_slot(existing_key) == slot):
                matches.append(fact)
        return min(
            matches,
            key=lambda fact: (not bool(fact["locked"]), int(fact["id"])),
            default=None,
        )

    def correct_fact(
        self,
        key: str,
        value: str,
        *,
        confidence: float,
        source: str = "bai:autonomous",
        basis: str = "",
        actor: str = "bai",
    ) -> bool:
        return self.edit_fact(
            key,
            action="correct",
            value=value,
            confidence=confidence,
            source=source,
            basis=basis,
            actor=actor,
        ) is not None

    def downgrade_fact(
        self,
        key: str,
        *,
        confidence: float,
        source: str = "bai:autonomous",
        basis: str = "",
        actor: str = "bai",
    ) -> bool:
        return self.edit_fact(
            key,
            action="downgrade",
            confidence=confidence,
            source=source,
            basis=basis,
            actor=actor,
        ) is not None

    def forget_fact(
        self,
        key: str,
        *,
        source: str = "bai:autonomous",
        basis: str = "",
        actor: str = "bai",
    ) -> bool:
        return self.edit_fact(
            key, action="forget", source=source, basis=basis, actor=actor,
        ) is not None

    def set_fact_locked(self, key: str, locked: bool) -> bool:
        clean_key = " ".join(key.strip().split())
        now = time.time()
        with self._lock, self._db:
            cursor = self._db.execute(
                "UPDATE facts SET locked = ?, updated_at = ? WHERE key = ?",
                (1 if locked else 0, now, clean_key),
            )
            return cursor.rowcount > 0

    def list_fact_versions(
        self,
        key: str | None = None,
        *,
        limit: int = 50,
    ) -> list[dict[str, object]]:
        with self._lock:
            if key:
                rows = self._db.execute(
                    """
                    SELECT *
                    FROM fact_versions
                    WHERE key = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (" ".join(key.strip().split()), max(1, int(limit))),
                ).fetchall()
            else:
                rows = self._db.execute(
                    """
                    SELECT *
                    FROM fact_versions
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (max(1, int(limit)),),
                ).fetchall()
        return [dict(row) for row in rows]

    def edit_fact(
        self,
        key: str,
        *,
        action: str,
        value: str = "",
        confidence: float | None = None,
        source: str,
        basis: str,
        actor: str,
    ) -> tuple[dict[str, object], dict[str, object]] | None:
        clean_key = " ".join(key.strip().split())
        clean_value = " ".join(value.strip().split())
        if action not in {"correct", "downgrade", "forget"}:
            raise ValueError(f"unknown fact edit: {action}")
        now = time.time()
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            current = self.get_fact(clean_key, include_inactive=False)
            if current is None:
                return None
            if bool(current["locked"]) and actor != "admin":
                raise PermissionError(f"protected fact: {clean_key}")
            old_value = str(current["value"])
            old_confidence = float(current["confidence"])
            new_value = (clean_value or old_value) if action == "correct" else old_value
            new_confidence = old_confidence
            if action != "forget" and confidence is not None:
                new_confidence = max(0.0, min(1.0, confidence))
            if action == "downgrade":
                new_confidence = min(old_confidence, new_confidence)
            active = int(action != "forget")
            if active and new_value == old_value and new_confidence == old_confidence:
                return current, current
            fact_source = source if new_value != old_value else current["source"]
            # A correction invalidates the old recollection, even if the fact stays pinned.
            note = current["room_note"] if active and new_value == old_value else ""
            self._db.execute(
                """
                UPDATE facts
                SET value = ?, confidence = ?, active = ?, source = ?, updated_at = ?, room_note = ?,
                    pinned = CASE WHEN ? = 0 THEN 0 ELSE pinned END
                WHERE key = ?
                """,
                (new_value, new_confidence, active, fact_source, now, note, active, clean_key),
            )
            self._record_fact_version(
                clean_key,
                action,
                old_value,
                new_value,
                old_confidence,
                new_confidence,
                1,
                active,
                source,
                basis,
                now,
            )
            updated = dict(
                current, value=new_value, confidence=new_confidence, active=active,
                source=fact_source, updated_at=now, room_note=note, pinned=current["pinned"] if active else 0,
            )
            return current, updated

    def _record_fact_version(
        self,
        key: str,
        action: str,
        old_value: str | None,
        new_value: str | None,
        old_confidence: float | None,
        new_confidence: float | None,
        old_active: int | None,
        new_active: int | None,
        source: str,
        basis: str,
        created_at: float,
    ) -> None:
        self._db.execute(
            """
            INSERT INTO fact_versions(
                key, action, old_value, new_value,
                old_confidence, new_confidence,
                old_active, new_active, source, basis, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                action,
                old_value,
                new_value,
                old_confidence,
                new_confidence,
                old_active,
                new_active,
                source.strip() or "unknown",
                " ".join(basis.strip().split()) or "unspecified",
                created_at,
            ),
        )

    def all_turns(
        self,
        *,
        include_inactive: bool = False,
    ) -> list[MemoryTurn]:
        where = "" if include_inactive else "WHERE active = 1"
        with self._lock:
            rows = self._db.execute(
                f"""
                SELECT id, episode_id, user_text, assistant_text,
                       created_at, active, source
                FROM turns
                {where}
                ORDER BY id ASC
                """
            ).fetchall()
        return [MemoryTurn(**dict(row)) for row in rows]

    def list_summaries(self) -> list[MemorySummary]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT id, start_turn_id, end_turn_id, text, created_at
                FROM summaries
                ORDER BY id ASC
                """
            ).fetchall()
        return [MemorySummary(**dict(row)) for row in rows]

    def search_facts(
        self,
        query: str,
        *,
        limit: int = 8,
        max_chars: int = 2000,
    ) -> list[dict[str, object]]:
        references = fact_reference_ids(query)
        if references:
            return [
                fact
                for fact_id in sorted(references)[:max(1, limit)]
                if (fact := self.get_fact_by_id(fact_id)) is not None
            ]
        if not _recall_terms(query):
            return []
        scored: list[tuple[int, dict[str, object]]] = []
        for fact in self.context_facts():
            score = _recall_score(f"{fact['key']} {fact['value']}", query)
            if score:
                scored.append((score, fact))
        scored.sort(
            key=lambda item: (item[0], float(item[1]["updated_at"])),
            reverse=True,
        )
        selected: list[dict[str, object]] = []
        used = 0
        for _, fact in scored:
            length = len(str(fact["key"])) + len(str(fact["value"]))
            if used + length > max_chars and selected:
                continue
            selected.append(fact)
            used += length
            if len(selected) >= max(1, limit):
                break
        return selected

    def summary_batch(self, size: int) -> list[MemoryTurn]:
        """Return the oldest full block that has not been summarized yet."""
        size = max(1, int(size))
        with self._lock:
            last_end = int(
                self._db.execute(
                    "SELECT COALESCE(MAX(end_turn_id), 0) FROM summaries"
                ).fetchone()[0]
            )
            rows = self._db.execute(
                """
                SELECT id, episode_id, user_text, assistant_text,
                       created_at, active, source
                FROM turns
                WHERE id > ? AND active = 1
                ORDER BY id ASC
                LIMIT ?
                """,
                (last_end, size),
            ).fetchall()
        turns = [MemoryTurn(**dict(row)) for row in rows]
        return turns if len(turns) >= size else []

    def pending_turns(
        self,
        *,
        limit: int,
        through_id: int | None = None,
    ) -> list[MemoryTurn]:
        """Return the next unreflected turns, optionally bounded by a snapshot."""
        limit = max(1, int(limit))
        with self._lock:
            last_end = int(
                self._db.execute(
                    "SELECT COALESCE(MAX(end_turn_id), 0) FROM summaries"
                ).fetchone()[0]
            )
            if through_id is None:
                rows = self._db.execute(
                    """
                    SELECT id, episode_id, user_text, assistant_text,
                           created_at, active, source
                    FROM turns
                    WHERE id > ? AND active = 1
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (last_end, limit),
                ).fetchall()
            else:
                rows = self._db.execute(
                    """
                    SELECT id, episode_id, user_text, assistant_text,
                           created_at, active, source
                    FROM turns
                    WHERE id > ? AND id <= ? AND active = 1
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (last_end, int(through_id), limit),
                ).fetchall()
        return [MemoryTurn(**dict(row)) for row in rows]

    def pending_turn_count(self, through_id: int | None = None) -> int:
        with self._lock:
            last_end = int(
                self._db.execute(
                    "SELECT COALESCE(MAX(end_turn_id), 0) FROM summaries"
                ).fetchone()[0]
            )
            if through_id is None:
                return int(
                    self._db.execute(
                        "SELECT COUNT(*) FROM turns "
                        "WHERE id > ? AND active = 1",
                        (last_end,),
                    ).fetchone()[0]
                )
            return int(
                self._db.execute(
                    """
                    SELECT COUNT(*) FROM turns
                    WHERE id > ? AND id <= ? AND active = 1
                    """,
                    (last_end, int(through_id)),
                ).fetchone()[0]
            )

    def current_self(self) -> str:
        with self._lock:
            row = self._db.execute(
                """
                SELECT text FROM self_versions
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
        return str(row["text"]).strip() if row else ""

    def add_self_version(self, text: str, *, source: str) -> int:
        clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
        if not clean:
            raise ValueError("self version must not be empty")
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                INSERT INTO self_versions(text, source, created_at)
                VALUES (?, ?, ?)
                """,
                (clean, source, time.time()),
            )
            return int(cursor.lastrowid)

    def list_self_versions(self, limit: int = 20) -> list[dict[str, object]]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT id, text, source, created_at
                FROM self_versions
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def last_summary_end(self) -> int:
        with self._lock:
            return int(
                self._db.execute(
                    "SELECT COALESCE(MAX(end_turn_id), 0) FROM summaries"
                ).fetchone()[0]
            )

    def prune_context(self, keep_turns: int) -> int:
        """Delete old raw turns only after they are represented by a summary."""
        keep = max(1, int(keep_turns))
        with self._lock, self._db:
            last_summary = int(
                self._db.execute(
                    "SELECT COALESCE(MAX(end_turn_id), 0) FROM summaries"
                ).fetchone()[0]
            )
            latest = int(
                self._db.execute(
                    "SELECT COALESCE(MAX(id), 0) FROM turns"
                ).fetchone()[0]
            )
            cutoff = min(latest - keep, last_summary)
            if cutoff <= 0:
                return 0
            cursor = self._db.execute(
                "DELETE FROM turns WHERE id <= ?",
                (cutoff,),
            )
            return cursor.rowcount

    def add_summary(
        self,
        start_turn_id: int,
        end_turn_id: int,
        text: str,
    ) -> int:
        clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
        if not clean:
            raise ValueError("summary must not be empty")
        with self._lock, self._db:
            cursor = self._db.execute(
                """
                INSERT INTO summaries(
                    start_turn_id, end_turn_id, text, created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (start_turn_id, end_turn_id, clean, time.time()),
            )
            return int(cursor.lastrowid)

    def recall_summaries(
        self,
        query: str,
        *,
        limit: int = 2,
        max_chars: int = 4000,
    ) -> list[MemorySummary]:
        if not _recall_terms(query):
            return []
        selected: list[MemorySummary] = []
        used = 0
        with self._lock:
            rows = self._db.execute(
                """
                SELECT id, start_turn_id, end_turn_id, text, created_at,
                       recall_score(text, ?) AS score
                FROM summaries WHERE score > 0
                ORDER BY score DESC, created_at DESC, id DESC
                """,
                (query,),
            )
            for row in rows:
                item = MemorySummary(*row[:-1])
                length = len(item.text)
                if selected and used + length > max_chars:
                    continue
                selected.append(item)
                used += length
                if len(selected) >= max(1, limit):
                    break
        selected.reverse()
        return selected

    def summary_context(
        self,
        query: str,
        start_turn_id: int,
        end_turn_id: int,
        *,
        limit: int = 4,
    ) -> list[MemoryTurn]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT id, episode_id, user_text, assistant_text,
                       created_at, active, source
                FROM turns
                WHERE id >= ? AND id <= ? AND active = 1
                ORDER BY id ASC
                """,
                (int(start_turn_id), int(end_turn_id)),
            ).fetchall()
        turns = [MemoryTurn(**dict(row)) for row in rows]
        if not turns:
            return []
        wanted = max(1, int(limit))
        scored: list[tuple[int, MemoryTurn]] = []
        for turn in turns:
            score = _recall_score(turn.user_text + "\n" + turn.assistant_text, query)
            if score:
                scored.append((score, turn))
        if scored:
            scored.sort(
                key=lambda item: (
                    item[0],
                    item[1].created_at,
                ),
                reverse=True,
            )
            selected = [turn for _score, turn in scored[:wanted]]
        elif wanted == 1:
            selected = [turns[-1]]
        elif len(turns) <= wanted:
            selected = turns
        else:
            selected = [turns[0], turns[-1]]
            remaining = wanted - len(selected)
            if remaining > 0:
                start = max(0, len(turns) // 2 - remaining // 2)
                selected.extend(turns[start : start + remaining])
        unique = {turn.id: turn for turn in selected}
        return [unique[key] for key in sorted(unique)]

    def delete_fact(self, key: str) -> bool:
        with self._lock, self._db:
            cursor = self._db.execute(
                "DELETE FROM facts WHERE key = ?",
                (key.strip(),),
            )
            return cursor.rowcount > 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            turns = int(
                self._db.execute(
                    "SELECT COUNT(*) FROM turns WHERE active = 1"
                ).fetchone()[0]
            )
            forgotten_episodes = int(
                self._db.execute(
                    "SELECT COUNT(*) FROM turns WHERE active = 0"
                ).fetchone()[0]
            )
            facts = int(
                self._db.execute(
                    "SELECT COUNT(*) FROM facts WHERE active = 1"
                ).fetchone()[0]
            )
            forgotten_facts = int(
                self._db.execute(
                    "SELECT COUNT(*) FROM facts WHERE active = 0"
                ).fetchone()[0]
            )
            fact_versions = int(
                self._db.execute(
                    "SELECT COUNT(*) FROM fact_versions"
                ).fetchone()[0]
            )
            summaries = int(
                self._db.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]
            )
            self_versions = int(
                self._db.execute(
                    "SELECT COUNT(*) FROM self_versions"
                ).fetchone()[0]
            )
            open_threads = int(
                self._db.execute(
                    "SELECT COUNT(*) FROM open_threads "
                    "WHERE status = 'open'"
                ).fetchone()[0]
            )
        return {
            "turns": turns,
            "forgotten_episodes": forgotten_episodes,
            "facts": facts,
            "forgotten_facts": forgotten_facts,
            "fact_versions": fact_versions,
            "summaries": summaries,
            "self_versions": self_versions,
            "open_threads": open_threads,
        }

    def recall_version(self) -> tuple[int, float]:
        with self._lock:
            summary_id = int(
                self._db.execute(
                    "SELECT COALESCE(MAX(id), 0) FROM summaries"
                ).fetchone()[0]
            )
            fact_time = float(
                self._db.execute(
                    "SELECT COALESCE(MAX(updated_at), 0) FROM facts"
                ).fetchone()[0]
            )
        return summary_id, fact_time

    def export_jsonl(self, path: Path) -> int:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT episode_id, session_id, user_text, assistant_text,
                       created_at, active, source
                FROM turns
                ORDER BY id ASC
                """
            ).fetchall()
            summaries = self._db.execute(
                """
                SELECT start_turn_id, end_turn_id, text, created_at
                FROM summaries
                ORDER BY id ASC
                """
            ).fetchall()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(dict(row), ensure_ascii=False) + "\n"
                )
            for row in summaries:
                record = {"kind": "summary", **dict(row)}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(rows)

    def close(self) -> None:
        with self._lock:
            self._db.close()
