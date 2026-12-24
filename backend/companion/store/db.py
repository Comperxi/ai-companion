"""SQLite storage: conversation history, long-term memories (with embeddings), summaries and turn timings.

Conversations are kept apart by source ("app" or "discord"): Store.view(source) gives the recent history,
summary and pending extraction of one of them. Long-term memories are shared.

One file (WAL). Vector search uses the sqlite-vec extension; if it cannot be loaded the same ranking is
computed with numpy. Rows are never physically removed: "forgotten" messages and deleted / replaced
memories are flagged and left out of everything the model sees.
"""
from __future__ import annotations

import copy
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

SCHEMA_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    lang TEXT NOT NULL,
    created_at TEXT NOT NULL,
    extracted INTEGER NOT NULL DEFAULT 0,
    forgotten INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'app'
);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    lang TEXT NOT NULL,
    importance INTEGER NOT NULL,
    due_date TEXT,
    source_ids TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    replaced_by INTEGER REFERENCES memories(id),
    deleted_at TEXT,
    embedding BLOB
);
CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    upto_message_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    discarded INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'app'
);
CREATE TABLE IF NOT EXISTS turn_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_message_id INTEGER NOT NULL,
    assistant_message_id INTEGER,
    llm TEXT NOT NULL,
    timings TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL
);
"""


@dataclass
class Message:
    id: int
    role: str
    content: str
    lang: str
    created_at: str
    source: str = "app"

    @property
    def day(self) -> str:
        return self.created_at[:10]


@dataclass
class Memory:
    id: int
    kind: str
    content: str
    lang: str
    importance: int
    due_date: str | None = None
    source_ids: list[int] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""


_MESSAGE_COLS = "id, role, content, lang, created_at, source"
_MEMORY_COLS = "id, kind, content, lang, importance, due_date, source_ids, created_at, updated_at"
_ACTIVE = "deleted_at IS NULL AND replaced_by IS NULL"


def _memory(row: tuple) -> Memory:
    return Memory(*row[:6], json.loads(row[6]), *row[7:9])


def _blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).reshape(-1).tobytes()


class Store:
    """Thread-safe (one connection, one lock): the chat turn and background memory work share it."""

    def __init__(self, path: str | Path, now: Callable[[], datetime] = datetime.now, use_vec: bool = True) -> None:
        self.source = "app"                     # whose conversation the message methods work on
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.now = now
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._migrate()
        self._db.execute("INSERT INTO meta VALUES ('schema_version', ?) ON CONFLICT(key) DO UPDATE SET "
                         "value = excluded.value", (str(SCHEMA_VERSION),))
        self._db.commit()
        self.vec = use_vec and self._load_vec()

    def _migrate(self) -> None:
        """Bring a database made by an earlier version up to date (version 1 had one conversation)."""
        for table in ("messages", "summaries"):
            if "source" not in [r[1] for r in self._db.execute(f"PRAGMA table_info({table})")]:
                self._db.execute(f"ALTER TABLE {table} ADD COLUMN source TEXT NOT NULL DEFAULT 'app'")

    def view(self, source: str) -> "Store":
        """The same database (connection and lock) seen from one conversation. Close only the original."""
        other = copy.copy(self)
        other.source = source
        return other

    def _load_vec(self) -> bool:
        try:
            import sqlite_vec

            self._db.enable_load_extension(True)
            sqlite_vec.load(self._db)
            self._db.enable_load_extension(False)
            return True
        except Exception:
            return False

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _stamp(self) -> str:
        return self.now().isoformat(timespec="seconds")

    def _all(self, sql: str, args: Iterable = ()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, tuple(args)).fetchall()

    def _write(self, sql: str, args: Iterable = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._db.execute(sql, tuple(args))
            self._db.commit()
            return cur

    def get_meta(self, key: str) -> str | None:
        rows = self._all("SELECT value FROM meta WHERE key = ?", (key,))
        return rows[0][0] if rows else None

    def set_meta(self, key: str, value: str) -> None:
        self._write("INSERT INTO meta VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value))

    # ---- messages ----------------------------------------------------------------------------------
    def add_message(self, role: str, content: str, lang: str) -> int:
        return self._write("INSERT INTO messages (role, content, lang, created_at, source) VALUES (?, ?, ?, ?, ?)",
                           (role, content, lang, self._stamp(), self.source)).lastrowid

    def set_message_content(self, message_id: int, content: str) -> None:
        """Shorten an interrupted reply to what was heard; an empty one is hidden."""
        if content:
            self._write("UPDATE messages SET content = ? WHERE id = ?", (content, message_id))
        else:
            self.forget_messages([message_id])

    def messages(self, after_id: int = 0) -> list[Message]:
        """This conversation's messages the model may still see, oldest first."""
        rows = self._all(f"SELECT {_MESSAGE_COLS} FROM messages WHERE id > ? AND forgotten = 0 AND source = ? "
                         "ORDER BY id", (after_id, self.source))
        return [Message(*r) for r in rows]

    def all_messages(self) -> list[Message]:
        """Every conversation together (export)."""
        return [Message(*r) for r in self._all(
            f"SELECT {_MESSAGE_COLS} FROM messages WHERE forgotten = 0 ORDER BY id")]

    def last_messages(self, n: int) -> list[Message]:
        rows = self._all(f"SELECT {_MESSAGE_COLS} FROM messages WHERE forgotten = 0 AND source = ? "
                         "ORDER BY id DESC LIMIT ?", (self.source, n))
        return [Message(*r) for r in reversed(rows)]

    def unextracted(self, limit: int) -> list[Message]:
        rows = self._all(f"SELECT {_MESSAGE_COLS} FROM messages WHERE extracted = 0 AND forgotten = 0 "
                         "AND source = ? ORDER BY id LIMIT ?", (self.source, limit))
        return [Message(*r) for r in rows]

    def messages_on(self, day: str) -> list[Message]:
        rows = self._all(f"SELECT {_MESSAGE_COLS} FROM messages WHERE substr(created_at, 1, 10) = ? "
                         "AND forgotten = 0 ORDER BY id", (day,))
        return [Message(*r) for r in rows]

    def days_before(self, day: str) -> list[str]:
        rows = self._all("SELECT DISTINCT substr(created_at, 1, 10) FROM messages "
                         "WHERE substr(created_at, 1, 10) < ? AND forgotten = 0 ORDER BY 1", (day,))
        return [r[0] for r in rows]

    def mark_extracted(self, ids: Iterable[int]) -> None:
        for i in ids:
            self._write("UPDATE messages SET extracted = 1 WHERE id = ?", (i,))

    def forget_messages(self, ids: Iterable[int]) -> None:
        """Hide messages from history, extraction, summaries and diaries."""
        ids = list(ids)
        if not ids:
            return
        for i in ids:
            self._write("UPDATE messages SET forgotten = 1, extracted = 1 WHERE id = ?", (i,))
        # a summary that covers a forgotten message may repeat it: drop it so it is rebuilt without
        # (each id's own conversation: a shared memory can name lines of either)
        marks = ", ".join("?" * len(ids))
        for source, first in self._all(f"SELECT source, MIN(id) FROM messages WHERE id IN ({marks}) GROUP BY source",
                                       ids):
            self._write("UPDATE summaries SET discarded = 1 WHERE upto_message_id >= ? AND source = ?",
                        (first, source))

    # ---- memories ----------------------------------------------------------------------------------
    def add_memory(self, kind: str, content: str, lang: str, importance: int, due_date: str | None = None,
                   source_ids: Iterable[int] = (), embedding: np.ndarray | None = None) -> int:
        stamp = self._stamp()
        return self._write(
            "INSERT INTO memories (kind, content, lang, importance, due_date, source_ids, created_at, "
            "updated_at, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (kind, content, lang, importance, due_date, json.dumps(list(source_ids)), stamp, stamp,
             None if embedding is None else _blob(embedding))).lastrowid

    def memories(self, kinds: Iterable[str] | None = None) -> list[Memory]:
        sql, args = f"SELECT {_MEMORY_COLS} FROM memories WHERE {_ACTIVE}", []
        if kinds is not None:
            args = list(kinds)
            sql += f" AND kind IN ({', '.join('?' * len(args))})"
        return [_memory(r) for r in self._all(sql + " ORDER BY id", args)]

    def get_memory(self, memory_id: int) -> Memory | None:
        rows = self._all(f"SELECT {_MEMORY_COLS} FROM memories WHERE id = ? AND {_ACTIVE}", (memory_id,))
        return _memory(rows[0]) if rows else None

    def touch_memory(self, memory_id: int, source_ids: Iterable[int] = ()) -> None:
        m = self.get_memory(memory_id)
        if m:
            merged = sorted(set(m.source_ids) | set(source_ids))
            self._write("UPDATE memories SET updated_at = ?, source_ids = ? WHERE id = ?",
                        (self._stamp(), json.dumps(merged), memory_id))

    def replace_memory(self, old_id: int, new_id: int) -> None:
        """The old text stays in the table as history; only the new one is used."""
        self._write("UPDATE memories SET replaced_by = ?, updated_at = ? WHERE id = ?",
                    (new_id, self._stamp(), old_id))

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a memory together with the older versions it replaced."""
        if not self.get_memory(memory_id):
            return False
        stamp = self._stamp()
        pending = [memory_id]
        while pending:
            i = pending.pop()
            self._write("UPDATE memories SET deleted_at = ? WHERE id = ?", (stamp, i))
            pending += [r[0] for r in self._all(
                "SELECT id FROM memories WHERE replaced_by = ? AND deleted_at IS NULL", (i,))]
        return True

    def search_memories(self, vector: np.ndarray, k: int,
                        exclude_kinds: Iterable[str] = ()) -> list[tuple[Memory, float]]:
        """Top-k active memories by cosine similarity."""
        skip = list(exclude_kinds)
        where = f"{_ACTIVE} AND embedding IS NOT NULL"
        if skip:
            where += f" AND kind NOT IN ({', '.join('?' * len(skip))})"
        if self.vec:
            rows = self._all(
                f"SELECT {_MEMORY_COLS}, 1.0 - vec_distance_cosine(embedding, ?) AS sim FROM memories "
                f"WHERE {where} ORDER BY sim DESC LIMIT ?", (_blob(vector), *skip, k))
            return [(_memory(r), float(r[-1])) for r in rows]
        q = np.asarray(vector, dtype=np.float32).reshape(-1)
        q = q / (np.linalg.norm(q) + 1e-12)
        scored = []
        for r in self._all(f"SELECT {_MEMORY_COLS}, embedding FROM memories WHERE {where}", skip):
            v = np.frombuffer(r[-1], dtype=np.float32)
            scored.append((_memory(r), float(v @ q / (np.linalg.norm(v) + 1e-12))))
        return sorted(scored, key=lambda x: -x[1])[:k]

    def edit_memory(self, memory_id: int, content: str, kind: str, importance: int, due_date: str | None,
                    embedding: np.ndarray | None) -> int | None:
        """A correction by the user. The old text stays as history. Returns the new memory's id."""
        with self._lock:
            old = self.get_memory(memory_id)
            if not old:
                return None
            new = self.add_memory(kind, content, old.lang, importance, due_date, old.source_ids, embedding)
            self.replace_memory(memory_id, new)
            return new

    # ---- history management ------------------------------------------------------------------------
    def delete_history(self, before: str | None = None, diaries: bool = True) -> int:
        """Physically remove messages (all, or those created before the given time) with their summaries and
        timings. diaries: also remove the diary memories written from them."""
        with self._lock:
            where, args = ("WHERE created_at < ?", (before,)) if before else ("", ())
            ids = [r[0] for r in self._all(f"SELECT id FROM messages {where}", args)]
            if not ids:
                return 0
            gone = set(ids)
            if diaries:
                for m in self.memories(("diary",)):
                    if gone & set(m.source_ids):
                        self._db.execute("DELETE FROM memories WHERE id = ?", (m.id,))
                        self._db.execute("DELETE FROM meta WHERE key = ?", (f"diary:{m.due_date}",))
            for i in ids:
                self._db.execute("DELETE FROM messages WHERE id = ?", (i,))
                self._db.execute("DELETE FROM turn_logs WHERE user_message_id = ?", (i,))
            # a summary covering removed messages may repeat them
            self._db.execute("DELETE FROM summaries WHERE upto_message_id >= ?", (min(ids),))
            self._db.commit()
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return len(ids)

    def backup(self, target: Path) -> None:
        """A consistent copy of the database, safe while it is in use."""
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        with self._lock:
            copy = sqlite3.connect(tmp)
            try:
                self._db.backup(copy)
            finally:
                copy.close()
        tmp.replace(target)

    # ---- summaries and logs ------------------------------------------------------------------------
    def latest_summary(self) -> tuple[str, int] | None:
        """(summary text, id of the last message it covers)."""
        rows = self._all("SELECT content, upto_message_id FROM summaries WHERE discarded = 0 AND source = ? "
                         "ORDER BY upto_message_id DESC, id DESC LIMIT 1", (self.source,))
        return rows[0] if rows else None

    def add_summary(self, content: str, upto_message_id: int) -> None:
        self._write("INSERT INTO summaries (content, upto_message_id, created_at, source) VALUES (?, ?, ?, ?)",
                    (content, upto_message_id, self._stamp(), self.source))

    def add_turn_log(self, user_message_id: int, assistant_message_id: int | None, llm: str, timings: dict,
                     error: str | None = None) -> None:
        self._write("INSERT INTO turn_logs (user_message_id, assistant_message_id, llm, timings, error, "
                    "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (user_message_id, assistant_message_id, llm, json.dumps(timings), error, self._stamp()))

    def turn_logs(self) -> list[dict]:
        rows = self._all("SELECT t.user_message_id, t.assistant_message_id, t.llm, t.timings, t.error "
                         "FROM turn_logs t LEFT JOIN messages m ON m.id = t.user_message_id "
                         "WHERE COALESCE(m.source, 'app') = ? ORDER BY t.id", (self.source,))
        return [{"user_message_id": r[0], "assistant_message_id": r[1], "llm": r[2], "timings": json.loads(r[3]),
                 "error": r[4]} for r in rows]
