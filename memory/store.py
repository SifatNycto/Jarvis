"""SQLite persistence for conversations, facts, audit events, and reminders."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class MemoryStore:
    def __init__(self, data_dir: Path, max_history_messages: int = 20) -> None:
        self.data_dir = data_dir
        self.max_history_messages = max_history_messages
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "jarvis.db"
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_session_id_id
                    ON messages(session_id, id);
                CREATE TABLE IF NOT EXISTS facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tool_audit (
                    id INTEGER PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    arguments TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY,
                    text TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0,
                    notified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def add_message(self, session_id: str, role: str, content: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO messages(session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, self._now()),
            )

    def recent_messages(self, session_id: str) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content FROM messages
                    WHERE session_id = ? ORDER BY id DESC LIMIT ?
                ) ORDER BY id
                """,
                (session_id, self.max_history_messages),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def set_fact(self, key: str, value: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO facts(key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, value, self._now()),
            )

    def get_facts(self, query: str = "", limit: int = 20) -> list[dict[str, str]]:
        with self._connect() as connection:
            if query:
                rows = connection.execute(
                    "SELECT key, value FROM facts WHERE key LIKE ? OR value LIKE ? "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (f"%{query}%", f"%{query}%", limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT key, value FROM facts ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [{"key": row["key"], "value": row["value"]} for row in rows]

    def add_audit_entry(
        self, tool_name: str, arguments: dict[str, Any], outcome: str
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO tool_audit(tool_name, arguments, outcome, created_at) "
                "VALUES (?, ?, ?, ?)",
                (tool_name, json.dumps(arguments), outcome, self._now()),
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
