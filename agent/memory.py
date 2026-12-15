"""SQLite-backed persistent memory for conversation history."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any

_DEFAULT_DB_PATH = os.path.join("data", "memory.db")

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT    NOT NULL,
    role       TEXT    NOT NULL,
    content    TEXT    NOT NULL,
    tool_calls TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_session ON messages(session_id);

CREATE TABLE IF NOT EXISTS facts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT    NOT NULL,
    fact       TEXT    NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_facts_session ON facts(session_id);

CREATE TABLE IF NOT EXISTS pending_approvals (
    session_id TEXT PRIMARY KEY,
    state      TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


class MemoryStore:
    """Persist chat messages in a local SQLite database."""

    def __init__(self, db_path: str = _DEFAULT_DB_PATH):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)

    # ---- write -------------------------------------------------------------

    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list[dict] | None = None,
    ) -> None:
        tc_json = json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None
        self._conn.execute(
            "INSERT INTO messages (session_id, role, content, tool_calls) VALUES (?, ?, ?, ?)",
            (session_id, role, content, tc_json),
        )
        self._conn.commit()

    def add_fact(self, session_id: str, fact: str) -> bool:
        """Save a long-term fact. Returns False if it was already saved."""
        fact = fact.strip()
        if not fact or fact.lower() in (f.lower() for f in self.list_facts(session_id)):
            return False
        self._conn.execute(
            "INSERT INTO facts (session_id, fact) VALUES (?, ?)",
            (session_id, fact),
        )
        self._conn.commit()
        return True

    def save_pending(self, session_id: str, state: dict[str, Any] | None) -> None:
        """Store (or clear, when state is None) a paused turn's tool-call queue."""
        if state is None:
            self._conn.execute("DELETE FROM pending_approvals WHERE session_id = ?", (session_id,))
        else:
            self._conn.execute(
                "INSERT OR REPLACE INTO pending_approvals (session_id, state) VALUES (?, ?)",
                (session_id, json.dumps(state, ensure_ascii=False)),
            )
        self._conn.commit()

    # ---- read --------------------------------------------------------------

    def load_pending(self, session_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT state FROM pending_approvals WHERE session_id = ?", (session_id,)
        ).fetchone()
        return json.loads(row["state"]) if row else None

    def list_facts(self, session_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT fact FROM facts WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        return [row["fact"] for row in rows]

    def load_history(self, session_id: str) -> list[dict[str, Any]]:
        """Load all messages for a session, ordered chronologically."""
        rows = self._conn.execute(
            "SELECT role, content, tool_calls FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in rows:
            msg: dict[str, Any] = {"role": row["role"], "content": row["content"]}
            if row["tool_calls"]:
                msg["tool_calls"] = json.loads(row["tool_calls"])
            messages.append(msg)
        return messages

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return a list of sessions with message count and last activity time."""
        rows = self._conn.execute(
            "SELECT session_id, COUNT(*) as msg_count, MAX(created_at) as last_active "
            "FROM messages GROUP BY session_id ORDER BY last_active DESC",
        ).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "message_count": row["msg_count"],
                "last_active": row["last_active"],
            }
            for row in rows
        ]

    # ---- delete ------------------------------------------------------------

    def delete_messages(self, session_id: str) -> int:
        """Delete a session's messages (and any paused turn) but keep its facts."""
        cursor = self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        self._conn.execute("DELETE FROM pending_approvals WHERE session_id = ?", (session_id,))
        self._conn.commit()
        return cursor.rowcount

    def delete_session(self, session_id: str) -> int:
        """Delete a session's messages, facts and any paused turn.

        Returns the number of messages and facts deleted.
        """
        deleted = 0
        for table in ("messages", "facts"):
            cursor = self._conn.execute(
                f"DELETE FROM {table} WHERE session_id = ?",
                (session_id,),
            )
            deleted += cursor.rowcount
        self._conn.execute("DELETE FROM pending_approvals WHERE session_id = ?", (session_id,))
        self._conn.commit()
        return deleted

    # ---- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._conn.close()
