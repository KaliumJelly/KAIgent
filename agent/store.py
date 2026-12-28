"""本地存档：工具结果被折叠前，先把原文存进 SQLite，之后可以按编号取回。"""
from __future__ import annotations

import copy
import sqlite3
import uuid
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

from agent import settings


class Store:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # 网页界面在另一个线程里运行 Agent，但同一时间只有一个线程使用这个连接。
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS tool_results ("
            "id TEXT PRIMARY KEY, tool TEXT NOT NULL, arguments TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL,"
            " session_id TEXT)"
        )
        if "session_id" not in [column[1] for column in self._db.execute("PRAGMA table_info(tool_results)")]:
            self._db.execute("ALTER TABLE tool_results ADD COLUMN session_id TEXT")  # 以前建的表没有这一列
        self._session_id: str | None = None

    def owned(self, session_id: str) -> Store:
        """同一个存档，但存进去的都记在这个会话名下，彻底删除会话时一起清除。"""
        own = copy.copy(self)
        own._session_id = session_id
        return own

    def forget(self, session_id: str) -> None:
        with self._db:
            self._db.execute("PRAGMA secure_delete = ON")
            self._db.execute("DELETE FROM tool_results WHERE session_id = ?", (session_id,))

    def save(self, tool: str, arguments: str, content: str) -> str:
        """存下一份原文，返回编号。"""
        id = uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO tool_results VALUES (?, ?, ?, ?, ?, ?)",
                (id, tool, arguments, content, datetime.now(timezone.utc).isoformat(timespec="seconds"), self._session_id),
            )
        return id

    def load(self, id: str) -> str | None:
        row = self._db.execute("SELECT content FROM tool_results WHERE id = ?", (id,)).fetchone()
        return row[0] if row else None


@cache
def default_store() -> Store:
    return Store(settings.DATA_DIR / "kaigent.db")
