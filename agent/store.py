"""本地存档：工具结果被折叠前，先把原文存进 SQLite，之后可以按编号取回。"""
from __future__ import annotations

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
            "id TEXT PRIMARY KEY, tool TEXT NOT NULL, arguments TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL)"
        )

    def save(self, tool: str, arguments: str, content: str) -> str:
        """存下一份原文，返回编号。"""
        id = uuid.uuid4().hex[:12]
        with self._db:
            self._db.execute(
                "INSERT INTO tool_results VALUES (?, ?, ?, ?, ?)",
                (id, tool, arguments, content, datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
        return id

    def load(self, id: str) -> str | None:
        row = self._db.execute("SELECT content FROM tool_results WHERE id = ?", (id,)).fetchone()
        return row[0] if row else None


@cache
def default_store() -> Store:
    return Store(settings.DATA_DIR / "kaigent.db")
