"""会话存档：每个问题连同答案和当时的上下文存进 SQLite，重启后能接着聊。

会话是一棵树：每个问题记着自己接在哪个问题后面，正常聊天时是一条直线。两边同时接着问同一个会话，会分成两支，
都不会丢；打开会话时显示最新的一支。
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import Any

from agent import settings
from agent.loop import Run

TITLE_CHARS = 30

# question、answer、steps 是原始记录，写好后不再改，工具结果始终是原文。
# keep 和 context 是答完时的上下文，可能已经压缩：前 keep 条和上一个问题的相同，后面接 context。
# 每次通常只变最后几条，所以不重复存整份。没答完的问题，answer 到 token_scale 都是空的。
TABLES = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL,
    memory TEXT  -- 会话开始时载入的长期记忆，之后一直用这一份，前面的提示词不变才能命中缓存
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    parent_id INTEGER REFERENCES turns(id),
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT, stop_reason TEXT, elapsed_s REAL, steps TEXT,
    keep INTEGER, context TEXT, token_scale REAL
);
CREATE INDEX IF NOT EXISTS turns_of_session ON turns (session_id);
-- 搜索用的索引，rowid 就是 turns.id，内容先经过 _spaced 处理。
CREATE VIRTUAL TABLE IF NOT EXISTS turn_words USING fts5(question, answer, tokenize = 'porter unicode61');
"""
PATH = """
WITH RECURSIVE path AS (
    SELECT * FROM turns WHERE id = ?
    UNION ALL SELECT turns.* FROM turns JOIN path ON turns.id = path.parent_id
) SELECT * FROM path ORDER BY id
"""


@dataclass
class Turn:
    id: int
    date: str  # 提问那天，按本机时区
    question: str
    run: Run | None  # None 表示没有答完：正在答、出错或者中途退出


@dataclass
class Past:
    """以前会话里答完的一轮，只有原话，没有工具结果。"""

    id: int
    date: str
    title: str
    question: str
    answer: str


def last_run(turns: list[Turn]) -> Run:
    """接着聊时用的上下文：最后一个答完的问题。没答完的不进上下文，它的工具调用可能缺结果。"""
    return next((turn.run for turn in reversed(turns) if turn.run), Run())


class Sessions:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # 网页界面的每个页面在自己的线程里，所以每次使用都要加锁。
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._db.executescript(TABLES)
        with self._db:  # 加上搜索以前就有的会话
            missing = "SELECT * FROM turns WHERE answer IS NOT NULL AND id NOT IN (SELECT rowid FROM turn_words)"
            for row in self._db.execute(missing).fetchall():
                self._index(row["id"], row["question"], row["answer"])

    def recent(self, limit: int = 50) -> list[tuple[str, str]]:
        """最近聊过的会话：编号和标题。"""
        rows = self._query(
            "SELECT sessions.id, title FROM sessions JOIN turns ON session_id = sessions.id"
            " GROUP BY sessions.id ORDER BY max(turns.id) DESC LIMIT ?",
            limit,
        )
        return [(row["id"], row["title"]) for row in rows]

    def load(self, session_id: str) -> list[Turn]:
        """按顺序返回最新一支里的问题；没有这个会话时返回空列表。"""
        return self._path(self._query("SELECT max(id) FROM turns WHERE session_id = ?", session_id)[0][0])

    def start(self, session_id: str, question: str, parent: Turn | None) -> int:
        """开始答题前先存下问题，中途退出也不会丢。返回这个问题的编号。"""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        title = " ".join(question.split())
        title = title if len(title) <= TITLE_CHARS else title[:TITLE_CHARS] + "…"
        with self._lock, self._db:
            self._db.execute("INSERT OR IGNORE INTO sessions (id, title, created_at) VALUES (?, ?, ?)", (session_id, title, now))
            return self._db.execute(
                "INSERT INTO turns (session_id, parent_id, created_at, question) VALUES (?, ?, ?, ?)",
                (session_id, parent and parent.id, now, question),
            ).lastrowid

    def memory(self, session_id: str, load: Callable[[], str]) -> str:
        """这个会话用的长期记忆，第一次用时载入。"""
        saved = self._query("SELECT memory FROM sessions WHERE id = ?", session_id)[0][0]
        if saved is None:
            saved = load()
            with self._lock, self._db:
                self._db.execute("UPDATE sessions SET memory = ? WHERE id = ?", (saved, session_id))
        return saved

    def finish(self, turn_id: int, run: Run) -> None:
        """一次写入答案和上下文，不会只写一半。"""
        before, keep = last_run(self._path(turn_id)).messages, 0
        while keep < min(len(before), len(run.messages)) and before[keep] == run.messages[keep]:
            keep += 1
        context = _dump(run.messages[keep:])
        with self._lock, self._db:
            self._db.execute(
                "UPDATE turns SET answer = ?, stop_reason = ?, elapsed_s = ?, steps = ?, keep = ?, context = ?, token_scale = ?"
                " WHERE id = ?",
                (run.answer, run.stop_reason, run.elapsed_s, _dump(run.steps), keep, context, run.token_scale, turn_id),
            )
            (question,) = self._db.execute("SELECT question FROM turns WHERE id = ?", (turn_id,)).fetchone()
            self._index(turn_id, question, run.answer)

    def search(
        self, query: str, limit: int, exclude: str = "", after: str | None = None, before: str | None = None
    ) -> list[Past]:
        """按关键词搜以前的问答，最相关的在前。after 和 before 是日期，都包含当天；exclude 是不搜的会话。"""
        if not (wanted := words(query)):
            return []
        rows = self._query(
            "SELECT turns.*, title FROM turn_words JOIN turns ON turns.id = turn_words.rowid JOIN sessions ON sessions.id = session_id"
            " WHERE turn_words MATCH ? AND session_id != ? AND turns.created_at >= ? AND turns.created_at < ?"
            " ORDER BY bm25(turn_words), turns.id DESC LIMIT ?",
            " OR ".join(f'"{word}"' for word in wanted),
            exclude,
            _midnight(after) if after else "",
            _midnight(before, 1) if before else "9999",
            limit,
        )
        return [_past(row, row["title"]) for row in rows]

    def around(self, turn_id: int) -> list[Past]:
        """这一轮所在的那一支里，全部答完的问答；没有这一轮时返回空列表。"""
        found = self._query("SELECT session_id, title FROM turns JOIN sessions ON sessions.id = session_id WHERE turns.id = ?", turn_id)
        if not found:
            return []
        (latest,) = self._query("SELECT max(id) FROM turns WHERE session_id = ?", found[0]["session_id"])[0]
        rows = self._query(PATH, latest)
        if turn_id not in [row["id"] for row in rows]:  # 在另一支上
            rows = self._query(PATH, turn_id)
        return [_past(row, found[0]["title"]) for row in rows if row["answer"] is not None]

    def _index(self, turn_id: int, question: str, answer: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO turn_words (rowid, question, answer) VALUES (?, ?, ?)", (turn_id, _spaced(question), _spaced(answer))
        )

    def _path(self, turn_id: int | None) -> list[Turn]:
        turns, messages = [], []
        for row in self._query(PATH, turn_id):
            run = None
            if row["answer"] is not None:
                messages = [*messages[: row["keep"]], *json.loads(row["context"])]
                run = Run(
                    answer=row["answer"],
                    stop_reason=row["stop_reason"],
                    elapsed_s=row["elapsed_s"],
                    steps=json.loads(row["steps"]),
                    messages=messages,
                    token_scale=row["token_scale"],
                )
            turns.append(Turn(row["id"], _local_date(row["created_at"]), row["question"], run))
        return turns

    def _query(self, sql: str, *values: Any) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()


def words(query: str) -> list[str]:
    """搜索词，和索引里的切法一致，去掉重复的。"""
    return list(dict.fromkeys(re.findall(r"\w+", _spaced(query))))


def _spaced(text: str) -> str:
    """中文没有空格，所以把每段中文切成相邻的两个字和三个字，和 KAIStudy 的关键词检索一样；其他文字由 FTS5 自己分词。"""

    def cut(found: re.Match[str]) -> str:
        part = found[0]
        grams = [part[at : at + size] for size in (2, 3) for at in range(len(part) - size + 1)]
        return f" {' '.join(grams or [part])} "

    return re.sub(r"[\u4e00-\u9fff]+", cut, text.lower())


def _past(row: sqlite3.Row, title: str) -> Past:
    return Past(row["id"], _local_date(row["created_at"]), title, row["question"], row["answer"])


def _local_date(created_at: str) -> str:
    return datetime.fromisoformat(created_at).astimezone().date().isoformat()


def _midnight(date: str, days: int = 0) -> str:
    """本机时区那天零点，换成数据库里用的 UTC。"""
    return (datetime.fromisoformat(date) + timedelta(days=days)).astimezone(timezone.utc).isoformat(timespec="seconds")


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


@cache
def default_sessions() -> Sessions:
    return Sessions(settings.DATA_DIR / "kaigent.db")
