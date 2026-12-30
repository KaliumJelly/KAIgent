"""会话存档：每个问题连同答案和当时的上下文存进 SQLite，重启后能接着聊。

会话是一棵树：每个问题记着自己接在哪个问题后面，正常聊天时是一条直线。两边同时接着问同一个会话，会分成两支，
都不会丢；打开会话时显示最新的一支。
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import Any

from agent import settings
from agent.harness import images
from agent.runtime.loop import Progress, Run

TITLE_CHARS = 30
CLAIM_S = 180  # 整理长期记忆时占用这么久，过了还没完成，就当作中途退出了
MAX_ATTEMPTS = 3  # 一轮问答最多试着整理这么多次
ALIVE_S = 20  # 正在跑的问题超过这么久没有报平安，就当作程序已经退出
BATCH = 20  # 一次最多整理几轮

# question、answer、steps 是原始记录，写好后不再改，工具结果始终是原文。
# keep 和 context 是答完时的上下文，可能已经压缩：前 keep 条和上一个问题的相同，后面接 context。
# 每次通常只变最后几条，所以不重复存整份。没答完的问题，answer 到 token_scale 都是空的。
TABLES = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL,
    memory TEXT,  -- 系统提示词里的长期记忆，以及模型已经知道的各文件版本
    deleted_at TEXT  -- 移到回收站的时间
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
-- 哪些问答整理过长期记忆。result 是改了什么和用量；没有 result 时，claimed_at 是开始的时间，失败后清空。
CREATE TABLE IF NOT EXISTS tidied (
    turn_id INTEGER PRIMARY KEY REFERENCES turns(id), claimed_at TEXT, attempts INTEGER NOT NULL DEFAULT 1, result TEXT
);
-- 还没答完的问题跑到哪里，答完就删掉。上下文的 keep 和 context 与 turns 里的一样；alive_at 是最近一次报平安的时间，
-- 停下后清空，突然退出时来不及清空，过 ALIVE_S 秒就当作停下了。
CREATE TABLE IF NOT EXISTS progress (
    turn_id INTEGER PRIMARY KEY REFERENCES turns(id), alive_at TEXT,
    keep INTEGER, context TEXT, question INTEGER, open_from INTEGER, compacted TEXT, elapsed_s REAL, token_scale REAL
);
CREATE TABLE IF NOT EXISTS progress_steps (
    turn_id INTEGER NOT NULL REFERENCES turns(id), step INTEGER NOT NULL, content TEXT NOT NULL, PRIMARY KEY (turn_id, step)
);
CREATE TABLE IF NOT EXISTS progress_tools (
    turn_id INTEGER NOT NULL REFERENCES turns(id), step INTEGER NOT NULL, number INTEGER NOT NULL, content TEXT NOT NULL,
    PRIMARY KEY (turn_id, step, number)
);
-- 用户对每个写入的决定，以及每个会话的授权模式；always 是选过 Always Allow 的工具。
CREATE TABLE IF NOT EXISTS progress_choices (
    turn_id INTEGER NOT NULL REFERENCES turns(id), step INTEGER NOT NULL, number INTEGER NOT NULL, choice TEXT NOT NULL,
    PRIMARY KEY (turn_id, step, number)
);
CREATE TABLE IF NOT EXISTS permissions (
    session_id TEXT PRIMARY KEY, mode TEXT NOT NULL DEFAULT 'manual', always TEXT NOT NULL DEFAULT '[]'
);
-- 在 Phoenix 里有记录的会话；彻底删除会话后 purged 为 1，等 Phoenix 里的记录也删掉再去掉这一行。
CREATE TABLE IF NOT EXISTS traced (session_id TEXT PRIMARY KEY, purged INTEGER NOT NULL DEFAULT 0);
-- 搜索用的索引，rowid 就是 turns.id，内容先经过 _spaced 处理。
CREATE VIRTUAL TABLE IF NOT EXISTS turn_words USING fts5(question, answer, tokenize = 'porter unicode61');
"""
PROGRESS_TABLES = ("progress", "progress_steps", "progress_tools", "progress_choices")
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
    session_id: str
    date: str
    title: str
    question: str
    answer: str


@dataclass
class Recent:
    """最近的一个会话。state 是最后一个问题的情况：done 答完，stopped 没答完，running 正在回答。"""

    id: str
    title: str
    at: datetime  # 最后一次提问的时间，按本机时区
    state: str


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
        self._before: dict[int, list[dict[str, Any]]] = {}  # 正在跑的问题，前一个答完的问题的上下文
        self._db.executescript(TABLES)
        with self._db:  # 加上搜索以前就有的会话
            missing = "SELECT * FROM turns WHERE answer IS NOT NULL AND id NOT IN (SELECT rowid FROM turn_words)"
            for row in self._db.execute(missing).fetchall():
                self._index(row["id"], _asked(row), row["answer"])

    def recent(self, limit: int = 50) -> list[tuple[str, str]]:
        """最近聊过的会话：编号和标题。"""
        rows = self._query(
            "SELECT sessions.id, title FROM sessions JOIN turns ON session_id = sessions.id"
            " WHERE deleted_at IS NULL GROUP BY sessions.id ORDER BY max(turns.id) DESC LIMIT ?",
            limit,
        )
        return [(row["id"], row["title"]) for row in rows]

    def latest(self, limit: int) -> list[Recent]:
        """最近聊过的会话，带上时间和有没有答完。"""
        rows = self._query(
            "SELECT turns.id, session_id, title, turns.created_at, answer IS NOT NULL AS done FROM turns JOIN sessions ON sessions.id = session_id"
            " WHERE turns.id IN (SELECT max(id) FROM turns GROUP BY session_id) AND deleted_at IS NULL ORDER BY turns.id DESC LIMIT ?",
            limit,
        )
        return [
            Recent(
                row["session_id"],
                row["title"],
                datetime.fromisoformat(row["created_at"]).astimezone(),
                "done" if row["done"] else "running" if self.is_running(row["id"]) else "stopped",
            )
            for row in rows
        ]

    def usage(self, session_id: str) -> dict[str, int] | None:
        """最近一次请求模型的 token 用量。还没请求过，或者刚压缩完、旧的不准了，返回 None。"""
        (turn_id,) = self._query("SELECT max(id) FROM turns WHERE session_id = ?", session_id)[0]
        while turn_id:
            (turn,) = self._query("SELECT parent_id, stop_reason, steps FROM turns WHERE id = ?", turn_id)
            if turn["stop_reason"] == "compact":
                return None
            unsaved = "SELECT content FROM progress_steps WHERE turn_id = ? ORDER BY step DESC LIMIT 1"
            steps = json.loads(turn["steps"] or "[]") or [json.loads(row["content"]) for row in self._query(unsaved, turn_id)]
            if steps:
                return steps[-1]["usage"]
            turn_id = turn["parent_id"]
        return None

    def delete(self, session_id: str) -> None:
        """移到回收站：不再出现在列表和搜索里，也不能接着聊，可以恢复。"""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._change("UPDATE sessions SET deleted_at = ? WHERE id = ? AND deleted_at IS NULL", now, session_id)

    def restore(self, session_id: str) -> None:
        self._change("UPDATE sessions SET deleted_at = NULL WHERE id = ?", session_id)

    def deleted(self) -> list[tuple[str, str, str]]:
        """回收站里的会话：编号、标题和删除时间，最近删的在前。"""
        rows = self._query("SELECT * FROM sessions WHERE deleted_at IS NOT NULL ORDER BY deleted_at DESC")
        return [(row["id"], row["title"], row["deleted_at"]) for row in rows]

    def is_deleted(self, session_id: str) -> bool:
        return bool(self._query("SELECT 1 FROM sessions WHERE id = ? AND deleted_at IS NOT NULL", session_id))

    def purge(self, session_id: str) -> None:
        """从数据库里彻底清除，只能用于回收站里的会话。"""
        with self._lock, self._db:
            self._db.execute("PRAGMA secure_delete = ON")  # 用零覆盖，文件里也不留原文
            gone = self._db.execute("DELETE FROM sessions WHERE id = ? AND deleted_at IS NOT NULL", (session_id,))
            if not gone.rowcount:
                raise ValueError("这个会话不在回收站里")
            turns = "(SELECT id FROM turns WHERE session_id = ?)"
            self._db.execute(f"DELETE FROM turn_words WHERE rowid IN {turns}", (session_id,))
            self._db.execute(f"DELETE FROM tidied WHERE turn_id IN {turns}", (session_id,))
            for table in PROGRESS_TABLES:
                self._db.execute(f"DELETE FROM {table} WHERE turn_id IN {turns}", (session_id,))
            self._db.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
            self._db.execute("DELETE FROM permissions WHERE session_id = ?", (session_id,))
            self._db.execute("UPDATE traced SET purged = 1 WHERE session_id = ?", (session_id,))
            self._db.execute("INSERT INTO turn_words (turn_words) VALUES ('optimize')")  # 索引里删掉的词要合并后才真正消失

    def traced(self, session_id: str) -> None:
        """记下这个会话在 Phoenix 里有记录。"""
        self._change("INSERT INTO traced (session_id) VALUES (?) ON CONFLICT DO UPDATE SET purged = 0", session_id)

    def traces_to_forget(self) -> list[str]:
        """已经彻底删除、但 Phoenix 里的记录还没删的会话。"""
        return [row["session_id"] for row in self._query("SELECT session_id FROM traced WHERE purged")]

    def trace_forgotten(self, session_id: str) -> None:
        self._change("DELETE FROM traced WHERE session_id = ? AND purged", session_id)

    def load(self, session_id: str) -> list[Turn]:
        """按顺序返回最新一支里的问题；没有这个会话时返回空列表。"""
        return self._path(self._query("SELECT max(id) FROM turns WHERE session_id = ?", session_id)[0][0])

    def start(self, session_id: str, question: str, parent: Turn | None, at: datetime | None = None) -> int:
        """开始答题前先存下问题，中途退出也不会丢。返回这个问题的编号。at 是提问的时间，导入以前的对话时用，不填就是现在。"""
        now = (at or datetime.now()).astimezone(timezone.utc).isoformat(timespec="seconds")
        title = " ".join((images.unmarked(question) or question).split())
        title = title if len(title) <= TITLE_CHARS else title[:TITLE_CHARS] + "…"
        with self._lock, self._db:
            self._db.execute("INSERT OR IGNORE INTO sessions (id, title, created_at) VALUES (?, ?, ?)", (session_id, title, now))
            return self._db.execute(
                "INSERT INTO turns (session_id, parent_id, created_at, question) VALUES (?, ?, ?, ?)",
                (session_id, parent and parent.id, now, question),
            ).lastrowid

    def mentions(self, image: str) -> bool:
        """还有没有会话用到这张图片，包括回收站里的。"""
        wanted = f"%{image}%"
        sql = "SELECT 1 FROM turns WHERE question LIKE ? OR context LIKE ? UNION ALL SELECT 1 FROM progress WHERE context LIKE ? LIMIT 1"
        return bool(self._query(sql, wanted, wanted, wanted))

    def memory(self, session_id: str) -> dict[str, Any] | None:
        """这个会话正在用的长期记忆，新会话还没有。"""
        saved = self._query("SELECT memory FROM sessions WHERE id = ?", session_id)[0][0]
        return json.loads(saved) if saved else None

    def save_memory(self, session_id: str, memory: dict[str, Any]) -> None:
        self._change("UPDATE sessions SET memory = ? WHERE id = ?", _dump(memory), session_id)

    def finish(self, turn_id: int, run: Run) -> None:
        """一次写入答案和上下文，不会只写一半；同时删掉中途存的进度。"""
        keep, context = self._difference(turn_id, run)
        self._before.pop(turn_id, None)
        with self._lock, self._db:
            self._db.execute(
                "UPDATE turns SET answer = ?, stop_reason = ?, elapsed_s = ?, steps = ?, keep = ?, context = ?, token_scale = ?"
                " WHERE id = ?",
                (run.answer, run.stop_reason, run.elapsed_s, _dump(run.steps), keep, context, run.token_scale, turn_id),
            )
            for table in PROGRESS_TABLES:
                self._db.execute(f"DELETE FROM {table} WHERE turn_id = ?", (turn_id,))
            for row in self._db.execute("SELECT question, steps FROM turns WHERE id = ?", (turn_id,)).fetchall():
                self._index(turn_id, _asked(row), run.answer)

    def save_progress(self, turn_id: int, progress: Progress) -> None:
        """存下跑到哪里。步骤写好后不再变，所以只加新的。"""
        run, (keep, context) = progress.run, self._difference(turn_id, progress.run)
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO progress (turn_id, alive_at, keep, context, question, open_from, compacted, elapsed_s, token_scale)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (turn_id) DO UPDATE SET"
                " alive_at = excluded.alive_at, keep = excluded.keep, context = excluded.context, question = excluded.question,"
                " open_from = excluded.open_from, compacted = excluded.compacted, elapsed_s = excluded.elapsed_s,"
                " token_scale = excluded.token_scale",
                (
                    turn_id, _now(), keep, context, progress.question, progress.open_from,
                    _dump(progress.compacted), run.elapsed_s, run.token_scale,
                ),
            )  # fmt: skip
            (saved,) = self._db.execute("SELECT count(*) FROM progress_steps WHERE turn_id = ?", (turn_id,)).fetchone()
            self._db.executemany(
                "INSERT INTO progress_steps VALUES (?, ?, ?)",
                [(turn_id, at, _dump({**step, "tool_calls": []})) for at, step in enumerate(run.steps) if at >= saved],
            )

    def save_tool(self, turn_id: int, step: int, number: int, done: dict[str, Any]) -> None:
        self._change("INSERT OR REPLACE INTO progress_tools VALUES (?, ?, ?, ?)", turn_id, step, number, _dump(done))

    def permission(self, session_id: str) -> tuple[str, list[str]]:
        """这个会话的授权模式，以及以后都允许的工具。"""
        for row in self._query("SELECT * FROM permissions WHERE session_id = ?", session_id):
            return row["mode"], json.loads(row["always"])
        return "manual", []

    def set_mode(self, session_id: str, mode: str) -> None:
        """换模式时，以前选过的 Always Allow 一起作废，换回 Manual 后重新问。"""
        self._change("INSERT OR REPLACE INTO permissions (session_id, mode) VALUES (?, ?)", session_id, mode)

    def allow_always(self, session_id: str, tool: str) -> None:
        mode, always = self.permission(session_id)
        always = _dump(sorted({*always, tool}))
        self._change("INSERT OR REPLACE INTO permissions (session_id, mode, always) VALUES (?, ?, ?)", session_id, mode, always)

    def choice(self, turn_id: int, step: int, number: int) -> str | None:
        rows = self._query("SELECT choice FROM progress_choices WHERE turn_id = ? AND step = ? AND number = ?", turn_id, step, number)
        return rows[0]["choice"] if rows else None

    def choose(self, turn_id: int, step: int, number: int, choice: str) -> None:
        self._change("INSERT OR REPLACE INTO progress_choices VALUES (?, ?, ?, ?)", turn_id, step, number, choice)

    def progress(self, turn_id: int) -> Progress | None:
        """没答完的问题跑到哪里；已经答完，或者还没存过进度的，返回 None。"""
        found = self._query("SELECT * FROM progress WHERE turn_id = ? AND context IS NOT NULL", turn_id)
        if not found:
            return None
        saved = found[0]
        steps = [json.loads(row[0]) for row in self._query("SELECT content FROM progress_steps WHERE turn_id = ? ORDER BY step", turn_id)]
        results: list[dict[int, dict[str, Any]]] = [{} for _ in steps]
        for row in self._query("SELECT * FROM progress_tools WHERE turn_id = ? ORDER BY step, number", turn_id):
            if row["step"] < len(results):  # 这一步本身没存成功时，它的结果也用不上
                results[row["step"]][row["number"]] = json.loads(row["content"])
        for step, done in zip(steps, results):
            step["tool_calls"] = list(done.values())
        messages = [*last_run(self._path(turn_id)).messages[: saved["keep"]], *json.loads(saved["context"])]
        waiting = bool(messages[-1].get("tool_calls"))
        run = Run(steps=steps, messages=messages, elapsed_s=saved["elapsed_s"], token_scale=saved["token_scale"])
        return Progress(
            run, saved["question"], saved["open_from"], json.loads(saved["compacted"]), results[-1] if waiting else {}
        )

    def take(self, turn_id: int) -> bool:
        """开始跑一个问题前先占住它。它还在别处跑着时返回 False，所以两个页面同时点继续，只有一个能跑。"""
        with self._lock, self._db:
            taken = self._db.execute(
                "INSERT INTO progress (turn_id, alive_at) VALUES (?, ?) ON CONFLICT (turn_id) DO UPDATE SET alive_at = excluded.alive_at"
                " WHERE alive_at IS NULL OR alive_at < ?",
                (turn_id, _now(), _now(-ALIVE_S)),
            )
        return bool(taken.rowcount)

    def alive(self, turn_id: int) -> None:
        """报平安：这个问题还在跑。"""
        self._change("UPDATE progress SET alive_at = ? WHERE turn_id = ?", _now(), turn_id)

    def stopped(self, turn_id: int) -> None:
        """这个问题停下了，可以马上继续。"""
        self._before.pop(turn_id, None)
        self._change("UPDATE progress SET alive_at = NULL WHERE turn_id = ?", turn_id)

    def is_running(self, turn_id: int) -> bool:
        return bool(self._query("SELECT 1 FROM progress WHERE turn_id = ? AND alive_at >= ?", turn_id, _now(-ALIVE_S)))

    def _difference(self, turn_id: int, run: Run) -> tuple[int, str]:
        """上下文里有几条和上一个答完的问题相同，以及后面不同的部分。"""
        if turn_id not in self._before:  # 前面的问题不会再变，一次运行里只读一遍
            self._before[turn_id] = last_run(self._path(turn_id)).messages
        before, keep = self._before[turn_id], 0
        while keep < min(len(before), len(run.messages)) and before[keep] == run.messages[keep]:
            keep += 1
        return keep, _dump(run.messages[keep:])

    def search(
        self, query: str, limit: int, exclude: str = "", after: str | None = None, before: str | None = None
    ) -> list[Past]:
        """按关键词搜以前的问答，最相关的在前。after 和 before 是日期，都包含当天；exclude 是不搜的会话。"""
        if not (wanted := words(query)):
            return []
        rows = self._query(
            "SELECT turns.*, title FROM turn_words JOIN turns ON turns.id = turn_words.rowid JOIN sessions ON sessions.id = session_id"
            " WHERE turn_words MATCH ? AND deleted_at IS NULL AND session_id != ? AND turns.created_at >= ? AND turns.created_at < ?"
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
        sql = "SELECT session_id, title FROM turns JOIN sessions ON sessions.id = session_id WHERE turns.id = ? AND deleted_at IS NULL"
        found = self._query(sql, turn_id)
        if not found:
            return []
        (latest,) = self._query("SELECT max(id) FROM turns WHERE session_id = ?", found[0]["session_id"])[0]
        rows = self._query(PATH, latest)
        if turn_id not in [row["id"] for row in rows]:  # 在另一支上
            rows = self._query(PATH, turn_id)
        return [_past(row, found[0]["title"]) for row in rows if row["answer"] is not None]

    def claim(self) -> list[Past]:
        """取出一个会话里还没整理的问答并占住，没有时返回空列表。正在整理的会话会跳过。"""
        now = datetime.now(timezone.utc)
        busy = "claimed_at > ? AND result IS NULL"
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")  # 网页和 API 是两个进程，不能同时占到同一个
            rows = self._db.execute(
                "SELECT turns.*, title FROM turns JOIN sessions ON sessions.id = session_id LEFT JOIN tidied ON turn_id = turns.id"
                " WHERE deleted_at IS NULL AND answer IS NOT NULL AND stop_reason != 'compact' AND result IS NULL AND coalesce(attempts, 0) < ?"
                f" AND session_id NOT IN (SELECT session_id FROM turns JOIN tidied ON turn_id = turns.id WHERE {busy})"
                " ORDER BY turns.id",
                (MAX_ATTEMPTS, _expired(now)),
            ).fetchall()
            rows = [row for row in rows if row["session_id"] == rows[0]["session_id"]][:BATCH]
            self._db.executemany(
                "INSERT INTO tidied (turn_id, claimed_at) VALUES (?, ?)"
                " ON CONFLICT (turn_id) DO UPDATE SET claimed_at = excluded.claimed_at, attempts = attempts + 1",
                [(row["id"], now.isoformat(timespec="seconds")) for row in rows],
            )
        return [_past(row, row["title"]) for row in rows]

    def tidying(self, session_id: str) -> bool:
        """这个会话是不是正在整理长期记忆。"""
        sql = "SELECT 1 FROM turns JOIN tidied ON turn_id = turns.id WHERE session_id = ? AND claimed_at > ?"
        return bool(self._query(sql, session_id, _expired(datetime.now(timezone.utc))))

    def tidied(self, turns: list[Past], result: dict[str, Any] | None) -> None:
        """整理结束。结果记在最后一轮上，前面的记成空的；没有结果就是失败了，以后再试。"""
        results = [result and {}] * (len(turns) - 1) + [result]
        with self._lock, self._db:
            self._db.executemany(
                "UPDATE tidied SET claimed_at = NULL, result = ? WHERE turn_id = ?",
                [(None if one is None else _dump(one), turn.id) for turn, one in zip(turns, results)],
            )

    def tidy_result(self, turn_id: int) -> dict[str, Any] | None:
        """整理的结果；还在等或正在整理时是 None，失败了是空的。"""
        found = self._query("SELECT claimed_at, result FROM tidied WHERE turn_id = ?", turn_id)
        if not found or found[0]["claimed_at"]:
            return None
        return json.loads(found[0]["result"] or "{}")

    def undone(self, turn_id: int, file: str) -> None:
        """记下这份文件的改动已经撤销。"""
        result = self.tidy_result(turn_id)
        for change in result["changes"]:
            change["undone"] = change.get("undone") or change["file"] == file
        with self._lock, self._db:
            self._db.execute("UPDATE tidied SET result = ? WHERE turn_id = ?", (_dump(result), turn_id))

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

    def _change(self, sql: str, *values: Any) -> None:
        with self._lock, self._db:
            self._db.execute(sql, values)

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


def _asked(row: sqlite3.Row) -> str:
    """问题，加上回答过程中的插话。"""
    steps = row["steps"] or ""
    if '"steer": [' not in steps:  # 大多数都没有，不用解析全部步骤
        return row["question"]
    steers = [text for step in json.loads(steps) for text in step.get("steer", [])]
    return "\n".join([row["question"], *(f"（中途补充）{text}" for text in steers)])


def _past(row: sqlite3.Row, title: str) -> Past:
    return Past(row["id"], row["session_id"], _local_date(row["created_at"]), title, _asked(row), row["answer"])


def _local_date(created_at: str) -> str:
    return datetime.fromisoformat(created_at).astimezone().date().isoformat()


def _midnight(date: str, days: int = 0) -> str:
    """本机时区那天零点，换成数据库里用的 UTC。"""
    return (datetime.fromisoformat(date) + timedelta(days=days)).astimezone(timezone.utc).isoformat(timespec="seconds")


def _expired(now: datetime) -> str:
    """在这之前开始的整理，当作已经中途退出。"""
    return (now - timedelta(seconds=CLAIM_S)).isoformat(timespec="seconds")


def _now(seconds: int = 0) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(timespec="milliseconds")


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


@cache
def default_sessions() -> Sessions:
    return Sessions(settings.DATA_DIR / "kaigent.db")
