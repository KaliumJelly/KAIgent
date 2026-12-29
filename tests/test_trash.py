import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from agent.harness import chat, trash
from agent.harness.history import HistoryTools
from agent.harness.memory import Memory
from agent.harness.sessions import Sessions
from agent.harness.store import Store
from agent.harness.toolbox import Toolbox
from agent.runtime.loop import Run
from api import server
from tests.test_loop import FakeToolbox, call, model, says  # noqa: F401  model 是 fixture

SOURCE = ("一", "原话", "2026-12-27")


@pytest.fixture
def path(tmp_path, monkeypatch):
    """三种数据和正式运行时一样，放在同一个数据库里。"""
    path = tmp_path / "全部.db"
    sessions, store, memory = Sessions(path), Store(path), Memory(tmp_path / "记忆", path)
    for module in (chat, trash):
        monkeypatch.setattr(module, "default_sessions", lambda: sessions)
        monkeypatch.setattr(module, "default_store", lambda: store)
        monkeypatch.setattr(module, "default_memory", lambda: memory)
    return path


def answered(session, question="聊缓存", answer="好"):
    sessions = trash.default_sessions()
    turns = sessions.load(session)
    id = sessions.start(session, question, turns[-1] if turns else None)
    sessions.finish(id, Run(answer))
    return id


def deleted_days_ago(path, table, days):
    at = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with sqlite3.connect(path) as db:
        if table == "sessions":
            db.execute("UPDATE sessions SET deleted_at = ? WHERE deleted_at IS NOT NULL", (at,))
        else:
            db.execute("UPDATE memory_versions SET created_at = ?", (at,))


def test_deleted_session_disappears_everywhere_and_can_come_back(path):
    sessions = trash.default_sessions()
    id = answered("一")
    answered("二", "别的")
    history = HistoryTools(sessions, "当前")
    sessions.delete("一")
    assert [session for session, _ in sessions.recent()] == ["二"]
    assert sessions.search("缓存", 10) == [] and sessions.is_deleted("一")
    with pytest.raises(ValueError, match="没有这一轮"):
        history.call("history_read", {"id": f"turn-{id}"})
    assert {turn.session_id for turn in sessions.claim()} == {"二"}  # 删掉的不再整理
    assert [(session, title) for session, title, _ in sessions.deleted()] == [("一", "聊缓存")]
    sessions.restore("一")
    assert len(sessions.recent()) == 2 and [turn.id for turn in sessions.search("缓存", 10)] == [id] and sessions.deleted() == []


def test_deleted_session_cannot_be_continued(path, monkeypatch):
    monkeypatch.setattr(server, "open_toolbox", Toolbox)
    monkeypatch.setattr(server.limiter, "enabled", False)
    monkeypatch.delenv("KAIGENT_API_KEY", raising=False)
    answered("一")
    trash.default_sessions().delete("一")
    with TestClient(server.app) as client:
        reply = client.post("/query", json={"question": "再问", "session_id": "一"})
    assert reply.status_code == 404 and "已经删除" in reply.json()["error"]
    trash.default_sessions().restore("一")
    assert len(trash.default_sessions().load("一")) == 1


def test_days_left_are_rounded_up():
    now = datetime.now(timezone.utc)
    assert [trash.days_left((now - timedelta(days=days)).isoformat()) for days in (0, 0.5, 29.5, 31)] == [30, 30, 1, 0]


def test_only_what_expired_in_the_trash_is_cleaned(path):
    sessions, memory = trash.default_sessions(), trash.default_memory()
    for name in "一二":
        answered(name)
    sessions.delete("一")
    for file in ("user.md", "feedback.md"):
        memory.write(file, 0, "", "- 第一版", SOURCE)
        memory.write(file, 1, "- 第一版", "- 第二版", SOURCE)
    memory.delete("user.md", 2, SOURCE)

    for table in ("sessions", "memory_versions"):
        deleted_days_ago(path, table, 29)
    trash.clean()
    assert len(sessions.deleted()) == len(memory.deleted()) == 1

    for table in ("sessions", "memory_versions"):
        deleted_days_ago(path, table, 31)
    trash.clean()
    assert sessions.deleted() == memory.deleted() == []
    assert [session for session, _ in sessions.recent()] == ["二"] and len(sessions.load("二")) == 1
    # 没有删除的文件，很久以前的旧版本也留着
    assert memory.history("user.md") == [] and [old.content for old in memory.history("feedback.md")] == ["- 第二版", "- 第一版"]


def test_purging_leaves_nothing_of_the_session_and_keeps_the_rest(path, model):  # noqa: F811
    async def lookup():
        return "网页原文芝麻" * 200

    model(lambda messages, allow_tools: says("", call("lookup")) if messages[-1]["content"].startswith("查") else says("答案青松"))
    for session in ("一", "二"):
        for question in ("查一下", "再问"):  # 第二个问题会把前面的工具结果折叠进存档
            asyncio.run(chat.chat(session, question, FakeToolbox(lookup)))
    trash.default_memory().write("user.md", 0, "", "- 喜欢茶", ("一", "原话", "2026-12-27"))
    sessions = trash.default_sessions()
    with pytest.raises(ValueError, match="不在回收站"):
        trash.purge_session("一")
    sessions.delete("一")
    trash.purge_session("一")
    with sqlite3.connect(path) as db:
        count = lambda sql: db.execute(sql).fetchone()[0]  # noqa: E731
        assert count("SELECT count(*) FROM turns WHERE session_id = '一'") == count("SELECT count(*) FROM sessions WHERE id = '一'") == 0
        assert count("SELECT count(*) FROM turn_words") == 2
        assert [owner for (owner,) in db.execute("SELECT session_id FROM tool_results")] == ["二"]
    assert len(sessions.load("二")) == 2 and trash.default_memory().read("user.md") == ("- 喜欢茶", 1)


def test_purging_wipes_the_text_from_the_database_file(path):
    answered("一", "只在这里出现的句子")
    trash.default_sessions().delete("一")
    trash.purge_session("一")
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA wal_checkpoint")
    assert "只在这里出现的句子".encode() not in path.read_bytes()


def test_old_archive_without_owners_still_works(tmp_path):
    path = tmp_path / "旧.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE tool_results (id TEXT PRIMARY KEY, tool TEXT NOT NULL, arguments TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL)")
        db.execute("INSERT INTO tool_results VALUES ('旧', 'lookup', '{}', '旧的原文', '2026-12-01')")
    store = Store(path)
    new = store.owned("一").save("lookup", "{}", "新的原文")
    store.forget("一")
    assert store.load("旧") == "旧的原文" and store.load(new) is None


def test_memory_can_be_edited_deleted_and_restored_by_hand(path):
    memory = trash.default_memory()
    memory.write("user.md", 0, "", "- 喜欢茶", SOURCE)
    assert memory.edit("user.md", 1, "- 喜欢咖啡\r\n- 住在杭州\r\n") == 2
    for version, text, reason in ((1, "- 过时的", "现在是版本 2"), (2, "密码是 abc", "密钥或密码")):
        with pytest.raises(ValueError, match=reason):
            memory.edit("user.md", version, text)
    with pytest.raises(ValueError, match="第一行"):
        memory.edit("project/青松.md", 0, "没有标题")
    memory.edit("user.md", 2, "  ")
    ((file, last, _),) = memory.deleted()
    memory.restore(file, last)
    assert memory.read("user.md") == ("- 喜欢咖啡\n- 住在杭州", 4) and memory.deleted() == []
    assert [(old.version, old.origin, old.quote) for old in memory.history("user.md")] == [
        (4, "撤销或恢复", None), (3, "手动修改", None), (2, "手动修改", None), (1, "对话", "原话"),
    ]  # fmt: skip
    with pytest.raises(ValueError, match="不在回收站"):
        memory.purge("user.md")


def test_a_file_made_again_after_purging_is_noticed(path, model):  # noqa: F811
    memory, seen = trash.default_memory(), model(lambda messages, allow_tools: says("好"))
    memory.write("user.md", 0, "", "- 喜欢茶", ("别的", "原话", "2026-12-27"))
    memory.write("user.md", 1, "", "- 住在杭州", ("别的", "原话", "2026-12-27"))
    asyncio.run(chat.chat("一", "你好", Toolbox()))
    memory.edit("user.md", 2, "")
    memory.purge("user.md")
    memory.edit("user.md", 0, "- 喜欢水")
    asyncio.run(chat.chat("一", "再问", Toolbox()))
    assert "加上 - 喜欢水" in seen[-1][0][-1]["content"]
