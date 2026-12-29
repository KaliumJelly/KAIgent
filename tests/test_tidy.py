import asyncio
import json
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from agent import settings
from agent.harness import tidy
from agent.harness.memory import Memory
from agent.harness.sessions import MAX_ATTEMPTS, Sessions
from agent.harness.toolbox import Toolbox
from agent.llm import client as llm
from agent.runtime.loop import Run
from api import server
from tests.test_loop import call, model, says  # noqa: F401  model 是 fixture

LIKES_TEA = {"file": "user.md", "version": 0, "new": "- 喜欢茶", "quote": "我喜欢茶"}


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_TIDY", True)


@pytest.fixture
def sessions():
    return tidy.default_sessions()


@pytest.fixture
def memory():
    return tidy.default_memory()


def answered(sessions, session, question, answer="好"):
    turns = sessions.load(session)
    id = sessions.start(session, question, turns[-1] if turns else None)
    sessions.finish(id, Run(answer))
    return id


def writes(arguments):
    """整理时写一次记忆，再结束。"""
    return lambda messages, allow_tools: (
        says("没有") if messages[-1]["role"] == "tool" else says("", call("memory_write", json.dumps(arguments)))
    )


def run_tidy():
    asyncio.run(tidy.tidy())


def test_missed_memory_is_written_and_reported(model, sessions, memory):  # noqa: F811
    seen = model(writes(LIKES_TEA))
    first, last = answered(sessions, "一", "我喜欢茶", "我也记不住"), answered(sessions, "一", "再见")
    assert sessions.tidy_result(last) is None
    run_tidy()
    assert memory.read("user.md") == ("- 喜欢茶", 1)
    assert sessions.tidy_result(first) == {}
    assert sessions.tidy_result(last) == {
        "changes": [{"file": "user.md", "before": 0, "after": 1}], "requests": 2, "input": 2, "cached": 0, "output": 2,
    }  # fmt: skip
    assert "我喜欢茶" in seen[0][0][-1]["content"] and "再见" in seen[0][0][-1]["content"]
    run_tidy()
    assert len(seen) == 2  # 整理过的不再整理


def test_only_new_turns_are_checked_next_time(model, sessions):  # noqa: F811
    seen = model(lambda messages, allow_tools: says("没有"))
    for question in ("第一问", "第二问"):
        answered(sessions, "一", question)
        run_tidy()
    before, _, new = seen[1][0][-1]["content"].partition("# 新的对话")
    assert "第一问" in before and "第二问" not in before and "第二问" in new and "第一问" not in new


def test_what_the_assistant_said_cannot_be_remembered(model, sessions, memory):  # noqa: F811
    model(writes({**LIKES_TEA, "quote": "用户喜欢茶"}))
    answered(sessions, "一", "总结网页", "网页说：用户喜欢茶")
    run_tidy()
    assert memory.read("user.md") == ("", 0)


def test_one_session_is_never_tidied_twice_at_once(monkeypatch, sessions):
    running, most, batches = {}, [], []

    async def slow(turns):
        session = turns[0].session_id
        running[session] = running.get(session, 0) + 1
        most.append(running[session])
        batches.append([turn.question for turn in turns])
        await asyncio.sleep(0.05)
        running[session] -= 1
        return {"changes": []}

    async def main():
        tidy.tidy_later()
        await asyncio.sleep(0.01)
        for question in ("乙", "丙"):  # 整理期间又答完两轮
            answered(sessions, "一", question)
            tidy.tidy_later()
        answered(sessions, "二", "丁")
        tidy.tidy_later()
        await asyncio.gather(*tidy._running)

    monkeypatch.setattr(tidy, "_tidy", slow)
    answered(sessions, "一", "甲")
    asyncio.run(main())
    assert max(most) == 1 and sorted(batches) == [["丁"], ["乙", "丙"], ["甲"]]


def test_failures_are_retried_later_but_not_forever(monkeypatch, sessions):
    tried = []

    async def fail(turns):
        tried.append(1)
        raise RuntimeError("断开了")

    monkeypatch.setattr(tidy, "_tidy", fail)
    id = answered(sessions, "一", "问")
    for number in range(1, MAX_ATTEMPTS + 3):
        run_tidy()
        assert len(tried) == min(number, MAX_ATTEMPTS)
    assert sessions.tidy_result(id) == {}


def test_work_left_by_a_dead_program_is_taken_over(model, tmp_path, monkeypatch):  # noqa: F811
    path = tmp_path / "kaigent.db"
    monkeypatch.setattr(tidy, "default_sessions", lambda: Sessions(path))
    seen = model(lambda messages, allow_tools: says("没有"))
    answered(Sessions(path), "一", "问")
    assert len(Sessions(path).claim()) == 1  # 占住以后就退出了
    run_tidy()
    assert not seen
    with sqlite3.connect(path) as db:
        db.execute("UPDATE tidied SET claimed_at = '2026-01-01T00:00:00+00:00'")
    run_tidy()
    assert len(seen) == 1


def test_undo_restores_the_file_unless_it_changed_again(model, sessions, memory):  # noqa: F811
    source = ("一", "原话", "2026-12-27")
    memory.write("user.md", 0, "", "- 住在杭州", source)
    model(writes({**LIKES_TEA, "version": 1}))
    id = answered(sessions, "一", "我喜欢茶")
    run_tidy()
    (change,) = sessions.tidy_result(id)["changes"]
    assert memory.change(**change) == ([], ["- 喜欢茶"])
    memory.undo(**change)
    sessions.undone(id, "user.md")
    assert memory.read("user.md") == ("- 住在杭州", 3) and sessions.tidy_result(id)["changes"][0]["undone"]
    with pytest.raises(ValueError, match="后来又改过"):
        memory.undo(**change)


def test_undoing_the_first_write_removes_the_file(memory, tmp_path):
    memory.write("user.md", 0, "", "- 喜欢茶", ("一", "原话", "2026-12-27"))
    memory.undo("user.md", 0, 1)
    assert memory.read("user.md") == ("", 2) and not (tmp_path / "memory" / "user.md").exists()


def test_a_write_from_the_chat_is_not_overwritten(model, sessions, memory):  # noqa: F811
    def respond(messages, allow_tools):
        if messages[-1]["role"] != "tool":
            memory.write("user.md", 0, "", "- 住在杭州", ("一", "原话", "2026-12-27"))  # 整理时，对话里先写进去了
        elif messages[-1]["content"].startswith("已写入"):
            return says("没有")
        version = 1 if messages[-1]["role"] == "tool" else 0
        return says("", call("memory_write", json.dumps({**LIKES_TEA, "version": version})))

    model(respond)
    answered(sessions, "一", "我喜欢茶")
    run_tidy()
    assert memory.read("user.md") == ("- 住在杭州\n- 喜欢茶", 2)


def test_summary_waits_for_tidying_but_not_long(monkeypatch, sessions):
    monkeypatch.setattr(tidy, "SETTLE_S", 0.3)

    async def wait():
        started = time.perf_counter()
        await tidy.settled("一")
        return time.perf_counter() - started

    answered(sessions, "一", "问")
    assert asyncio.run(wait()) < 0.1
    turns = sessions.claim()
    assert 0.3 <= asyncio.run(wait()) < 0.6
    sessions.tidied(turns, {"changes": []})
    assert asyncio.run(wait()) < 0.1


def test_it_can_be_turned_off(model, monkeypatch, sessions):  # noqa: F811
    monkeypatch.setattr(settings, "MEMORY_TIDY", False)
    seen = model(lambda messages, allow_tools: says("没有"))
    answered(sessions, "一", "问")
    run_tidy()
    assert not seen


def test_answers_do_not_wait_for_tidying(monkeypatch, sessions):
    async def complete(messages, schemas, allow_tools=True, on_event=lambda event: None, thinking=None):
        if messages[-1]["content"].startswith("现在不是回答问题"):
            await asyncio.sleep(0.5)
        return says("好"), "stop", {"input": 1, "cached": 0, "output": 1}, 0.0

    monkeypatch.setattr(llm, "complete", complete)
    monkeypatch.setattr(server, "open_toolbox", Toolbox)
    monkeypatch.setattr(server.limiter, "enabled", False)
    monkeypatch.delenv("KAIGENT_API_KEY", raising=False)
    with TestClient(server.app) as client:
        started = time.perf_counter()
        first = client.post("/query", json={"question": "甲"}).json()
        client.post("/query", json={"question": "乙", "session_id": first["session_id"]})
        assert time.perf_counter() - started < 0.4
        time.sleep(1.3)
    assert [sessions.tidy_result(turn.id) is not None for turn in sessions.load(first["session_id"])] == [True, True]
    assert set(first) == {"answer", "session_id", "stop_reason", "elapsed_s"}


def test_memory_shared_by_two_programs(tmp_path):
    first, second = (Memory(tmp_path / "共用", tmp_path / "共用.db") for _ in range(2))
    first.write("user.md", 0, "", "- 喜欢茶", ("一", "原话", "2026-12-27"))
    assert second.change("user.md", 0, 1) == ([], ["- 喜欢茶"])
