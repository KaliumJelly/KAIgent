import asyncio
import json
import sqlite3
from datetime import datetime

import pytest

from agent.harness import runner
from agent.harness.compaction import ARCHIVE_ID, NOTE_HEAD, SUMMARY_HEAD, Compaction
from agent.harness.sessions import TITLE_CHARS, Sessions, last_run
from agent.harness.store import Store
from agent.runtime.loop import Run
from tests.test_loop import FakeToolbox, call, model, says  # noqa: F401  model 是 fixture


@pytest.fixture
def path(tmp_path):
    return tmp_path / "kaigent.db"


def ask(path, question, lookup=None, session="会话", **policy):
    """每次都重新打开数据库，相当于每个问题之间都重启了一次。返回这次运行。"""
    sessions = Sessions(path)
    turns = sessions.load(session)
    previous = last_run(turns)
    turn = sessions.start(session, question, turns[-1] if turns else None)
    policy = Compaction(**{"window": 100_000, **policy})
    run = asyncio.run(
        runner.run_agent(
            question, FakeToolbox(lookup), previous.messages, compaction=policy, store=Store(path), token_scale=previous.token_scale
        )
    )
    sessions.finish(turn, run)
    return run


async def document():
    return "开头" + "无关" * 1000 + "暗号是芝麻"


def looks_up_first(messages, allow_tools):
    return says("", call("lookup")) if messages[-1]["content"].startswith("查") else says("答完")


def test_context_is_the_same_after_a_restart(path, model):  # noqa: F811
    seen = model(looks_up_first)
    for question in ("查甲", "乙", "查丙", "丁"):
        run = ask(path, question, document)
        saved = Sessions(path).load("会话")[-1]
        assert (saved.question, saved.run.answer, saved.run.steps) == (question, "答完", run.steps)
        assert (saved.run.messages, saved.run.token_scale) == (run.messages, run.token_scale)
        history = saved.run.messages
    # 默认策略会折叠前面问题的结果：上下文里是说明，原始记录里仍是原文
    results = [m["content"] for m in history if m["role"] == "tool"]
    assert len(results) == 2 and all(result.startswith(NOTE_HEAD) for result in results)
    assert Sessions(path).load("会话")[0].run.steps[0]["tool_calls"][0]["result"].endswith("芝麻")
    assert seen[-1][0][1:] == history[:-1]


def test_folded_original_can_be_read_after_a_restart(path, model):  # noqa: F811
    def respond(messages, allow_tools):
        if messages[-1]["content"] == "暗号是什么":
            note = next(m["content"] for m in messages if m["role"] == "tool")
            return says("", call("history_read", json.dumps({"id": ARCHIVE_ID.findall(note)[-1]})))
        return says("芝麻" if "芝麻" in messages[-1]["content"] else "没找到") if messages[-1]["role"] == "tool" else says("", call("lookup"))

    model(respond)
    ask(path, "查一下", document)
    assert ask(path, "暗号是什么").answer == "芝麻"


def test_summary_is_kept_after_a_restart(path, model):  # noqa: F811
    model(lambda messages, allow_tools: says("摘要正文" if messages[-1]["content"].startswith("请把上面的对话") else "字" * 850))
    for number in range(8):
        ask(path, f"第{number}问" + "字" * 850, window=10_000)
    turns = Sessions(path).load("会话")
    assert len(turns) == 8 and turns[0].run.messages[0]["content"].startswith("第0问")
    messages = last_run(turns).messages
    assert messages[0]["content"].startswith(SUMMARY_HEAD) and "摘要正文" in messages[0]["content"]
    assert len(messages) < 16


def test_only_changed_messages_are_stored(path, model):  # noqa: F811
    model(looks_up_first)
    for number in range(6):
        ask(path, f"查{number}", document)
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT keep, json_array_length(context) FROM turns").fetchall()
    # 每题 4 条消息；上一题的工具结果这时才折叠，所以从那一条开始重存
    assert rows == [(0, 4)] + [(4 * number - 2, 6) for number in range(1, 6)]


def test_question_is_kept_when_the_program_dies(path, model):  # noqa: F811
    seen = model(lambda messages, allow_tools: says("答完"))
    ask(path, "第一问")
    sessions = Sessions(path)
    sessions.start("会话", "没答完的", sessions.load("会话")[-1])
    run = ask(path, "第三问")
    turns = Sessions(path).load("会话")
    assert [(turn.question, turn.run is None) for turn in turns] == [("第一问", False), ("没答完的", True), ("第三问", False)]
    assert "没答完的" not in str(seen[-1][0]) and turns[-1].run.messages == run.messages


def test_answering_the_same_session_twice_makes_two_branches():
    sessions = Sessions(":memory:")
    messages = {name: {"role": "user", "content": name} for name in "甲乙丙"}
    sessions.finish(sessions.start("会话", "甲", None), Run("答甲", messages=[messages["甲"]]))
    (first,) = sessions.load("会话")
    left, right = (sessions.start("会话", name, first) for name in "乙丙")
    sessions.finish(right, Run("答丙", messages=[messages["甲"], messages["丙"]], token_scale=0.8))
    sessions.finish(left, Run("答乙", messages=[messages["甲"], messages["乙"]]))
    turns = sessions.load("会话")
    assert [turn.question for turn in turns] == ["甲", "丙"]
    assert last_run(turns).messages == [messages["甲"], messages["丙"]] and last_run(turns).token_scale == 0.8


def test_sessions_are_separate_and_listed_by_last_use():
    sessions = Sessions(":memory:")
    sessions.start("一", "长" * 100, None)
    sessions.start("二", "两行\n标题", None)
    assert sessions.recent() == [("二", "两行 标题"), ("一", "长" * TITLE_CHARS + "…")]
    sessions.start("一", "再问", sessions.load("一")[-1])
    assert [id for id, _ in sessions.recent()] == ["一", "二"]
    assert [turn.question for turn in sessions.load("二")] == ["两行\n标题"] and sessions.load("没有") == []


def test_existing_database_keeps_its_originals(path):
    id = Store(path).save("lookup", "{}", "旧的原文")
    sessions = Sessions(path)
    sessions.start("会话", "问题", None)
    assert Store(path).load(id) == "旧的原文" and len(Sessions(path).load("会话")) == 1


def test_imported_conversations_keep_their_own_time():
    sessions = Sessions(":memory:")
    sessions.finish(sessions.start("旧", "以前的问题", None, datetime(2023, 5, 20, 2, 21)), Run("好"))
    assert [turn.date for turn in sessions.load("旧")] == ["2023-05-20"]
    assert sessions.search("以前", 5, before="2023-05-20") and not sessions.search("以前", 5, after="2023-05-21")
