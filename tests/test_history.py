import asyncio
import json
import sqlite3

import pytest

from agent.harness import chat
from agent.harness.history import EXCERPT_CHARS, MAX_SEARCHES, SHOWN, HistoryTools
from agent.harness.sessions import Sessions
from agent.harness.tools.page import PAGE_CHARS
from agent.runtime.loop import Run
from tests.test_loop import FakeToolbox, call, model, says  # noqa: F401  model 是 fixture


@pytest.fixture
def path(tmp_path):
    return tmp_path / "kaigent.db"


@pytest.fixture
def sessions(path):
    return Sessions(path)


def add(sessions, session, question, answer, parent="上一轮"):
    if parent == "上一轮":
        parent = next(reversed(sessions.load(session)), None)
    id = sessions.start(session, question, parent)
    sessions.finish(id, Run(answer))
    return id


def found(sessions, query, **options):
    return [turn.id for turn in sessions.search(query, 10, **options)]


@pytest.mark.parametrize(
    "query", ["公式", "注意力机制的公式", "transformer", "Transformers", "transformer 公式", "gpt-4.1", "1706", "“公式”AND (", "青松"]
)
def test_words_in_any_language_are_found(sessions, query):
    add(sessions, "别的", "今天吃什么", "可以吃面条，或者 rice")
    id = add(sessions, "一", "讲讲 Transformer 的注意力机制，我的项目叫青松", "公式是 softmax(QK/√d)V，见 1706.03762。GPT-4.1 也用它。")
    assert found(sessions, query) == [id]


def test_nothing_is_found_without_a_match(sessions):
    add(sessions, "一", "讲讲注意力机制", "好")
    assert found(sessions, "天气预报") == found(sessions, "？！") == found(sessions, "") == []


def test_the_best_match_comes_first(sessions):
    add(sessions, "一", "推荐一本书", "可以看小说")
    best = add(sessions, "二", "推荐一本讲缓存的书", "《缓存原理》")
    assert found(sessions, "讲缓存的书")[0] == best


def test_current_session_and_other_dates_are_left_out(sessions, path):
    old, new = add(sessions, "一", "聊缓存", "好"), add(sessions, "二", "再聊缓存", "好")
    with sqlite3.connect(path) as db:
        db.execute("UPDATE turns SET created_at = '2026-03-05T12:00:00+00:00' WHERE id = ?", (old,))
        db.execute("UPDATE turns SET created_at = '2026-03-08T12:00:00+00:00' WHERE id = ?", (new,))
    assert found(sessions, "缓存", exclude="一") == [new]
    assert found(sessions, "缓存", before="2026-03-06") == [old] and found(sessions, "缓存", after="2026-03-07") == [new]
    assert set(found(sessions, "缓存", after="2026-03-05", before="2026-03-08")) == {old, new}  # 两头都包含当天
    with pytest.raises(ValueError):
        found(sessions, "缓存", after="上周")


def test_unanswered_questions_are_not_searched(sessions):
    sessions.start("一", "聊缓存", None)
    assert found(sessions, "缓存") == []


def test_older_sessions_are_indexed_when_the_program_starts(sessions, path):
    id = add(sessions, "一", "聊缓存", "好")
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE turn_words")
    assert found(Sessions(path), "缓存") == found(Sessions(path), "缓存") == [id]


def test_results_are_short_and_show_the_matching_part(sessions):
    for number in range(SHOWN + 5):
        add(sessions, f"会话{number}", "长问题" * 500 + "暗号是芝麻", "长回答" * 5000)
    result = HistoryTools(sessions, "当前").call("history_search", {"query": "暗号"})
    assert result.count("[turn-") == SHOWN and result.count("暗号是芝麻") == SHOWN
    assert len(result) < SHOWN * (2 * EXCERPT_CHARS + 100) and "不是现在的要求" in result
    assert HistoryTools(sessions, "当前").call("history_search", {"query": "天气"}) == "没有搜到。"


def test_searches_are_limited_for_each_question(sessions):
    add(sessions, "一", "聊缓存", "好")
    own = HistoryTools(sessions, "当前")
    results = [own.call("history_search", {"query": "缓存"}) for _ in range(MAX_SEARCHES + 1)]
    assert all("[turn-" in result for result in results[:-1]) and "不能再搜" in results[-1]
    assert "[turn-" in HistoryTools(sessions, "当前").call("history_search", {"query": "缓存"})


def test_reading_starts_at_the_turn_and_can_go_back(sessions):
    first = add(sessions, "一", "第一问", "甲" * PAGE_CHARS)
    second = add(sessions, "一", "第二问", "乙")
    own = HistoryTools(sessions, "当前")
    result = own.call("history_read", {"id": f"turn-{second}"})
    assert result.startswith(f"[turn-{second}]") and "第二问" in result and "第一问" not in result
    assert own.call("history_read", {"id": f"turn-{second}", "start": 0}).startswith(f"[turn-{first}]")
    with pytest.raises(ValueError, match="没有这一轮"):
        own.call("history_read", {"id": "turn-99"})


def test_both_branches_can_be_searched_and_read(sessions):
    add(sessions, "一", "开头", "好")
    (start,) = sessions.load("一")
    left, right = add(sessions, "一", "聊缓存", "左", start), add(sessions, "一", "聊压缩", "右", start)
    own = HistoryTools(sessions, "当前")
    for id, answer, other in ((left, "左", "右"), (right, "右", "左")):
        result = own.call("history_read", {"id": f"turn-{id}", "start": 0})
        assert "开头" in result and answer in result and other not in result
    assert found(sessions, "缓存") == [left]


def test_agent_finds_an_old_answer_and_its_own_archive(model):  # noqa: F811
    """history_read 既能读以前的会话，也能读当前会话里折叠的原文。"""

    async def lookup():
        return "网页正文" * 500 + "密令是芝麻"

    def respond(messages, allow_tools):
        last = messages[-1]["content"]
        if last == "查一下":
            return says("", call("lookup"))
        if last == "以前的暗号是什么":
            return says("", call("history_search", json.dumps({"query": "暗号"})))
        if last.startswith("以下是以前"):
            return says("", call("history_read", json.dumps({"id": last.split("[")[1].split("]")[0]})))
        return says("暗号是青松" if "暗号是青松" in last else "好")

    model(respond)
    ask = lambda session, question: asyncio.run(chat.chat(session, question, FakeToolbox(lookup)))  # noqa: E731
    ask("一", "记一下，暗号是青松")
    ask("一", "查一下")
    run = ask("二", "以前的暗号是什么")
    assert run.answer == "暗号是青松" and all(step["tool_calls"][0]["ok"] for step in run.steps[:2])
    # 工具取回的网页内容不会被搜到
    assert chat.default_sessions().search("密令", 10) == []
