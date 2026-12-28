"""假模型、假判分，对话都是编的。"""
import asyncio
import json

import pytest

from agent import chat, loop, settings, tidy
from agent.sessions import Sessions
from benchmarks.browsecomp_plus import run as running
from benchmarks.browsecomp_plus.judge import cost
from benchmarks.longmemeval import judge as judging
from benchmarks.longmemeval import run as bench
from benchmarks.longmemeval.retrieval import by_date, load_history

USED = {"input": 1000, "cached": 0, "output": 100}


def says(role, content, **more):
    return {"role": role, "content": content, **more}


def make(id="q1", kind="knowledge-update"):
    return {
        "question_id": id, "question_type": kind, "question": "Where do I live now?", "answer": "Paris",
        "question_date": "2023/06/01 (Thu) 09:00", "answer_session_ids": ["answer_1", "answer_2"],
        "haystack_session_ids": ["answer_2", "answer_1", "other", "other"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/03/01 (Wed) 23:50", "2023/04/01 (Sat) 10:00", "2023/04/02 (Sun) 10:00"],
        "haystack_sessions": [
            [says("user", "I live in Paris now", has_answer=True), says("assistant", "Nice")],
            [says("user", "I live in Rome", has_answer=True), says("assistant", "Lovely"), says("user", "Bye"), says("assistant", "Bye")],
            [says("assistant", "Welcome back"), says("user", "Hello"), says("assistant", "Hi")],
            [says("user", "Good morning"), says("assistant", "Morning")],
        ],
    }  # fmt: skip


def is_tidy(messages):
    return any("整理长期记忆" in (m["content"] or "") for m in messages if m["role"] == "user")


def remember(messages):
    """整理时记住住址；答题时直接用记忆，没有记忆就搜一次。"""
    last, text = messages[-1], messages[-1]["content"]
    if is_tidy(messages):
        for version, city in enumerate(("I live in Rome", "I live in Paris now")):
            if last["role"] == "user" and city in text.partition("# 新的对话")[2]:
                old = "- I live in Rome" if version else ""
                return "", "memory_write", {"file": "user.md", "version": version, "old": old, "new": f"- {city}", "quote": city}
        return "没有", None, None
    if last["role"] == "user" and "Paris" not in messages[0]["content"] + text:
        return "", "history_search", {"query": "live"}
    return "Paris" if "Paris" in json.dumps(messages) else "I don't know", None, None


@pytest.fixture
def start(monkeypatch, tmp_path):
    """返回一个函数，用假模型跑一遍。respond 输入消息，返回正文、工具名和参数。"""
    for module, names in (
        (loop, ("SYSTEM_PROMPT", "LANGUAGE_RULE", "Compactor", "complete", "datetime", "default_store")),
        (chat, ("datetime", "default_store", "default_sessions", "default_memory")),
        (tidy, ("TIMEOUT_S", "default_sessions", "default_memory")),
        (settings, ("MODEL", "MODEL_BASE_URL", "MODEL_KEY", "MEMORY_TIDY")),
        (running, ("monitor",)),
    ):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))  # 结束后恢复
    monkeypatch.setattr(running, "RETRY_DELAY_S", 0)
    monkeypatch.setattr(bench.formal, "REFRESH_S", 0.01)
    seen, prompt, rule = [], loop.SYSTEM_PROMPT, loop.LANGUAGE_RULE

    async def judge(item, response):
        return {"id": item["question_id"], "judge": "fake", "correct": "Paris" in response, "raw": ""}

    monkeypatch.setattr(judging, "judge", judge)

    def run(respond=remember, modes=("memory", "search", "full"), budget=100.0, name="t"):
        async def complete(messages, schemas, allow_tools=True, on_text=lambda text: None):
            seen.append((list(messages), schemas))
            text, tool, arguments = respond(messages)
            reply = says("assistant", text)
            if tool:
                reply["tool_calls"] = [{"id": "c", "type": "function", "function": {"name": tool, "arguments": json.dumps(arguments)}}]
            return reply, "tool_calls" if tool else "stop", USED, 0.0

        loop.SYSTEM_PROMPT, loop.LANGUAGE_RULE = prompt, rule
        bench.isolate(complete)
        return asyncio.run(bench.execute([make()], list(modes), tmp_path / name, tmp_path / "t" / "memory", budget, 9))

    run.seen, run.root = seen, tmp_path
    return run


def rows(start, mode):
    return running.load_jsonl(start.root / "t" / mode / "answers.jsonl")


def test_history_is_imported_in_order_with_dates_and_without_evidence_labels():
    item, sessions = make(), Sessions(":memory:")
    assert by_date(item) == [1, 2, 3, 0]
    turns = load_history(sessions, item)
    assert load_history(sessions, item) == turns  # 再导入一次不会重复
    assert [turns[id] for id in sorted(turns)] == [
        ("answer_1", True), ("answer_1", False), ("other", False), ("other", False), ("other", False), ("answer_2", True),
    ]  # fmt: skip
    found = sessions.search("live", 10)
    assert {(turn.date, turn.question) for turn in found} == {("2023-03-01", "I live in Rome"), ("2023-05-20", "I live in Paris now")}
    assert len(sessions.recent()) == 4 and not any("answer" in id for id, _ in sessions.recent())
    opening = sessions.around(min(id for id in turns if turns[id][0] == "other"))
    assert [(turn.question, turn.answer) for turn in opening] == [("", "Welcome back"), ("Hello", "Hi")]


def test_all_modes_answer_with_their_own_data(start, capsys):
    assert start() is None
    memory, search, full = (rows(start, mode)[0] for mode in bench.MODES)
    assert memory["tools"] == {} and memory["evidence_remembered"] == 1 and memory["memory_files"] == 1
    assert memory["tidy"]["requests"] == 6 and memory["requests"] == 1  # 四个会话，其中两个多一次写入
    assert search["tools"] == {"history_search": 1} and search["evidence_found"] == 1 and search["memory_files"] == 0
    assert full["requests"] == 1 and full["tidy"]["requests"] == 0
    shown = capsys.readouterr().out
    assert "1/1" in shown and "Paris" not in shown and "live" not in shown


def test_dates_prompts_and_labels_seen_by_the_model(start):
    start()
    tidying = [messages for messages, _ in start.seen if is_tidy(messages) and messages[-1]["role"] == "user"]
    assert [messages[0]["content"].strip()[-11:-1] for messages in tidying] == ["2023-03-01", "2023-04-01", "2023-04-02", "2023-05-20"]
    for messages, schemas in ((messages, schemas) for messages, schemas in start.seen if not is_tidy(messages)):
        if schemas:
            assert "今天是 2023-06-01" in messages[0]["content"] and loop.LANGUAGE_RULE in messages[0]["content"] and "web_search" not in json.dumps([messages[0], schemas])
        else:
            assert len(messages) == 1 and "Current Date: 2023/06/01" in messages[0]["content"]
    assert not any(label in json.dumps(messages) for messages, _ in start.seen for label in ("answer_", "has_answer"))


def test_budget_stops_and_the_next_run_continues(start):
    assert "上限" in start(budget=cost(USED) * 3, modes=["memory"])
    before = len(start.seen)
    assert before == 3 and not rows(start, "memory")
    assert start(modes=["memory"]) is None
    assert len(start.seen) - before <= 5  # 一共 7 次，最多重做一次没整理完的
    assert rows(start, "memory")[0]["evidence_remembered"] == 1
    assert bench.spent_before(start.root / "t") == pytest.approx(cost(USED) * len(start.seen))
    count = len(start.seen)
    assert start(modes=["memory"]) is None and len(start.seen) == count


def test_memory_can_be_reused_and_answers_do_not_change_it(start):
    start(modes=["memory"])
    file = start.root / "t" / "memory" / "q1" / "memory" / "user.md"
    before, count = file.read_text(encoding="utf-8"), len(start.seen)

    def forget(messages):
        if messages[-1]["role"] == "user":
            return "", "memory_delete", {"file": "user.md", "version": 2, "quote": "Where do I live now?"}
        assert "已删除" in messages[-1]["content"]
        return "Paris", None, None

    assert start(forget, modes=["memory"], name="again") is None
    assert len(start.seen) - count == 2
    assert file.read_text(encoding="utf-8") == before


def test_failed_requests_stop_the_question_instead_of_skipping_memories(start):
    def broken(messages):
        raise RuntimeError("断线")

    assert start(broken, modes=["memory"]) is not None
    assert not rows(start, "memory")
    assert start(modes=["memory"]) is None
    assert rows(start, "memory")[0]["evidence_remembered"] == 1


def test_grading_uses_the_prompt_for_the_type():
    assert "off-by-one" in judging.grading_prompt(make(kind="temporal-reasoning"), "x")
    assert "Rubric: Paris" in judging.grading_prompt(make(kind="single-session-preference"), "x")
    assert "unanswerable" in judging.grading_prompt(make("q1_abs"), "x")
    assert judging.parse_verdict("Yes.") and judging.parse_verdict("<think>no</think>yes") and not judging.parse_verdict("Wrong: no")
    with pytest.raises(ValueError):
        judging.parse_verdict("")


def test_only_listed_questions_can_be_chosen():
    items = [make("a"), make("b"), make("c", "multi-session"), make("d")]
    assert [item["question_id"] for item in bench.choose(items, ["b", "a", "c"], "", 1, "")] == ["b", "c"]
    with pytest.raises(SystemExit):
        bench.choose(items, ["a"], "", None, "d")


def test_chinese_in_an_answer_to_an_english_question_is_counted():
    assert bench.wrong_language("Where do I live?", "你住在 Paris")
    assert not bench.wrong_language("Where do I live?", "Paris: you said “我住在巴黎”") and not bench.wrong_language("我住在哪？", "你住在巴黎")
