"""用假模型和假检索测试，题目都是编的。"""
import asyncio
import json
import socket
from types import SimpleNamespace

import pytest
import uvicorn
from mcp.server import MCPServer

from agent.harness import prompts, runner
from agent.harness.compaction import NOTE_HEAD
from agent.harness.knowledge import KnowledgeBase
from agent.harness.store import Store
from agent.harness.tools.page import PAGE_CHARS, read_part
from agent.llm import client as llm
from benchmarks.browsecomp_plus import judge as judging
from benchmarks.browsecomp_plus import run as running
from benchmarks.browsecomp_plus.retrieval import OFFICIAL_REPO, LargeMessages, SearchToolbox, TrialStopped

LONG = "开头" + "x" * 45_000 + "结尾"
ITEM = {"query_id": "t1", "query": "a {made up} question", "answer": "42", "evidence_docids": ["1", "9"], "gold_docids": ["1"]}
needs_repo = pytest.mark.skipif(not OFFICIAL_REPO.is_dir(), reason="没有下载官方仓库")


class FakeServer:
    """代替官方服务：search 总是返回两篇，get_document 只认识 1 号。"""

    async def describe(self):
        def tool(name, field):
            schema = {"type": "object", "properties": {field: {"type": "string"}}, "required": [field]}
            return SimpleNamespace(name=name, description=f"{name}.", input_schema=schema)

        return [tool("search", "query"), tool("get_document", "docid")], ""

    async def call(self, name, arguments):
        if name == "search":
            return json.dumps([{"docid": "1", "score": 2.0, "snippet": "a" * 500}, {"docid": "2", "score": 1.0, "snippet": "b"}])
        return json.dumps({"docid": "1", "text": LONG}) if arguments["docid"] == "1" else ""


def call(name, id="c", **arguments):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


@pytest.fixture
def model(monkeypatch):
    """按顺序返回准备好的回复；异常会直接抛出。"""
    monkeypatch.setattr(running, "query_template", lambda: "Q: {Question}")
    monkeypatch.setattr(running, "RETRY_DELAY_S", 0)
    monkeypatch.setattr(prompts, "SYSTEM_PROMPT", "")
    monkeypatch.setattr(runner, "Compactor", running.RecordedCompactor)

    def install(*replies, cached=90, size=100):
        queue, seen = list(replies), []

        async def complete(messages, schemas, allow_tools=True, on_event=lambda event: None, thinking=None):
            seen.append((list(messages), schemas))
            reply = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(reply, Exception):
                raise reply
            calls = reply if isinstance(reply, list) else []
            message = {"role": "assistant", "content": "" if calls else reply}
            if calls:
                message["tool_calls"] = calls
            return message, "tool_calls" if calls else "stop", {"input": size, "cached": cached, "output": 10}, 0.0

        monkeypatch.setattr(llm, "complete", running.recorded(complete))
        return seen

    return install


def solve(strategy="none", **options):
    record, _, error = asyncio.run(running.answer(ITEM, FakeServer(), strategy, Store(":memory:"), **options))
    return record, error


def solve_session(items, strategy="none", **options):
    return asyncio.run(running.answer_session(items, FakeServer(), strategy, Store(":memory:"), **options))


def assert_calls_have_results(messages):
    """每个工具调用后面都紧跟着自己的结果。"""
    for index, message in enumerate(messages):
        ids = [c["id"] for c in message.get("tool_calls") or []]
        assert [m.get("tool_call_id") for m in messages[index + 1 : index + 1 + len(ids)]] == ids


def test_only_the_two_official_tools_are_offered():
    schemas = {s["function"]["name"]: s["function"] for s in asyncio.run(SearchToolbox(FakeServer()).schemas())}
    assert set(schemas) == {"search", "get_document"}
    assert set(schemas["search"]["parameters"]["properties"]) == {"query"}
    assert set(schemas["get_document"]["parameters"]["properties"]) == {"docid", "start"}
    assert schemas["get_document"]["parameters"]["required"] == ["docid"] and "next page" in schemas["get_document"]["description"]


def test_long_documents_are_read_page_by_page():
    async def scenario():
        box = SearchToolbox(FakeServer())
        return box, [await box.call("get_document", {"docid": "1", "start": start}) for start in (0, 20_000, 40_000)]

    box, pages = asyncio.run(scenario())
    assert pages[0].startswith("开头") and "start=20000" in pages[0]
    assert "start=40000" in pages[1]
    assert "结尾" in pages[2] and "往后读" not in pages[2]
    assert box.opened == ["1"]


def test_documents_over_one_megabyte_can_be_opened_over_http():
    texts = {"big": "长文档 text " * 200_000, "small": "短文档"}
    server = MCPServer("fake")

    @server.tool()
    def get_document(docid: str) -> dict[str, str]:
        return {"docid": docid, "text": texts[docid]}

    async def scenario():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        web = uvicorn.Server(uvicorn.Config(server.streamable_http_app(), host="127.0.0.1", port=port, log_level="error"))
        running_server = asyncio.create_task(web.serve())
        while not web.started:
            await asyncio.sleep(0.02)
        base = KnowledgeBase(LargeMessages(f"http://127.0.0.1:{port}/mcp"))
        try:
            box = SearchToolbox(base)
            return [await box.call("get_document", {"docid": id, "start": start}) for id, start in [("big", 0), ("big", PAGE_CHARS), ("small", 0)]]
        finally:
            await base.close()
            web.should_exit = True
            await running_server

    pages = asyncio.run(scenario())
    assert pages == [read_part(texts["big"], 0, "正文"), read_part(texts["big"], PAGE_CHARS, "正文"), read_part(texts["small"], 0, "正文")]


def test_record_has_usage_documents_and_evidence(model):
    seen = model([call("search", query="k")], [call("get_document", docid="1"), call("get_document", "d", docid="7")], "Exact Answer: 42")
    record, error = solve()
    assert error is None and record["answer"] == "Exact Answer: 42"
    assert (record["requests"], record["tool_calls"], record["failed_calls"]) == (3, 3, 1)
    assert (record["input"], record["cached"], record["output"], record["peak_context"]) == (300, 270, 30, 110)
    assert (record["found_docids"], record["opened_docids"]) == (["1", "2"], ["1"])
    assert (record["evidence_found"], record["gold_opened"]) == (0.5, 1.0)
    assert seen[0][0][-1]["content"] == "Q: a {made up} question"
    assert [s["function"]["name"] for s in seen[0][1]] == ["search", "get_document"]


def test_strategy_switches_on_history_read_and_folding(model, monkeypatch):
    monkeypatch.setattr(running, "POLICY", {**running.POLICY, "window": 40_000})
    seen = model([call("get_document", docid="1")], *([[call("search", query=f"k{n}")] for n in range(4)]), "done", size=20_500)
    record, error = solve("lazy")
    assert error is None and record["compactions"]
    assert "history_read" in [s["function"]["name"] for s in seen[0][1]]
    assert any(m["role"] == "tool" and m["content"].startswith(NOTE_HEAD) for m in seen[-1][0])


def test_request_is_retried_and_the_error_is_kept(model):
    model(RuntimeError("断开"), "done")
    record, error = solve()
    assert error is None and record["requests"] == 1 and len(record["errors"]) == 1


@pytest.mark.parametrize(
    ("replies", "options", "requests"),
    [
        ([RuntimeError("断开")], {}, 0),
        ([[call("search", query=f"k{n}")] for n in range(20)], {"cached": 0}, 7),
        ([[call("search", query="same")]], {}, 6),
        ([[call("search", query="k")]], {"size": 950_000, "cached": 940_000}, 1),
    ],
    ids=["errors", "low cache", "repeated search", "too long"],
)
def test_trial_stops_and_keeps_what_was_spent(model, replies, options, requests):
    model(*replies, **options)
    record, error = solve()
    assert isinstance(error, TrialStopped)
    assert (record["requests"], record["answer"], record["stop_reason"]) == (requests, None, "error")


def test_question_ends_at_the_request_limit_without_counting_summaries(model):
    seen = model(*([call("search", query=f"k{n}")] for n in range(9)))
    record, error = solve(max_requests=3)
    assert error is None and len(seen) == 3
    assert (record["requests"], record["answer"], record["stop_reason"]) == (3, None, "max_requests")
    assert record["input"] == 300 and "没答完" in judging.summary([record], {})

    recorder = running.Recorder("t1", SearchToolbox(FakeServer()), max_requests=2)
    usage = {"input": 100, "cached": 90, "output": 10}
    for summary in (True, False, True):
        recorder.add(usage, 0.0, summary, [])
        assert not recorder.used_up
    recorder.add(usage, 0.0, False, [])
    assert recorder.used_up


def test_low_cache_right_after_a_compaction_does_not_stop_the_run():
    recorder = running.Recorder("t1", SearchToolbox(FakeServer()))
    usage = {"input": 100, "cached": 10, "output": 10}
    for _ in range(12):
        recorder.add_compaction({"level": 1})
        recorder.add(usage, 0.0, False, [])
    assert [c["before_request"] for c in recorder.compactions[:2]] == [1, 2]
    with pytest.raises(TrialStopped):
        for _ in range(running.AFTER_COMPACTION - 1 + running.MAX_LOW_CACHED):
            recorder.add(usage, 0.0, False, [])


def items(*ids):
    return [{**ITEM, "query_id": id, "query": f"question {id}"} for id in ids]


def test_history_is_carried_into_the_next_question(model):
    seen = model([call("get_document", docid="1")], "first", [call("get_document", "d", docid="1")], "second")
    records, error = solve_session(items("a", "b"))
    assert error is None and [r["answer"] for r in records] == ["first", "second"]
    last = seen[-1][0]
    assert [m["content"] for m in last if m["role"] == "user"] == ["Q: question a", "Q: question b"]
    assert "first" in [m["content"] for m in last]
    assert [(r["session"], r["turn"], r["requests"], r["opened_docids"], r["reopened_docids"]) for r in records] == [
        ("a-b", 1, 2, ["1"], []),
        ("a-b", 2, 2, ["1"], ["1"]),
    ]
    assert (records[1]["context_start"], records[1]["context_end"]) == (100, 110)


def test_length_scale_is_carried_even_when_a_question_is_not_finished(model, monkeypatch):
    scales, run_agent = [], runner.run_agent

    async def spy(*args, token_scale, **options):
        scales.append(token_scale)
        return await run_agent(*args, token_scale=token_scale, **options)

    monkeypatch.setattr(runner, "run_agent", spy)
    model([call("search", query="k1")], [call("search", query="k2")], "second", size=400)
    solve_session(items("a", "b"), max_requests=2)
    assert scales[0] == 1.0 and scales[1] != 1.0


def test_session_goes_on_after_a_question_hits_the_request_limit(model):
    searches = [[call("search", f"x{n}", query=f"k{n}"), call("search", f"y{n}", query=f"j{n}")] for n in range(2)]
    seen = model(*searches, "second")
    records, error = solve_session(items("a", "b"), max_requests=2)
    assert error is None
    assert [(r["stop_reason"], r["answer"], r["requests"]) for r in records] == [("max_requests", None, 2), ("answer", "second", 1)]
    last = seen[-1][0]
    assert_calls_have_results(last)
    assert [m["role"] for m in last[-4:]] == ["tool", "tool", "assistant", "user"]
    assert last[-2]["content"] == running.UNANSWERED


def test_folding_in_a_session_is_recorded_on_the_right_question(model, monkeypatch):
    monkeypatch.setattr(running, "POLICY", {**running.POLICY, "window": 1_000_000})
    seen = model([call("get_document", docid="1")], "first", "second")
    records, error = solve_session(items("a", "b"), "aggressive")
    assert error is None and records[0]["compactions"] == []
    assert [(c["level"], c["folded"]) for c in records[1]["compactions"]] == [(1, 1)]
    assert any(m["role"] == "tool" and m["content"].startswith(NOTE_HEAD) for m in seen[-1][0])


def test_multi_turn_uses_the_loop_context_limit_and_names_the_question(model, monkeypatch):
    monkeypatch.setattr(running, "POLICY", {**running.POLICY, "window": 1_000})
    model("first", [call("get_document", docid="1")], "second", size=500)
    records, error = solve_session(items("a", "b"), max_context=None)
    assert error is None and [r["stop_reason"] for r in records] == ["answer", "context_limit"]


def test_window_is_smaller_only_without_compaction(model, monkeypatch):
    policies, run_agent = [], runner.run_agent

    async def spy(*args, compaction, **options):
        policies.append(compaction)
        return await run_agent(*args, compaction=compaction, **options)

    monkeypatch.setattr(runner, "run_agent", spy)
    model("done")
    for strategy in ("none", "aggressive"):
        assert solve(strategy)[1] is None
    assert [policy.window for policy in policies] == [950_000, 1_000_000]


def test_session_stops_at_an_error(model):
    model("first", RuntimeError("断开"))
    records, error = solve_session(items("a", "b", "c"))
    assert isinstance(error, TrialStopped) and [r["stop_reason"] for r in records] == ["answer", "error"]


def test_sessions_follow_the_sample_order_and_end_with_the_chosen_followups():
    sample = items("a", "b", "c", "d", "e")
    followups = [{"query_id": f"f{n}", "session": "a-b", "about": about, "use": n < 2} for n, about in enumerate("baa")]
    ids = lambda sessions: [[item["query_id"] for item in session] for session in sessions]  # noqa: E731
    assert ids(running.make_sessions(sample, ["d", "b", "a"], None, followups)) == [["d"], ["b"], ["a"]]
    sessions = running.make_sessions(sample, ["d", "b", "a"], 2, followups)
    assert ids(sessions) == [["a", "b", "f1", "f0"], ["d"]] and running.session_id(sessions[0]) == "a-b"
    with pytest.raises(ValueError):
        running.make_sessions(sample, ["zzz"], None, [])


def test_followups_are_reported_apart_from_the_main_score(model):
    model("first", "second", "third")
    followup = {**items("f")[0], "followup": True}
    records, _ = solve_session([*items("a", "b"), followup])
    text = judging.report(records, {"a": True, "b": False, "f": True})
    main, extra, sessions = text.split("\n\n")
    assert "合计 2 题" in main and "f |" not in main
    assert "回头问的题" in extra and "合计 1 题" in extra
    assert "a-b | 3 | f | 100→110 | 无 | 0 | 0 | answer" in sessions


def test_finished_questions_are_saved_and_nothing_starts_after_a_stop(tmp_path):
    async def work(session):
        records = [{"id": item["query_id"], "stop_reason": "answer", "requests": 1, "elapsed_s": 0.0} for item in session]
        return records, TrialStopped("停") if session[0]["query_id"] == "b" else None

    output = tmp_path / "answers.jsonl"
    stopped = asyncio.run(running.run_all([[{"query_id": id}] for id in "abc"], work, output, 1))
    assert "停" in stopped
    assert [r["id"] for r in running.load_jsonl(output)] == ["a"]
    assert [r["id"] for r in running.load_jsonl(tmp_path / "failed.jsonl")] == ["b"]


@pytest.mark.parametrize(
    ("text", "correct"),
    [("reasoning: x\n\ncorrect: yes\n\nconfidence: 90", True), ("**correct:** no", False), ("**correct**: Yes", True)],
)
def test_verdict(text, correct):
    assert judging.parse_verdict(text) is correct


def test_verdict_must_be_present():
    with pytest.raises(ValueError):
        judging.parse_verdict("I think it is correct")


def test_cost_uses_three_prices():
    assert judging.cost({"input": 2_000_000, "cached": 1_000_000, "output": 1_000_000}) == pytest.approx(5.02)


@needs_repo
def test_official_prompts_can_be_loaded():
    running.query_template.cache_clear()
    assert "get_document" in running.query_template() and "{Question}" in running.query_template()
    assert all(field in judging.grader_template() for field in ("{question}", "{response}", "{correct_answer}"))
