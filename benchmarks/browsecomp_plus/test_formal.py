"""一键运行的测试：假模型、假检索、假判分，题目都是编的。"""
import asyncio
import json
import signal
from collections import Counter

import httpx
import pytest
from openai import RateLimitError

from agent import loop
from benchmarks.browsecomp_plus import formal
from benchmarks.browsecomp_plus import judge as judging
from benchmarks.browsecomp_plus import run as running
from benchmarks.browsecomp_plus.test_browsecomp import FakeServer, call

SESSIONS = [
    [
        {"query_id": f"{s}{n}", "query": f"question {s}{n}", "answer": "42", "evidence_docids": ["1"], "gold_docids": ["1"], "followup": n == 2}
        for n in range(3)
    ]
    for s in "ab"
]
COST = judging.cost({"input": 100_000, "cached": 90_000, "output": 100})  # 每次请求


class Server(FakeServer):
    async def close(self):
        pass


@pytest.fixture
def start(monkeypatch, tmp_path):
    """返回一个函数，用假模型运行一次。每题先搜索一次再回答；on_request 可以在某次请求时捣乱。"""
    monkeypatch.setattr(running, "query_template", lambda: "Q: {Question}")
    monkeypatch.setattr(running, "RETRY_DELAY_S", 0)
    monkeypatch.setattr(running, "monitor", running.Monitor())
    monkeypatch.setattr(formal, "RATE_DELAY_S", 0)
    monkeypatch.setattr(formal, "REFRESH_S", 0.01)
    monkeypatch.setattr(loop, "SYSTEM_PROMPT", "")
    monkeypatch.setattr(loop, "Compactor", running.RecordedCompactor)
    asked, state = Counter(), {"now": 0, "most": 0, "requests": 0}

    async def fake_judge(item, response):
        state["judging"] = state.get("judging", 0) + 1
        state["most_judging"] = max(state.get("most_judging", 0), state["judging"])
        await asyncio.sleep(0.001)
        state["judging"] -= 1
        return {"id": item["query_id"], "judge": "fake", "correct": True, "raw": ""}

    monkeypatch.setattr(judging, "judge", fake_judge)

    def run(on_request=lambda number: None, budget=1000.0, concurrency=50):
        async def complete(messages, schemas, allow_tools=True, on_text=lambda text: None):
            state["requests"] += 1
            on_request(state["requests"])
            state["now"] += 1
            state["most"] = max(state["most"], state["now"])
            await asyncio.sleep(0.002)
            state["now"] -= 1
            usage = {"input": 100_000, "cached": 90_000, "output": 100}
            if messages[-1]["role"] == "user":
                return {"role": "assistant", "content": "", "tool_calls": [call("search", f"c{state['requests']}", query=f"q{state['requests']}")]}, "tool_calls", usage, 0.0
            question = [m["content"] for m in messages if m["role"] == "user"][-1]
            asked[formal._key.get()[0], question] += 1
            return {"role": "assistant", "content": "Exact Answer: 42"}, "stop", usage, 0.0

        monkeypatch.setattr(loop, "complete", running.recorded(complete))
        return asyncio.run(formal.execute(SESSIONS, Server(), tmp_path, "t", budget, concurrency, 100))

    run.asked, run.state, run.root = asked, state, tmp_path
    return run


def answers(root, strategy):
    return running.load_jsonl(root / f"t-{strategy}" / "answers.jsonl")


def assert_finished_once(start):
    """三组每道题都恰好答完一次，也判了一次。"""
    ids = sorted(item["query_id"] for session in SESSIONS for item in session)
    for strategy in formal.NAMES:
        folder = start.root / f"t-{strategy}"
        assert sorted(r["id"] for r in answers(start.root, strategy)) == ids
        assert sorted(j["id"] for j in running.load_jsonl(folder / "judgments.jsonl")) == ids
        assert not list(folder.glob("state/*")) and (folder / "summary.txt").exists()
    assert set(start.asked.values()) == {1} and len(start.asked) == 18


def test_everything_is_answered_judged_and_compared(start, capsys):
    assert start() is None
    assert_finished_once(start)
    assert start.state["most_judging"] <= formal.JUDGES
    shown = capsys.readouterr().out
    assert "4/4" in shown and "2/2" in shown and "question a0" not in shown
    # 再运行一次什么都不用做
    before = start.state["requests"]
    assert start() is None and start.state["requests"] == before


def test_concurrency_is_limited(start):
    assert start(concurrency=2) is None
    assert start.state["most"] <= 2
    assert_finished_once(start)


def test_budget_stops_new_requests_and_counts_earlier_runs(start):
    budget = COST * 10
    assert "上限" in start(budget=budget)
    spent = formal.spent_before(start.root, "t")
    # 到上限时已经发出的请求最多每个会话一次
    assert budget <= spent <= budget + COST * 6
    assert spent == pytest.approx(COST * start.state["requests"])
    before = start.state["requests"]
    assert "上限" in start(budget=budget) and start.state["requests"] == before
    assert start() is None
    assert_finished_once(start)


def test_ctrl_c_saves_finished_questions_and_the_next_run_goes_on(start):
    def press(number):
        if number == 20:
            signal.raise_signal(signal.SIGINT)

    handler = signal.getsignal(signal.SIGINT)
    assert "Ctrl+C" in start(press)
    assert signal.getsignal(signal.SIGINT) is handler
    assert 20 <= start.state["requests"] <= 26
    assert start.asked and list(start.root.glob("t-*/state/*.json"))
    assert start() is None
    assert_finished_once(start)
    for strategy in formal.NAMES:
        for record in answers(start.root, strategy):
            assert record["session"] in ("a0-a1", "b0-b1") and record["turn"] == int(record["id"][1]) + 1


def limited():
    response = httpx.Response(429, request=httpx.Request("POST", "http://fake"))
    return RateLimitError("slow down", response=response, body=None)


def test_rate_limits_are_retried_with_fewer_sessions(start, capsys):
    def limit(number):
        if number in (8, 9, 10):
            raise limited()

    assert start(limit) is None
    assert_finished_once(start)
    assert "减到 4 个" in capsys.readouterr().out


def test_constant_errors_stop_everything(start):
    def fail(number):
        raise RuntimeError("断开")

    assert "连续 3 个会话出错" in start(fail)
    assert start.state["requests"] <= 6 * running.ATTEMPTS
    assert start() is None
    assert_finished_once(start)


def test_judging_goes_on_where_it_stopped(start, monkeypatch):
    working, count = judging.judge, Counter()

    async def broken(item, response):
        count["calls"] += 1
        if count["calls"] > 5:
            raise RuntimeError("断开")
        return await working(item, response)

    monkeypatch.setattr(judging, "judge", broken)
    assert "没判完" in start()
    monkeypatch.setattr(judging, "judge", working)
    assert start() is None
    assert_finished_once(start)


def test_screen_fits_thirty_sessions_in_a_small_terminal():
    cells = {(strategy, n): formal.Cell(8, 3, "运行", 57, 871_234, 1.0) for n in range(1, 11) for strategy in formal.NAMES}
    screen = formal.Screen(formal.Control(90, 12.3, 30, cells), live=True)
    lines = screen.lines()
    assert len(lines) == 13 and all(formal.width(line) <= 110 for line in lines)
    assert formal.width(formal.fit("进度" * 50, 79)) <= 79


def test_date_stays_the_same_when_a_run_goes_on_another_day(monkeypatch, tmp_path):
    monkeypatch.setattr(loop, "datetime", loop.datetime)
    path = tmp_path / "date.txt"
    formal.fix_date(path)
    path.write_text("2020-01-02", encoding="utf-8")
    formal.fix_date(path)
    assert loop.datetime.date.today().isoformat() == "2020-01-02"


def test_state_can_be_written_and_read_back(tmp_path):
    path = tmp_path / "state" / "a.json"
    formal.save_state(path, {"records": [], "carried": {"history": [{"role": "user", "content": "题\u2028目"}]}})
    assert json.loads(path.read_text(encoding="utf-8")) == formal.load_state(path)
    assert [p.name for p in path.parent.iterdir()] == ["a.json"]
