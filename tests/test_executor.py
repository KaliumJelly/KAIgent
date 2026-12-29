"""工具执行层：哪些同时跑、哪些排队，以及超时和重试。"""
import asyncio
import json

import httpx
import pytest

from agent import settings
from agent.harness.rules import RULES
from agent.harness.tools import search
from agent.runtime import executor
from agent.runtime.executor import Rule, execute, run_in_order


def function(name, **arguments):
    return {"name": name, "arguments": json.dumps(arguments)}


def write(file):
    return function("memory_write", file=file)


def read(file):
    return function("memory_read", file=file)


def timeline(*functions):
    """执行一遍，返回开始和结束的顺序，例如 ["+0", "+1", "-0", "-1"]。"""
    events = []

    async def run(index, _):
        events.append(f"+{index}")
        await asyncio.sleep(0.01)
        events.append(f"-{index}")
        return index

    assert asyncio.run(run_in_order(functions, run, RULES)) == list(range(len(functions)))
    return events


@pytest.mark.parametrize(
    "functions",
    [
        [function("web_search", query="甲"), function("web_open", url="乙"), function("没登记的工具")],
        [write("user.md"), write("feedback.md"), function("web_search", query="甲")],  # 写不同的文件
        [read("user.md"), read("user.md")],
        [write("user.md"), {"name": "memory_write", "arguments": "{坏的"}],
    ],
)
def test_run_at_the_same_time(functions):
    count = len(functions)
    assert timeline(*functions)[:count] == [f"+{index}" for index in range(count)]


@pytest.mark.parametrize(
    "functions", [[write("user.md")] * 3, [write("user.md"), read("user.md")], [read("user.md"), write("user.md")]]
)
def test_same_file_is_taken_in_turn(functions):
    assert timeline(*functions) == [f"{mark}{index}" for index in range(len(functions)) for mark in "+-"]


def test_waiting_for_one_file_does_not_hold_up_the_others():
    assert timeline(write("user.md"), write("user.md"), write("feedback.md"))[:2] == ["+0", "+2"]


def test_a_folder_conflicts_with_every_file_in_it(monkeypatch):
    monkeypatch.setitem(RULES, "list", Rule(target=lambda arguments: ("memory",)))
    assert timeline(write("user.md"), function("list"), write("feedback.md")) == ["+0", "-0", "+1", "-1", "+2", "-2"]


def test_stopping_stops_everything_in_line():
    started = []

    async def run(index, _):
        started.append(index)
        await asyncio.sleep(5)

    async def stop():
        task = asyncio.create_task(run_in_order([write("user.md")] * 2, run, RULES))
        await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0.01)
        return [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]

    assert asyncio.run(stop()) == [] and started == [0]


def attempt(name, *outcomes):
    """依次给出每次的结果，异常表示失败。返回记录和实际调用的次数。"""
    calls = []

    async def call(name, arguments):
        calls.append(1)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return asyncio.run(execute(function(name), call, RULES)), len(calls)


def status(code):
    request = httpx.Request("GET", "https://api.test")
    return httpx.HTTPStatusError(f"状态 {code}", request=request, response=httpx.Response(code, request=request))


@pytest.fixture
def no_wait(monkeypatch):
    monkeypatch.setitem(RULES, "web_search", Rule(retry_delays_s=(0, 0)))


def test_network_errors_are_retried(no_wait):
    done, calls = attempt("web_search", status(429), httpx.ConnectError("断网"), "资料")
    assert calls == 3 and (done["result"], done["ok"], done["retries"]) == ("资料", True, 2)


def test_gives_up_and_tells_the_model(no_wait):
    done, calls = attempt("web_search", status(500), status(500), status(503), "用不到")
    assert calls == 3 and not done["ok"] and "状态 503" in done["result"]


@pytest.mark.parametrize("error", [status(404), ValueError("参数不对")])
def test_other_errors_are_not_retried(no_wait, error):
    assert attempt("web_search", error, "用不到")[1] == 1


def test_writes_are_never_retried():
    assert all(not rule.retry_delays_s for rule in RULES.values() if rule.writes)
    assert attempt("memory_write", httpx.ReadError("断网"), "用不到")[1] == 1


def test_slow_tools_are_stopped(monkeypatch):
    monkeypatch.setattr(settings, "TOOL_TIMEOUT_S", 0.05)

    async def call(name, arguments):
        await asyncio.sleep(5)

    done = asyncio.run(execute(function("web_open"), call, RULES))
    assert not done["ok"] and "超过 0.05 秒没有完成" in done["result"] and done["elapsed_s"] < 1


def test_paper_search_waits_in_line_before_every_retry(monkeypatch):
    waits, queue = [], [httpx.Response(429), httpx.Response(200, json={"data": [{"title": "DPO"}]})]

    async def wait():
        waits.append(1)

    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: queue.pop(0)))
    monkeypatch.setattr(search, "_http", lambda: client)
    monkeypatch.setattr(search, "_wait_for_paper_slot", wait)
    monkeypatch.setitem(RULES, "paper_search", Rule(retry_delays_s=(0,)))
    call = lambda name, arguments: search.paper_search(**arguments)  # noqa: E731
    done = asyncio.run(execute(function("paper_search", query="dpo"), call, RULES))
    assert done["ok"] and "DPO" in done["result"] and len(waits) == 2


def test_every_rule_belongs_to_a_real_tool():
    from agent.harness import memory, toolbox

    names = {schema["function"]["name"] for schema in (*toolbox.BUILTIN_SCHEMAS, *memory.SCHEMAS)}
    assert set(RULES) <= names
