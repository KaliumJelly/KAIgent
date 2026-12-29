"""模型请求失败时的重试，以及回复写到一半断开时重新生成。"""
import asyncio
from types import SimpleNamespace

import httpx
import openai
import pytest

from agent import settings
from agent.harness import chat, runner
from agent.llm import openai_chat
from agent.llm import client as llm
from agent.runtime.control import Control
from tests.test_loop import FakeToolbox, call, chunk, says, tool_part
from tests.test_resume import Killed, World

USAGE = SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None))
CUT = httpx.ReadError("连接断开")


def status(code):
    response = httpx.Response(code, request=httpx.Request("POST", "https://api.test"))
    kind = {400: openai.BadRequestError, 401: openai.AuthenticationError, 429: openai.RateLimitError}.get(code, openai.InternalServerError)
    return kind("出错", response=response, body=None)


@pytest.fixture
def server(monkeypatch):
    """每次请求依次用一份安排：异常表示请求失败，列表是流里的内容，其中的异常表示中途断开。"""
    monkeypatch.setattr(settings, "MODEL_RETRY_DELAYS_S", (0, 0, 0))

    def install(*plans):
        requests, queue = [], list(plans)

        def client(*args):
            async def create(**kwargs):
                requests.append(kwargs["messages"])
                plan = queue.pop(0)
                if isinstance(plan, Exception):
                    raise plan

                async def stream():
                    for item in plan:
                        if isinstance(item, Exception):
                            raise item
                        yield item

                return stream()

            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        monkeypatch.setattr(openai_chat, "_client", client)
        return requests

    return install


def ask(events=None):
    return asyncio.run(runner.run_agent("问题", FakeToolbox(None), control=Control((events if events is not None else []).append)))


def test_failed_requests_are_retried(server):
    requests = server(status(429), status(503), openai.APITimeoutError(httpx.Request("POST", "https://api.test")), [chunk(content="好"), chunk("stop"), USAGE])
    assert ask().answer == "好" and len(requests) == 4


def test_gives_up_with_the_original_error(server):
    requests = server(*[status(429)] * 5)
    with pytest.raises(openai.RateLimitError):
        ask()
    assert len(requests) == 4  # 第一次加上重试三次


def test_a_wrong_key_is_not_retried(server):
    requests = server(status(401))
    with pytest.raises(openai.AuthenticationError):
        ask()
    assert len(requests) == 1


@pytest.mark.parametrize("ending", [CUT, chunk()], ids=["报错", "没有结束标记"])
def test_half_an_answer_is_written_again(server, ending):
    requests = server([chunk(content="写到一"), ending], [chunk(content="完整的"), chunk(content="回答"), chunk("stop"), USAGE])
    events = []
    run = ask(events)
    assert run.answer == "完整的回答" and requests[0] == requests[1]
    assert [(event["type"], event.get("text")) for event in events[1:-1]] == [
        ("text", "写到一"), ("restart", None), ("text", "完整的"), ("text", "回答"),
    ]  # fmt: skip
    assert run.messages == [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "完整的回答"}]  # 半段不留在历史里


def test_half_a_tool_call_is_made_again(server):
    looked = []

    async def lookup(x):
        looked.append(x)
        return f"资料{x}"

    server(
        [chunk(tool_calls=[tool_part(0, "a", "lookup", '{"x')]), CUT],
        [chunk(tool_calls=[tool_part(0, "b", "lookup", '{"x": 1}')]), chunk("tool_calls"), USAGE],
        [chunk(content="好"), chunk("stop"), USAGE],
    )
    events = []
    run = asyncio.run(runner.run_agent("问题", FakeToolbox(lookup), control=Control(events.append)))
    assert run.answer == "好" and looked == [1]
    assert [event["type"] for event in events] == ["run_start", "tool_start", "tool_end", "text", "run_end"]  # 还没有显示正文，不用通知页面


def test_finished_tools_are_kept_when_the_answer_breaks(tmp_path, monkeypatch, server):
    """资料查完、回答写到一半时放弃，点继续后只重写回答，不重查资料。"""
    world = World(tmp_path, monkeypatch)
    monkeypatch.setattr(llm, "complete", REAL_COMPLETE)
    monkeypatch.setattr(settings, "MODEL_RETRY_DELAYS_S", ())
    server(
        [chunk(tool_calls=[tool_part(0, "a", "lookup", '{"key": "甲"}')]), chunk("tool_calls"), USAGE],
        [chunk(content="写到一"), CUT],
        [chunk(content="完整的回答"), chunk("stop"), USAGE],
    )
    with pytest.raises(httpx.ReadError):
        world.start()
    assert world.resume().answer == "完整的回答" and world.looked == ["甲"]
    with pytest.raises(chat.NothingToResume):
        world.resume()


REAL_COMPLETE = llm.complete
