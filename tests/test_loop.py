import asyncio
import time
from types import SimpleNamespace

import pytest

from agent import settings
from agent.harness import prompts, runner
from agent.harness.toolbox import Toolbox
from agent.llm import openai_chat
from agent.llm import client as llm
from agent.llm.types import Broken, TextDelta
from agent.runtime.control import Control


def call(name, arguments="{}", id="c1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def says(content="", *calls):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return message


class FakeToolbox(Toolbox):
    """只有一个 lookup 工具，结果由测试指定。"""

    def __init__(self, lookup):
        super().__init__()
        self.lookup = lookup

    async def call(self, name, arguments):
        if name != "lookup":
            return await super().call(name, arguments)
        return await self.lookup(**arguments)


@pytest.fixture
def model(monkeypatch):
    """用一个函数代替模型：输入消息，返回回复。"""

    def install(respond):
        seen = []

        async def complete(messages, schemas, allow_tools, on_event=lambda event: None, thinking=None):
            seen.append((list(messages), allow_tools))
            reply = respond(messages, allow_tools)
            if reply["content"]:
                on_event(TextDelta(reply["content"]))
            return reply, "tool_calls" if reply.get("tool_calls") else "stop", {"input": 1, "output": 1}, 0.0

        monkeypatch.setattr(llm, "complete", complete)
        return seen

    return install


def run(question, lookup=None, history=None):
    return asyncio.run(runner.run_agent(question, FakeToolbox(lookup), history))


def test_answers_directly_without_tools(model):
    model(lambda messages, allow_tools: says("你好"))
    result = run("你好")
    assert (result.answer, result.stop_reason, len(result.steps)) == ("你好", "answer", 1)


def test_tool_result_reaches_the_model_in_full(model):
    async def lookup():
        return "开头" + "x" * 50_000 + "答案在最后"

    model(lambda messages, _: says(messages[-1]["content"][-5:]) if messages[-1]["role"] == "tool" else says("", call("lookup")))
    assert run("问题", lookup).answer == "答案在最后"


def test_tool_errors_go_back_to_the_model(model):
    async def lookup():
        raise RuntimeError("接口超时")

    replies = [says("", call("lookup", id="a"), call("不存在", id="b"), call("lookup", "{坏的", id="c")), says("好的")]
    seen = model(lambda messages, _: replies.pop(0))
    result = run("问题", lookup)
    errors = [message["content"] for message in seen[-1][0] if message["role"] == "tool"]
    assert "接口超时" in errors[0] and "没有这个工具" in errors[1] and "JSONDecodeError" in errors[2]
    assert [step["ok"] for step in result.steps[0]["tool_calls"]] == [False] * 3
    assert result.answer == "好的"


def test_last_step_answers_without_tools(model, monkeypatch):
    async def lookup():
        return "资料"

    monkeypatch.setattr(settings, "MAX_STEPS", 5)
    seen = model(lambda messages, allow_tools: says("", call("lookup")) if allow_tools else says("只查到这些"))
    result = run("问题", lookup)
    assert (result.answer, result.stop_reason, len(result.steps)) == ("只查到这些", "step_limit", 5)
    assert [allow_tools for _, allow_tools in seen] == [True] * 4 + [False]
    assert seen[-1][0][-1]["content"] == prompts.LIMIT_NOTICES["step_limit"]
    assert prompts.LIMIT_NOTICES["step_limit"] not in [m["content"] for m in result.messages]  # 不带进下一个问题


def test_tools_in_one_turn_run_together(model):
    async def lookup(wait):
        await asyncio.sleep(wait)
        return str(wait)

    calls = [call("lookup", f'{{"wait": {wait}}}', id=str(wait)) for wait in (0.2, 0.1, 0.15)]
    model(lambda messages, _: says("完成") if messages[-1]["role"] == "tool" else says("", *calls))
    result = run("问题", lookup)
    assert result.elapsed_s < 0.4
    assert [m["content"] for m in result.messages if m["role"] == "tool"] == ["0.2", "0.1", "0.15"]


def test_concurrent_runs_do_not_mix(model):
    async def lookup(key):
        await asyncio.sleep(0.05)
        return f"{key} 的资料"

    def respond(messages, _):
        question = messages[1]["content"]
        if messages[-1]["role"] == "tool":
            return says(f"{question}：" + "、".join(m["content"] for m in messages if m["role"] == "tool"))
        return says("", call("lookup", f'{{"key": "{question}"}}'))

    model(respond)

    async def many():
        toolbox = FakeToolbox(lookup)
        return await asyncio.gather(*(runner.run_agent(f"用户{i}", toolbox) for i in range(50)))

    started = time.perf_counter()
    results = asyncio.run(many())
    assert [r.answer for r in results] == [f"用户{i}：用户{i} 的资料" for i in range(50)]
    assert time.perf_counter() - started < 1.5


def test_history_is_continued_but_not_modified(model):
    history = [{"role": "user", "content": "第一问"}, says("第一答")]
    seen = model(lambda messages, _: says("第二答"))
    result = run("第二问", history=history)
    assert len(history) == 2
    assert [m["content"] for m in seen[0][0][1:]] == ["第一问", "第一答", "第二问"]
    assert [m["content"] for m in result.messages] == ["第一问", "第一答", "第二问", "第二答"]


def test_only_the_end_of_the_system_prompt_changes_with_the_date(model):
    seen = model(lambda messages, _: says("好"))
    run("问题")
    system = seen[0][0][0]["content"]
    assert system.startswith(prompts.SYSTEM_PROMPT) and system.rstrip().splitlines()[-1].startswith("今天是 20")


def test_events_and_time_to_the_final_answer(model):
    async def lookup():
        await asyncio.sleep(0.1)
        return "资料"

    model(lambda messages, _: says("答案") if messages[-1]["role"] == "tool" else says("我先查一下", call("lookup")))
    events = []
    result = asyncio.run(runner.run_agent("问题", FakeToolbox(lookup), control=Control(events.append)))
    assert [event["seq"] for event in events] == [1, 2, 3, 4, 5, 6] and len({event["run"] for event in events}) == 1
    assert [(event["type"], event.get("text")) for event in events] == [
        ("run_start", None), ("text", "我先查一下"), ("tool_start", None), ("tool_end", None), ("text", "答案"), ("run_end", None),
    ]  # fmt: skip
    start, end = events[2:4]
    assert (start["step"], start["number"], start["name"], start["arguments"]) == (0, 0, "lookup", "{}")
    assert end["ok"] and end["result"] == "资料" and end["elapsed_s"] >= 0.09 and events[-1]["reason"] == "answer"
    assert result.first_text_s >= 0.09  # 从最终答案算起，不是从过程说明算起


def chunk(finish_reason=None, usage=None, **delta):
    delta = SimpleNamespace(**{"content": None, "tool_calls": None, **delta})
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)], usage=usage)


def tool_part(index, id=None, name=None, arguments=None):
    return SimpleNamespace(index=index, id=id, function=SimpleNamespace(name=name, arguments=arguments))


def stream_from(monkeypatch, *chunks):
    async def create(**kwargs):
        async def chunks_():
            for item in chunks:
                yield item

        return chunks_()

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai_chat, "_client", lambda *args: client)
    seen = []
    return asyncio.run(llm.complete([{"role": "user", "content": "问题"}], [], on_event=seen.append)), [event.text for event in seen if isinstance(event, TextDelta)]


def test_stream_is_put_back_together(monkeypatch):
    usage = SimpleNamespace(
        prompt_tokens=10, completion_tokens=5, prompt_tokens_details=SimpleNamespace(cached_tokens=8)
    )
    (reply, reason, tokens, ttft), seen = stream_from(
        monkeypatch,
        chunk(reasoning_content="先查"),
        chunk(reasoning_content="一下"),
        chunk(content="好"),
        chunk(content="的"),
        chunk(tool_calls=[tool_part(0, "a", "lookup", '{"x"')]),
        chunk(tool_calls=[tool_part(1, "b", "lookup", "{}")]),
        chunk(tool_calls=[tool_part(0, arguments=": 1}")]),
        chunk("tool_calls"),
        SimpleNamespace(choices=[], usage=usage),
    )
    assert reply == {
        "role": "assistant",
        "content": "好的",
        "reasoning_content": "先查一下",
        "tool_calls": [call("lookup", '{"x": 1}', id="a"), call("lookup", id="b")],
    }
    assert (reason, tokens, seen) == ("tool_calls", {"input": 10, "cached": 8, "output": 5}, ["好", "的"]) and ttft >= 0


def test_broken_stream_is_not_taken_as_an_answer(monkeypatch):
    with pytest.raises(Broken, match="断开"):
        stream_from(monkeypatch, chunk(content="说到一半"))
