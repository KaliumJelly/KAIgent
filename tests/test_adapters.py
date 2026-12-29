"""两种接口的适配器：用假的 HTTP 服务，检查发出去的请求和收到的流。"""
import asyncio
import json

import anthropic
import httpx
import httpx2
import openai
import pytest

from agent import settings
from agent.harness import chat, runner
from agent.harness.compaction import Compaction
from agent.llm import anthropic_messages, client, models, openai_chat
from agent.llm.models import Model
from agent.llm.types import Broken, TextDelta, ThinkingDelta, ToolCallStart
from tests.test_loop import FakeToolbox, call, says

SCHEMAS = [{"type": "function", "function": {"name": "lookup", "description": "查", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}]
CALLS = [("a1", "lookup", {"x": 1}), ("a2", "lookup", {"x": 2})]
HIGH = {"openai": {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}, "anthropic": {"output_config": {"effort": "high"}}}


def make(protocol, **options):
    options = {"thinking": {"high": HIGH[protocol]}, "replay_reasoning": protocol == "openai", **options}
    return Model(protocol, protocol, f"http://{protocol}.test", "DS_API", f"{protocol}-1", 1_000_000, **options)


def openai_stream(thinking="", text="", calls=(), stop="stop", cut=False):
    def chunk(delta=None, finish=None, usage=None):
        choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
        return "data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": choices, "usage": usage}) + "\n\n"

    out = [chunk({"role": "assistant", "content": ""})]
    out += [chunk({"reasoning_content": part}) for part in halves(thinking)]
    out += [chunk({"content": part}) for part in halves(text)]
    for at, (id, name, arguments) in enumerate(calls):
        first, second = halves(json.dumps(arguments))
        out.append(chunk({"tool_calls": [{"index": at, "id": id, "type": "function", "function": {"name": name, "arguments": first}}]}))
        out.append(chunk({"tool_calls": [{"index": at, "function": {"arguments": second}}]}))
    if not cut:
        usage = {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107, "prompt_tokens_details": {"cached_tokens": 60}}
        out += [chunk({}, "tool_calls" if calls else stop), chunk(usage=usage), "data: [DONE]\n\n"]
    return "".join(out)


def anthropic_stream(thinking="", text="", calls=(), stop="end_turn", cut=False, error=None):
    out = []

    def send(type, **data):
        out.append(f"event: {type}\ndata: {json.dumps({'type': type, **data})}\n\n")

    def block(index, start, *deltas):
        send("content_block_start", index=index, content_block=start)
        for delta in deltas:
            send("content_block_delta", index=index, delta=delta)
        send("content_block_stop", index=index)

    usage = {"input_tokens": 30, "cache_read_input_tokens": 60, "cache_creation_input_tokens": 10, "output_tokens": 1}
    message = {"id": "m", "type": "message", "role": "assistant", "model": "m", "content": [], "stop_reason": None, "stop_sequence": None}
    send("message_start", message={**message, "usage": usage})
    send("ping")
    index = 0
    if thinking:
        deltas = [{"type": "thinking_delta", "thinking": part} for part in halves(thinking)]
        block(index, {"type": "thinking", "thinking": "", "signature": ""}, *deltas, {"type": "signature_delta", "signature": f"签名-{thinking}"})
        index += 1
    if text:
        block(index, {"type": "text", "text": ""}, *({"type": "text_delta", "text": part} for part in halves(text)))
        index += 1
    for id, name, arguments in calls:
        deltas = [{"type": "input_json_delta", "partial_json": part} for part in halves(json.dumps(arguments))]
        block(index, {"type": "tool_use", "id": id, "name": name, "input": {}}, *deltas)
        index += 1
    if error:
        send("error", error={"type": error, "message": "出错"})
    elif not cut:
        send("message_delta", delta={"stop_reason": "tool_use" if calls and stop == "end_turn" else stop, "stop_sequence": None}, usage={"output_tokens": 7})
        send("message_stop")
    return "".join(out)


def halves(text):
    return [text[: len(text) // 2], text[len(text) // 2 :]] if text else []


STREAMS = {"openai": openai_stream, "anthropic": anthropic_stream}


@pytest.fixture
def server(monkeypatch):
    """两家都换成假服务。给每次请求安排一个回复：流的内容，或者 (状态码, 错误类型)。返回收到的请求。"""
    monkeypatch.setattr(settings, "MODEL_RETRY_DELAYS_S", (0, 0, 0))
    requests, plans = [], []

    def handler(library):
        def handle(request):
            requests.append(json.loads(request.content))
            plan = plans.pop(0)
            if isinstance(plan, tuple):
                return library.Response(plan[0], json={"type": "error", "error": {"type": plan[1], "message": "出错"}})
            return library.Response(200, headers={"content-type": "text/event-stream"}, content=plan.encode())

        return library.MockTransport(handle)

    def openai_client(base_url, key):
        http = httpx.AsyncClient(transport=handler(httpx))
        return openai.AsyncOpenAI(api_key=key, base_url=base_url, max_retries=0, http_client=http)

    def anthropic_client(base_url, key):
        http = anthropic.DefaultAsyncHttpxClient(transport=handler(httpx2))
        return anthropic.AsyncAnthropic(api_key=key, base_url=base_url, max_retries=0, http_client=http)

    monkeypatch.setattr(openai_chat, "_client", openai_client)
    monkeypatch.setattr(anthropic_messages, "_client", anthropic_client)

    def install(protocol, *replies, **options):
        models.use(make(protocol, **options))
        plans[:] = replies
        requests.clear()
        return requests

    return install


def ask(messages=None, allow_tools=True, thinking="default", schemas=SCHEMAS):
    events, restarts = [], []
    messages = messages or [{"role": "system", "content": "系统"}, {"role": "user", "content": "问题"}]
    reply = asyncio.run(client.ask(messages, schemas, allow_tools, events.append, lambda: restarts.append(len(events)), thinking))
    return reply, events, restarts


both = pytest.mark.parametrize("protocol", ["openai", "anthropic"])


@both
def test_streams_are_put_into_the_same_format(server, protocol):
    server(protocol, STREAMS[protocol]("先想想", "我查一下", CALLS))
    reply, events, _ = ask()
    assert events == [
        ThinkingDelta("先"), ThinkingDelta("想想"), TextDelta("我查"), TextDelta("一下"), ToolCallStart("lookup"), ToolCallStart("lookup"),
    ]  # fmt: skip
    assert reply.message["content"] == "我查一下" and reply.stop_reason == "tool_calls"
    assert [(c["id"], c["type"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in reply.message["tool_calls"]] == [
        ("a1", "function", "lookup", {"x": 1}), ("a2", "function", "lookup", {"x": 2}),
    ]  # fmt: skip
    assert reply.usage == {"input": 100, "cached": 60, "output": 7}


@both
def test_plain_answers_and_the_length_limit(server, protocol):
    server(protocol, STREAMS[protocol](text="好的"), STREAMS[protocol](text="说到一", stop={"openai": "length", "anthropic": "max_tokens"}[protocol]))
    reply, _, _ = ask()
    assert (reply.message, reply.stop_reason) == ({"role": "assistant", "content": "好的"}, "stop")
    assert ask()[0].stop_reason == "length"


@both
@pytest.mark.parametrize("problem", ["cut", (429, "rate_limit_error"), (500, "api_error"), (529, "overloaded_error")])
def test_temporary_problems_are_retried(server, protocol, problem):
    plan = STREAMS[protocol](text="写到一半", cut=True) if problem == "cut" else problem
    requests = server(protocol, plan, STREAMS[protocol](text="完整"))
    reply, events, restarts = ask()
    assert reply.message["content"] == "完整" and len(requests) == 2 and requests[0] == requests[1]
    assert restarts == ([2] if problem == "cut" else [])  # 已经显示了半段，才要通知页面作废


@both
def test_gives_up_after_a_few_tries(server, protocol):
    requests = server(protocol, *[STREAMS[protocol](text="一半", cut=True)] * 4)
    with pytest.raises(Broken):
        ask()
    assert len(requests) == 4


@both
@pytest.mark.parametrize("status, type", [(400, "invalid_request_error"), (401, "authentication_error"), (404, "not_found_error")])
def test_permanent_problems_are_not_retried(server, protocol, status, type):
    requests = server(protocol, (status, type))
    with pytest.raises((openai.APIStatusError, anthropic.APIStatusError)) as error:
        ask()
    assert error.value.status_code == status and len(requests) == 1


def test_errors_in_the_middle_of_an_anthropic_stream(server):
    requests = server("anthropic", anthropic_stream(text="一半", error="overloaded_error"), anthropic_stream(text="完整"))
    assert ask()[0].message["content"] == "完整" and len(requests) == 2
    requests = server("anthropic", anthropic_stream(text="一半", error="invalid_request_error"))
    with pytest.raises(anthropic.APIStatusError):
        ask()
    assert len(requests) == 1


@both
def test_tools_can_be_turned_off(server, protocol):
    requests = server(protocol, *[STREAMS[protocol](text="好")] * 3)
    ask(), ask(allow_tools=False), ask(schemas=[])
    choices = {"openai": ["auto", "none"], "anthropic": [{"type": "auto"}, {"type": "none"}]}[protocol]
    assert [request["tool_choice"] for request in requests[:2]] == choices and requests[0]["tools"] == requests[1]["tools"]
    assert "tools" not in requests[2] and "tool_choice" not in requests[2]


@both
def test_thinking_levels_only_add_their_own_parameters(server, protocol):
    requests = server(protocol, *[STREAMS[protocol](text="好")] * 2)
    ask(), ask(thinking="high")
    assert not {"thinking", "reasoning_effort", "output_config", "temperature"} & requests[0].keys()
    assert requests[1] == {**requests[0], **HIGH[protocol]}


def test_openai_request_has_nothing_extra(server):
    requests = server("openai", openai_stream(text="好"), openai_stream(text="好"))
    messages = [{"role": "system", "content": "系统"}, {"role": "user", "content": "问题"}]
    ask(messages)
    assert requests[0] == {
        "model": "openai-1", "messages": messages, "tools": SCHEMAS, "tool_choice": "auto",
        "max_tokens": settings.MODEL_MAX_TOKENS, "stream": True, "stream_options": {"include_usage": True},
    }  # fmt: skip
    models.use(make("openai", max_tokens_field="max_completion_tokens"))
    ask(messages)
    assert "max_tokens" not in requests[1] and requests[1]["max_completion_tokens"] == settings.MODEL_MAX_TOKENS


# 别家模型留下的一段历史：带思考过程，两个工具同时调用，其中一个的参数写坏了，编号里有特殊字符
OLD = [
    {"role": "system", "content": "系统"},
    {"role": "user", "content": "第一问"},
    {**says("", call("lookup", '{"x": 1}', "functions.lookup:0"), call("lookup", "{坏的", "b")), "reasoning_content": "想"},
    {"role": "tool", "tool_call_id": "functions.lookup:0", "content": "资料一"},
    {"role": "tool", "tool_call_id": "b", "content": ""},
    says("第一答"),
    {"role": "user", "content": "第二问"},
]


def test_anthropic_request_is_converted(server):
    requests = server("anthropic", anthropic_stream(text="好"))
    ask(OLD)
    cached = {"cache_control": {"type": "ephemeral"}}
    assert requests[0] == {
        "model": "anthropic-1", "max_tokens": settings.MODEL_MAX_TOKENS, "stream": True, "tool_choice": {"type": "auto"},
        "system": [{"type": "text", "text": "系统", **cached}],
        "tools": [{"name": "lookup", "description": "查", "input_schema": SCHEMAS[0]["function"]["parameters"]}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "第一问"}]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "functions_lookup_0", "name": "lookup", "input": {"x": 1}},
                {"type": "tool_use", "id": "b", "name": "lookup", "input": {"invalid_arguments": "{坏的"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "functions_lookup_0", "content": "资料一"},
                {"type": "tool_result", "tool_use_id": "b", "content": ""},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "第一答"}]},
            {"role": "user", "content": [{"type": "text", "text": "第二问", **cached}]},
        ],
    }  # fmt: skip


def test_deepseek_reasoning_goes_back_only_where_it_is_wanted(server):
    requests = server("openai", *[openai_stream(text="好")] * 3)
    ask(OLD)
    assert requests[0]["messages"] == OLD
    # 正在回答的问题里，别家模型调用工具时没有留下 reasoning_content，DeepSeek 要求有，补空的；答完的不补
    asking = [*OLD, says("", call("lookup", "{}", "c")), {"role": "tool", "tool_call_id": "c", "content": "资料"}]
    del (bare := dict(OLD[2]))["reasoning_content"]
    ask([*OLD[:2], bare, *OLD[3:], *asking[-2:]])
    assert "reasoning_content" not in requests[1]["messages"][2] and requests[1]["messages"][-2]["reasoning_content"] == ""
    models.use(make("openai", replay_reasoning=False))
    ask(OLD)
    assert all("reasoning_content" not in message for message in requests[2]["messages"])


def thinking_sent(request):
    return [block["signature"] for message in request["messages"] if message["role"] == "assistant" for block in message["content"] if block["type"] == "thinking"]


def talk(question, history=None, toolbox=None, **options):
    async def lookup(x):
        return f"资料{x}" * 200

    return asyncio.run(runner.run_agent(question, toolbox or FakeToolbox(lookup), history, **options))


NONE = Compaction(strategy="none", window=1_000_000)


def test_thinking_goes_back_unchanged_while_nothing_before_it_changed(server):
    requests = server(
        "anthropic",
        anthropic_stream("想一", "先查", CALLS), anthropic_stream("想二", "", [("a3", "lookup", {"x": 3})]), anthropic_stream("想三", "第一答"),
        anthropic_stream("想四", "第二答"),
    )  # fmt: skip
    first = talk("第一问", compaction=NONE)
    talk("第二问", first.messages, compaction=NONE)
    assert [thinking_sent(request) for request in requests] == [[], ["签名-想一"], ["签名-想一", "签名-想二"], ["签名-想一", "签名-想二", "签名-想三"]]
    reply = requests[1]["messages"][1]["content"]
    assert reply[0] == {"type": "thinking", "thinking": "想一", "signature": "签名-想一"}
    assert [block["type"] for block in reply] == ["thinking", "text", "tool_use", "tool_use"]  # 顺序和收到时一样
    assert json.loads(json.dumps(first.messages)) == first.messages  # 能存进数据库


def test_thinking_is_left_out_after_an_edit_or_a_switch(server, monkeypatch):
    requests = server("anthropic", anthropic_stream("想一", "", CALLS), anthropic_stream("想二", "第一答"), *[anthropic_stream("新", "好")] * 4)
    first = talk("第一问", compaction=NONE)
    edited = [{**message, "content": "[已归档]"} if message["role"] == "tool" else message for message in first.messages]
    talk("第二问", edited, compaction=NONE)
    assert thinking_sent(requests[-1]) == ["签名-想一"]  # 改动在它后面，仍然有效
    monkeypatch.setattr(runner.prompts, "SYSTEM_PROMPT", "换了系统提示词")
    talk("第二问", first.messages, compaction=NONE)
    assert thinking_sent(requests[-1]) == []


@pytest.mark.parametrize("change", ["model", "tools"])
def test_thinking_belongs_to_one_model_and_one_set_of_tools(server, change):
    requests = server("anthropic", anthropic_stream("想一", "第一答"), anthropic_stream(text="好"))
    messages = [{"role": "system", "content": "系统"}, {"role": "user", "content": "问题"}]
    reply = ask(messages)[0].message
    if change == "model":
        other = make("anthropic")
        models.use(Model(other.name, other.protocol, other.base_url, other.key_env, "anthropic-2", other.window))
    ask([*messages, reply, {"role": "user", "content": "再问"}], schemas=[] if change == "tools" else SCHEMAS)
    assert thinking_sent(requests[1]) == [] and requests[1]["messages"][1]["content"] == [{"type": "text", "text": "第一答"}]


def test_a_cut_off_reply_runs_no_tools_and_keeps_no_thinking(server):
    server("anthropic", anthropic_stream("想", "说到一", CALLS[:1], stop="max_tokens"), anthropic_stream(text="拒绝", stop="refusal"))
    reply, _, _ = ask()
    assert reply.message == {"role": "assistant", "content": "说到一"} and reply.stop_reason == "length"
    assert ask()[0].stop_reason == "refusal"


def test_compaction_removes_thinking_with_the_old_results(server):
    requests = server("anthropic", anthropic_stream("想一", "", CALLS), anthropic_stream("想二", "第一答"), anthropic_stream("想三", "第二答"))
    policy = Compaction(strategy="aggressive", window=1_000_000)
    first = talk("第一问", compaction=policy)
    second = talk("第二问", first.messages, compaction=policy)
    assert thinking_sent(requests[2]) == [] and "[已归档]" in json.dumps(requests[2], ensure_ascii=False)
    uses = [block["id"] for block in requests[2]["messages"][1]["content"] if block["type"] == "tool_use"]
    assert uses == [block["tool_use_id"] for block in requests[2]["messages"][2]["content"]]
    assert "thinking_blocks" in second.messages[-1]


def test_one_conversation_can_change_models_and_levels(server):
    async def lookup(x):
        return f"资料{x}"

    box = FakeToolbox(lookup)
    server("openai", openai_stream("想", "", CALLS), openai_stream("想", "第一答"))
    asyncio.run(chat.chat("会话", "第一问", box, thinking="high"))
    requests = server("anthropic", anthropic_stream("想一", "", CALLS), anthropic_stream("想二", "第二答"))
    asyncio.run(chat.chat("会话", "第二问", box, thinking="high"))
    assert all(request["output_config"] == {"effort": "high"} for request in requests)
    requests = server("openai", openai_stream(text="第三答"), openai_stream(text="第四答"))
    run = asyncio.run(chat.chat("会话", "第三问", box))
    asyncio.run(chat.chat("会话", "第四问", box, thinking="low"))  # 不支持，换成 high
    assert run.answer == "第三答" and "thinking_blocks" not in json.dumps(requests)
    assert "reasoning_effort" not in requests[0] and requests[1]["reasoning_effort"] == "high"
    assert [turn.run.answer for turn in chat.default_sessions().load("会话")] == ["第一答", "第二答", "第三答", "第四答"]


def test_summaries_use_the_default_level(server):
    history = [message for number in range(6) for message in ({"role": "user", "content": f"第{number}问"}, says("答"))]
    requests = server("openai", openai_stream(text="摘要"))
    assert talk("/compact", history, thinking="high").stop_reason == "compact"
    assert len(requests) == 1 and "reasoning_effort" not in requests[0]
