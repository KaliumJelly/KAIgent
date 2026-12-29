"""Agent 循环：模型自己决定调用工具还是直接回答，不再调用工具时，那段文字就是答案。"""
from __future__ import annotations

import asyncio
import datetime
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from typing import Any, Protocol

import httpx
from openai import APIConnectionError, APIError, APIStatusError, AsyncOpenAI

from agent import settings
from agent.compaction import HISTORY_READ, Compaction, Compactor
from agent.executor import execute, review, run_in_order
from agent.store import Store, default_store
from agent.toolbox import Toolbox
from agent.trace import span

SYSTEM_PROMPT = """\
你是 KAIgent，一个学习与研究助手，帮用户查资料、回答问题。

- 闲聊，以及关于你自己或当前对话的问题，直接回答；其他问题先查再答。
- 机器学习、深度学习、大模型的概念和原理，优先查知识库；版本、价格、新闻这类会变化的信息用 web_search，摘要里没有答案时用 web_open 打开官方页面；找论文用 paper_search，要看论文细节用 paper_read；找开源项目和代码用 github_search 和 github_read。
- 问题包含几个方面时，先列出要查什么，再逐项查，并根据查到的内容调整。
- 查到的内容不够时，换个说法或换个工具再查，不要重复同样的查询。
- 回答以查到的内容为依据，并注明出处。查不到的直接说明，不要编造；问题的前提有误时，先指出来。
- 先给结论，再展开。
"""

# 放在系统提示词末尾，长期记忆之后；离得远时，中文的提示词和工具结果更容易把英文问题带成中文回答。
LANGUAGE_RULE = """
回答的语言：整个回答都用用户最新这个问题所用的语言，不管这份提示词、长期记忆、以前的对话和查到的资料是什么语言，除非用户另外要求。
Always write the whole answer in the language of the user's latest question: English question, English answer.
"""

logger = logging.getLogger(__name__)

COMPACT_COMMAND = "/compact"
LIMIT_NOTICES = {
    "context_limit": "上下文已经放不下更多资料，不能再调用工具。请根据已经查到的内容直接回答，并说明还缺什么。",
    "step_limit": "这个问题的步数已经用完，不能再调用工具。请根据已经查到的内容直接回答，并说明还缺什么。",
}

Message = dict[str, Any]
# 运行中的事件：{"type": "text", "text"} 是一段正文，{"type": "tool", "name", "arguments"} 是开始调用一个工具，
# {"type": "restart"} 是回复写到一半断了，要重新生成，这次回复已经显示的正文作废。
# 正文后面又出现 tool，说明那段正文只是过程说明，不是最终答案。
Event = dict[str, Any]


class Extra(Protocol):
    """只属于这个会话的工具，例如长期记忆。prompt 加进系统提示词，平时不能变，否则缓存失效；
    对话写成摘要后，前面的缓存已经失效，这时调用 refresh，可以换成新的。"""

    schemas: list[dict[str, Any]]
    prompt: str

    async def refresh(self) -> None: ...

    def accepts(self, name: str, arguments: dict[str, Any]) -> bool: ...

    def call(self, name: str, arguments: dict[str, Any]) -> str: ...


@dataclass
class Run:
    """一次运行的完整记录。messages 不含系统提示词，可以直接作为下一轮的历史；其中较早的工具结果可能已经折叠，
    steps 里始终是原文。"""

    answer: str = ""
    # answer：模型自己结束；compact：用户主动压缩，没有提问；
    # context_limit：压缩后上下文仍然放不下；step_limit：用满了 MAX_STEPS 步；其他值是模型返回的 finish_reason，例如 length
    stop_reason: str = "answer"
    elapsed_s: float = 0.0
    # 从提问到最终答案的第一个字
    first_text_s: float | None = None
    tools: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    # 真实 token 数和估算值之比，和 messages 一起传给下一轮，长度才估得准
    token_scale: float = 1.0


@dataclass
class Progress:
    """没跑完的运行停在哪里，用来接着跑。run 里是到最后一次存盘为止的上下文和步骤。"""

    run: Run
    question: int  # 当前问题在 run.messages 里的位置
    open_from: int  # 从这条消息开始，是还没答完的问题
    compacted: dict[str, Any] | None = None  # 存盘前刚做过的压缩，还没记进步骤
    finished: dict[int, dict[str, Any]] = field(default_factory=dict)  # 最后一步里已经有结果的工具调用：第几个和结果


class NeedsApproval(Exception):
    """有写入要等用户同意，先停在这里。用户决定后用 resume 接着跑。"""


class Saver(Protocol):
    """边跑边存。每次请求模型之前、每次模型回复之后调用 save，每个工具返回后马上调用 save_tool。"""

    def save(self, progress: Progress) -> None: ...

    def save_tool(self, step: int, index: int, done: dict[str, Any]) -> None: ...


async def run_agent(
    question: str,
    toolbox: Toolbox,
    history: list[Message] | None = None,
    on_event: Callable[[Event], None] = lambda event: None,
    compaction: Compaction = Compaction(),
    store: Store | None = None,
    token_scale: float = 1.0,
    extras: Sequence[Extra] = (),
    saver: Saver | None = None,
    resume: Progress | None = None,
    open_from: int | None = None,
    permit: Callable[[int, int, str], str] = lambda step, number, name: "unattended",
) -> Run:
    """回答一个问题。填了 resume 就从停下的地方接着跑，不再看 history 和 token_scale。
    history 里最后一个问题没答完时，open_from 是它的位置，它的资料暂时不折叠。
    permit 说明第几步的第几个工具能不能执行，见 permission.py；要等用户决定时抛出 NeedsApproval。"""
    started = time.perf_counter() - (resume.run.elapsed_s if resume else 0)
    schemas = await toolbox.schemas()
    for extra in extras:
        schemas = [*schemas, *extra.schemas]
    system = _system_prompt(toolbox, extras)

    async def summarize(covered: list[Message]) -> tuple[str, dict[str, int]]:
        return await _summarize([{"role": "system", "content": system}, *covered], schemas)

    manual = question.strip() == COMPACT_COMMAND
    if resume:
        messages, token_scale = [*resume.run.messages], resume.run.token_scale
        position, open_from = resume.question, resume.open_from
    else:
        messages, position = [*(history or [])], len(history or [])
        if not manual:
            messages.append({"role": "user", "content": question})
    tools = json.dumps(schemas, ensure_ascii=False)
    context = Compactor(
        compaction, store or default_store(), messages, position, system + tools, summarize, token_scale, open_from
    )
    schemas = [*schemas, *context.schemas]

    async def compact(force: bool = False) -> dict[str, Any] | None:
        nonlocal system
        done = await context.compact(force)
        if done and done["level"] > 1:
            for extra in extras:
                await extra.refresh()
            system = _system_prompt(toolbox, extras)
            context.set_prefix(system + tools)
        return done

    if manual:
        done = await compact(force=True)
        if done:
            answer = f"已压缩：上下文从约 {done['before']} token 减到约 {done['after']} token。"
        else:
            answer = "没有可以压缩的内容。"
        if context.summary_failed:
            answer += "较早的问答没有写成摘要，保留了原文。"
        elapsed_s = round(time.perf_counter() - started, 2)
        return Run(answer, "compact", elapsed_s, messages=messages, token_scale=context.scale)
    run = Run(tools=[schema["function"]["name"] for schema in schemas], messages=messages)
    if resume:
        run.steps = [*resume.run.steps]

    def save(compacted: dict[str, Any] | None = None) -> None:
        run.elapsed_s = round(time.perf_counter() - started, 2)
        run.token_scale = context.scale
        if saver:
            saver.save(Progress(run, context.question, context.open_from, compacted))

    def on_text(text: str) -> None:
        if run.first_text_s is None:
            run.first_text_s = round(time.perf_counter() - started, 2)
        on_event({"type": "text", "text": text})

    def on_restart() -> None:
        run.first_text_s = None
        on_event({"type": "restart"})

    def call_tool(name: str, arguments: dict[str, Any]) -> Any:
        if extra := next((extra for extra in extras if extra.accepts(name, arguments)), None):
            return extra.call(name, arguments)
        if name == HISTORY_READ:
            return context.read(**arguments)
        return toolbox.call(name, arguments)

    async def run_tools(calls: list[dict[str, Any]], finished: dict[int, dict[str, Any]]) -> None:
        step = len(run.steps) - 1

        async def one(index: int, function: dict[str, str]) -> dict[str, Any] | None:
            if index in finished:
                return finished[index]
            permission, done = review(function, partial(permit, step, index))
            if permission == "ask":
                return None
            if done is None:
                on_event({"type": "tool", **function})
                done = await execute(function, call_tool)
            if permission:
                done["permission"] = permission
            if saver:
                saver.save_tool(step, index, done)
            return done

        results = await run_in_order([call["function"] for call in calls], one)
        if None in results:
            raise NeedsApproval("有写入要等用户同意")
        run.steps[step]["tool_calls"] = results
        context.add(
            *({"role": "tool", "tool_call_id": call["id"], "content": done["result"]} for call, done in zip(calls, results))
        )

    with span("agent_run", "AGENT", question) as root:
        compacted, finished = (resume.compacted, resume.finished) if resume else (None, {})
        if not resume:
            save()
        while True:
            # 最后一条是工具调用，说明还差结果：刚收到模型的回复，或者上次停在这里，已经有结果的不再重跑。
            if calls := messages[-1].get("tool_calls"):
                await run_tools(calls, finished)
                finished = {}
            if done := await compact():
                compacted = done
                save(compacted)
            # 压缩后仍然放不下，或者这是最后一步，就让模型用已有资料作答。
            limit = "context_limit" if context.overflowed else None
            if not limit and len(run.steps) + 1 >= settings.MAX_STEPS:
                limit = "step_limit"
            # 上限提示只在这一次请求里用，不留在历史里，否则下一个问题的模型会以为仍然不能用工具。
            notice = [{"role": "user", "content": LIMIT_NOTICES[limit]}] if limit else []

            step_started = time.perf_counter()
            run.first_text_s = None
            reply, finish_reason, usage, ttft_s = await _ask(
                [{"role": "system", "content": system}, *run.messages, *notice], schemas, not limit, on_text, on_restart
            )
            context.add_reply(reply, usage)
            step = {
                "model_s": round(time.perf_counter() - step_started, 2),
                "ttft_s": ttft_s,
                "usage": usage,
                "compacted": compacted,
                "text": reply["content"],
                "tool_calls": [],
            }
            run.steps.append(step)
            compacted = None

            if limit or not reply.get("tool_calls"):
                run.answer = reply["content"]
                run.stop_reason = limit or ("answer" if finish_reason == "stop" else finish_reason)
                break
            save()
        root.set_attribute("output.value", run.answer)

    run.elapsed_s = round(time.perf_counter() - started, 2)
    run.token_scale = context.scale
    return run


def _system_prompt(toolbox: Toolbox, extras: Sequence[Extra]) -> str:
    system = SYSTEM_PROMPT
    if toolbox.instructions:
        system += f"\n知识库说明：\n{toolbox.instructions}\n"
    system += "".join(extra.prompt for extra in extras) + LANGUAGE_RULE
    # 日期每天会变，放在最后，前面固定的部分才能一直命中缓存。
    return system + f"\n今天是 {datetime.date.today().isoformat()}。\n"


async def _summarize(messages: list[Message], schemas: list[dict[str, Any]]) -> tuple[str, dict[str, int]]:
    """写摘要。系统提示词和工具说明都和平时一样，这样才能用上前面的缓存；模型仍去调用工具时，禁用工具再要求一次。"""
    spent = {"input": 0, "cached": 0, "output": 0}
    for allow_tools in (True, False):
        reply, finish_reason, usage, _ = await _ask(messages, schemas, allow_tools)
        spent = {key: spent[key] + usage.get(key, 0) for key in spent}
        if finish_reason == "stop" and reply["content"].strip():
            return reply["content"].strip(), spent
    raise RuntimeError(f"没有得到完整的摘要，结束原因是 {finish_reason}")


async def _ask(
    messages: list[Message],
    schemas: list[dict[str, Any]],
    allow_tools: bool,
    on_text: Callable[[str], None] = lambda text: None,
    on_restart: Callable[[], None] = lambda: None,
) -> tuple[Message, str, dict[str, int], float]:
    """请求一次模型，断线、限流和服务端错误会重试。回复写到一半断了就整段重新生成：让模型接着写，偶尔会重复一行或写坏表格。"""
    shown = False

    def show(text: str) -> None:
        nonlocal shown
        shown = True
        on_text(text)

    delays = [*settings.MODEL_RETRY_DELAYS_S]
    while True:
        try:
            return await complete(messages, schemas, allow_tools, show)
        except Exception as exc:
            if not delays or not _can_retry(exc):
                raise
            logger.warning("模型请求失败，%s 秒后重试：%s: %s", delays[0], type(exc).__name__, exc)
        if shown:
            on_restart()
            shown = False
        await asyncio.sleep(delays.pop(0))


def _can_retry(error: BaseException) -> bool:
    """密钥错误、余额不足、参数错误这些，重试也没用。"""
    if isinstance(error, APIStatusError):
        return error.status_code in (408, 429) or error.status_code >= 500
    return isinstance(error, (Broken, APIConnectionError, APIError, httpx.TransportError))


@cache
def _client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.require_key(settings.MODEL_KEY),
        base_url=settings.MODEL_BASE_URL,
        timeout=settings.MODEL_TIMEOUT_S,
        max_retries=0,  # 由 _ask 统一重试，免得两边的次数相乘
    )


class Broken(RuntimeError):
    """流没有报错，但回复没有结束就停了。"""


async def complete(
    messages: list[Message],
    schemas: list[dict[str, Any]],
    allow_tools: bool = True,
    on_text: Callable[[str], None] = lambda text: None,
) -> tuple[Message, str, dict[str, int], float]:
    """流式调用一次模型，正文每到一段就交给 on_text。返回完整的消息、结束原因、token 用量和 TTFT。"""
    started, ttft = time.perf_counter(), None
    text, reasoning, calls = [], None, {}
    finish_reason = usage = None
    # 没有工具时不能传空列表，接口会报错。
    tools = {"tools": schemas, "tool_choice": "auto" if allow_tools else "none"} if schemas else {}
    with span("model", "LLM", messages[-1]["content"]) as current:
        stream = await _client().chat.completions.create(
            model=settings.MODEL,
            messages=messages,
            **tools,
            max_tokens=settings.MODEL_MAX_TOKENS,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            usage = chunk.usage or usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            thought = getattr(choice.delta, "reasoning_content", None)
            if ttft is None and (thought or choice.delta.content or choice.delta.tool_calls):
                ttft = time.perf_counter() - started
            if thought is not None:
                reasoning = (reasoning or "") + thought
            if choice.delta.content:
                text.append(choice.delta.content)
                on_text(choice.delta.content)
            for part in choice.delta.tool_calls or []:
                call = calls.setdefault(part.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = part.id or call["id"]
                if part.function:
                    call["function"]["name"] += part.function.name or ""
                    call["function"]["arguments"] += part.function.arguments or ""
        if finish_reason is None or usage is None:
            raise Broken("模型的回复中途断开了")

        message: Message = {"role": "assistant", "content": "".join(text)}
        # DeepSeek 要求在带工具的多轮请求里传回 reasoning_content；已经答完的问题，压缩时会删掉。
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        if calls:
            message["tool_calls"] = [calls[index] for index in sorted(calls)]
        details = usage.prompt_tokens_details
        tokens = {
            "input": usage.prompt_tokens,
            "cached": (details.cached_tokens or 0) if details else 0,  # input 里命中缓存的部分
            "output": usage.completion_tokens,
        }
        current.set_attributes({
            "output.value": json.dumps(message, ensure_ascii=False),
            "llm.model_name": settings.MODEL,
            "llm.token_count.prompt": tokens["input"],
            "llm.token_count.prompt_details.cache_read": tokens["cached"],
            "llm.token_count.completion": tokens["output"],
            "llm.token_count.total": tokens["input"] + tokens["output"],
        })
    return message, finish_reason, tokens, round(ttft or 0.0, 2)
