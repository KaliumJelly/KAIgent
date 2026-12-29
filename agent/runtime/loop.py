"""Agent 循环：模型自己决定调用工具还是直接回答，不再调用工具时，那段文字就是答案。

循环不认识具体的工具、提示词和压缩方法，它们都由上层传进来。
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Protocol

from agent import settings
from agent.llm import models
from agent.llm.client import ask
from agent.llm.types import Message, StreamEvent, TextDelta
from agent.runtime.executor import Rule, execute, review, run_in_order
from agent.trace import span

# 运行中的事件：{"type": "text", "text"} 是一段正文，{"type": "tool", "name", "arguments"} 是开始调用一个工具，
# {"type": "restart"} 是回复写到一半断了，要重新生成，这次回复已经显示的正文作废。
# 正文后面又出现 tool，说明那段正文只是过程说明，不是最终答案。
Event = dict[str, Any]


class Context(Protocol):
    """一次运行的上下文，由上层管理：里面有什么、什么时候压缩。"""

    messages: list[Message]  # 不含系统提示词；压缩时直接改这个列表

    @property
    def question(self) -> int:
        """当前问题在 messages 里的位置。"""

    @property
    def open_from(self) -> int:
        """从这条消息开始，是还没答完的问题。"""

    @property
    def scale(self) -> float:
        """真实 token 数和估算值之比。"""

    @property
    def overflowed(self) -> bool:
        """压缩后仍然放不下。"""

    def request(self) -> list[Message]:
        """发给模型的完整消息，包括系统提示词。"""

    def add(self, *messages: Message) -> None: ...

    def add_reply(self, reply: Message, usage: dict[str, int]) -> None: ...

    async def compact(self) -> dict[str, Any] | None:
        """每次请求模型之前调用，需要时压缩。压缩过就返回做了什么。"""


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


async def run_loop(
    question: str,
    context: Context,
    schemas: list[dict[str, Any]],
    call_tool: Callable[[str, dict[str, Any]], Any],
    rules: Mapping[str, Rule],
    notices: Mapping[str, str],
    on_event: Callable[[Event], None] = lambda event: None,
    saver: Saver | None = None,
    resume: Progress | None = None,
    permit: Callable[[int, int, str], str] = lambda step, number, name: "unattended",
    started: float | None = None,
    thinking: str = models.DEFAULT,
) -> Run:
    """回答一个问题，它已经放进 context。填了 resume 就从停下的地方接着跑。
    call_tool 执行一个工具；rules 说明每个工具怎么执行；notices 是到上限时给模型的提示。
    permit 说明第几步的第几个工具能不能执行；要等用户决定时抛出 NeedsApproval。
    started 是开始计时的时刻，不填就从现在算起；thinking 是思考等级，见 llm/models.py。"""
    started = time.perf_counter() if started is None else started
    messages = context.messages
    run = Run(tools=[schema["function"]["name"] for schema in schemas], messages=messages)
    if resume:
        run.steps = [*resume.run.steps]

    def save(compacted: dict[str, Any] | None = None) -> None:
        run.elapsed_s = round(time.perf_counter() - started, 2)
        run.token_scale = context.scale
        if saver:
            saver.save(Progress(run, context.question, context.open_from, compacted))

    def on_stream(event: StreamEvent) -> None:
        if not isinstance(event, TextDelta):
            return
        if run.first_text_s is None:
            run.first_text_s = round(time.perf_counter() - started, 2)
        on_event({"type": "text", "text": event.text})

    def on_restart() -> None:
        run.first_text_s = None
        on_event({"type": "restart"})

    async def run_tools(calls: list[dict[str, Any]], finished: dict[int, dict[str, Any]]) -> None:
        step = len(run.steps) - 1

        async def one(index: int, function: dict[str, str]) -> dict[str, Any] | None:
            if index in finished:
                return finished[index]
            permission, done = review(function, partial(permit, step, index), rules)
            if permission == "ask":
                return None
            if done is None:
                on_event({"type": "tool", **function})
                done = await execute(function, call_tool, rules)
            if permission:
                done["permission"] = permission
            if saver:
                saver.save_tool(step, index, done)
            return done

        results = await run_in_order([call["function"] for call in calls], one, rules)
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
            if done := await context.compact():
                compacted = done
                save(compacted)
            # 压缩后仍然放不下，或者这是最后一步，就让模型用已有资料作答。
            limit = "context_limit" if context.overflowed else None
            if not limit and len(run.steps) + 1 >= settings.MAX_STEPS:
                limit = "step_limit"
            # 上限提示只在这一次请求里用，不留在历史里，否则下一个问题的模型会以为仍然不能用工具。
            notice = [{"role": "user", "content": notices[limit]}] if limit else []

            step_started = time.perf_counter()
            run.first_text_s = None
            reply, finish_reason, usage, ttft_s = await ask(
                [*context.request(), *notice], schemas, not limit, on_stream, on_restart, thinking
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
