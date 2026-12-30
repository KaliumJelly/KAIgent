"""装配一次运行：系统提示词、上下文压缩和工具都准备好，交给 runtime 的循环。"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from agent.harness import images, prompts
from agent.harness.compaction import HISTORY_READ, Compaction, Compactor
from agent.harness.mcp import MCP_PREFIX
from agent.harness.rules import RULES
from agent.harness.store import Store, default_store
from agent.harness.toolbox import Toolbox
from agent.harness.tools.page import PAGE_CHARS
from agent.i18n import t
from agent.llm import models
from agent.llm.client import ask
from agent.llm.types import Message
from agent.runtime.control import Control
from agent.runtime.loop import Progress, Run, Saver, run_loop

COMPACT_COMMAND = "/compact"


class Extra(Protocol):
    """只属于这个会话的工具，例如长期记忆。prompt 加进系统提示词，平时不能变，否则缓存失效；
    对话写成摘要后，前面的缓存已经失效，这时调用 refresh，可以换成新的。"""

    schemas: list[dict[str, Any]]
    prompt: str

    async def refresh(self) -> None: ...

    def accepts(self, name: str, arguments: dict[str, Any]) -> bool: ...

    def call(self, name: str, arguments: dict[str, Any]) -> str: ...


class PromptedContext:
    """系统提示词加上会压缩的对话。对话写成摘要后，系统提示词也换成新的。"""

    def __init__(
        self,
        policy: Compaction,
        store: Store,
        messages: list[Message],
        question: int,
        toolbox: Toolbox,
        extras: Sequence[Extra],
        schemas: list[dict[str, Any]],
        token_scale: float,
        open_from: int | None,
    ):
        """schemas 是除 history_read 以外的工具说明。"""
        self.messages = messages
        self._toolbox, self._extras = toolbox, extras
        self._images: dict[str, dict[str, Any]] = {}  # 已经读过的图片，每一步都要重新发
        self._tools = json.dumps(schemas, ensure_ascii=False)
        self._system = self._prompt()
        self._compactor = Compactor(
            policy, store, messages, question, self._system + self._tools, self._summarize, token_scale, open_from
        )
        self.schemas = [*schemas, *self._compactor.schemas]
        self.add, self.add_reply, self.read = self._compactor.add, self._compactor.add_reply, self._compactor.read

    @property
    def question(self) -> int:
        return self._compactor.question

    @property
    def open_from(self) -> int:
        return self._compactor.open_from

    @property
    def scale(self) -> float:
        return self._compactor.scale

    @property
    def overflowed(self) -> bool:
        return self._compactor.overflowed

    @property
    def summary_failed(self) -> bool:
        return self._compactor.summary_failed

    def request(self) -> list[Message]:
        return [{"role": "system", "content": self._system}, *images.loaded(self.messages, self._images)]

    async def compact(self, force: bool = False) -> dict[str, Any] | None:
        done = await self._compactor.compact(force)
        if done and done["level"] > 1:
            for extra in self._extras:
                await extra.refresh()
            self._system = self._prompt()
            self._compactor.set_prefix(self._system + self._tools)
        return done

    def _prompt(self) -> str:
        return prompts.system_prompt(self._toolbox.instructions, [self._toolbox.prompt, *(extra.prompt for extra in self._extras)])

    async def _summarize(self, covered: list[Message]) -> tuple[str, dict[str, int]]:
        return await _summarize([{"role": "system", "content": self._system}, *images.loaded(covered, self._images)], self.schemas)


async def run_agent(
    question: str,
    toolbox: Toolbox,
    history: list[Message] | None = None,
    control: Control | None = None,
    compaction: Compaction | None = None,
    store: Store | None = None,
    token_scale: float = 1.0,
    extras: Sequence[Extra] = (),
    saver: Saver | None = None,
    resume: Progress | None = None,
    open_from: int | None = None,
    permit: Callable[[int, int, str], str] = lambda step, number, name: "unattended",
    thinking: str | None = None,
    pictures: Sequence[str] = (),
) -> Run:
    """回答一个问题。填了 resume 就从停下的地方接着跑，不再看 history 和 token_scale。
    history 里最后一个问题没答完时，open_from 是它的位置，它的资料暂时不折叠。
    permit 说明第几步的第几个工具能不能执行，见 permission.py；要等用户决定时抛出 NeedsApproval。
    thinking 是思考等级，不填就用 models.toml 里的；写摘要时总是用 default。pictures 是这个问题带的图片编号。
    control 用来接收事件和插话，见 runtime/control.py。"""
    control = control or Control()
    with models.pinned(models.current()), control.running(question):  # 中途换模型，不影响正在跑的
        run = await _run_agent(
            question, toolbox, history, control, compaction, store, token_scale, extras, saver, resume, open_from, permit, thinking, pictures
        )
        control.reason = run.stop_reason
    return run


async def _run_agent(
    question: str,
    toolbox: Toolbox,
    history: list[Message] | None,
    control: Control,
    compaction: Compaction | None,
    store: Store | None,
    token_scale: float,
    extras: Sequence[Extra],
    saver: Saver | None,
    resume: Progress | None,
    open_from: int | None,
    permit: Callable[[int, int, str], str],
    thinking: str | None,
    pictures: Sequence[str],
) -> Run:
    level = models.current().level(thinking)
    started = time.perf_counter() - (resume.run.elapsed_s if resume else 0)
    schemas = await toolbox.schemas()
    for extra in extras:
        schemas = [*schemas, *extra.schemas]
    manual = question.strip() == COMPACT_COMMAND
    if resume:
        messages, token_scale = [*resume.run.messages], resume.run.token_scale
        position, open_from = resume.question, resume.open_from
    else:
        messages, position = [*(history or [])], len(history or [])
        if not manual:
            messages.append(images.attached({"role": "user", "content": question}, [*pictures]))
    store = store or default_store()
    context = PromptedContext(
        compaction or Compaction(), store, messages, position, toolbox, extras, schemas, token_scale, open_from
    )
    if manual:
        return await _compact_now(context, started)

    def call_tool(name: str, arguments: dict[str, Any]) -> Any:
        if extra := next((extra for extra in extras if extra.accepts(name, arguments)), None):
            return extra.call(name, arguments)
        if name == HISTORY_READ:
            return context.read(**arguments)
        if name.startswith(MCP_PREFIX):
            return call_external(name, arguments)
        return toolbox.call(name, arguments)

    async def call_external(name: str, arguments: dict[str, Any]) -> str:
        """其他 MCP 服务器的结果可能很长，先存下全文，只给开头，其余用 history_read 读。"""
        text = await toolbox.call(name, arguments, RULES.get(name).repeatable)
        if len(text) <= PAGE_CHARS:
            return text
        id = store.save(name, json.dumps(arguments, ensure_ascii=False), text)
        note = f"[结果共 {len(text)} 字符，这里是前 {PAGE_CHARS} 字符。往后读用 history_read，id：{id}，start={PAGE_CHARS}]"
        return f"{text[:PAGE_CHARS]}\n\n{note}"

    notices = {**prompts.LIMIT_NOTICES, "steer": prompts.STEER_HEAD}
    return await run_loop(
        question, context, context.schemas, call_tool, RULES, notices, control, saver, resume, permit, started, level
    )


async def _compact_now(context: PromptedContext, started: float) -> Run:
    """用户主动压缩，不提问。"""
    done = await context.compact(force=True)
    if done:
        answer = t("已压缩：上下文从约 {before} token 减到约 {after} token。", before=done["before"], after=done["after"])
    else:
        answer = t("没有可以压缩的内容。")
    if context.summary_failed:
        answer += t("较早的问答没有写成摘要，保留了原文。")
    elapsed_s = round(time.perf_counter() - started, 2)
    return Run(answer, "compact", elapsed_s, messages=context.messages, token_scale=context.scale)


async def _summarize(messages: list[Message], schemas: list[dict[str, Any]]) -> tuple[str, dict[str, int]]:
    """写摘要。系统提示词和工具说明都和平时一样，这样才能用上前面的缓存；模型仍去调用工具时，禁用工具再要求一次。"""
    spent = {"input": 0, "cached": 0, "output": 0}
    for allow_tools in (True, False):
        reply, finish_reason, usage, _ = await ask(messages, schemas, allow_tools)
        spent = {key: spent[key] + usage.get(key, 0) for key in spent}
        if finish_reason == "stop" and reply["content"].strip():
            return reply["content"].strip(), spent
    raise RuntimeError(f"没有得到完整的摘要，结束原因是 {finish_reason}")
