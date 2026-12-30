"""在一个会话里回答一个问题：接上以前的上下文，带上长期记忆和历史搜索，边跑边存，答完存下来。网页和 API 都用这一个入口。"""
from __future__ import annotations

import asyncio
import datetime
import logging
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial
from typing import Any

from agent import trace
from agent.harness import images
from agent.harness.commands import expand
from agent.harness.history import HISTORY_SEARCH, HistoryTools
from agent.harness.memory import MemoryTools, default_memory
from agent.harness.permission import Permission
from agent.harness.prompts import steered
from agent.harness.runner import COMPACT_COMMAND, run_agent
from agent.harness.sessions import ALIVE_S, Sessions, Turn, default_sessions, last_run
from agent.harness.store import default_store
from agent.harness.skills import SkillTools
from agent.harness.tidy import settled
from agent.harness.toolbox import Toolbox
from agent.i18n import t
from agent.llm.types import Message
from agent.runtime.control import Control
from agent.runtime.loop import Progress, Run

logger = logging.getLogger(__name__)

# 放在新问题前面。由模型判断新问题要不要用到上一个问题的结果，要用就先做完，等于间接的“继续”。
UNFINISHED = """\
（上一个问题被中断，还没有答完，已经查到的内容都在上面。下面这个问题要用到它的结果时，先接着把它做完，再回答；\
用不到时不用管它，直接回答下面的问题。）

"""
NO_RESULT = "调用被中断，没有结果。还需要时重新调用。"


class SessionDeleted(ValueError):
    """这个会话在回收站里，要先恢复才能接着聊。"""


class NothingToResume(ValueError):
    """最后一个问题已经答完，或者还在跑，不能继续。"""


async def chat(
    session_id: str,
    question: str,
    toolbox: Toolbox,
    control: Control | None = None,
    attended: bool = False,
    thinking: str | None = None,
) -> Run:
    """attended：有人在页面上，写入可以停下来等确认，这时抛出 NeedsApproval；没有人时直接当作不允许。
    thinking 是这次的思考等级，不填就用 models.toml 里的；同一个会话每次可以不同。"""
    sessions = default_sessions()
    turns = _load(sessions, session_id)
    turn_id = sessions.start(session_id, question, turns[-1] if turns else None)
    sessions.take(turn_id)
    turn = Turn(turn_id, datetime.date.today().isoformat(), question, None)
    return await _run(sessions, session_id, [*turns, turn], toolbox, control or Control(), attended, thinking)


async def resume(
    session_id: str,
    toolbox: Toolbox,
    control: Control | None = None,
    attended: bool = False,
    thinking: str | None = None,
) -> Run:
    """接着跑会话里最后一个没答完的问题。已经有结果的步骤不重跑，没有结果的都重跑。"""
    sessions = default_sessions()
    turns = _load(sessions, session_id)
    if not turns or turns[-1].run or not sessions.take(turns[-1].id):
        raise NothingToResume(t("没有可以继续的问题，它可能已经答完，或者还在运行"))
    return await _run(sessions, session_id, turns, toolbox, control or Control(), attended, thinking)


async def _run(
    sessions: Sessions,
    session_id: str,
    turns: list[Turn],
    toolbox: Toolbox,
    control: Control,
    attended: bool,
    thinking: str | None,
) -> Run:
    """跑最后一个问题。存过进度就从那里接着跑，没有就从头开始。"""
    *before, turn = turns
    if trace.ENABLED:
        sessions.traced(session_id)
    with control.running(turn.question):
        async with _alive(sessions, turn.id):
            said = [(one.date, text) for one in turns for text in (one.question, *_steers(sessions, one))]
            control.on_steer = lambda text: said.append((datetime.date.today().isoformat(), text))  # 插话也是用户的原话，可以记进记忆
            remembered = MemoryTools(default_memory(), sessions.memory(session_id), session_id, said, partial(settled, session_id))
            question, history, searched, options = turn.question, None, 0, {}
            if progress := sessions.progress(turn.id):
                searched = sum(call["name"] == HISTORY_SEARCH for step in progress.run.steps for call in step["tool_calls"])
                options = {"resume": progress}
            else:
                previous = last_run(before)
                history, options = previous.messages, {"token_scale": previous.token_scale}
                stopped = _stopped(sessions, before)
                if stopped:
                    history = _with_results(stopped)
                    options = {"token_scale": stopped.run.token_scale, "open_from": stopped.open_from}
                if question.strip() != COMPACT_COMMAND:
                    if question.startswith("/"):
                        await toolbox.schemas()  # 先连好服务器，才知道 /MCP名 有哪些工具
                    question = (UNFINISHED if stopped else "") + expand(question, toolbox) + remembered.notice()
                    options["pictures"] = images.marked(turn.question)
            extras = [remembered, HistoryTools(sessions, session_id, searched)]
            if toolbox.skills:
                extras.append(SkillTools(toolbox.skills))
            saver = _Saver(sessions, session_id, turn.id, remembered)
            store = default_store().owned(session_id)
            options["permit"] = Permission(sessions, session_id, turn.id, attended)
            options["thinking"] = thinking
            with trace.session(session_id):
                run = await run_agent(question, toolbox, history, control, store=store, extras=extras, saver=saver, **options)
            sessions.finish(turn.id, run)
            sessions.save_memory(session_id, remembered.state)
    return run


def _steers(sessions: Sessions, turn: Turn) -> list[str]:
    """回答这个问题的过程中，用户插的话。"""
    if turn.run:
        return [text for step in turn.run.steps for text in step.get("steer", [])]
    progress = sessions.progress(turn.id)
    return steered(progress.run.messages[progress.question + 1 :]) if progress else []


class _Saver:
    """把进度存进会话。存不进去时只记录警告，不影响这次回答。"""

    def __init__(self, sessions: Sessions, session_id: str, turn_id: int, remembered: MemoryTools):
        self._sessions, self._session_id, self._turn_id, self._remembered = sessions, session_id, turn_id, remembered

    def save(self, progress: Progress) -> None:
        try:
            # 系统提示词里的记忆要和上下文对应，先存它：中间断掉时，最多是提示词比上下文新，仍然能接着跑。
            self._sessions.save_memory(self._session_id, self._remembered.state)
            self._sessions.save_progress(self._turn_id, progress)
        except sqlite3.Error as exc:
            logger.warning("进度没有存成功：%s: %s", type(exc).__name__, exc)

    def save_tool(self, step: int, index: int, done: dict[str, Any]) -> None:
        try:
            self._sessions.save_tool(self._turn_id, step, index, done)
        except sqlite3.Error as exc:
            logger.warning("工具结果没有存成功：%s: %s", type(exc).__name__, exc)


@asynccontextmanager
async def _alive(sessions: Sessions, turn_id: int) -> AsyncGenerator[None, None]:
    """运行期间定时报平安；停下、出错或答完时马上让出。程序突然退出时来不及让出，过一会儿自动失效。"""

    async def beat() -> None:
        while True:
            await asyncio.sleep(ALIVE_S / 4)
            try:
                sessions.alive(turn_id)
            except sqlite3.Error as exc:
                logger.warning("没有记下运行状态：%s: %s", type(exc).__name__, exc)

    task = asyncio.create_task(beat())
    try:
        yield
    finally:
        task.cancel()
        sessions.stopped(turn_id)


def _load(sessions: Sessions, session_id: str) -> list[Turn]:
    if sessions.is_deleted(session_id):
        raise SessionDeleted(t("这个会话已经删除，恢复后才能接着聊"))
    return sessions.load(session_id)


def _stopped(sessions: Sessions, turns: list[Turn]) -> Progress | None:
    """上一个答完的问题之后，最近一个停在半路的问题的进度；还在别处跑着的不算。"""
    for turn in reversed(turns):
        if turn.run or sessions.is_running(turn.id):
            return None
        if progress := sessions.progress(turn.id):
            return progress
    return None


def _with_results(progress: Progress) -> list[Message]:
    """没答完的问题的上下文。每个工具调用都要有结果，接口才接受，所以没有结果的注明被中断。"""
    messages = progress.run.messages
    calls = messages[-1].get("tool_calls") or []
    results = [progress.finished[at]["result"] if at in progress.finished else NO_RESULT for at in range(len(calls))]
    return [*messages, *({"role": "tool", "tool_call_id": call["id"], "content": text} for call, text in zip(calls, results))]
