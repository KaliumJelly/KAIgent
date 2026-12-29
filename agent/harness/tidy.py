"""自动整理：每次回答后，在后台检查这次对话有没有漏记的长期记忆，不挡住下一个问题。

整理到哪里记在数据库里，所以程序中途关掉、整理失败的，下次启动或下次回答后会补做。
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from agent import settings, trace
from agent.harness.compaction import Compaction
from agent.harness.memory import MemoryTools, default_memory
from agent.harness.runner import run_agent
from agent.harness.sessions import CLAIM_S, Past, default_sessions
from agent.harness.toolbox import Toolbox
from agent.llm import models

logger = logging.getLogger(__name__)

TIMEOUT_S = CLAIM_S - 60  # 比占用时间短，超时以后别人才能接手
ANSWER_CHARS = 2_000
SETTLE_S = 5  # 写摘要后要换成最新的记忆，最多为正在进行的整理等这么久
BEFORE = 2  # 另外带上前面几轮，才看得懂“它”“第二个”指什么

PROMPT = """\
现在不是回答问题，而是整理长期记忆。看看下面“新的对话”里，有没有用户说过、以后还用得上、但现有记忆里还没有的内容，有就用 memory_write 补上。

- 完全按 memory_write 的规则判断。大多数对话都没有要记的，这时不要调用工具，直接回答“没有”。
- 用户不在场，不能问。和现有记忆矛盾、又分不清哪个对时，保留原来的，在那一条末尾加上“（待确认：……）”。
- episode 只记以后会回想的事，例如完成了什么、作了什么决定。
- “你”的回答只用来理解用户的意思，里面的内容不要记。

{before}# 新的对话

{new}"""

_running: set[asyncio.Task[None]] = set()


class _NoTools(Toolbox):
    async def schemas(self) -> list[dict[str, Any]]:
        return []


def tidy_later() -> None:
    """在当前的事件循环里开始整理，马上返回。"""
    task = asyncio.get_running_loop().create_task(tidy())
    _running.add(task)  # 事件循环只留弱引用，不存下来可能中途被回收
    task.add_done_callback(_running.discard)


def tidy_on_start() -> None:
    """补做上次没整理完的。上次是突然退出的话，占用还没过期，所以过一会儿再看一次。"""
    tidy_later()
    asyncio.get_running_loop().call_later(CLAIM_S, tidy_later)


async def settled(session_id: str) -> None:
    """等这个会话正在进行的整理结束，等太久就不等了。"""
    deadline = time.monotonic() + SETTLE_S
    while default_sessions().tidying(session_id) and time.monotonic() < deadline:
        await asyncio.sleep(0.1)


async def tidy() -> None:
    """整理全部还没整理的问答。同一个会话不会同时整理两次，中途新答完的留到下一批。"""
    sessions = default_sessions()
    while settings.MEMORY_TIDY and (turns := sessions.claim()):
        result = None
        try:
            async with asyncio.timeout(TIMEOUT_S):
                result = await _tidy(turns)
        except Exception as exc:
            logger.warning("这次没有整理成长期记忆，以后再试：%s: %s", type(exc).__name__, exc)
            return
        finally:
            sessions.tidied(turns, result)


async def _tidy(turns: list[Past]) -> dict[str, Any]:
    """返回改了哪些记忆，以及这次的用量。"""
    memory, branch = default_memory(), default_sessions().around(turns[-1].id)
    new = {turn.id for turn in turns}
    before = [turn for turn in branch if turn.id < turns[0].id][-BEFORE:]
    said = [(turn.date, turn.question) for turn in [*(turn for turn in branch if turn.id not in new), *turns]]
    tools = MemoryTools(memory, None, turns[0].session_id, said, origin="自动整理")
    prompt = PROMPT.format(before=f"# 前文，已经整理过\n\n{_text(before)}\n\n" if before else "", new=_text(turns))
    if trace.ENABLED:
        default_sessions().traced(turns[0].session_id)
    with trace.session(turns[0].session_id):
        run = await run_agent(prompt, _NoTools(), compaction=Compaction(strategy="none"), extras=[tools], thinking=models.DEFAULT)
    usage = {key: sum(step["usage"].get(key, 0) for step in run.steps) for key in ("input", "cached", "output")}
    logger.info("整理了 %d 轮，改了 %d 份记忆，%d 次请求，%s", len(turns), len(tools.changed), len(run.steps), usage)
    changes = [{"file": file, "before": first, "after": last} for file, (first, last) in tools.changed.items()]
    return {"changes": changes, "requests": len(run.steps), **usage}


def _text(turns: list[Past]) -> str:
    return "\n\n".join(f"[{turn.date}]\n用户：{turn.question}\n你：{turn.answer[:ANSWER_CHARS]}" for turn in turns)
