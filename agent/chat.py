"""在一个会话里回答一个问题：接上以前的上下文，带上长期记忆和历史搜索，答完存下来。网页和 API 都用这一个入口。"""
from __future__ import annotations

import datetime
from collections.abc import Callable
from functools import partial

from agent.history import HistoryTools
from agent.loop import COMPACT_COMMAND, Event, Run, run_agent
from agent.memory import MemoryTools, default_memory
from agent.sessions import default_sessions, last_run
from agent.store import default_store
from agent.tidy import settled
from agent.toolbox import Toolbox


class SessionDeleted(ValueError):
    """这个会话在回收站里，要先恢复才能接着聊。"""


async def chat(session_id: str, question: str, toolbox: Toolbox, on_event: Callable[[Event], None] = lambda event: None) -> Run:
    sessions, memory = default_sessions(), default_memory()
    if sessions.is_deleted(session_id):
        raise SessionDeleted("这个会话已经删除，恢复后才能接着聊")
    turns = sessions.load(session_id)
    turn_id = sessions.start(session_id, question, turns[-1] if turns else None)
    previous = last_run(turns)
    said = [*((turn.date, turn.question) for turn in turns), (datetime.date.today().isoformat(), question)]
    remembered = MemoryTools(memory, sessions.memory(session_id), session_id, said, partial(settled, session_id))
    extras = [remembered, HistoryTools(sessions, session_id)]
    asked = question if question.strip() == COMPACT_COMMAND else question + remembered.notice()
    store = default_store().owned(session_id)
    run = await run_agent(
        asked, toolbox, previous.messages, on_event, store=store, token_scale=previous.token_scale, extras=extras
    )
    sessions.finish(turn_id, run)
    sessions.save_memory(session_id, remembered.state)
    return run
