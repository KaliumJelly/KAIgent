"""回收站：删除的会话和记忆保留 30 天，到期后在程序启动时彻底清除。只清除已经删除的，不碰其他数据。"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone

import httpx

from agent import trace
from agent.harness import images
from agent.harness.memory import default_memory
from agent.harness.sessions import default_sessions
from agent.harness.store import default_store

logger = logging.getLogger(__name__)

KEEP_DAYS = 30


def purge_session(session_id: str) -> None:
    """彻底删除一个会话：问答原文、图片、搜索索引、归档的工具结果和 Phoenix 里的记录。从中提炼出的长期记忆不受影响。"""
    sessions, stored = default_sessions(), images.default_images()
    used = [id for id in stored.ids() if sessions.mentions(id)]
    sessions.purge(session_id)  # 没有先删除的会话，在这里就会报错
    for id in used:
        if not sessions.mentions(id):  # 别的会话还在用的留着
            stored.remove(id)
    default_store().forget(session_id)
    _forget_traces()


def _forget_traces() -> None:
    """删掉已经彻底删除的会话在 Phoenix 里的记录。Phoenix 没启动时，留到下次启动程序或下次删除时再删。"""
    for session_id in default_sessions().traces_to_forget():
        try:
            trace.forget(session_id)
        except httpx.HTTPError as exc:
            logger.warning("Phoenix 里的记录还没有删掉，下次再删：%s: %s", type(exc).__name__, exc)
            return
        default_sessions().trace_forgotten(session_id)


def days_left(deleted_at: str) -> int:
    """还能恢复几天，不满一天的算一天；已经到期、还没清除的是 0。"""
    left = datetime.fromisoformat(deleted_at) + timedelta(days=KEEP_DAYS) - datetime.now(timezone.utc)
    return max(math.ceil(left / timedelta(days=1)), 0)


def clean() -> None:
    """清除过期的，程序启动时调用。出错不影响启动，下次再清。"""
    limit = (datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)).isoformat(timespec="seconds")
    try:
        for session_id, _, deleted_at in default_sessions().deleted():
            if deleted_at < limit:
                purge_session(session_id)
        for file, _, deleted_at in default_memory().deleted():
            if deleted_at < limit:
                default_memory().purge(file)
        images.default_images().clean(default_sessions().mentions)
        _forget_traces()
    except Exception as exc:
        logger.warning("回收站没有清理完：%s: %s", type(exc).__name__, exc)
