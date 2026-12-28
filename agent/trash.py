"""回收站：删除的会话和记忆保留 30 天，到期后在程序启动时彻底清除。只清除已经删除的，不碰其他数据。"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone

from agent.memory import default_memory
from agent.sessions import default_sessions
from agent.store import default_store

logger = logging.getLogger(__name__)

KEEP_DAYS = 30


def purge_session(session_id: str) -> None:
    """彻底删除一个会话：问答原文、搜索索引和归档的工具结果。从中提炼出的长期记忆不受影响。"""
    default_sessions().purge(session_id)  # 没有先删除的会话，在这里就会报错
    default_store().forget(session_id)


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
    except Exception as exc:
        logger.warning("回收站没有清理完：%s: %s", type(exc).__name__, exc)
