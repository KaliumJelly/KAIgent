import os

import pytest

# 测试不受本机 .env 影响：不导出 Trace，也不需要真实的 key。
os.environ["TRACE_ENABLED"] = "false"
os.environ["DS_API"] = "test"

from agent import loop
from agent.sessions import Sessions
from agent.store import Store
from api import server


@pytest.fixture(autouse=True)
def memory_store(monkeypatch):
    """不写本机的数据库。"""
    store = Store(":memory:")
    monkeypatch.setattr(loop, "default_store", lambda: store)
    sessions = Sessions(":memory:")
    monkeypatch.setattr(server, "default_sessions", lambda: sessions)
    return store
