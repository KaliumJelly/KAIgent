import os

import pytest

# 测试不受本机 .env 影响：不导出 Trace，也不需要真实的 key。
os.environ["TRACE_ENABLED"] = "false"
os.environ["DS_API"] = "test"

from agent import chat, loop
from agent.memory import Memory
from agent.sessions import Sessions
from agent.store import Store


@pytest.fixture(autouse=True)
def memory_store(monkeypatch, tmp_path):
    """不写本机的数据库和长期记忆。"""
    store = Store(":memory:")
    monkeypatch.setattr(loop, "default_store", lambda: store)
    sessions = Sessions(":memory:")
    monkeypatch.setattr(chat, "default_sessions", lambda: sessions)
    memory = Memory(tmp_path / "memory", tmp_path / "memory.db")
    monkeypatch.setattr(chat, "default_memory", lambda: memory)
    return store
