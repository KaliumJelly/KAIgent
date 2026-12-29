import os

import pytest

# 测试不受本机 .env 影响：不导出 Trace，也不需要真实的 key。
os.environ["TRACE_ENABLED"] = "false"
os.environ["DS_API"] = "test"

from agent import chat, loop, settings, tidy, trash
from agent.memory import Memory
from agent.sessions import Sessions
from agent.store import Store


@pytest.fixture(autouse=True)
def memory_store(monkeypatch, tmp_path):
    """不写本机的数据库和长期记忆。"""
    store = Store(":memory:")
    for module in (loop, chat, trash):
        monkeypatch.setattr(module, "default_store", lambda: store)
    sessions = Sessions(":memory:")
    memory = Memory(tmp_path / "memory", tmp_path / "memory.db")
    for module in (chat, tidy, trash):
        monkeypatch.setattr(module, "default_sessions", lambda: sessions)
        monkeypatch.setattr(module, "default_memory", lambda: memory)
    monkeypatch.setattr(settings, "FILES_DIR", tmp_path / "files")
    monkeypatch.setattr(settings, "MEMORY_TIDY", False)  # 要测的地方再打开
    return store
