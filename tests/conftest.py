import os

import pytest

# 测试不受本机 .env 影响：不导出 Trace，也不需要真实的 key。
os.environ["TRACE_ENABLED"] = "false"
os.environ["DS_API"] = "test"
os.environ["KAIGENT_MODEL"] = ""

from agent import prefs, settings
from agent.harness import chat, commands, images, mcp, runner, runs, tidy, trash
from agent.harness.memory import Memory
from agent.harness.sessions import Sessions
from agent.harness.store import Store
from agent.llm import models


@pytest.fixture(autouse=True)
def memory_store(monkeypatch, tmp_path):
    """不写本机的数据库和长期记忆。"""
    store = Store(":memory:")
    for module in (runner, chat, trash):
        monkeypatch.setattr(module, "default_store", lambda: store)
    sessions = Sessions(":memory:")
    pictures = images.Images(":memory:", tmp_path / "images")
    monkeypatch.setattr(images, "default_images", lambda: pictures)
    memory = Memory(tmp_path / "memory", tmp_path / "memory.db")
    for module in (chat, runs, tidy, trash):
        monkeypatch.setattr(module, "default_sessions", lambda: sessions)
    for module in (chat, tidy, trash, commands.memory):
        monkeypatch.setattr(module, "default_memory", lambda: memory)
    monkeypatch.setattr(models, "_current", None)  # 重新读配置，测试里换的模型不影响别的测试
    monkeypatch.setattr(settings, "MCP_FILE", tmp_path / "mcp.json")  # 不用本机的 MCP 和 skill
    monkeypatch.setattr(settings, "SKILLS_DIR", tmp_path / "skills")
    mcp.config.cache_clear()
    monkeypatch.setattr(settings, "FILES_DIR", tmp_path / "files")
    monkeypatch.setattr(prefs, "file", lambda: tmp_path / "settings.json")  # 不用本机的设置、自己接入的模型和密钥
    monkeypatch.setattr(prefs, "_known", {**prefs.DEFAULTS, "language": "zh"})
    monkeypatch.setattr(models, "own_file", lambda: tmp_path / "own_models.toml")
    monkeypatch.setattr(settings, "_registry", lambda name: "")
    monkeypatch.setattr(settings, "dotenv_values", lambda path: {})
    monkeypatch.setattr(settings, "MEMORY_TIDY", False)  # 要测的地方再打开
    return store
