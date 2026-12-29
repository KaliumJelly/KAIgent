"""每个工具怎么执行：会不会写、动哪个文件、出错时重试几次、要不要用户同意。"""
from __future__ import annotations

from typing import Any

from agent.harness.tools import files
from agent.runtime.executor import Rule


def _memory(arguments: dict[str, Any]) -> tuple[str, ...]:
    return "memory", str(arguments["file"])


SEARCH = Rule(retry_delays_s=(1, 2, 4, 8))
RULES = {
    "web_search": SEARCH,
    "paper_search": SEARCH,
    "web_open": Rule(retry_delays_s=(1,)),  # 网址常常是模型猜的，不值得多等
    "paper_read": Rule(retry_delays_s=(1, 3)),
    "github_search": Rule(retry_delays_s=(1, 3)),
    "github_read": Rule(retry_delays_s=(1, 3)),
    "memory_read": Rule(target=_memory),
    "memory_write": Rule(writes=True, target=_memory),
    "memory_delete": Rule(writes=True, target=_memory),
    "file_read": Rule(target=files.target),
    "file_write": Rule(writes=True, target=files.target, asks=files.changes),
}
