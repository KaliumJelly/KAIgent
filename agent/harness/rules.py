"""每个工具怎么执行：会不会写、动哪个文件、出错时重试几次、要不要用户同意。

其他 MCP 服务器的工具不知道会做什么，所以每次都问用户，一次一个，中断后也不重跑。用户在 mcp.json 的 readOnlyTools 里
写明只读的除外；服务器自己声明的只读不可信，不看。
"""
from __future__ import annotations

from typing import Any

from agent.harness.mcp import MCP_PREFIX, config, tool_name
from agent.harness.tools import files
from agent.runtime.executor import Rule


def _memory(arguments: dict[str, Any]) -> tuple[str, ...]:
    return "memory", str(arguments["file"])


class _Rules(dict[str, Rule]):
    """登记过的工具，加上按 mcp.json 算出来的 MCP 工具。不用先连上服务器，重启后也能知道哪些要确认。"""

    def get(self, name: str, default: Any = None) -> Any:
        if name in self or not name.startswith(MCP_PREFIX):
            return super().get(name, default)
        for server in config().servers:
            if name.startswith(tool_name(server.name, "")):
                if name in {tool_name(server.name, tool) for tool in server.read_only}:
                    return Rule(timeout_s=server.timeout)
                return _external(server.name, server.timeout)
        return _external(name, None)


def _external(server: str, timeout: float | None) -> Rule:
    return Rule(
        writes=True, target=lambda arguments: ("mcp", server), asks=lambda arguments: True, repeatable=False, timeout_s=timeout
    )


SEARCH = Rule(retry_delays_s=(1, 2, 4, 8))
RULES = _Rules({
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
})
