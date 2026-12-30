"""写入前的授权。Auto 模式直接执行；Manual 模式先停下，等用户在页面上选 Deny、Allow Once 或 Always Allow。

等待时不占着程序：没有结果的调用留在进度里，用户选好以后从那里接着跑，所以关掉程序再回来也能选。
是否允许只看用户在页面上点了什么，不看模型或网页里写了什么。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.harness.mcp import MCP_PREFIX
from agent.harness.rules import RULES
from agent.harness.sessions import Sessions
from agent.runtime.executor import waiting

MANUAL, AUTO = "manual", "auto"
DENY, ONCE, ALWAYS = "deny", "once", "always"
ASK = "ask"
UNATTENDED = "unattended"  # API 和命令行没有地方确认


@dataclass
class Request:
    """一个等用户决定的调用。"""

    step: int
    number: int
    name: str
    arguments: str


class Permission:
    def __init__(self, sessions: Sessions, session_id: str, turn_id: int, attended: bool):
        """attended：有没有人能在页面上确认。"""
        self._sessions, self._session_id, self._turn_id, self._attended = sessions, session_id, turn_id, attended

    def __call__(self, step: int, number: int, name: str) -> str:
        """返回 auto、always、once、deny、ask 或 unattended。"""
        if choice := self._sessions.choice(self._turn_id, step, number):
            return choice
        if not self._attended:  # 没有人看着，会话是 Auto 也不写
            return UNATTENDED
        mode, always = self._sessions.permission(self._session_id)
        if mode == AUTO and not name.startswith(MCP_PREFIX):  # Auto 只管写文件，外部工具仍然要问
            return AUTO
        if name in always:
            return ALWAYS
        return ASK


def requests(sessions: Sessions, session_id: str, turn_id: int) -> list[Request]:
    """停下的问题里，正在等用户决定的调用。"""
    progress = sessions.progress(turn_id)
    calls: list[dict[str, Any]] = progress.run.messages[-1].get("tool_calls") or [] if progress else []
    functions, permit = [call["function"] for call in calls], Permission(sessions, session_id, turn_id, True)
    step = len(progress.run.steps) - 1 if progress else 0
    return [
        Request(step, number, functions[number]["name"], functions[number]["arguments"])
        for number in waiting(functions, progress.finished if progress else {}, RULES)
        if permit(step, number, functions[number]["name"]) == ASK
    ]


def choose(sessions: Sessions, session_id: str, turn_id: int, request: Request, choice: str) -> None:
    sessions.choose(turn_id, request.step, request.number, choice)
    if choice == ALWAYS:
        sessions.allow_always(session_id, request.name)
