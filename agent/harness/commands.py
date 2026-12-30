"""“/”开头的命令，网页、API 和命令行共用。

重名时内置命令优先，其次是 skill，最后是 MCP 服务器。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from agent.harness import memory, permission
from agent.harness.runner import COMPACT_COMMAND
from agent.harness.toolbox import Toolbox
from agent.llm import models

# 名称后面是空白或者结束。/home/user 这样的路径里还有 /，不算命令。
COMMAND = re.compile(r"/([^\s/]*)(?:\s+(.*))?", re.S)
BUILTIN = {
    "compact": "压缩这个会话的上下文",
    "model": "看有哪些模型，或者换一个：/model 名称",
    "think": "看或者换思考等级：/think high",
    "mode": "看或者换写文件的授权模式：/mode auto 直接写，/mode manual 先问你",
    "kb": "管理知识库：/kb 列出，/kb add 文件路径，/kb remove 名称",
    "image": "带图片提问：/image 图片路径 问题",
    "memory": "看长期记忆：/memory 列出，/memory 名称 看内容",
    "new": "开始新会话",
    "resume": "继续没有答完的问题；命令行里还可以列出和打开以前的会话",
    "exit": "退出命令行",
    "help": "列出全部命令，只输入 / 也可以",
}

MODES = {
    permission.AUTO: "写文件不再问你。外部 MCP 工具不包括在内，仍然每次都问",
    permission.MANUAL: "写文件前都先问你，以前选的“以后都允许”也作废",
}


@dataclass(frozen=True)
class Ask:
    """交给模型的问题，是用户的原话。以 skill 或 MCP 名称开头的，开始回答时由 expand 展开。"""

    question: str


@dataclass(frozen=True)
class Notice:
    """不用问模型，直接告诉用户。action 是还要由入口做的事：new、exit、think（value 是等级）、mode（value 是模式），
    或者 resume、kb、image（value 是后面的内容，kb 和 image 交给 knowledge.command 和 images.parse）。"""

    text: str
    action: str | None = None
    value: str | None = None


async def interpret(text: str, toolbox: Toolbox, thinking: str | None = None, mode: str | None = None) -> Ask | Notice:
    """thinking 和 mode 是这个会话现在的思考等级和授权模式。mode 不填，说明这个入口不能换模式。"""
    found = COMMAND.fullmatch(text.strip())
    if not found:
        return Ask(text)
    name, rest = found[1].lower(), (found[2] or "").strip()
    if name in ("", "help"):
        return Notice(overview(toolbox))
    if name == "compact":
        return Ask(COMPACT_COMMAND)
    if name == "new":
        return Notice("开始新会话。", "new")
    if name == "resume":
        return Notice("继续没有答完的问题。", "resume", rest)
    if name == "exit":
        return Notice("这里不用退出，/exit 只用于命令行。", "exit")
    if name == "memory":
        return Notice(memory.show(memory.default_memory(), rest))
    if name == "mode":
        return _mode(rest, mode)
    if name == "kb":
        return Notice("", "kb", rest)
    if name == "image":
        return Notice("这里不能用 /image，图片要在命令行里或者通过 API 上传。", "image", rest)
    if name == "model":
        return _model(rest)
    if name == "think":
        return _think(rest, thinking)
    if any(skill.name == name for skill in toolbox.skills):
        return Ask(text)
    server = next((one for one in toolbox.servers if one.name.lower() == name), None)
    if server and server.error:
        await server.refresh()  # 上次没连上，可能现在已经好了
    if server and not server.error:
        return Ask(text) if rest else Notice(f"{server.name} 有这些工具：{'、'.join(server.tools)}。用法：/{server.name} 问题")
    if server:
        return Notice(f"MCP 服务器 {server.name} 现在用不了：{server.error}")
    if off := next((one for one in toolbox.off if one.lower() == name), None):
        return Notice(f"MCP 服务器 {off} 没有启用。在 mcp.json 里把它的 enabled 改成 true，再重启。")
    return Notice(f"没有 /{found[1]} 这个命令，没有发给模型。输入 / 看全部命令；如果不是命令，换个开头再发。")


def expand(question: str, toolbox: Toolbox) -> str:
    """/skill名 和 /MCP名 开头的问题，换成给模型看的内容。其他的不变。"""
    found = COMMAND.fullmatch(question.strip())
    if not found or found[1].lower() in ("", *BUILTIN):
        return question
    name, rest = found[1].lower(), (found[2] or "").strip()
    if skill := next((one for one in toolbox.skills if one.name == name), None):
        asked = rest or "按这个 skill 的说明开始。"
        return f"（用户指定用 skill {skill.name}，下面是它的说明，照着做。）\n\n{skill.text()}\n\n（说明到此结束，下面是用户的问题。）\n\n{asked}"
    if server := next((one for one in toolbox.servers if one.name.lower() == name and one.tools), None):
        return f"（用户指定这个问题优先用 {server.name} 的工具：{'、'.join(server.tools)}。）\n\n{rest}"
    return question


def listed(toolbox: Toolbox) -> dict[str, str]:
    """全部命令和说明，重名的只留优先的。"""
    found = dict(BUILTIN)
    for skill in toolbox.skills:
        found.setdefault(skill.name, f"skill：{skill.description}")
    for server in toolbox.servers:
        state = f"（现在用不了：{server.error}）" if server.error else ""
        found.setdefault(server.name.lower(), f"MCP：{server.config.description or '优先用它的工具'}{state}")
    return found


def hidden(toolbox: Toolbox) -> list[str]:
    """因为重名用不了的命令。"""
    names = [*BUILTIN, *(skill.name for skill in toolbox.skills), *(server.name.lower() for server in toolbox.servers)]
    return sorted({name for name in names if names.count(name) > 1})


def overview(toolbox: Toolbox) -> str:
    lines = [f"/{name}  {_short(text)}" for name, text in listed(toolbox).items()]
    if clash := hidden(toolbox):
        lines.append(f"重名的只有前面的有效（内置命令、skill、MCP 的顺序）：{'、'.join(clash)}")
    return "\n".join(lines)


def _short(text: str, limit: int = 80) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _model(name: str) -> Notice:
    now, names = models.current(), models.names()
    if not name:
        return Notice(f"现在用 {now.name}（{now.model}）。可以换成：{'、'.join(names)}")
    try:
        chosen = models.load(name=name)
        chosen.key()
    except RuntimeError as exc:
        return Notice(f"没有换：{exc}")
    models.use(chosen)
    return Notice(f"之后的问题用 {chosen.name}（{chosen.model}），正在回答的不受影响。重启后恢复成配置里的。")


def _mode(wanted: str, now: str | None) -> Notice:
    if now is None:
        return Notice("这里不能用 /mode。命令行和 /runs 接口可以，网页在左边的“写文件”里换。")
    if not wanted:
        return Notice(f"现在是 {now.capitalize()}：{MODES[now]}。用 /mode auto 或 /mode manual 换。")
    if (wanted := wanted.lower()) not in MODES:
        return Notice(f"没有换：没有 {wanted} 这个模式，只有 auto 和 manual。")
    return Notice(f"这个会话换成 {wanted.capitalize()}：{MODES[wanted]}。", "mode", wanted)


def _think(level: str, now: str | None) -> Notice:
    model = models.current()
    supported = "、".join((models.DEFAULT, *(one for one in models.LEVELS if one in model.thinking)))
    if not level:
        return Notice(f"现在是 {model.level(now)}。{model.name} 支持：{supported}")
    level = level.lower()
    try:
        used = model.level(level)
    except ValueError as exc:
        return Notice(f"没有换：{exc}")
    note = "" if used == level else f"（{model.name} 不支持 {level}，用最接近的）"
    return Notice(f"之后的问题用思考等级 {used}{note}。", "think", used)
