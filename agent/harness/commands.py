"""“/”开头的命令，网页、API 和命令行共用。MCP 服务器和 skill 都在 /mcp 和 /skills 下面，不会和命令重名。"""
from __future__ import annotations

import re
from dataclasses import dataclass

from agent import prefs, settings
from agent.harness import memory, permission
from agent.harness.mcp import Server
from agent.harness.runner import COMPACT_COMMAND
from agent.harness.toolbox import Toolbox
from agent.i18n import later, listing, t
from agent.llm import models

# 名称后面是空白或者结束。/home/user 这样的路径里还有 /，不算命令。
COMMAND = re.compile(r"/([^\s/]*)(?:\s+(.*))?", re.S)
GROUPS = {
    later("对话"): {
        "new": later("开始新会话"),
        "resume": later("继续没答完的，或者打开以前的会话"),
        "compact": later("压缩这个会话的上下文"),
        "image": later("带图片提问：/image 图片路径 问题"),
    },
    later("模型和权限"): {
        "model": later("换模型，或者接入新模型"),
        "think": later("思考等级，例如 /think high"),
        "mode": later("写文件前要不要问你：/mode auto 或 /mode manual"),
    },
    later("工具和资料"): {
        "mcp": later("MCP 服务器：/mcp 名称 问题"),
        "skills": later("skill：/skills 名称 问题"),
        "kb": later("知识库里的资料：/kb add 文件路径"),
        "memory": later("看长期记忆"),
    },
    later("其他"): {
        "setting": later("设置，例如界面语言"),
        "help": later("列出全部命令"),
        "exit": later("退出"),
    },
}
BUILTIN = {name: text for group in GROUPS.values() for name, text in group.items()}
MODES = {
    permission.AUTO: later("写文件不再问你。外部 MCP 工具不包括在内，仍然每次都问"),
    permission.MANUAL: later("写文件前都先问你，以前选的“以后都允许”也作废"),
}
MODEL_ACTIONS = {
    "use": later("换成这个模型"),
    "add": later("接入新模型"),
    "edit": later("改自己接入的模型"),
    "remove": later("删掉自己接入的模型"),
}
DOCS = "docs/extensions.md"


@dataclass(frozen=True)
class Ask:
    """交给模型的问题，是用户的原话。/mcp 和 /skills 开头的，开始回答时由 expand 展开。"""

    question: str


@dataclass(frozen=True)
class Notice:
    """不用问模型，直接告诉用户。action 是还要由入口做的事：new、exit、think（value 是等级）、mode（value 是模式）、
    used（换了模型，value 是名称），或者 resume、kb、image（value 是后面的内容，kb 和 image 交给 knowledge.command 和 images.parse）。
    命令行可以打开菜单的：setting、model、mcp、skills；add、edit、remove 是改自己接入的模型，value 是名称。做不到的入口显示 text。"""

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
        return Notice(overview())
    if name == "compact":
        return Ask(COMPACT_COMMAND)
    if name == "new":
        return Notice(t("开始新会话。"), "new")
    if name == "resume":
        return Notice(t("继续没有答完的问题。"), "resume", rest)
    if name == "exit":
        return Notice(t("这里不用退出，/exit 只用于命令行。"), "exit")
    if name == "memory":
        return Notice(memory.show(memory.default_memory(), rest))
    if name == "mode":
        return _mode(rest, mode)
    if name == "kb":
        return Notice("", "kb", rest)
    if name == "image":
        return Notice(t("这里不能用 /image，图片要在命令行里或者通过 API 上传。"), "image", rest)
    if name == "model":
        return _model(rest)
    if name == "think":
        return _think(rest, thinking)
    if name == "setting":
        return _setting(rest)
    if name == "mcp":
        return await _mcp(text, rest, toolbox)
    if name == "skills":
        return _skills(text, rest, toolbox)
    return Notice(t("没有 /{name} 这个命令，没有发给模型。输入 / 看全部命令；如果不是命令，换个开头再发。", name=found[1]))


def expand(question: str, toolbox: Toolbox) -> str:
    """“/skills 名称”和“/mcp 名称”开头的问题，换成给模型看的内容。其他的不变。"""
    found = COMMAND.fullmatch(question.strip())
    if not found or found[1].lower() not in ("mcp", "skills"):
        return question
    name, rest = _first(found[2] or "")
    if found[1].lower() == "skills":
        if skill := next((one for one in toolbox.skills if one.name == name.lower()), None):
            asked = rest or "按这个 skill 的说明开始。"
            return f"（用户指定用 skill {skill.name}，下面是它的说明，照着做。）\n\n{skill.text()}\n\n（说明到此结束，下面是用户的问题。）\n\n{asked}"
    elif (server := _server(name, toolbox)) and server.tools:
        return f"（用户指定这个问题优先用 {server.name} 的工具：{'、'.join(server.tools)}。）\n\n{rest}"
    return question


def listed() -> dict[str, str]:
    """全部命令和说明。"""
    return {name: t(text) for name, text in BUILTIN.items()}


def options(typed: str, toolbox: Toolbox, named: bool = False) -> dict[str, str]:
    """正在输入的命令，接下来可以填什么：整个词和说明。typed 是光标前的内容。
    named 是在说明前面加上这个词，给菜单用。"""
    if not typed.startswith("/") or "\n" in typed:
        return {}
    *before, last = re.split(r"\s+", typed)
    found = _choices([word.lower() for word in before], toolbox)
    found = {word: text for word, text in found.items() if word.lower().startswith(last.lower())}
    return {word: f"{word}  {_short(text)}" for word, text in found.items()} if named else found


def _choices(before: list[str], toolbox: Toolbox) -> dict[str, str]:
    """前面几个词确定以后，下一个词有哪些选择。"""
    match before:
        case []:
            return {f"/{name}": text for name, text in listed().items()}
        case ["/model"]:
            return {**{name: "" for name in models.names()}, **{name: t(text) for name, text in MODEL_ACTIONS.items()}}
        case ["/model", "use"]:
            return {name: "" for name in models.names()}
        case ["/model", "edit" | "remove"]:
            return {name: "" for name in models.names() if models.is_own(name)}
        case ["/think"]:
            return {name: "" for name in _levels()}
        case ["/mode"]:
            return {name: t(text) for name, text in MODES.items()}
        case ["/kb"]:
            return {"add": t("添加一份资料"), "remove": t("删除自己上传的资料"), "list": t("列出资料和进度")}
        case ["/setting"]:
            return {"language": t("界面语言")}
        case ["/setting", "language"]:
            return dict(prefs.LANGUAGES)
        case ["/mcp"]:
            return {server.name: _state(server) for server in toolbox.servers}
        case ["/skills"]:
            return {skill.name: skill.description for skill in toolbox.skills}
        case ["/memory"]:
            return {file.removesuffix(".md"): "" for file in memory.default_memory().files()}
    return {}


def overview() -> str:
    lines = []
    for title, group in GROUPS.items():
        lines += [t(title), *(f"  /{name:<8} {t(text)}" for name, text in group.items())]
    return "\n".join(lines)


def _first(text: str) -> tuple[str, str]:
    """第一个词，和后面的内容。"""
    name, *rest = text.strip().split(None, 1) or [""]
    return name, rest[0].strip() if rest else ""


def _short(text: str, limit: int = 80) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


# ---- MCP 和 skill


def _server(name: str, toolbox: Toolbox) -> Server | None:
    return next((one for one in toolbox.servers if one.name.lower() == name.lower()), None)


def _state(server: Server) -> str:
    if server.error:
        return t("用不了：{error}", error=_short(t(server.error)))
    return t("可用，{count} 个工具", count=len(server.tools))


async def _mcp(text: str, rest: str, toolbox: Toolbox) -> Ask | Notice:
    name, question = _first(rest)
    if not name:
        lines = [f"  {one.name}  {_state(one)}" + (f"  {_short(one.config.description)}" if one.config.description else "") for one in toolbox.servers]
        lines += [f"  {one}  {t('没有启用')}" for one in toolbox.off]
        if not lines:
            return Notice(t("还没有接入 MCP 服务器。怎么加见 {docs}。", docs=DOCS))
        return Notice("\n".join([t("MCP 服务器："), *lines, t("/mcp 名称 看工具，/mcp 名称 问题 优先用它的工具。")]), "mcp")
    server = _server(name, toolbox)
    if server and server.error:
        await server.refresh()  # 上次没连上，可能现在已经好了
    if server and server.error:
        return Notice(t("MCP 服务器 {name} 现在用不了：{error}", name=server.name, error=t(server.error)))
    if server:
        return Ask(text) if question else Notice("\n".join([t("{name} 有这些工具：", name=server.name), *(f"  {tool}" for tool in server.tools)]))
    if off := next((one for one in toolbox.off if one.lower() == name.lower()), None):
        return Notice(t("MCP 服务器 {name} 没有启用。在 mcp.json 里把它的 enabled 改成 true，再重启。", name=off))
    return Notice(t("没有 MCP 服务器 {name}。输入 /mcp 看有哪些。", name=name))


def _skills(text: str, rest: str, toolbox: Toolbox) -> Ask | Notice:
    name, _ = _first(rest)
    if name and any(skill.name == name.lower() for skill in toolbox.skills):
        return Ask(text)
    if name:
        return Notice(t("没有 skill {name}。输入 /skills 看有哪些。", name=name))
    if not toolbox.skills:
        return Notice(t("还没有 skill。怎么加见 {docs}。", docs=DOCS))
    lines = [f"  {skill.name}  {_short(skill.description)}" for skill in toolbox.skills]
    return Notice("\n".join(["skill" + t("："), *lines, t("用 /skills 名称 问题 来使用。")]), "skills")


# ---- 设置和模型


def _setting(rest: str) -> Notice:
    name, value = _first(rest.lower())
    now = prefs.load()["language"]
    if not name:
        text = t("界面语言：{now}。用 /setting language en 或 /setting language zh 换。", now=prefs.LANGUAGES[now])
        return Notice(text, "setting")
    if name != "language":
        return Notice(t("没有 {name} 这个设置，现在只有 language。", name=name))
    if value not in prefs.LANGUAGES:
        return Notice(t("界面语言只能是 en 或 zh。"))
    prefs.save("language", value)
    return Notice(t("界面语言换成 {now}。", now=prefs.LANGUAGES[value]))


def _model(rest: str) -> Notice:
    action, name = _first(rest)
    if not action:
        now = models.current()
        lines = [f"  {describe(one)}" for one in models.names()]
        lines.append(t("/model 名称 换模型，/model add 接入新模型。"))
        return Notice("\n".join([t("现在用 {name}（{model}）。全部模型：", name=now.name, model=now.model), *lines]), "model")
    if action in ("add", "edit", "remove"):
        if action != "add" and not name:
            return Notice(t("要写上模型的名称：/model {action} 名称", action=action))
        if name and action != "add" and not models.is_own(name):
            return Notice(t("只能改自己接入的模型，{name} 不是。", name=name))
        text = t("要在命令行的窗口里做，或者直接改 {file}。", file=models.own_file())
        return Notice(text, action, name)
    return _use(name if action == "use" and name else action)


def _use(name: str) -> Notice:
    try:
        chosen = models.load(name=name)
        settings.refresh(chosen.key_env)
        chosen.key()
    except RuntimeError as exc:
        return Notice(t("没有换：{error}", error=exc))
    models.use(chosen)
    return Notice(t("之后的问题用 {name}（{model}），正在回答的不受影响。", name=chosen.name, model=chosen.model), "used", chosen.name)


def describe(name: str) -> str:
    """列表里的一个模型：名称、模型名，以及现在用的、缺密钥的。"""
    try:
        model = models.load(name=name)
    except RuntimeError as exc:
        return f"{name}  {exc}"
    notes = [t("正在用")] if name == models.current().name else []
    if not settings.refresh(model.key_env):
        notes.append(t("没有设置 {key}", key=model.key_env))
    return f"{name}  {model.model}" + (f"  ({listing(notes)})" if notes else "")


def _levels() -> list[str]:
    return [models.DEFAULT, *(one for one in models.LEVELS if one in models.current().thinking)]


def _mode(wanted: str, now: str | None) -> Notice:
    if now is None:
        return Notice(t("这里不能用 /mode。命令行和 /runs 接口可以，网页在左边的“写文件”里换。"))
    if not wanted:
        return Notice(t("现在是 {mode}：{about}。用 /mode auto 或 /mode manual 换。", mode=now.capitalize(), about=t(MODES[now])))
    if (wanted := wanted.lower()) not in MODES:
        return Notice(t("没有换：没有 {mode} 这个模式，只有 auto 和 manual。", mode=wanted))
    return Notice(t("这个会话换成 {mode}：{about}。", mode=wanted.capitalize(), about=t(MODES[wanted])), "mode", wanted)


def _think(level: str, now: str | None) -> Notice:
    model = models.current()
    if not level:
        return Notice(t("现在是 {level}。{model} 支持：{levels}", level=model.level(now), model=model.name, levels=listing(_levels())))
    level = level.lower()
    try:
        used = model.level(level)
    except ValueError as exc:
        return Notice(t("没有换：{error}", error=exc))
    note = "" if used == level else t("（{model} 不支持 {level}，用最接近的）", model=model.name, level=level)
    return Notice(t("之后的问题用思考等级 {level}{note}。", level=used, note=note), "think", used)
