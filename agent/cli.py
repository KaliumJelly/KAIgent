"""命令行：连续对话，回答过程中也能输入。

运行都交给 harness/runs.py，这里只管处理输入和显示事件。真实终端里怎么显示见 terminal.py；用管道或重定向时输出原始文本。
"""
from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any

from agent import dialogs, markdown, prefs, settings
from agent.harness import images, knowledge, permission, trash
from agent.harness.chat import NothingToResume, SessionDeleted
from agent.harness.commands import COMMAND, Ask, Notice, interpret, options
from agent.harness.runner import COMPACT_COMMAND
from agent.harness.runs import APPROVAL, IDLE, RUNNING, Conflict, Runs
from agent.harness.sessions import Recent, default_sessions
from agent.harness.tidy import tidy_on_start
from agent.harness.toolbox import Toolbox, open_toolbox
from agent.harness.tools import files
from agent.i18n import later, listing, seconds, t
from agent.llm import models
from agent.runtime.control import Event
from agent.runtime.executor import REFUSED, UNKNOWN

logger = logging.getLogger(__name__)

HELP = later("输入 / 看命令。回答时直接输入是插话，以 + 开头是排队。Ctrl+J 换行，Ctrl+C 停止回答，空闲时退出。")
clock = time.monotonic
THINKING, TOOLS, WRITING, COMPACTING = later("思考中…"), later("使用工具中…"), later("回答中…"), later("压缩中…")
# 工具没有执行时的结果是写给模型看的，给用户换成一句话
NOT_DONE = {REFUSED["deny"]: later("你没有允许，没有执行"), UNKNOWN: later("没有等到结果，不知道有没有执行成功")}
FAILED = "工具调用失败："
CHOICES = {"y": "once", "a": "always", "n": "deny"}
SHOWN_ARGUMENTS = 100
SHOWN_CHANGE = 60  # 确认写入时最多显示几行
RECENT = 10  # /resume 列出几个会话
AFTER_BLANK = re.compile(r"\n[ \t]*\n.{0,20}\Z")  # 空行后面刚开始写，这时才看得出上一个列表是不是写完了
PATIENCE_S = 0.3  # 命令这么久还没处理完，就先让用户接着输入


class Chat:
    """一个命令行窗口。write 显示完整的一行，live 显示正在写的部分。
    block 显示写完的一块 Markdown；不填就不排版，每写完一行原样显示。
    doing 显示正在做什么和用时，note 显示不重要的一行。dialog 用来打开菜单，不填就只显示文字。"""

    def __init__(
        self,
        runs: Runs,
        toolbox: Toolbox,
        write: Callable[[str], None],
        live: Callable[[str], None] = lambda text: None,
        block: Callable[[str], None] | None = None,
        doing: Callable[[str], None] = lambda text: None,
        note: Callable[[str], None] = lambda text: None,
        dialog: dialogs.Dialog | None = None,
    ):
        self._runs, self._toolbox, self._write, self._live, self._block = runs, toolbox, write, live, block
        self.session_id = uuid.uuid4().hex
        self.thinking: str | None = None
        self.mode = permission.MANUAL
        self.used: int | None = None  # 最近一次请求用了多少上下文
        self.state = IDLE
        self.leaving = False  # 用户要退出
        self._found: list[Recent] = []  # 上次列出的会话，/resume 序号 按它来
        self._doing, self._note, self._dialog = doing, note, dialog
        self._work, self._since = "", 0.0  # 正在做什么，从什么时候开始
        self._ticking: asyncio.Task[None] | None = None
        self._using: set[tuple[int, int]] = set()  # 正在跑的工具
        self._run_id = ""
        self._line = ""  # 正在写的回答里，还没显示完整的部分
        self._spaced = False  # 下一块前面要不要空一行
        self._level: tuple[str, str | None, str] = ("", None, "")  # 状态栏里的思考等级，以及它是按哪个模型和选择算的
        self._approval: list[dict[str, Any]] = []
        self._unseen: dict[tuple[int, int], dict[str, Any]] = {}  # 开始看的时候已经在跑的工具
        self._watching: asyncio.Task[None] | None = None
        self._following: set[asyncio.Task[None]] = set()

    async def enter(self, text: str) -> None:
        """处理用户输入的一行。"""
        text = text.strip()
        if not text:
            return
        try:
            if self.state == APPROVAL:
                await self._decide(text)
            elif self.state == RUNNING:
                await self._interrupt(text)
            else:
                await self._ask(text)
        except (Conflict, NothingToResume, SessionDeleted) as exc:
            if self.state != RUNNING:
                self._stop_work()
            self._write(str(exc))
        except Exception as exc:  # 一条命令出错，不能让整个程序退出
            logger.error("处理输入时出错", exc_info=exc)
            self._stop_work()
            self._write(t("没有做成：{error}", error=f"{type(exc).__name__}: {exc}"))

    def say(self, text: str) -> None:
        self._write(text)

    def status(self) -> list[str]:
        """状态栏：模型、思考等级、授权模式，以及上下文用了多少。"""
        model = models.current()
        if self._level[:2] != (model.name, self.thinking):  # 换成不支持这个等级的模型时，level 会记一条警告，不能每次刷新都调用
            self._level = (model.name, self.thinking, model.level(self.thinking))
        parts = [model.model, t("思考 {level}", level=self._level[2]), self.mode.capitalize()]
        if self.used:
            parts.append(t("上下文 {used} / {window}", used=_short(self.used), window=_short(model.window)))
        return parts

    async def interrupt(self) -> bool:
        """Ctrl+C。正在回答时停下，返回 True；空闲时返回 False，表示退出。"""
        if self.state == IDLE:
            return False
        try:
            left = await self._runs.stop(self.session_id)
        except Conflict:  # 正好答完
            return True
        if self._watching:
            await self._watching  # 事件都显示完，状态变回空闲
        for text in (*left["steers"], *left["queued"]):
            self._write("  " + t("没有处理：{text}", text=text))
        self._write(t("已停止，查到的内容都在。输入 /resume 继续，或者直接问新的。"))
        return True

    async def quiet(self) -> None:
        """等到不在回答：答完了，或者等用户确认。"""
        while self.state == RUNNING:
            await asyncio.sleep(0.02)

    async def close(self) -> None:
        """不再显示知识库的进度，处理本身由 KAIStudy 接着做。"""
        for task in self._following:
            task.cancel()
        await asyncio.gather(*self._following, return_exceptions=True)

    async def _ask(self, text: str) -> None:
        said = await self._interpret(text)
        if isinstance(said, Notice):
            await self._notice(said)
            return
        self._start_work(COMPACTING if said.question == COMPACT_COMMAND else THINKING)
        await self._runs.start(self.session_id, said.question, self.thinking)
        self._watch()

    def _start_work(self, work: str) -> None:
        """换成在做另一件事，重新计时。已经在做的不变。"""
        if work == self._work:
            return
        self._work, self._since = work, clock()
        self._show_work()
        if self._ticking is None or self._ticking.done():
            self._ticking = asyncio.create_task(self._tick())

    def _stop_work(self) -> None:
        self._work = ""
        self._doing("")

    def _show_work(self) -> None:
        self._doing(f"{t(self._work)} {seconds(clock() - self._since)}")

    async def _tick(self) -> None:
        while self._work:
            await asyncio.sleep(1 - (clock() - self._since) % 1)
            if self._work:
                self._show_work()

    def _thought(self) -> None:
        """思考结束，留下用时；不到 1 秒的不留。"""
        if self._work == THINKING and (used := clock() - self._since) >= 1:
            self._note("  " + t("思考了 {time}", time=seconds(used)))

    async def _interpret(self, text: str) -> Ask | Notice:
        """/image 在这里读本机的图片，变成带图片的问题。"""
        said = await interpret(text, self._toolbox, self.thinking, self.mode)
        if isinstance(said, Ask) or said.action != "image":
            return said
        try:
            images.check_model()
            paths, question = images.parse(said.value)
            ready = [(path.name, *await asyncio.to_thread(images.prepare, images.read(path))) for path in paths]
            return Ask(images.ask(question, [images.default_images().add(*one) for one in ready]))
        except images.ImageError as exc:
            return Notice(str(exc))

    async def _notice(self, notice: Notice) -> None:
        if notice.action == "think":
            self.thinking = notice.value
        elif notice.action == "new":
            self._open(uuid.uuid4().hex)
        elif notice.action == "used":
            prefs.save("model", notice.value)
        elif self._dialog and notice.action in ("setting", "model", "mcp", "skills", "add", "edit", "remove"):
            await self._menu(self._dialog, notice)
            return
        elif notice.action == "exit":
            self.leaving = True
            return
        elif notice.action == "mode":
            await self._set_mode(notice)
            return
        elif notice.action == "resume":
            await (self._pick(notice.value) if notice.value else self._resume())
            return
        elif notice.action == "kb":
            text, job = await knowledge.command(notice.value, self._toolbox)
            self._write(text)
            if job:  # 处理要一会儿，进度在后台显示，不挡住对话
                task = asyncio.create_task(knowledge.follow(self._toolbox, job, lambda line: self._write("  " + t("知识库：{line}", line=line))))
                self._following.add(task)
                task.add_done_callback(self._following.discard)
            return
        self._write(notice.text)

    async def _menu(self, ui: dialogs.Dialog, notice: Notice) -> None:
        """打开菜单。选好以后和直接输入那条命令一样。"""
        action, following = notice.action, None
        if action == "setting":
            await dialogs.setting(ui)
        elif action == "model":
            following = await dialogs.model(ui)
        elif action == "remove":
            await dialogs.remove(ui, notice.value)
        elif action in ("add", "edit"):
            name = await dialogs.add(ui, notice.value if action == "edit" else "")
            following = name and f"/model use {name}"
        elif action == "mcp":
            names = [server.name for server in self._toolbox.servers]
            chosen = await ui.choose(t("MCP 服务器："), options("/mcp ", self._toolbox, True)) if names else self._write(notice.text)
            following = chosen and f"/mcp {chosen}"
        else:
            chosen = await ui.choose(t("用哪个 skill"), options("/skills ", self._toolbox, True))
            asked = chosen and await ui.ask(t("要它做什么？可以不填"))
            if asked is not None and chosen:
                text = f"/skills {chosen} {asked}".strip()
                self._write(f"› {text}")
                await self.enter(text)
            return
        if following:
            said = await self._interpret(following)
            if isinstance(said, Notice):
                await self._notice(said)

    def _open(self, session_id: str) -> None:
        """换到另一个会话。"""
        self.session_id = session_id
        self._measure()

    def _measure(self) -> None:
        """更新状态栏里会变的内容。"""
        sessions = default_sessions()
        usage, self.mode = sessions.usage(self.session_id), sessions.permission(self.session_id)[0]
        self.used = usage and usage["input"] + usage["output"]

    async def _set_mode(self, notice: Notice) -> None:
        going_on = self._runs.set_mode(self.session_id, notice.value)
        self.mode = notice.value
        self._write(notice.text)
        if going_on:  # 等着确认的写入都不用再问
            self._approval, self.state = [], RUNNING
        elif self.state == APPROVAL:
            await self._still_waiting()

    async def _resume(self) -> None:
        """继续这个会话里没答完的；没有的话，列出最近的会话。"""
        turns = default_sessions().load(self.session_id)
        if not turns or turns[-1].run:
            self._list()
            return
        await self._runs.resume(self.session_id, self.thinking)
        self._write(t("继续：{question}", question=turns[-1].question))
        self._start_work(THINKING)
        self._watch()

    def _list(self) -> None:
        self._found = default_sessions().latest(RECENT)
        if not self._found:
            self._write(t("还没有以前的会话。"))
            return
        self._write(t("最近的会话："))
        for number, one in enumerate(self._found, 1):
            note = {"stopped": t("（没答完）"), "running": t("（正在回答）")}.get(one.state, "")
            here = t("（当前）") if one.id == self.session_id else ""
            self._write(f"  {number:>2}  {one.at:%Y-%m-%d %H:%M}  {one.title}{note}{here}")
        self._write(t("输入 /resume 序号 打开。"))

    async def _pick(self, number: str) -> None:
        """打开列表里的一个会话。序号按上次显示的列表算，之后有新会话也不会选错。"""
        if not self._found:
            self._list()
            return
        if not number.isdecimal() or not 0 < int(number) <= len(self._found):
            self._write(t("没有第 {number} 个，可以选 1 到 {count}。输入 /resume 重新列出。", number=number, count=len(self._found)))
            return
        chosen, sessions = self._found[int(number) - 1], default_sessions()
        turns = [] if sessions.is_deleted(chosen.id) else sessions.load(chosen.id)
        if not turns:
            self._write(t("会话“{title}”已经删除，打不开。", title=chosen.title))
            return
        self._open(chosen.id)
        self._write(t("打开会话：{title}", title=chosen.title) + "\n")
        self._write(f"› {turns[-1].question}")
        if turns[-1].run:
            self._text(turns[-1].run.answer)
            self._end_line()
            self._write("")
        elif sessions.is_running(turns[-1].id):
            self._write(t("这个问题正在别的窗口里回答。"))
        else:
            self._write(t("这个问题没有答完。输入 /resume 继续，或者直接问新的。"))

    async def _interrupt(self, text: str) -> None:
        """回答过程中的输入：命令、排队或者插话。"""
        queued = text.startswith("+")
        said = await self._interpret(text[1:].strip() if queued else text)
        if isinstance(said, Notice):
            if said.action in ("new", "resume", "exit"):
                self._write(t("正在回答，先按 Ctrl+C 停止。"))
            else:
                await self._notice(said)
        elif queued or COMMAND.fullmatch(text):  # 命令要从新问题开始，不能插话
            if said.question:
                place = await self._runs.queue(self.session_id, said.question, self.thinking)
                queued_at = t("排队第 {number} 个：{question}", number=place["queued"], question=said.question)
                self._write("  " + (queued_at if place["queued"] else t("已经答完，马上开始。")))
                self._watch()
        else:
            self._runs.steer(self.session_id, self._run_id, said.question)
            self._write("  " + t("收到，等这一步做完就交给模型。"))

    async def _decide(self, text: str) -> None:
        choice = CHOICES.get(text.lower())
        said = await self._interpret(text) if choice is None and COMMAND.fullmatch(text) else None
        if isinstance(said, Notice) and said.action not in ("new", "resume", "exit"):
            await self._notice(said)
            return
        if choice is None:
            self._write(t("先选 y、a 或 n；不想管它就按 Ctrl+C，再问别的。"))
            return
        one = self._approval.pop(0)
        result = await self._runs.decide(self.session_id, one["step"], one["number"], choice)
        if result["waiting"]:
            await self._still_waiting()  # 选了“以后都允许”时，同一个工具的其他调用也不用再问
        else:
            self._approval, self.state = [], RUNNING

    async def _still_waiting(self) -> None:
        self._approval = (await self._snapshot())["approval"]
        self._show_approval()

    def _watch(self) -> None:
        self.state = RUNNING
        if self._watching is None or self._watching.done():
            self._watching = asyncio.create_task(self._show_all())

    async def _snapshot(self) -> Event:
        events = self._runs.events(self.session_id)
        try:
            return await anext(events)
        finally:
            await events.aclose()

    async def _show_all(self) -> None:
        try:
            async for event in self._runs.events(self.session_id):
                self._show(event)
        except Exception as exc:  # 只是没有显示出来，回答在后台照常进行，也都存下了
            logger.error("显示回答时出错", exc_info=exc)
            self._write(t("没有做成：{error}", error=f"{type(exc).__name__}: {exc}"))
        finally:
            self._stop_work()
            self.state = IDLE
            self._live("")

    def _show(self, event: Event) -> None:
        kind = event["type"]
        if kind == "snapshot":
            self._run_id, self._using = event["run"] or "", set()
            self._recap(event)
            self._text(event["text"])
            if event["state"] == IDLE:  # 还没开始看就结束了，后面没有事件
                self._ended(event["stop_reason"])
            if event["approval"]:
                self._approval, self.state = event["approval"], APPROVAL
                self._show_approval()
        elif kind == "run_start":
            self._run_id, self.state = event["run"], RUNNING
            self._measure()
            self._start_work(COMPACTING if event["question"] == COMPACT_COMMAND else THINKING)
            if event["seq"] == 1 and self._line == "":
                self._write(f"› {event['question']}")
        elif kind == "text":
            self._thought()
            self._start_work(WRITING)
            self._text(event["text"])
        elif kind == "thinking":
            self._start_work(THINKING)
        elif kind == "restart":
            self._line, self._spaced = "", False
            self._live("")
            self._write("  " + t("连接断开，重新生成，刚才这段作废。"))
            self._work = ""  # 重新计时
            self._start_work(THINKING)
        elif kind == "tool_start":
            self._end_line()
            self._thought()
            self._using.add((event["step"], event["number"]))
            self._start_work(TOOLS)
            self._unseen.pop((event["step"], event["number"]), None)
            self._tool(event)
            self._measure()
        elif kind == "tool_end":
            if call := self._unseen.pop((event["step"], event["number"]), None):
                self._tool(call)
            self._failure(event)
            self._using.discard((event["step"], event["number"]))
            if not self._using:  # 都跑完了，轮到模型
                self._start_work(THINKING)
        elif kind == "approval":
            self._end_line()
            self._thought()
            self._stop_work()
            self._approval, self.state = [*event["calls"]], APPROVAL
            self._live("")
            self._show_approval()
        elif kind == "steer":
            self._end_line()
            self._write("  " + t("插话已交给模型：{text}", text=event["text"]))
            self._start_work(THINKING)
        elif kind == "run_end":
            self._ended(event["reason"], event["error"])

    def _ended(self, reason: str | None, error: str | None = None) -> None:
        """一次运行结束了。reason 见 runtime/control.py，不知道原因时是空的。"""
        self._end_line()
        self._stop_work()
        self._measure()
        if reason == "compact":  # 压缩的结果不是模型写的，没有正文事件
            turns = default_sessions().load(self.session_id)
            self._write(next(turn.run.answer for turn in reversed(turns) if turn.run and turn.run.stop_reason == "compact"))
        elif reason in ("error", None):
            said = t("运行失败：{error}。", error=error) if error else t("停在半路，没有答完。")
            self._write(said + t("输入 /resume 可以继续。"))
        elif reason in ("step_limit", "context_limit", "length"):
            self._write(t("（没有查完就结束了，原因：{reason}）", reason=reason))
        self._write("")

    def _recap(self, snapshot: Event) -> None:
        """开始看之前已经完成的步骤：刚开始的一小段，或者继续以前没答完的。"""
        for at, step in enumerate(snapshot["steps"]):
            self._text(step["text"])
            self._end_line()
            last = snapshot["calls"] and at == len(snapshot["steps"]) - 1
            for call in [one["result"] for one in snapshot["calls"] if one["result"]] if last else step["tool_calls"]:
                self._tool(call)
                self._failure(call)
        # 最后一步还没有结果的：可能正在跑，也可能在等确认，等它的事件来了再显示
        self._unseen = {(one["step"], one["number"]): one for one in snapshot["calls"] if not one["result"]}

    def _tool(self, call: dict[str, Any]) -> None:
        arguments = " ".join(_plain_json(call["arguments"]).split())
        short = arguments if len(arguments) <= SHOWN_ARGUMENTS else arguments[:SHOWN_ARGUMENTS] + "…"
        self._write(f"  · {call['name']} {short}")

    def _failure(self, call: dict[str, Any]) -> None:
        if not call["ok"]:
            result = str(call["result"])
            why = t(NOT_DONE[result]) if result in NOT_DONE else " ".join(result.removeprefix(FAILED).split())[:200]
            self._write(f"  × {call['name']}{t('：')}{why}")

    def _text(self, text: str) -> None:
        if self._block is None:
            *whole, self._line = (self._line + text).split("\n")
            for line in whole:
                self._write(line)
        else:
            whole, self._line = [], self._line + text
            if "\n" in text or AFTER_BLANK.search(self._line):
                whole, self._line = markdown.split(self._line)
            for block in whole:
                self._show_block(block)
        self._live(self._line)

    def _show_block(self, block: str) -> None:
        if self._spaced:
            self._write("")
        self._block(block)
        self._spaced = True

    def _end_line(self) -> None:
        """正在写的部分到此为止。"""
        if self._block and self._line.strip():
            self._show_block(self._line)
        elif self._line and self._block is None:
            self._write(self._line)
        self._line, self._spaced = "", False
        self._live("")

    def _show_approval(self) -> None:
        if self._approval:
            for line in describe(self._approval[0]):
                self._write(line)
            self._write(t("允许吗？y 这一次，a 以后都允许，n 不允许"))


def _short(tokens: int) -> str:
    """1234 写成 1.2K，1000000 写成 1M。"""
    for size, unit in ((1_000_000, "M"), (1_000, "K")):
        if tokens >= size:
            return f"{tokens / size:.1f}".removesuffix(".0") + unit
    return str(tokens)


def _plain_json(arguments: str) -> str:
    """有的模型把中文写成 \\u 开头的编码，换回来才看得懂。"""
    try:
        return json.dumps(json.loads(arguments), ensure_ascii=False)
    except ValueError:
        return arguments


def describe(call: dict[str, Any]) -> list[str]:
    """等用户确认的操作：写文件显示改了什么，其他的显示参数。"""
    arguments = json.loads(call["arguments"] or "{}")
    if call["name"] != "file_write":
        text = json.dumps(arguments, ensure_ascii=False, indent=2).splitlines()
        return [t("要使用 {name}：", name=call["name"]), *_cut(text)]
    name, before, after = files.preview(arguments)
    if before is None:
        return [t("要新建文件 {name}，{size} 字符：", name=name, size=len(after)), *_cut(after.splitlines())]
    changes = [*difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)][2:]
    return [t("要修改文件 {name}，{before} → {after} 字符：", name=name, before=len(before), after=len(after)), *_cut(changes)]


def _cut(lines: list[str]) -> list[str]:
    more = ["    " + t("……还有 {count} 行", count=len(lines) - SHOWN_CHANGE)] if len(lines) > SHOWN_CHANGE else []
    return [f"    {line}" for line in lines[:SHOWN_CHANGE]] + more


async def talk(
    chat: Chat, read: Callable[[], Awaitable[str]], patience: float | None = None, asking: asyncio.Event | None = None
) -> None:
    """一直读输入，直到用户退出。read 遇到 Ctrl+C 抛出 KeyboardInterrupt，输入结束抛出 EOFError。
    patience 是一条输入处理多久还没完，就先读下一条；不填就一直等。上传大文件、连接 MCP 服务器时会很久。
    asking 说明这条命令打开了菜单，要马上接着读按键。"""
    doing: asyncio.Task[None] | None = None
    try:
        while not chat.leaving:
            try:
                text = await read()
            except KeyboardInterrupt:
                if doing and not doing.done():
                    doing.cancel()
                    await asyncio.wait({doing})
                elif not await chat.interrupt():
                    return
                continue
            except EOFError:
                await chat.quiet()  # 输入是从文件来的，等最后一个问题答完
                return
            if doing and not doing.done():
                chat.say(t("上一条命令还没处理完，这条没有处理，按上键可以找回。按 Ctrl+C 取消上一条。"))
                continue
            doing = asyncio.create_task(chat.enter(text))
            doing.add_done_callback(lambda task: chat.say(t("已取消。")) if task.cancelled() else None)
            opened = asyncio.create_task(asking.wait()) if asking else None
            await asyncio.wait({doing, opened} if opened else {doing}, timeout=patience, return_when=asyncio.FIRST_COMPLETED)
            if opened:
                opened.cancel()
    finally:
        if doing and not doing.done():
            doing.cancel()


async def main() -> None:
    problem = _last_model()
    models.current().key()  # 缺密钥时马上说明
    toolbox = open_toolbox()
    runs = Runs(toolbox)
    trash.clean()
    tidy_on_start()
    try:
        if sys.stdin.isatty() and sys.stdout.isatty():
            await _terminal(runs, toolbox, problem)
        else:
            await _plain(runs, toolbox)
    finally:
        await runs.close()
        await toolbox.close()


def _last_model() -> str:
    """接着用上次选的模型，环境变量 KAIGENT_MODEL 优先。用不了时换回配置里的，返回原因。"""
    name = prefs.load()["model"]
    if not name or os.getenv("KAIGENT_MODEL", "").strip():
        return ""
    try:
        chosen = models.load(name=name)
        settings.refresh(chosen.key_env)
        chosen.key()
    except RuntimeError as exc:
        return t("上次选的模型 {name} 用不了，换回默认的：{error}", name=name, error=exc)
    models.use(chosen)
    return ""


def _greet(write: Callable[[str], None], toolbox: Toolbox) -> None:
    write(f"KAIgent v{settings.VERSION} · {models.current().model}")
    write(t(HELP))
    if prefs.broken:
        write(t("{file} 读不出来，先用默认设置。", file=prefs.file()))
    if failed := [server.name for server in toolbox.servers if server.error]:
        write(t("现在用不了的 MCP 服务器：{names}，输入 /mcp 看原因。", names=listing(failed)))
    write("")


async def _terminal(runs: Runs, toolbox: Toolbox, problem: str) -> None:
    from prompt_toolkit.patch_stdout import patch_stdout

    from agent.terminal import Terminal

    terminal = Terminal(lambda typed: options(typed, toolbox), lambda: chat.status(), lambda: chat.state == IDLE)
    chat = Chat(runs, toolbox, terminal.write, terminal.live, terminal.block, terminal.doing, terminal.note, terminal)
    with patch_stdout(raw=True), _logged(terminal.write):
        terminal.write(t("正在连接工具…"))
        await toolbox.schemas()
        _greet(terminal.write, toolbox)
        if problem:
            terminal.write(problem)
        await talk(chat, terminal.read, PATIENCE_S, terminal.asking)
        await chat.close()
        await terminal.close()


@contextmanager
def _logged(write: Callable[[str], None]) -> Iterator[None]:
    """警告在屏幕上只显示一句话；完整的记录，包括出错的位置，写进 data/cli.log。"""

    class Screen(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno == logging.WARNING:  # 错误另外有说明
                text = t(str(record.msg))
                loop.call_soon_threadsafe(write, "  " + t("提示：{text}", text=text % record.args if record.args else text))

    loop = asyncio.get_running_loop()
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    screen, file = Screen(), logging.FileHandler(settings.DATA_DIR / "cli.log", encoding="utf-8", delay=True)
    file.setLevel(logging.WARNING)
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    ours, everything = logging.getLogger("agent"), logging.getLogger()
    ours.addHandler(screen)
    everything.addHandler(file)
    try:
        yield
    finally:
        ours.removeHandler(screen)
        everything.removeHandler(file)
        file.close()


async def _plain(runs: Runs, toolbox: Toolbox) -> None:
    """输入或输出不是终端，例如用管道时：一行一个问题，答完一个再读下一个。"""
    chat = Chat(runs, toolbox, lambda text: print(text, flush=True))
    await toolbox.schemas()

    async def read() -> str:
        await chat.quiet()
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            raise EOFError
        return line

    await talk(chat, read)
    await asyncio.gather(*chat._following)  # 用管道添加资料时，等它处理完
