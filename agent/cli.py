"""命令行：连续对话，回答过程中也能输入。

运行都交给 harness/runs.py，这里只管处理输入和显示事件。真实终端里怎么显示见 terminal.py；用管道或重定向时输出原始文本。
"""
from __future__ import annotations

import asyncio
import difflib
import json
import logging
import re
import sys
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any

from agent import markdown, settings
from agent.harness import images, knowledge, permission, trash
from agent.harness.chat import NothingToResume, SessionDeleted
from agent.harness.commands import COMMAND, Ask, Notice, interpret, listed
from agent.harness.runs import APPROVAL, IDLE, RUNNING, Conflict, Runs
from agent.harness.sessions import Recent, default_sessions
from agent.harness.tidy import tidy_on_start
from agent.harness.toolbox import Toolbox, open_toolbox
from agent.harness.tools import files
from agent.llm import models
from agent.runtime.control import Event

logger = logging.getLogger(__name__)

HELP = "输入 / 看命令。回答时直接输入是插话，以 + 开头是排队。Ctrl+J 换行，Ctrl+C 停止回答，空闲时退出。"
CHOICES = {"y": "once", "a": "always", "n": "deny"}
SHOWN_ARGUMENTS = 100
SHOWN_CHANGE = 60  # 确认写入时最多显示几行
RECENT = 10  # /resume 列出几个会话
AFTER_BLANK = re.compile(r"\n[ \t]*\n.{0,20}\Z")  # 空行后面刚开始写，这时才看得出上一个列表是不是写完了
PATIENCE_S = 0.3  # 命令这么久还没处理完，就先让用户接着输入


class Chat:
    """一个命令行窗口。write 显示完整的一行，live 显示正在写的部分。
    block 显示写完的一块 Markdown；不填就不排版，每写完一行原样显示。"""

    def __init__(
        self,
        runs: Runs,
        toolbox: Toolbox,
        write: Callable[[str], None],
        live: Callable[[str], None] = lambda text: None,
        block: Callable[[str], None] | None = None,
    ):
        self._runs, self._toolbox, self._write, self._live, self._block = runs, toolbox, write, live, block
        self.session_id = uuid.uuid4().hex
        self.thinking: str | None = None
        self.mode = permission.MANUAL
        self.used: int | None = None  # 最近一次请求用了多少上下文
        self.state = IDLE
        self.leaving = False  # 用户要退出
        self._found: list[Recent] = []  # 上次列出的会话，/resume 序号 按它来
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
            self._write(str(exc))
        except Exception as exc:  # 一条命令出错，不能让整个程序退出
            logger.error("处理输入时出错", exc_info=exc)
            self._write(f"没有做成：{type(exc).__name__}: {exc}")

    def say(self, text: str) -> None:
        self._write(text)

    def status(self) -> list[str]:
        """状态栏：模型、思考等级、授权模式，以及上下文用了多少。"""
        model = models.current()
        if self._level[:2] != (model.name, self.thinking):  # 换成不支持这个等级的模型时，level 会记一条警告，不能每次刷新都调用
            self._level = (model.name, self.thinking, model.level(self.thinking))
        parts = [model.model, f"思考 {self._level[2]}", self.mode.capitalize()]
        if self.used:
            parts.append(f"上下文 {_short(self.used)} / {_short(model.window)}")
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
            self._write(f"  没有处理：{text}")
        self._write("已停止，查到的内容都在。输入 /resume 继续，或者直接问新的。")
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
        await self._runs.start(self.session_id, said.question, self.thinking)
        self._watch()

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
                task = asyncio.create_task(knowledge.follow(self._toolbox, job, lambda line: self._write(f"  知识库：{line}")))
                self._following.add(task)
                task.add_done_callback(self._following.discard)
            return
        self._write(notice.text)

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
        self._write(f"继续：{turns[-1].question}")
        self._watch()

    def _list(self) -> None:
        self._found = default_sessions().latest(RECENT)
        if not self._found:
            self._write("还没有以前的会话。")
            return
        self._write("最近的会话：")
        for number, one in enumerate(self._found, 1):
            note = {"stopped": "（没答完）", "running": "（正在回答）"}.get(one.state, "")
            here = "（当前）" if one.id == self.session_id else ""
            self._write(f"  {number:>2}  {one.at:%Y-%m-%d %H:%M}  {one.title}{note}{here}")
        self._write("输入 /resume 序号 打开。")

    async def _pick(self, number: str) -> None:
        """打开列表里的一个会话。序号按上次显示的列表算，之后有新会话也不会选错。"""
        if not self._found:
            self._list()
            return
        if not number.isdecimal() or not 0 < int(number) <= len(self._found):
            self._write(f"没有第 {number} 个，可以选 1 到 {len(self._found)}。输入 /resume 重新列出。")
            return
        chosen, sessions = self._found[int(number) - 1], default_sessions()
        turns = [] if sessions.is_deleted(chosen.id) else sessions.load(chosen.id)
        if not turns:
            self._write(f"会话“{chosen.title}”已经删除，打不开。")
            return
        self._open(chosen.id)
        self._write(f"打开会话：{chosen.title}\n")
        self._write(f"› {turns[-1].question}")
        if turns[-1].run:
            self._text(turns[-1].run.answer)
            self._end_line()
            self._write("")
        elif sessions.is_running(turns[-1].id):
            self._write("这个问题正在别的窗口里回答。")
        else:
            self._write("这个问题没有答完。输入 /resume 继续，或者直接问新的。")

    async def _interrupt(self, text: str) -> None:
        """回答过程中的输入：命令、排队或者插话。"""
        queued = text.startswith("+")
        said = await self._interpret(text[1:].strip() if queued else text)
        if isinstance(said, Notice):
            if said.action in ("new", "resume", "exit"):
                self._write("正在回答，先按 Ctrl+C 停止。")
            else:
                await self._notice(said)
        elif queued or COMMAND.fullmatch(text):  # 命令要从新问题开始，不能插话
            if said.question:
                place = await self._runs.queue(self.session_id, said.question, self.thinking)
                self._write(f"  排队第 {place['queued']} 个：{said.question}" if place["queued"] else "  已经答完，马上开始。")
                self._watch()
        else:
            self._runs.steer(self.session_id, self._run_id, said.question)
            self._write("  收到，等这一步做完就交给模型。")

    async def _decide(self, text: str) -> None:
        choice = CHOICES.get(text.lower())
        said = await self._interpret(text) if choice is None and COMMAND.fullmatch(text) else None
        if isinstance(said, Notice) and said.action not in ("new", "resume", "exit"):
            await self._notice(said)
            return
        if choice is None:
            self._write("先选 y、a 或 n；不想管它就按 Ctrl+C，再问别的。")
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
        finally:
            self.state = IDLE
            self._live("")

    def _show(self, event: Event) -> None:
        kind = event["type"]
        if kind == "snapshot":
            self._run_id = event["run"] or ""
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
            if event["seq"] == 1 and self._line == "":
                self._write(f"› {event['question']}")
        elif kind == "text":
            self._text(event["text"])
        elif kind == "thinking":
            self._live(self._line or "思考中…")
        elif kind == "restart":
            self._line, self._spaced = "", False
            self._write("  连接断开，重新生成，刚才这段作废。")
        elif kind == "tool_start":
            self._end_line()
            self._unseen.pop((event["step"], event["number"]), None)
            self._tool(event)
            self._measure()
            self._live("查资料中…")
        elif kind == "tool_end":
            if call := self._unseen.pop((event["step"], event["number"]), None):
                self._tool(call)
            self._failure(event)
        elif kind == "approval":
            self._end_line()
            self._approval, self.state = [*event["calls"]], APPROVAL
            self._live("")
            self._show_approval()
        elif kind == "steer":
            self._end_line()
            self._write(f"  插话已交给模型：{event['text']}")
        elif kind == "run_end":
            self._ended(event["reason"], event["error"])

    def _ended(self, reason: str | None, error: str | None = None) -> None:
        """一次运行结束了。reason 见 runtime/control.py，不知道原因时是空的。"""
        self._end_line()
        self._measure()
        if reason == "compact":  # 压缩的结果不是模型写的，没有正文事件
            turns = default_sessions().load(self.session_id)
            self._write(next(turn.run.answer for turn in reversed(turns) if turn.run and turn.run.stop_reason == "compact"))
        elif reason in ("error", None):
            self._write(f"{f'运行失败：{error}' if error else '停在半路，没有答完'}。输入 /resume 可以继续。")
        elif reason in ("step_limit", "context_limit", "length"):
            self._write(f"（没有查完就结束了，原因：{reason}）")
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
            self._write(f"  × {call['name']}：{' '.join(str(call['result']).split())[:200]}")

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
            self._write("允许吗？y 这一次，a 以后都允许，n 不允许")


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
        return [f"要使用 {call['name']}：", *_cut(text)]
    name, before, after = files.preview(arguments)
    if before is None:
        return [f"要新建文件 {name}，{len(after)} 字符：", *_cut(after.splitlines())]
    changes = [*difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)][2:]
    return [f"要修改文件 {name}，{len(before)} → {len(after)} 字符：", *_cut(changes)]


def _cut(lines: list[str]) -> list[str]:
    more = [f"    ……还有 {len(lines) - SHOWN_CHANGE} 行"] if len(lines) > SHOWN_CHANGE else []
    return [f"    {line}" for line in lines[:SHOWN_CHANGE]] + more


async def talk(chat: Chat, read: Callable[[], Awaitable[str]], patience: float | None = None) -> None:
    """一直读输入，直到用户退出。read 遇到 Ctrl+C 抛出 KeyboardInterrupt，输入结束抛出 EOFError。
    patience 是一条输入处理多久还没完，就先读下一条；不填就一直等。上传大文件、连接 MCP 服务器时会很久。"""
    doing: asyncio.Task[None] | None = None
    try:
        while not chat.leaving:
            try:
                text = await read()
            except KeyboardInterrupt:
                if doing and not doing.done():
                    doing.cancel()
                    await asyncio.wait({doing})
                    chat.say("已取消刚才的命令。")
                elif not await chat.interrupt():
                    return
                continue
            except EOFError:
                await chat.quiet()  # 输入是从文件来的，等最后一个问题答完
                return
            if doing and not doing.done():
                chat.say("上一条命令还没处理完，这条没有处理，按上键可以找回。按 Ctrl+C 取消上一条。")
                continue
            doing = asyncio.create_task(chat.enter(text))
            await asyncio.wait({doing}, timeout=patience)
    finally:
        if doing and not doing.done():
            doing.cancel()


async def main() -> None:
    models.current().key()  # 缺密钥时马上说明
    toolbox = open_toolbox()
    runs = Runs(toolbox)
    trash.clean()
    tidy_on_start()
    try:
        await (_terminal if sys.stdin.isatty() and sys.stdout.isatty() else _plain)(runs, toolbox)
    finally:
        await runs.close()
        await toolbox.close()


def _greet(write: Callable[[str], None], toolbox: Toolbox) -> None:
    write(f"KAIgent · {models.current().model}")
    write(HELP)
    if failed := [server.name for server in toolbox.servers if server.error]:
        write(f"现在用不了的 MCP 服务器：{'、'.join(failed)}，输入 / 看原因。")
    write("")


async def _terminal(runs: Runs, toolbox: Toolbox) -> None:
    from prompt_toolkit.patch_stdout import patch_stdout

    from agent.terminal import Terminal

    terminal = Terminal(lambda: listed(toolbox), lambda: chat.status(), lambda: chat.state == IDLE)
    chat = Chat(runs, toolbox, terminal.write, terminal.live, terminal.block)
    with patch_stdout(raw=True), _logged(terminal.write):
        terminal.write("正在连接工具…")
        await toolbox.schemas()
        _greet(terminal.write, toolbox)
        await talk(chat, terminal.read, PATIENCE_S)
        await chat.close()
        await terminal.close()


@contextmanager
def _logged(write: Callable[[str], None]) -> Iterator[None]:
    """警告在屏幕上只显示一句话；完整的记录，包括出错的位置，写进 data/cli.log。"""

    class Screen(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno == logging.WARNING:  # 错误另外有说明
                loop.call_soon_threadsafe(write, f"  提示：{record.getMessage()}")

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
