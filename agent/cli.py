"""命令行：连续对话，回答过程中也能输入。

运行都交给 harness/runs.py，这里只管读输入和显示事件。输入行固定在最下面，正在写的那一行显示在它上面，写完一行就往上滚，
所以边输出边输入不会混在一起。标准库的 input() 做不到这一点，中文输入法的候选框也会被打乱，因此用 prompt_toolkit。
"""
from __future__ import annotations

import asyncio
import difflib
import json
import sys
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from agent.harness import images, knowledge, trash
from agent.harness.chat import NothingToResume
from agent.harness.commands import COMMAND, Ask, Notice, interpret, listed
from agent.harness.runs import APPROVAL, RUNNING, Conflict, Runs
from agent.harness.sessions import default_sessions
from agent.harness.tidy import tidy_on_start
from agent.harness.toolbox import Toolbox, open_toolbox
from agent.harness.tools import files
from agent.llm import models
from agent.runtime.control import Event

HELP = "输入 / 看命令。回答时直接输入是插话，以 + 开头是排队。Ctrl+C 停止回答，空闲时退出。"
CHOICES = {"y": "once", "a": "always", "n": "deny"}
SHOWN_ARGUMENTS = 100
SHOWN_CHANGE = 60  # 确认写入时最多显示几行


class Chat:
    """一个命令行窗口。write 显示完整的一行，live 显示正在写的那一行。"""

    def __init__(self, runs: Runs, toolbox: Toolbox, write: Callable[[str], None], live: Callable[[str], None] = lambda text: None):
        self._runs, self._toolbox, self._write, self._live = runs, toolbox, write, live
        self.session_id = uuid.uuid4().hex
        self.thinking: str | None = None
        self.state = "idle"
        self._run_id = ""
        self._line = ""  # 正在写的回答里，还没换行的部分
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
        except (Conflict, NothingToResume) as exc:
            self._write(str(exc))

    async def interrupt(self) -> bool:
        """Ctrl+C。正在回答时停下，返回 True；空闲时返回 False，表示退出。"""
        if self.state == "idle":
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
        said = await interpret(text, self._toolbox, self.thinking)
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
            self.session_id = uuid.uuid4().hex
        elif notice.action == "resume":
            await self._resume()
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

    async def _resume(self) -> None:
        """继续这个会话里没答完的；这是新会话时，回到最近的一个会话。"""
        sessions = default_sessions()
        if not sessions.load(self.session_id):
            recent = sessions.recent(1)
            if not recent:
                self._write("还没有以前的会话。")
                return
            self.session_id, title = recent[0]
            self._write(f"回到会话：{title}")
        turn = sessions.load(self.session_id)[-1]
        if turn.run:
            self._write("最后一个问题已经答完，可以接着问。")
            return
        self._write(f"继续：{turn.question}")
        await self._runs.resume(self.session_id, self.thinking)
        self._watch()

    async def _interrupt(self, text: str) -> None:
        """回答过程中的输入：命令、排队或者插话。"""
        queued = text.startswith("+")
        said = await self._interpret(text[1:].strip() if queued else text)
        if isinstance(said, Notice):
            if said.action in ("new", "resume"):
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
        if choice is None:
            self._write("先选 y、a 或 n；不想管它就按 Ctrl+C，再问别的。")
            return
        one = self._approval.pop(0)
        result = await self._runs.decide(self.session_id, one["step"], one["number"], choice)
        if result["waiting"]:
            # 选了“以后都允许”时，同一个工具的其他调用也不用再问
            left = await self._snapshot()
            self._approval = left["approval"]
            self._show_approval()
        else:
            self._approval, self.state = [], RUNNING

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
        async for event in self._runs.events(self.session_id):
            self._show(event)
        self.state = "idle"
        self._live("")

    def _show(self, event: Event) -> None:
        kind = event["type"]
        if kind == "snapshot":
            self._run_id = event["run"] or ""
            self._recap(event)
            self._text(event["text"])
            if event["approval"]:
                self._approval, self.state = event["approval"], APPROVAL
                self._show_approval()
        elif kind == "run_start":
            self._run_id, self.state = event["run"], RUNNING
            if event["seq"] == 1 and self._line == "":
                self._write(f"› {event['question']}")
        elif kind == "text":
            self._text(event["text"])
        elif kind == "thinking":
            self._live(self._line or "思考中…")
        elif kind == "restart":
            self._line = ""
            self._write("  连接断开，重新生成。")
        elif kind == "tool_start":
            self._end_line()
            self._unseen.pop((event["step"], event["number"]), None)
            self._tool(event)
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
            self._end_line()
            if event["reason"] == "error":
                self._write(f"运行失败：{event['error']}。输入 /resume 可以继续。")
            elif event["reason"] in ("step_limit", "context_limit", "length"):
                self._write(f"（没有查完就结束了，原因：{event['reason']}）")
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
        *whole, self._line = (self._line + text).split("\n")
        for line in whole:
            self._write(line)
        self._live(self._line)

    def _end_line(self) -> None:
        if self._line:
            self._write(self._line)
        self._line = ""
        self._live("")

    def _show_approval(self) -> None:
        if self._approval:
            for line in describe(self._approval[0]):
                self._write(line)
            self._write("允许吗？y 这一次，a 以后都允许，n 不允许")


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


async def talk(chat: Chat, read: Callable[[], Awaitable[str]]) -> None:
    """一直读输入，直到用户退出。read 遇到 Ctrl+C 抛出 KeyboardInterrupt，输入结束抛出 EOFError。"""
    while True:
        try:
            text = await read()
        except KeyboardInterrupt:
            if not await chat.interrupt():
                return
            continue
        except EOFError:
            await chat.quiet()  # 输入是从文件来的，等最后一个问题答完
            return
        await chat.enter(text)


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
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.patch_stdout import patch_stdout

    tail = ""

    class Commands(Completer):
        def get_completions(self, document: Any, event: Any) -> Any:
            typed = document.text_before_cursor
            if typed.startswith("/") and " " not in typed:
                for name, text in listed(toolbox).items():
                    if name.startswith(typed[1:].lower()):
                        yield Completion(f"/{name} ", -len(typed), display=f"/{name}", display_meta=text)

    def live(text: str) -> None:
        nonlocal tail
        tail = text
        session.app.invalidate()

    keys = KeyBindings()

    @keys.add("c-c")
    def _(event: Any) -> None:
        if event.current_buffer.text and chat.state == "idle":
            event.current_buffer.reset()  # 先清掉打了一半的字
        else:
            event.app.exit(exception=KeyboardInterrupt, style="class:aborting")

    session: PromptSession[str] = PromptSession(
        lambda: [("", f"{tail}\n" if tail else ""), ("bold", "› ")], completer=Commands(), complete_while_typing=True, key_bindings=keys
    )
    with patch_stdout(raw=True):
        chat = Chat(runs, toolbox, print, live)
        print("正在连接工具…")
        await toolbox.schemas()
        _greet(print, toolbox)
        await talk(chat, session.prompt_async)
        await chat.close()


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
