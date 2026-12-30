"""真实终端里的显示和输入，用 prompt_toolkit。

最下面是输入行和状态栏，上面是正在写的那一块，写完就排好版往上滚。所以边输出边输入不会混在一起，中文输入法的候选框也不会被打乱。
菜单和一步步的填写也显示在输入行的位置，不另开窗口，后台的回答照常往上滚。
"""
from __future__ import annotations

import asyncio
import logging
import re
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.enums import DEFAULT_BUFFER
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from agent.i18n import t
from agent.markdown import render

logger = logging.getLogger(__name__)

# 网页和模型写的内容里可能有控制字符，会改掉屏幕上的字，例如让要确认的写入看起来是别的内容
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
KEPT_ROWS = 11  # 正在写的部分太长时只显示最后几行，至少给输入、菜单和状态栏留这么多行
STYLE = Style.from_dict({"bottom-toolbar": "noreverse ansibrightblack", "dim": "ansibrightblack", "chosen": "ansicyan bold"})
DIM, PLAIN = "\x1b[90m", "\x1b[0m"


def safe(text: str) -> str:
    return CONTROL.sub("", text)


def last_rows(text: str, width: int, rows: int) -> str:
    """按窗口宽度折行，只留最后几行。"""
    folded = [""]
    for line in text.expandtabs(4).split("\n")[-rows:]:
        used = 0
        for char in line:
            size = get_cwidth(char)
            if used + size > width:
                folded.append("")
                used = 0
            folded[-1] += char
            used += size
        folded.append("")
    return "\n".join(folded[:-1][-rows:])


def by_words(text: str, width: int) -> str:
    """英文太长时在空格处换行，不把一个词切成两半。中文，以及缩进的代码和文件内容，交给终端折行，复制时才不会多出换行。"""
    lines = []
    for line in text.split("\n"):
        if len(line) > width and not line.startswith("    ") and not re.search(r"[\u3000-\u9fff]", line):
            indent = line[: len(line) - len(line.lstrip())]
            lines += textwrap.wrap(line, width, subsequent_indent=indent, break_long_words=False, break_on_hyphens=False)
        else:
            lines.append(line)
    return "\n".join(lines)


def shortened(text: str, width: int) -> str:
    """只留一行，放不下的部分换成省略号。"""
    if get_cwidth(text) <= width:
        return text
    return last_rows(text, max(width - 1, 1), len(text)).split("\n")[0] + "…"


@dataclass
class _Question:
    """正在等用户选或者填的。options 是空的就是填一行。"""

    title: str
    options: dict[str, str]
    at: int = 0
    answer: asyncio.Future[str | None] = field(default_factory=lambda: asyncio.get_running_loop().create_future())


class Terminal:
    """write 显示一行，note 显示淡色的一行，block 显示写完的一块 Markdown，live 显示正在写的部分，doing 显示正在做什么。

    写完的内容和正在写的部分一起换，所以不会重复，也不会先消失一下再出现。choose 和 ask 见 dialogs.Dialog。
    """

    def __init__(self, options: Callable[[str], dict[str, str]], status: Callable[[], list[str]], idle: Callable[[], bool]):
        """options 按已经输入的内容给出接下来的选择，status 是状态栏的各项，idle 说明现在是不是没有在回答。"""
        self._idle = idle
        self._waiting: list[str] = []  # 写完了，还没显示
        self._tail = self._shown = ("", "")  # 正在写的部分和正在做什么，以及屏幕上的
        self._draft = ""  # 按 Ctrl+C 停止回答时，打了一半的字
        self._question: _Question | None = None
        self.asking = asyncio.Event()  # 正在等用户选或者填
        self._drawing: asyncio.Task[None] | None = None
        self._session: PromptSession[str] = PromptSession(
            self._prompt,
            multiline=True,
            prompt_continuation="  ",
            completer=_Options(lambda text: {} if self._question else options(text)),
            complete_while_typing=Condition(lambda: not self._question and bool(options(self._session.default_buffer.text))),
            key_bindings=self._keys(),
            bottom_toolbar=lambda: _joined(status(), self.width),
            style=STYLE,
        )
        self._session.app.min_redraw_interval = 0.03

    @property
    def width(self) -> int:
        return max(self._session.app.output.get_size().columns - 1, 1)

    def write(self, text: str) -> None:
        self._waiting.append(by_words(safe(text), self.width))
        self._refresh()

    def note(self, text: str) -> None:
        self._waiting.append(f"{DIM}{safe(text)}{PLAIN}")
        self._refresh()

    def block(self, text: str) -> None:
        text = safe(text)
        try:
            text = render(text, self.width)
        except Exception as exc:  # 排版出错时显示原文，不能让回答消失
            logger.error("这一块没有排版成功", exc_info=exc)
        self._waiting.append(text)
        self._refresh()

    def live(self, text: str) -> None:
        self._tail = safe(text), self._tail[1]
        self._refresh()

    def doing(self, text: str) -> None:
        self._tail = self._tail[0], text
        self._refresh()

    async def read(self) -> str:
        """读一次输入，可以有几行。Ctrl+C 抛出 KeyboardInterrupt，空闲时按 Ctrl+D 抛出 EOFError。"""
        draft, self._draft = self._draft, ""
        return await self._session.prompt_async(default=draft)

    async def choose(self, title: str, options: dict[str, str], chosen: str | None = None) -> str | None:
        return await self._answer(_Question(title, options, [*options].index(chosen) if chosen in options else 0), "")

    async def ask(self, title: str, text: str = "") -> str | None:
        return await self._answer(_Question(title, {}), text)

    async def _answer(self, question: _Question, text: str) -> str | None:
        buffer = self._session.default_buffer
        self._question = question
        if self._session.app.is_running:
            buffer.text, buffer.cursor_position = text, len(text)
        else:
            self._draft = text  # 输入行打开时填上
        self.asking.set()
        self._session.app.invalidate()
        try:
            return await question.answer
        finally:
            self._question = None
            self.asking.clear()
            buffer.reset()
            self._session.app.invalidate()

    async def close(self) -> None:
        """把还没显示的显示完。"""
        while self._drawing and not self._drawing.done():
            await self._drawing

    def _refresh(self) -> None:
        if self._drawing is None or self._drawing.done():
            self._drawing = asyncio.create_task(self._draw())

    async def _draw(self) -> None:
        while self._waiting:
            await run_in_terminal(self._print)
        if self._shown != self._tail:
            self._shown = self._tail
            self._session.app.invalidate()

    def _print(self) -> None:
        lines, self._waiting, self._shown = self._waiting, [], self._tail
        output = self._session.app.output
        output.enable_autowrap()  # 画输入行时会关掉，不打开的话长的一行会缺字
        output.write_raw("".join(f"{line}\n" for line in lines).replace("\n", "\r\n"))
        output.flush()

    def _prompt(self) -> list[tuple[str, str]]:
        app = self._session.app
        if app.is_done:  # 按了回车以后，这一行会留在屏幕上，其他的不能跟着留下
            return [("bold", "› ")]
        (text, doing), question, shown = self._shown, self._question, []
        rows = app.output.get_size().rows - KEPT_ROWS - (len(question.options) if question else 0)
        if text:
            shown.append(("", last_rows(text, self.width, max(rows, 1)) + "\n"))
        if doing:
            shown.append(("class:dim", shortened(doing, self.width) + "\n"))
        return [*shown, *(self._asked(question) if question else [("bold", "› ")])]

    def _asked(self, question: _Question) -> list[tuple[str, str]]:
        title = ("bold", shortened(question.title, self.width) + "\n")
        if not question.options:
            return [title, ("class:chosen", "› ")]
        # 选项比窗口高时，只显示选中的附近几项
        shown, room = [title], max(self._session.app.output.get_size().rows - 6, 3)
        first = max(0, min(question.at - room // 2, len(question.options) - room))
        for at, text in [*enumerate(question.options.values())][first : first + room]:
            line = shortened(f"{'❯' if at == question.at else ' '} {safe(text)}", self.width) + "\n"
            shown.append(("class:chosen" if at == question.at else "", line))
        return [*shown, ("class:dim", shortened(t("↑↓ 选择 · Enter 确认 · Esc 返回"), self.width - 1) + " ")]

    def _keys(self) -> KeyBindings:
        keys = KeyBindings()
        asked, picking = Condition(lambda: self._question is not None), Condition(lambda: bool(self._question and self._question.options))

        @keys.add("enter", filter=has_focus(DEFAULT_BUFFER) & ~asked)
        def _(event: Any) -> None:
            buffer = event.current_buffer
            if event.app.key_processor.input_queue:  # 后面还有字一起到，说明是粘贴的
                buffer.insert_text("\n")
            elif buffer.text.strip():
                buffer.validate_and_handle()

        @keys.add("c-j", filter=~asked)
        @keys.add("escape", "enter", filter=~asked)
        def _(event: Any) -> None:
            event.current_buffer.insert_text("\n")

        @keys.add("c-c")
        def _(event: Any) -> None:
            if self._question:
                self._question.answer.cancel()
                return
            text = event.current_buffer.text
            event.current_buffer.reset()
            if text and self._idle():
                return  # 先清掉打了一半的字，再按一次才退出
            self._draft = text  # 停止回答后还给用户
            event.app.exit(exception=KeyboardInterrupt, style="class:aborting")

        @keys.add("c-d", filter=Condition(lambda: not self._session.default_buffer.text))
        def _(event: Any) -> None:
            if self._idle() and not self._question:
                event.app.exit(exception=EOFError, style="class:exiting")

        # ---- 正在选或者填的时候
        def reply(text: str | None) -> None:
            if self._question and not self._question.answer.done():
                self._question.answer.set_result(text)

        @keys.add(Keys.Any, filter=picking)
        @keys.add(Keys.BracketedPaste, filter=picking)
        def _(event: Any) -> None:
            pass  # 菜单里打字没有作用

        @keys.add("up", filter=picking)
        @keys.add("down", filter=picking)
        def _(event: Any) -> None:
            step = -1 if event.key_sequence[0].key == Keys.Up else 1
            self._question.at = (self._question.at + step) % len(self._question.options)

        @keys.add("enter", filter=asked)
        def _(event: Any) -> None:
            question = self._question
            reply([*question.options][question.at] if question.options else event.current_buffer.text)

        @keys.add("escape", filter=asked, eager=True)
        def _(event: Any) -> None:
            reply(None)

        return keys


def _joined(parts: list[str], width: int) -> str:
    """状态栏。窗口很窄时在两项之间换行。"""
    lines = [parts[0]]
    for part in parts[1:]:
        longer = f"{lines[-1]} · {part}"
        if get_cwidth(longer) <= width:
            lines[-1] = longer
        else:
            lines.append(part)
    return "\n".join(lines)


class _Options(Completer):
    def __init__(self, options: Callable[[str], dict[str, str]]):
        self._options = options

    def get_completions(self, document: Any, event: Any) -> Any:
        typed = document.text_before_cursor
        last = len(typed) - max(typed.rfind(" "), typed.rfind("\t")) - 1
        for word, text in self._options(typed).items():
            yield Completion(f"{word} ", -last, display=word, display_meta=text)
