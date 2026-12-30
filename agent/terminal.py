"""真实终端里的显示和输入，用 prompt_toolkit。

最下面是输入行和状态栏，上面是正在写的那一块，写完就排好版往上滚。所以边输出边输入不会混在一起，中文输入法的候选框也不会被打乱。
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.enums import DEFAULT_BUFFER
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from agent.markdown import render

logger = logging.getLogger(__name__)

# 网页和模型写的内容里可能有控制字符，会改掉屏幕上的字，例如让要确认的写入看起来是别的内容
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
KEPT_ROWS = 10  # 正在写的部分太长时只显示最后几行，至少给输入、菜单和状态栏留这么多行
STYLE = Style.from_dict({"bottom-toolbar": "noreverse ansibrightblack"})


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


class Terminal:
    """write 显示一行，block 显示写完的一块 Markdown，live 显示正在写的部分。

    写完的内容和正在写的部分一起换，所以不会重复，也不会先消失一下再出现。
    """

    def __init__(self, commands: Callable[[], dict[str, str]], status: Callable[[], list[str]], idle: Callable[[], bool]):
        """commands 是全部命令和说明，status 是状态栏的各项，idle 说明现在是不是没有在回答。"""
        self._commands, self._idle = commands, idle
        self._waiting: list[str] = []  # 写完了，还没显示
        self._tail = self._shown = ""  # 正在写的部分，和屏幕上的
        self._draft = ""  # 按 Ctrl+C 停止回答时，打了一半的字
        self._drawing: asyncio.Task[None] | None = None
        self._session: PromptSession[str] = PromptSession(
            self._prompt,
            multiline=True,
            prompt_continuation="  ",
            completer=_Commands(commands),
            complete_while_typing=Condition(lambda: _naming(self._session.default_buffer.text)),
            key_bindings=self._keys(),
            bottom_toolbar=lambda: _joined(status(), self.width),
            style=STYLE,
        )
        self._session.app.min_redraw_interval = 0.03

    @property
    def width(self) -> int:
        return max(self._session.app.output.get_size().columns - 1, 1)

    def write(self, text: str) -> None:
        self._waiting.append(safe(text))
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
        self._tail = safe(text)
        self._refresh()

    async def read(self) -> str:
        """读一次输入，可以有几行。Ctrl+C 抛出 KeyboardInterrupt，空闲时按 Ctrl+D 抛出 EOFError。"""
        draft, self._draft = self._draft, ""
        return await self._session.prompt_async(default=draft)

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
        # 按了回车以后，这一行会留在屏幕上，正在写的部分不能跟着留下
        if not self._shown or app.is_done:
            return [("bold", "› ")]
        rows = max(app.output.get_size().rows - KEPT_ROWS, 1)
        return [("", last_rows(self._shown, self.width, rows) + "\n"), ("bold", "› ")]

    def _keys(self) -> KeyBindings:
        keys = KeyBindings()

        @keys.add("enter", filter=has_focus(DEFAULT_BUFFER))
        def _(event: Any) -> None:
            buffer = event.current_buffer
            if event.app.key_processor.input_queue:  # 后面还有字一起到，说明是粘贴的
                buffer.insert_text("\n")
            elif buffer.text.strip():
                buffer.validate_and_handle()

        @keys.add("c-j")
        @keys.add("escape", "enter")
        def _(event: Any) -> None:
            event.current_buffer.insert_text("\n")

        @keys.add("c-c")
        def _(event: Any) -> None:
            text = event.current_buffer.text
            event.current_buffer.reset()
            if text and self._idle():
                return  # 先清掉打了一半的字，再按一次才退出
            self._draft = text  # 停止回答后还给用户
            event.app.exit(exception=KeyboardInterrupt, style="class:aborting")

        @keys.add("c-d", filter=Condition(lambda: not self._session.default_buffer.text))
        def _(event: Any) -> None:
            if self._idle():
                event.app.exit(exception=EOFError, style="class:exiting")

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


def _naming(text: str) -> bool:
    """正在输入命令的名称。"""
    return text.startswith("/") and not re.search(r"\s", text)


class _Commands(Completer):
    def __init__(self, commands: Callable[[], dict[str, str]]):
        self._commands = commands

    def get_completions(self, document: Any, event: Any) -> Any:
        typed = document.text_before_cursor
        if _naming(typed):
            for name, text in self._commands().items():
                if name.startswith(typed[1:].lower()):
                    yield Completion(f"/{name} ", -len(typed), display=f"/{name}", display_meta=text)
