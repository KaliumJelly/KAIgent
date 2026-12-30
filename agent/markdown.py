"""把模型写的 Markdown 显示在终端里：split 从正在写的回答里分出写完的块，render 把一块排好版。

rich 自带的效果会丢字：表格放不下时截断，HTML 标签和公式的反斜杠会不见。这里都改成原样留着。
"""
from __future__ import annotations

import io
import re

from markdown_it import MarkdownIt
from markdown_it.rules_inline import StateInline
from markdown_it.token import Token
from rich import box, markdown
from rich.console import Console, ConsoleOptions, RenderResult
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

MIN_WIDTH = 20
MIN_COLUMN = 6  # 平均每列比这还窄时，不画表格，直接显示原文
MATH = re.compile(r"\$\$.+?\$\$|\$(?=\S)[^$\n]+?(?<=\S)\$|\\\(.+?\\\)|\\\[.+?\\\]", re.S)
STRONG = re.compile(r"\*\*(?![\s*])((?:[^\n*]|\*(?!\*))*?[^\s*])\*\*(?!\*)")
# 列表后面的这一行刚开始写，还看不出是不是下一项
UNCLEAR = re.compile(r"([-+*]|\d{1,9}[.)]?)?(\s|$)")
THEME = Theme({"markdown.code": "cyan"})  # 不加底色，浅色窗口里也看得清
CLOSED_BY_BLANK = ("paragraph_open", "heading_open", "hr", "table_open")


def _math(state: StateInline, silent: bool) -> bool:
    """公式原样显示，里面的反斜杠、下划线和星号都不是 Markdown。"""
    found = MATH.match(state.src, state.pos)
    if not found:
        return False
    if not silent:
        state.pending += found[0]
    state.pos = found.end()
    return True


def _strong(state: StateInline, silent: bool) -> bool:
    """“**注意：**后面”按标准不算加粗，因为标点后面紧跟着文字。中文里很常见，所以单独处理。"""
    found = STRONG.match(state.src, state.pos, state.posMax)
    if not found:
        return False
    if not silent:
        end = state.posMax
        state.push("strong_open", "strong", 1)
        state.pos, state.posMax = found.start(1), found.end(1)
        state.md.inline.tokenize(state)
        state.posMax = end
        state.push("strong_close", "strong", -1)
    state.pos = found.end()
    return True


def _parser() -> MarkdownIt:
    # HTML、图片、自动链接和引用式链接都当作文字，否则内容或网址会看不到
    parser = MarkdownIt("commonmark", {"html": False}).enable(["strikethrough", "table"]).disable(["image", "autolink", "reference"])
    parser.inline.ruler.before("escape", "math", _math)
    parser.inline.ruler.before("emphasis", "strong", _strong)
    return parser


PARSER = _parser()
BLOCKS = _parser().disable("inline")  # 只分块，不看行内的格式


def split(text: str) -> tuple[list[str], str]:
    """分出已经写完的块，和还在写的部分。拿不准时先当作没写完。"""
    whole, _, partial = text.rpartition("\n")
    lines = whole.split("\n")
    blocks = [token for token in BLOCKS.parse(whole) if token.level == 0 and token.map]
    if not blocks:
        return [], text
    starts, last = [token.map[0] for token in blocks], blocks[-1]
    if last.type == "fence":
        done = re.fullmatch(rf" {{0,3}}{re.escape(last.markup)}{last.markup[0]}*\s*", lines[last.map[1] - 1]) and last.map[1] - 1 > starts[-1]
    else:
        done = not lines[-1].strip() and (last.type in CLOSED_BY_BLANK or not UNCLEAR.match(partial))
    if done:
        starts.append(len(lines))
    pieces = ["\n".join(lines[start:end]).rstrip() for start, end in zip(starts, starts[1:])]
    return pieces, "\n".join([*lines[starts[-1] :], partial])


class _Heading(markdown.Heading):
    LEVEL_ALIGN = {}  # 都靠左


class _Code(markdown.CodeBlock):
    """上下各留一行 ```，和正文分得开；不加底色和缩进，方便复制。"""

    @classmethod
    def create(cls, markdown: markdown.Markdown, token: Token) -> _Code:
        return cls(token.info.strip(), "ansi_dark")

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        language = (self.lexer_name.split() or ["text"])[0]
        yield Text(f"```{self.lexer_name}", style="dim")
        yield Syntax(str(self.text).rstrip("\n"), language, theme=self.theme, word_wrap=True, background_color="default")
        yield Text("```", style="dim")


class _Table(markdown.TableElement):
    """放不下时换行，不截断。"""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        table = Table(box=box.SIMPLE, pad_edge=False)
        for cell in self.header.row.cells:
            table.add_column(cell.content, header_style="bold", justify=cell.justify, overflow="fold")
        for row in self.body.rows if self.body else ():
            table.add_row(*(cell.content for cell in row.cells))
        yield table


class _Markdown(markdown.Markdown):
    elements = {**markdown.Markdown.elements, "heading_open": _Heading, "fence": _Code, "code_block": _Code, "table_open": _Table}

    def __init__(self, tokens: list[Token]):
        super().__init__("", hyperlinks=False)  # 直接写出网址
        self.parsed = tokens


def render(text: str, width: int) -> str:
    """一块 Markdown 排好版的样子，带颜色，每行不超过 width。"""
    width, tokens = max(width, MIN_WIDTH), PARSER.parse(text)
    if any(columns * MIN_COLUMN > width for columns in _columns(tokens)):
        return text
    for token in tokens:
        for child in token.children or ():
            if child.type == "softbreak":  # 模型换行就是想换行
                child.type = "hardbreak"
    out = io.StringIO()
    console = Console(
        file=out, width=width, force_terminal=True, color_system="standard", legacy_windows=False, emoji=False, theme=THEME
    )
    console.print(_Markdown(tokens))
    # 去掉 rich 在行尾补的空格，窗口变窄时才不会多出空行
    return "\n".join(re.sub(r" +(\x1b\[0m)?$", r"\1", line) for line in out.getvalue().split("\n")).strip("\n")


def _columns(tokens: list[Token]) -> list[int]:
    """每个表格有几列。"""
    kinds = " ".join(token.type for token in tokens)
    return [head.count("th_open") for head in re.findall(r"thead_open.*?thead_close", kinds)]
