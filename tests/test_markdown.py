"""终端里显示 Markdown：分块不丢字、不重复，排版不截断。"""
import random
import re

import pytest

from agent.markdown import render, split

TEXT = r"""# 标题

**注意：**这里有 *重点*、`code`，见 [论文](https://example.com/a)。
第二行，公式 \(x_1 * y_1 * z\) 和 $a_1^*b$，标签 <div>内容</div>，List<String>。
![图](http://example.com/c.png) <https://auto.example>

- 第一项
  - 里面的

  同一项的第二段

1. 甲
   ```python
   x = 1

   y = 2
   ```
2. 乙

接在列表后面。

| 名称 | 说明 | 数值 |
|---|:-:|---:|
| 注意力 | 这是一段没有空格的很长中文说明用来检查窄窗口下会不会丢字 | 12 |

> 引用
> 第二行

~~~bash
echo 一

``` 不是结尾
# 空行之后
~~~

---
[1]: https://ref.example
$$
\frac{a}{b} \\ c_{1}
$$

    缩进的代码

结束"""


def plain(text):
    return re.sub(r"\x1b\[[\d;]*m", "", text)


def bare(text):
    return re.sub(r"\s", "", text)


def feed(text, pieces):
    """一小段一小段地写，返回分出来的块。"""
    blocks, rest = [], ""
    for piece in pieces:
        done, rest = split(rest + piece)
        blocks += done
    return [block.strip("\n") for block in (*blocks, rest) if block.strip()]


def test_blocks_do_not_depend_on_how_the_text_arrives():
    expected = feed(TEXT, [*TEXT])
    assert len(expected) == 12 and bare("".join(expected)) == bare(TEXT)
    dice = random.Random(1)
    for _ in range(30):
        cuts = sorted(dice.sample(range(len(TEXT)), 60))
        assert feed(TEXT, [TEXT[start:end] for start, end in zip([0, *cuts], [*cuts, len(TEXT)])]) == expected


@pytest.mark.parametrize(
    "text, count",
    [
        ("一段", 0),
        ("一段\n", 0),  # 下一行还可能接着写
        ("一段\n\n", 1),
        ("- 一\n\n", 0),  # 列表可能还没完
        ("- 一\n\n2", 0),
        ("- 一\n\n接", 1),
        ("- 一\n\n  接", 0),
        ("```\nx\n\n", 0),
        ("```\nx\n```\n", 1),
        ("| a |\n|---|\n| 1 |\n", 0),
        ("| a |\n|---|\n| 1 |\n\n", 1),
    ],
)
def test_a_block_is_shown_once_it_is_surely_finished(text, count):
    blocks, rest = split(text)
    assert len(blocks) == count and bare("".join(blocks) + rest) == bare(text)


@pytest.mark.parametrize("width", [100, 40, 20])
def test_nothing_is_cut_off(width):
    from rich.cells import cell_len

    shown = plain("\n".join(render(block, width) for block in feed(TEXT, [TEXT])))
    if width > 20:  # 最窄时表格直接显示原文
        assert max(map(cell_len, shown.split("\n"))) <= width
    letters = "".join(re.findall(r"\w", shown))
    for part in ("标题", "论文httpsexamplecoma", "x_1y_1z", "a_1b", "div内容div", "ListString", "httpexamplecomcpng", "httpsautoexample", "缩进的代码", "fracabc_1", "httpsrefexample", "不是结尾"):
        assert part in letters, part
    assert "…" not in shown and r"\(x_1" in shown and "**" not in shown
    left = iter(shown)  # 表格里一格折成几行，中间夹着别的列，所以只看顺序
    assert all(char in left for char in "这是一段没有空格的很长中文说明用来检查窄窗口下会不会丢字")


def test_styles():
    assert "\x1b[1m注意：\x1b[0m后面" in render("**注意：**后面", 40)
    assert plain(render("一\n二", 40)) == "一\n二"  # 换行留着
    assert plain(render("```py\nif x:\n    y\n```", 40)) == "```py\nif x:\n    y\n```"
    assert "价格 $5 和 $10，*重点*".replace("*", "") == plain(render("价格 $5 和 $10，*重点*", 40))
    table = "| a | b | c | d | e | f |\n|---|---|---|---|---|---|\n| 1 | 2 | 3 | 4 | 5 | 6 |"
    assert render(table, 30) == table and "─" in render(table, 60)
