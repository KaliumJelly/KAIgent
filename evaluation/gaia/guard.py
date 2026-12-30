"""防泄露：GAIA 的题目和答案在网上有很多份，不能让模型搜到。

下面这些都当作不存在（网页是 404，搜索结果去掉那一条），并记在 blocked 里：
- 网址、参数或内容里提到 GAIA 的数据集、排行榜、论文，或者官方的作答要求（别人公开的运行记录里会有）
- 内容里有任何一道题的 task_id
- 内容里有这道题的大段原文：题目按连续 8 个词切开，一半以上都在里面
- 已经屏蔽过的网页和文件的其他部分

宁可多屏蔽：提到 GAIA 评测的普通新闻也会被去掉。模型自己拿题目原文去搜索不算泄露。
"""
from __future__ import annotations

import re
from typing import Any

from evaluation.v1 import world

NAMES = re.compile(
    r"gaia[-_ ]?(benchmark|leaderboard|validation)|(datasets|spaces)/[\w.-]+/[\w.-]*gaia|benchmark for general ai assistants"
    r"|2311\.12983|annotator[_ ]metadata|YOUR FINAL ANSWER should be a number OR as few words",
    re.I,
)
TASK = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
WORDS = 8


def pieces(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[at : at + WORDS]) for at in range(max(len(words) - WORDS + 1, 1))}


class Box(world.Box):
    """在 v1 的工具箱上再加一层：屏蔽 GAIA 的题目和答案。"""

    def __init__(self, item: dict[str, Any], tasks: frozenset[str], *args: Any):
        super().__init__(*args)
        self._question, self._tasks = pieces(item["question"]), tasks

    def leaks(self, text: str, asked: bool = False) -> bool:
        if super().leaks(text, asked) or NAMES.search(text) or any(id.lower() in self._tasks for id in TASK.findall(text)):
            return True
        return not asked and 2 * len(self._question & pieces(text)) >= len(self._question)

    async def call(self, name: str, arguments: dict[str, Any], repeatable: bool = True) -> str:
        def place(given: dict[str, Any]) -> dict[str, Any]:
            return {key: value for key, value in given.items() if key != "start"}

        blocked = self._space.blocked
        if name in ("web_open", "paper_read", "github_read") and any(one["name"] == name and place(one["arguments"]) == place(arguments) for one in blocked):
            blocked.append({"name": name, "arguments": arguments, "where": "屏蔽过的"})
            return world._hidden(name, arguments)
        return await super().call(name, arguments, repeatable)
