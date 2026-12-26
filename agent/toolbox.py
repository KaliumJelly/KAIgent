"""工具箱：内置的网页搜索、打开网页和论文搜索，加上 KAIStudy 通过 MCP 提供的知识库工具。"""
from __future__ import annotations

import logging
from typing import Any

from agent import settings
from agent.knowledge import KnowledgeBase
from agent.page import web_open
from agent.search import paper_search, web_search

logger = logging.getLogger(__name__)

BUILTIN = {"web_search": web_search, "web_open": web_open, "paper_search": paper_search}
KNOWLEDGE_PREFIX = "kaistudy_"


def _schema(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


def _query(description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"query": {"type": "string", "description": description}},
        "required": ["query"],
    }


BUILTIN_SCHEMAS = [
    _schema(
        "web_search",
        "搜索网页，返回标题、网址、日期和摘要。适合版本、发布、价格、报错等会变化的信息，以及知识库没有的内容。",
        _query("搜索词，简短直接"),
    ),
    _schema(
        "web_open",
        "打开一个网页，读取正文。搜索摘要不够用，或者知道官网、官方文档的网址时使用。长页面会分段返回。",
        {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "完整网址，以 http:// 或 https:// 开头"},
                "start": {"type": "integer", "description": "从正文第几个字符开始读，默认 0"},
            },
            "required": ["url"],
        },
    ),
    _schema(
        "paper_search",
        "在 Semantic Scholar 上找论文，返回标题、作者、年份、引用数和摘要，不含全文。",
        _query("英文关键词，用具体的术语、算法名或论文标题"),
    ),
]


class Toolbox:
    def __init__(self, knowledge: KnowledgeBase | None = None):
        self._knowledge = knowledge
        self.instructions = ""

    async def schemas(self) -> list[dict[str, Any]]:
        """所有可用工具的说明。知识库连不上时只提供内置工具，并记录原因。"""
        if self._knowledge is None:
            return BUILTIN_SCHEMAS
        try:
            tools, self.instructions = await self._knowledge.describe()
        except Exception as exc:
            logger.warning("知识库不可用，本次只能用网页和论文搜索：%s: %s", type(exc).__name__, exc)
            self.instructions = ""
            return BUILTIN_SCHEMAS
        return [
            *(_schema(KNOWLEDGE_PREFIX + tool.name, tool.description or "", tool.input_schema) for tool in tools),
            *BUILTIN_SCHEMAS,
        ]

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name in BUILTIN:
            return await BUILTIN[name](**arguments)
        if self._knowledge is not None and name.startswith(KNOWLEDGE_PREFIX):
            return await self._knowledge.call(name.removeprefix(KNOWLEDGE_PREFIX), arguments)
        raise ValueError(f"没有这个工具：{name}")

    async def close(self) -> None:
        if self._knowledge is not None:
            await self._knowledge.close()


def open_toolbox() -> Toolbox:
    if not settings.KAISTUDY_DIR.is_dir():
        logger.warning("没有找到 KAIStudy（%s），知识库工具不可用", settings.KAISTUDY_DIR)
        return Toolbox()
    return Toolbox(KnowledgeBase.from_directory(settings.KAISTUDY_DIR))
