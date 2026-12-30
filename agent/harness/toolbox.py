"""工具箱：内置的网页、论文、GitHub 和文件工具，加上知识库和其他 MCP 服务器的工具。"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent import settings
from agent.harness.mcp import KAISTUDY, KNOWLEDGE_PREFIX, Connection, Server, config, load_config, tool_name
from agent.harness.skills import Skill, load_skills
from agent.harness.tools.files import file_read, file_write
from agent.harness.tools.github import github_read, github_search
from agent.harness.tools.page import web_open
from agent.harness.tools.paper import paper_read
from agent.harness.tools.search import paper_search, web_search

logger = logging.getLogger(__name__)

# 模型能用的知识库工具。KAIStudy 另有添加和删除资料的操作，只能由用户的命令和 API 触发，模型猜到名称也调用不了。
KNOWLEDGE_TOOLS = (f"{KNOWLEDGE_PREFIX}search", f"{KNOWLEDGE_PREFIX}read")
MAX_UPLOADS = 30  # 系统提示词里最多列出几份上传的资料

BUILTIN = {
    "web_search": web_search,
    "web_open": web_open,
    "paper_search": paper_search,
    "paper_read": paper_read,
    "github_search": github_search,
    "github_read": github_read,
    "file_read": file_read,
    "file_write": file_write,
}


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
        "在 Semantic Scholar 上找论文，返回标题、作者、年份、引用数、摘要和全文地址（pdf）。要看全文用 paper_read；已经知道 arXiv 编号时不用先搜，直接用它。",
        _query("英文关键词，用具体的术语、算法名或论文标题"),
    ),
    _schema(
        "paper_read",
        "读论文的 PDF 全文，分段返回，带页码。公式和表格取出来可能是乱的，看不清的不要猜。",
        {
            "type": "object",
            "properties": {
                "paper": {"type": "string", "description": "arXiv 编号，例如 1706.03762，或 PDF 的网址"},
                "start": {"type": "integer", "description": "从第几个字符开始读，默认 0"},
            },
            "required": ["paper"],
        },
    ),
    _schema(
        "github_search",
        "搜索 GitHub 上的公开仓库，返回简介、星数、语言和最近提交日期。",
        _query("英文关键词，也可以加条件，例如 vector database language:python stars:>1000"),
    ),
    _schema(
        "github_read",
        "读 GitHub 公开仓库。只填 repo 时返回简介、根目录和 README；填 path 时读那个文件，或列出那个目录。长内容会分段返回。",
        {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "用户名/仓库名，例如 pytorch/pytorch；也可以直接填仓库或文件的网址"},
                "path": {"type": "string", "description": "仓库里的文件或目录，例如 docs/index.md"},
                "ref": {"type": "string", "description": "分支、标签或提交，不填就是默认分支"},
                "start": {"type": "integer", "description": "从第几个字符开始读，默认 0"},
            },
            "required": ["repo"],
        },
    ),
    _schema(
        "file_read",
        "读用户文件夹里的文本文件。不填 path 就列出有哪些文件。长文件会分段返回。",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "文件或子文件夹，用相对路径，例如 笔记/注意力.md"},
                "start": {"type": "integer", "description": "从第几个字符开始读，默认 0"},
            },
        },
    ),
    _schema(
        "file_write",
        "把文字写进用户文件夹里的文件，没有就新建。只在用户要求保存、写成文件或修改文件时用。可以同时写几个不同的文件。"
        "长文档分几次写，每次几千字：第一次不填 start，后面每次用上次返回的 start 接着写。"
        "修改已有的文件前，先用 file_read 读完整份。写之前先想好，写完后除非用户要求，不要再重写润色，每次写入都可能要用户确认。用户可能会拒绝写入，被拒绝后不要换个写法再试。",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对路径，例如 笔记/注意力.md"},
                "content": {"type": "string", "description": "要写的内容"},
                "start": {"type": "integer", "description": "接在文件末尾写时，填文件现在的字符数；不填就是整份换成 content"},
            },
            "required": ["path", "content"],
        },
    ),
]


class Toolbox:
    """模型能用的工具：知识库、内置工具和其他 MCP 服务器，去掉用户关掉的；还有 skill。"""

    def __init__(
        self,
        servers: Sequence[Server] = (),
        skills: tuple[Skill, ...] = (),
        disabled: Sequence[str] = (),
        off: Sequence[str] = (),
    ):
        """disabled 是关掉的工具名；off 是配置里没有启用的 MCP 服务器。"""
        self.servers, self.skills, self.off = [*servers], skills, [*off]
        self._disabled, self._warned = frozenset(disabled), set()
        self.instructions = ""
        self._uploads: list[str] = []
        self.prompt = self._prompt()  # 放进系统提示词，默认配置下是空的

    async def schemas(self) -> list[dict[str, Any]]:
        """所有可用工具的说明。连不上的服务器先跳过，并记录原因。"""
        await asyncio.gather(*(server.refresh() for server in self.servers))
        knowledge, others = [], []
        self.instructions = ""
        for server in self.servers:
            if server.error and server.name == KAISTUDY:
                logger.warning("知识库不可用，本次只能用其他工具：%s", server.error)
            elif server.error:
                logger.warning("MCP 服务器 %s 不可用，先跳过：%s", server.name, server.error)
            if server.name == KAISTUDY:
                self.instructions = server.instructions
                self._uploads = await _uploads(server)
                knowledge += [
                    _schema(name, tool.description or "", tool.input_schema)
                    for name, tool in server.tools.items()
                    if name in KNOWLEDGE_TOOLS
                ]
            else:
                others += [
                    _schema(name, tool.description or tool.name, _object(tool.input_schema)) for name, tool in server.tools.items()
                ]
        self.prompt = self._prompt()
        found = [*knowledge, *BUILTIN_SCHEMAS, *others]
        self._check_disabled({schema["function"]["name"] for schema in found})
        return [schema for schema in found if schema["function"]["name"] not in self._disabled]

    async def call(self, name: str, arguments: dict[str, Any], repeatable: bool = True) -> str:
        if name in self._disabled:
            raise ValueError(f"这个工具被用户关掉了：{name}")
        if name in BUILTIN:
            return await BUILTIN[name](**arguments)
        for server in self.servers:
            if server.name != KAISTUDY and (tool := server.tool(name)):
                return await server.connection.call(tool.name, arguments, repeatable)
            if server.name == KAISTUDY and name in KNOWLEDGE_TOOLS:  # 还没列出过工具时也能用，连接会在这时建立
                return await server.connection.call(name.removeprefix(KNOWLEDGE_PREFIX), arguments)
        raise ValueError(f"没有这个工具：{name}")

    async def close(self) -> None:
        await asyncio.gather(*(server.close() for server in self.servers))

    def _prompt(self) -> str:
        prompt = ""
        if mentioned := sorted(self._disabled & BUILTIN.keys()):
            prompt += f"\n用户关掉了这些工具，不能用，说明里提到它们的地方不用管：{'、'.join(mentioned)}。\n"
        if about := [f"- {one.name}：{one.config.description}" for one in self.servers if one.config.description and one.name != KAISTUDY]:
            prompt += "\n用户接入的其他 MCP 服务器，工具名以 mcp__服务器__ 开头：\n" + "\n".join(about) + "\n"
        if self._uploads:
            more = f" 等 {len(self._uploads)} 份" if len(self._uploads) > MAX_UPLOADS else ""
            names = "、".join(self._uploads[:MAX_UPLOADS])
            prompt += f"\n知识库里还有用户自己上传的资料，问到相关内容时也要查知识库：{names}{more}。\n"
        return prompt

    def _check_disabled(self, names: set[str]) -> None:
        """关掉的工具名写错时提示。服务器没连上时，不知道它有哪些工具，先不管。"""
        waiting = tuple(tool_name(server.name, "") for server in self.servers if server.error)
        waiting += tuple(tool_name(name, "") for name in self.off)
        for name in sorted(self._disabled - names - self._warned):
            if not (waiting and name.startswith(waiting)):
                self._warned.add(name)
                logger.warning("mcp.json 的 disabledTools 里没有这个工具，或者它不能关：%s", name)


async def _uploads(server: Server) -> list[str]:
    """知识库里用户自己上传的资料。查不到时当作没有，例如旧版的 KAIStudy。"""
    if server.error:
        return []
    try:
        return [one["name"] for one in json.loads(await server.connection.call("admin_overview", {}))["uploads"]]
    except Exception:
        return []


def _object(schema: dict[str, Any]) -> dict[str, Any]:
    """有的模型要求参数说明必须是对象，而且有 properties。"""
    return {**schema, "type": "object", "properties": schema.get("properties") or {}}


def open_toolbox(extensions: bool = True) -> Toolbox:
    """按 mcp.json 和 skills 准备工具。extensions 为假时只有知识库和内置工具，评测用它，免得受个人配置影响。"""
    config.cache_clear()
    found = config() if extensions else load_config(Path("没有这个文件"))
    servers = [Server(one.name, Connection(one.server(), one.timeout), one) for one in found.servers if one.enabled]
    off = [one.name for one in found.servers if not one.enabled]
    return Toolbox(servers, load_skills(settings.SKILLS_DIR) if extensions else (), found.disabled, off)
