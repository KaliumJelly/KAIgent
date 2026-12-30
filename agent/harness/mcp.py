"""MCP 服务器：读 mcp.json，连接服务器，断开后在下次使用时重连。

mcp.json 用通用的 mcpServers 格式，写法见 docs/extensions.md。某一项写错或连不上时跳过它，不影响其他的。
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
import re
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, TypeVar

from mcp import Client, ConnectionClosedError, RequestTimeoutError, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from agent import settings
from agent.i18n import later, listing, t

logger = logging.getLogger(__name__)

T = TypeVar("T")
KAISTUDY = "kaistudy"  # 知识库，不写 command 和 url 时按 KAISTUDY_DIR 或 KAISTUDY_URL 启动
KNOWLEDGE_PREFIX = "kaistudy_"
MCP_PREFIX = "mcp__"  # 其他服务器的工具叫 mcp__服务器__工具
MAX_NAME = 64  # 各家模型都接受的工具名长度
SERVER_NAME = re.compile(r"(?!.*__)[A-Za-z0-9_-]{1,30}")
FIELDS = {
    "type": str, "command": str, "args": list, "env": dict, "cwd": str, "url": str, "headers": dict,
    "enabled": bool, "timeout": (int, float), "description": str, "readOnlyTools": list,
}  # fmt: skip
VARIABLE = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


class ResultUnknown(RuntimeError):
    """请求发出去以后断了，不知道对方有没有执行。"""


@dataclass(frozen=True)
class ServerConfig:
    name: str
    command: str = ""
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    cwd: str | None = None
    url: str = ""
    headers: tuple[tuple[str, str], ...] = ()
    enabled: bool = True
    timeout: float | None = None  # 一次调用最多等几秒，不填就是 TOOL_TIMEOUT_S
    description: str = ""
    read_only: tuple[str, ...] = ()  # 用户确认过只读的工具，不用每次询问

    def server(self) -> Any:
        """交给 MCP 客户端的连接方式。"""
        if not self.url:
            cwd = settings.PROJECT_ROOT / self.cwd if self.cwd else None
            # 子进程默认拿不到自定义的环境变量，只传这里写明的
            return StdioServerParameters(command=self.command, args=[*self.args], env=dict(self.env), cwd=cwd)
        if not self.headers:
            return self.url

        @asynccontextmanager
        async def transport() -> AsyncGenerator[Any, None]:
            async with create_mcp_http_client(headers=dict(self.headers)) as http:
                async with streamable_http_client(self.url, http_client=http) as streams:
                    yield streams

        return transport


@dataclass(frozen=True)
class Config:
    servers: tuple[ServerConfig, ...] = ()
    disabled: tuple[str, ...] = ()  # 关掉的工具，写模型看到的名称


@cache
def config() -> Config:
    return load_config(settings.MCP_FILE)


def load_config(path: Path) -> Config:
    """没有文件时只有知识库。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        servers, disabled = data.get("mcpServers", {}), data.get("disabledTools", [])
        if not isinstance(servers, dict) or not isinstance(disabled, list):
            raise ValueError(t("mcpServers 要写成对象，disabledTools 要写成列表"))
    except FileNotFoundError:
        servers, disabled = {KAISTUDY: {}}, []
    except (ValueError, AttributeError) as exc:
        logger.warning("%s 的格式不对，只启用知识库：%s", path.name, exc)
        servers, disabled = {KAISTUDY: {}}, []
    found = []
    for name, values in servers.items():
        try:
            found.append(_server(name, values))
        except ValueError as exc:
            logger.warning("跳过 %s 里的 MCP 服务器 %s：%s", path.name, name, exc)
    found.sort(key=lambda one: one.name != KAISTUDY)  # 知识库的工具总排在最前面
    return Config(tuple(found), tuple(map(str, disabled)))


def _server(name: str, values: Any) -> ServerConfig:
    if not SERVER_NAME.fullmatch(name):
        raise ValueError(t("名称只能用英文字母、数字、- 和 _，最多 30 个字符，不能有连续两个 _"))
    if not isinstance(values, dict):
        raise ValueError(t("要写成对象"))
    if unknown := [key for key in values if key not in FIELDS]:
        raise ValueError(t("有不认识的项：{keys}", keys=listing(unknown)))
    for key, value in values.items():
        if not isinstance(value, FIELDS[key]) or isinstance(value, bool) != (FIELDS[key] is bool):
            raise ValueError(t("{key} 的类型不对", key=key))
    enabled = values.get("enabled", True)
    if not enabled:
        return ServerConfig(name, enabled=False, description=values.get("description", ""))
    if values.get("type", "stdio") not in ("stdio", "http", "streamable-http"):
        raise ValueError(t("不支持 {type}，可以用 stdio 或 http", type=values["type"]))
    if values.get("timeout", 1) <= 0:
        raise ValueError(t("timeout 要大于 0"))
    command, url = values.get("command", ""), values.get("url", "")
    common = {
        "timeout": values.get("timeout"),
        "description": values.get("description", ""),
        "read_only": tuple(map(str, values.get("readOnlyTools", []))),
    }
    if name == KAISTUDY and not command and not url:
        return ServerConfig(name, **common, **_kaistudy())
    if bool(command) == bool(url):
        raise ValueError(t("command 和 url 要写一个，而且只能写一个"))
    return ServerConfig(
        name,
        command=_expand(command),
        args=tuple(_expand(str(one)) for one in values.get("args", [])),
        env=tuple((key, _expand(str(value))) for key, value in values.get("env", {}).items()),
        cwd=_expand(values["cwd"]) if values.get("cwd") else None,
        url=_expand(url),
        headers=tuple((key, _expand(str(value))) for key, value in values.get("headers", {}).items()),
        **common,
    )


def _kaistudy() -> dict[str, Any]:
    if settings.KAISTUDY_URL:
        return {"url": settings.KAISTUDY_URL}
    if not settings.KAISTUDY_DIR.is_dir():
        raise ValueError(t("没有找到 KAIStudy（{folder}），知识库工具不可用", folder=settings.KAISTUDY_DIR))
    args = ("run", "--directory", str(settings.KAISTUDY_DIR), "kaistudy", "serve")
    return {"command": "uv", "args": args, "env": (("Qwen_API", os.getenv("Qwen_API", "")),)}


def _expand(text: str) -> str:
    """换掉 ${环境变量}，也可以写 ${环境变量:-默认值}。"""

    def value(found: re.Match[str]) -> str:
        value = os.getenv(found[1]) or found[2]
        if value is None:
            raise ValueError(t("没有设置环境变量 {name}", name=found[1]))
        return value

    return VARIABLE.sub(value, text)


def tool_name(server: str, tool: str) -> str:
    """模型看到的工具名。名称里有不能用的字符或者太长时，末尾加一段校验码，不会和别的重名。"""
    if server == KAISTUDY:
        return KNOWLEDGE_PREFIX + tool
    name = f"{MCP_PREFIX}{server}__{re.sub(r'[^A-Za-z0-9_-]', '_', tool)}"
    if name.endswith(f"__{tool}") and len(name) <= MAX_NAME:
        return name
    return f"{name[: MAX_NAME - 9]}_{hashlib.sha256(tool.encode()).hexdigest()[:8]}"


class Connection:
    """到一个 MCP 服务器的连接，整个进程共用。"""

    def __init__(self, server: Any, timeout: float | None = None):
        """server 是启动命令、已经启动的服务的网址，或者返回连接的函数；测试时也可以传进程内的 MCPServer。"""
        self._server, self._timeout = server, timeout
        self._lock = asyncio.Lock()
        self._client: Client | None = None
        self._release = asyncio.Event()
        self._holder: asyncio.Task[None] | None = None

    async def describe(self) -> tuple[list[Any], str]:
        """返回服务器提供的工具和使用说明。"""

        async def list_tools(client: Client) -> tuple[list[Any], str]:
            return (await client.list_tools()).tools, client.instructions or ""

        return await self._use(list_tools)

    async def call(self, name: str, arguments: dict[str, Any], repeatable: bool = True) -> str:
        """repeatable：重复调用没有副作用，断开时可以重连再试一次。"""
        result = await self._use(lambda client: client.call_tool(name, arguments), repeatable)
        text = "\n".join(block.text if block.type == "text" else f"[{block.type} 内容，不能显示]" for block in result.content)
        if not result.content and result.structured_content:
            text = json.dumps(result.structured_content, ensure_ascii=False)
        if result.is_error:
            raise RuntimeError(text)
        return text

    async def close(self) -> None:
        if self._client is not None:
            await self._drop(self._client)

    async def _use(self, action: Callable[[Client], Awaitable[T]], repeatable: bool = True) -> T:
        client = await self._connect()
        try:
            return await action(client)
        except ConnectionClosedError as exc:
            await self._drop(client)
            if not repeatable:
                raise ResultUnknown("调用时连接断开了") from exc
            return await action(await self._connect())
        except RequestTimeoutError as exc:
            if not repeatable:
                raise ResultUnknown("对方太久没有回应") from exc
            raise

    async def _connect(self) -> Client:
        async with self._lock:
            if self._client is None:
                ready: asyncio.Future[Client] = asyncio.get_running_loop().create_future()
                self._release = asyncio.Event()
                self._holder = asyncio.create_task(self._hold(ready, self._release))
                self._client = await ready
            return self._client

    async def _hold(self, ready: asyncio.Future[Client], release: asyncio.Event) -> None:
        """连接必须由同一个任务打开和关闭，所以用一个后台任务持有它。"""
        try:
            server = self._server() if inspect.isfunction(self._server) else self._server
            timeout = self._timeout or settings.TOOL_TIMEOUT_S
            # 结果只当文字用，不用核对结构；核对的话，每次用不公开的管理工具都会多一条警告
            async with Client(server, read_timeout_seconds=timeout, validate_tool_results=False) as client:
                ready.set_result(client)
                await release.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)

    async def _drop(self, client: Client) -> None:
        """丢弃一个连接。多个调用同时发现断开时，只处理一次。"""
        async with self._lock:
            if self._client is client:
                self._client = None
                self._release.set()
                await self._holder


class Server:
    """一个启用的服务器，以及它现在有哪些工具。"""

    def __init__(self, name: str, connection: Connection, config: ServerConfig | None = None):
        self.name, self.connection = name, connection
        self.config = config or ServerConfig(name)
        self.tools: dict[str, Any] = {}  # 模型看到的名称，对应服务器的工具
        self.instructions = ""
        self.error = later("还没有连接")  # 不可用的原因，空的就是正常
        self._known: dict[str, Any] = {}  # 见过的工具，暂时连不上时，正在进行的运行还要用
        self._listing: asyncio.Task[tuple[list[Any], str]] | None = None
        self._late = False

    async def refresh(self) -> None:
        """重新列出工具，几个问题同时问时共用一次。知识库会一直等；其他服务器最多等一会儿，还没好就在后台接着连，
        连好以后的问题就能用。"""
        listing = self._listing = self._listing or asyncio.create_task(self.connection.describe())
        wait = settings.TOOL_TIMEOUT_S if self.name == KAISTUDY else 0 if self._late else settings.MCP_CONNECT_S
        done, _ = await asyncio.wait({listing}, timeout=wait)
        self._late = not done
        if not done:
            self.tools, self.instructions, self.error = {}, "", later("还在连接")
            return
        if self._listing is listing:
            self._listing = None
        try:
            tools, instructions = listing.result()
        except Exception as exc:
            self.tools, self.instructions, self.error = {}, "", f"{type(exc).__name__}: {exc}"
            return
        found: dict[str, Any] = {}
        for tool in tools:
            found.setdefault(tool_name(self.name, tool.name), tool)
        self.tools, self.instructions, self.error = found, instructions, ""
        self._known.update(found)

    def tool(self, name: str) -> Any:
        """按模型看到的名称找工具。"""
        return self._known.get(name)

    async def close(self) -> None:
        if self._listing is not None:
            self._listing.cancel()
            await asyncio.gather(self._listing, return_exceptions=True)
        await self.connection.close()
