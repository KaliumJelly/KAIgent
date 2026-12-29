"""到 KAIStudy 的 MCP 连接：整个进程共用一个，断开后在下次使用时重连。"""
from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

from mcp import Client, ConnectionClosedError, StdioServerParameters

from agent import settings

T = TypeVar("T")


class KnowledgeBase:
    def __init__(self, server: Any):
        """server 是启动命令，或者已经启动的服务的网址；测试时也可以传进程内的 MCPServer。"""
        self._server = server
        self._lock = asyncio.Lock()
        self._client: Client | None = None
        self._release = asyncio.Event()
        self._holder: asyncio.Task[None] | None = None

    @classmethod
    def from_directory(cls, directory: Path) -> KnowledgeBase:
        return cls(
            StdioServerParameters(
                command="uv",
                args=["run", "--directory", str(directory), "kaistudy", "serve"],
                # 子进程默认拿不到自定义的环境变量，这里只传知识库需要的 key。
                env={"Qwen_API": os.getenv("Qwen_API", "")},
            )
        )

    async def describe(self) -> tuple[list[Any], str]:
        """返回知识库提供的工具和使用说明。"""

        async def list_tools(client: Client) -> tuple[list[Any], str]:
            return (await client.list_tools()).tools, client.instructions or ""

        return await self._use(list_tools)

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self._use(lambda client: client.call_tool(name, arguments))
        text = "\n".join(block.text for block in result.content if block.type == "text")
        if result.is_error:
            raise RuntimeError(text)
        return text

    async def close(self) -> None:
        if self._client is not None:
            await self._drop(self._client)

    async def _use(self, action: Callable[[Client], Awaitable[T]]) -> T:
        """连接已经断开时，重连并重试一次。知识库只读，重复调用没有副作用。"""
        client = await self._connect()
        try:
            return await action(client)
        except ConnectionClosedError:
            await self._drop(client)
            return await action(await self._connect())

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
            async with Client(self._server, read_timeout_seconds=settings.TOOL_TIMEOUT_S) as client:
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
