"""BrowseComp-Plus 的检索：启动官方 BM25 服务，并把它的两个工具交给 KAIgent 的循环。"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mcp.client.streamable_http import streamable_http_client

from agent.harness.knowledge import KnowledgeBase
from agent.harness.tools.page import PAGE_CHARS, read_part

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parents[1] / "datasets"
OFFICIAL_REPO = DATASETS / "browsecomp-plus-repo"
INDEX = DATASETS / "browsecomp-plus-indexes" / "bm25"
SERVER_ENV = DATASETS / "browsecomp-plus-env"
START_TIMEOUT_S = 120
MAX_SAME_SEARCH = 5
# 官方服务一次返回整篇文档，最长的上千万字符；MCP 客户端默认只收 1 MB，超过就报错。
MAX_MESSAGE_BYTES = 200_000_000

PAGING = (
    f" Long documents are returned in pages of {PAGE_CHARS} characters. The last line of each page shows the total length"
    " and, if there is more, the `start` value to pass to read the next page."
)
START = {"type": "integer", "description": "Character offset to start reading from. Default 0."}


class TrialStopped(RuntimeError):
    """遇到要停下来检查的情况，整次试跑都不再继续。"""


@contextmanager
def bm25_server(log: Path) -> Generator[str, None, None]:
    """启动官方服务，只监听本机；退出时关掉它和它的子进程。"""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [
        SERVER_ENV / "Scripts" / "python.exe", HERE / "serve_bm25.py", OFFICIAL_REPO / "searcher" / "mcp_server.py",
        "--searcher-type", "bm25", "--index-path", INDEX, "--get-document",
        "--k", "5", "--snippet-max-tokens", "512", "--transport", "streamable-http", "--port", port,
    ]  # fmt: skip
    # pyserini 导入时必须有 OPENAI_API_KEY，给一个假的，也避免用到真的。
    env = {**os.environ, "OPENAI_API_KEY": "placeholder", "HF_HOME": str(SERVER_ENV / "hf-home"), "HF_HUB_OFFLINE": "1"}
    with log.open("ab") as output:
        # 单独一个进程组：按 Ctrl+C 时先让正在答的题收尾，再由这里关掉服务。
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        process = subprocess.Popen([str(part) for part in command], env=env, stdout=output, stderr=output, creationflags=flags)
        try:
            deadline = time.monotonic() + START_TIMEOUT_S
            while not _listening(port):
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"检索服务没有启动成功，见 {log}")
                time.sleep(0.5)
            yield f"http://127.0.0.1:{port}/mcp"
        finally:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
            process.wait(timeout=30)


def _listening(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


class LargeMessages:
    """连接检索服务，允许很长的返回。和直接传网址一样，断开后可以重新连接。"""

    def __init__(self, url: str):
        self._url = url

    async def __aenter__(self) -> Any:
        self._connection = streamable_http_client(self._url, max_sse_event_size=MAX_MESSAGE_BYTES)
        return await self._connection.__aenter__()

    async def __aexit__(self, *error: Any) -> Any:
        return await self._connection.__aexit__(*error)


class SearchToolbox:
    """只有官方的 search 和 get_document。唯一的改动是 get_document 分页。每道题用一个，记下搜到和打开过的文档。"""

    instructions = ""

    def __init__(self, server: KnowledgeBase):
        self._server = server
        self.found: list[str] = []
        self.opened: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self._queries: Counter[str] = Counter()

    async def schemas(self) -> list[dict[str, Any]]:
        tools, _ = await self._server.describe()
        schemas = []
        for tool in tools:
            description, parameters = tool.description or "", tool.input_schema
            if tool.name == "get_document":
                description += PAGING
                parameters = {**parameters, "properties": {**parameters["properties"], "start": START}}
            schemas.append(
                {"type": "function", "function": {"name": tool.name, "description": description, "parameters": parameters}}
            )
        return schemas

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        done: dict[str, Any] = {"name": name, "arguments": arguments, "ok": False}
        self.calls.append(done)
        if name == "search":
            result = await self._search(**arguments)
        elif name == "get_document":
            result = await self._get_document(**arguments)
        else:
            raise ValueError(f"没有这个工具：{name}")
        done.update(ok=True, chars=len(result))
        return result

    @property
    def most_repeated(self) -> int:
        return max(self._queries.values(), default=0)

    async def _search(self, query: str) -> str:
        self._queries[" ".join(query.lower().split())] += 1
        result = await self._server.call("search", {"query": query})
        _add_new(self.found, [str(hit["docid"]) for hit in json.loads(result)] if result else [])
        return result or "[]"

    async def _get_document(self, docid: str, start: int = 0) -> str:
        docid = str(docid)
        result = await self._server.call("get_document", {"docid": docid})
        document = json.loads(result) if result else None
        if document is None:
            raise ValueError(f"no document with docid {docid}")
        _add_new(self.opened, [docid])
        return read_part(document["text"], start, "正文")


def _add_new(seen: list[str], docids: list[str]) -> None:
    seen += [docid for docid in dict.fromkeys(docids) if docid not in seen]
