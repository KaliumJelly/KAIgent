import asyncio
import json
import os
import signal
import sys
from pathlib import Path

import pytest
from mcp import StdioServerParameters

from agent.harness.mcp import Connection, Server
from agent.harness.toolbox import BUILTIN_SCHEMAS, Toolbox
from tests.fake_kaistudy import server

FAKE_SERVER = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).with_name("fake_kaistudy.py"))])


def names(schemas):
    return [schema["function"]["name"] for schema in schemas]


def test_knowledge_tools_are_offered_with_a_prefix():
    async def go():
        toolbox = Toolbox([Server("kaistudy", Connection(server))])
        try:
            schemas = await toolbox.schemas()
            found = await toolbox.call("kaistudy_search", {"query": "注意力"})
            with pytest.raises(RuntimeError, match="没有这个片段"):
                await toolbox.call("kaistudy_read", {"id": "x"})
        finally:
            await toolbox.close()
        return schemas, toolbox.instructions, found

    schemas, instructions, found = asyncio.run(go())
    assert names(schemas) == ["kaistudy_search", "kaistudy_read", "web_search", "web_open", "paper_search", "paper_read", "github_search", "github_read", "file_read", "file_write"]
    assert instructions == "资料是机器学习书籍"
    assert "关于注意力的原文" in found


def test_reconnects_after_the_server_process_dies():
    async def go():
        toolbox = Toolbox([Server("kaistudy", Connection(FAKE_SERVER))])
        try:
            first = json.loads(await toolbox.call("kaistudy_search", {"query": "a"}))["pid"]
            os.kill(first, signal.SIGTERM)
            await asyncio.sleep(0.5)
            results = await asyncio.gather(*(toolbox.call("kaistudy_search", {"query": "b"}) for _ in range(5)))
            return first, {json.loads(result)["pid"] for result in results}
        finally:
            await toolbox.close()

    first, later = asyncio.run(go())
    assert len(later) == 1 and first not in later


def test_works_without_the_knowledge_base(caplog):
    async def go():
        toolbox = Toolbox([Server("kaistudy", Connection(StdioServerParameters(command="不存在的命令")))])
        return await toolbox.schemas()

    assert asyncio.run(go()) == BUILTIN_SCHEMAS
    assert "知识库不可用" in caplog.text
