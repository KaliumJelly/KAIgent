"""/kb 命令和上传接口。KAIStudy 换成一个假的，它的管理工具和真的一样不出现在工具列表里。"""
import asyncio
import base64
import hashlib
import io
import json

import pytest
from fastapi.testclient import TestClient
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from agent.harness import knowledge, prompts
from agent.harness.commands import Notice, interpret, listed
from agent.harness.mcp import Connection, Server
from agent.harness.toolbox import Toolbox
from api import server as api
from tests.fake_kaistudy import server as old_kaistudy


class Kaistudy:
    def __init__(self):
        self.parts, self.uploads, self.jobs, self.polls = {}, {}, [], 0

    def server(self):
        class Hidden(MCPServer):
            async def list_tools(self):
                return [tool for tool in await super().list_tools() if not tool.name.startswith("admin_")]

        server = Hidden("kaistudy", instructions="说明", log_level="ERROR")

        @server.tool()
        async def search(query: str) -> str:
            """查"""
            return "原文"

        @server.tool(structured_output=False)
        async def admin_upload(upload: str, offset: int, data: str) -> str:
            assert offset == len(self.parts.get(upload, b""))
            self.parts[upload] = self.parts.get(upload, b"") + base64.b64decode(data)
            return "0"

        @server.tool(structured_output=False)
        async def admin_add(upload: str, name: str, sha256: str) -> str:
            assert hashlib.sha256(self.parts[upload]).hexdigest() == sha256
            job = {"id": upload, "name": name, "state": "queued", "pages": 0, "done": 0, "total": 4, "error": ""}
            if name.endswith(".exe"):
                return json.dumps({**job, "state": "failed", "error": "只支持 pdf 文件"})
            self.jobs.append(job)
            return json.dumps(job)

        @server.tool(structured_output=False)
        async def admin_overview() -> str:
            for job in self.jobs:  # 每查一次往前走一步
                steps = ["queued", "converting", "embedding", "saving", "done", "done"]
                job["state"] = steps[steps.index(job["state"]) + 1]
                job["pages"] = 40
                if job["state"] == "done":
                    self.uploads[job["name"]] = 4
            uploads = [{"name": name, "chunks": count, "bytes": 1} for name, count in self.uploads.items()]
            return json.dumps({"uploads": uploads, "documents": 5, "chunks": 100, "jobs": self.jobs})

        @server.tool(structured_output=False)
        async def admin_remove(name: str) -> str:
            if name not in self.uploads:
                raise ToolError(f"没有找到自己上传的资料：{name}")
            return json.dumps({"removed": name, "chunks": self.uploads.pop(name)})

        return server


@pytest.fixture
def kaistudy(monkeypatch):
    monkeypatch.setattr(knowledge, "POLL_S", 0)
    return Kaistudy()


def run(kaistudy, action):
    async def go():
        box = Toolbox([Server("kaistudy", Connection(kaistudy.server()))])
        try:
            return await action(box)
        finally:
            await box.close()

    return asyncio.run(go())


def command(kaistudy, text, **options):
    return run(kaistudy, lambda box: knowledge.command(text, box, **options))


def test_a_file_is_sent_in_parts_and_followed_to_the_end(kaistudy, tmp_path, monkeypatch):
    monkeypatch.setattr(knowledge, "PART_BYTES", 10)
    path = tmp_path / "我的 论文.pdf"
    path.write_bytes(b"0123456789" * 3 + b"end")

    async def go(box):
        text, job = await knowledge.command(f'add "{path}"', box)
        shown = []
        await knowledge.follow(box, job, shown.append)
        return text, shown

    text, shown = run(kaistudy, go)
    assert "开始处理 我的 论文.pdf" in text and [*kaistudy.parts.values()] == [path.read_bytes()]
    assert shown == [
        "我的 论文.pdf：解析中，40 页，大约要 2 分钟", "我的 论文.pdf：向量化 0/4", "我的 论文.pdf：正在写入索引",
        "我的 论文.pdf：已入库，4 个片段，现在就能搜到",
    ]  # fmt: skip


@pytest.mark.parametrize("form", ['"{}"', "'{}'", "{}", "& '{}'"])
def test_windows_paths_with_spaces_and_quotes(kaistudy, tmp_path, form):
    path = tmp_path / "有 空格.md"
    path.write_text("内容", encoding="utf-8")
    assert command(kaistudy, f"add {form.format(path)}")[1]


def test_problems_are_explained(kaistudy, tmp_path):
    assert "没有找到文件" in command(kaistudy, "add D:/没有.pdf")[0]
    assert "打不开" in command(kaistudy, f"add {tmp_path}")[0] or "没有找到" in command(kaistudy, f"add {tmp_path}")[0]
    (tmp_path / "a.exe").write_bytes(b"x")
    assert command(kaistudy, f"add {tmp_path / 'a.exe'}") == ("a.exe 没有添加：只支持 pdf 文件", None)
    assert "上传接口" in command(kaistudy, "add D:/a.pdf", local=False)[0]
    for text in ("add", "remove", "别的 x"):
        assert command(kaistudy, text)[0].startswith("用法")


def test_removing_asks_first(kaistudy):
    kaistudy.uploads = {"我的 论文.pdf": 4}
    asked = command(kaistudy, "remove 我的 论文.pdf")[0]
    assert "确认就输入：/kb remove 我的 论文.pdf --yes" in asked and kaistudy.uploads
    assert "没有找到" in command(kaistudy, "remove LLM/原来的.pdf")[0]
    assert "没有找到" in command(kaistudy, "remove LLM/原来的.pdf --yes")[0]
    assert "已从知识库删除 我的 论文.pdf" in command(kaistudy, 'remove "我的 论文.pdf" --yes')[0] and not kaistudy.uploads


def test_listing(kaistudy):
    assert "还没有自己上传的资料" in command(kaistudy, "")[0]
    kaistudy.uploads = {"a.pdf": 4}
    kaistudy.jobs = [{"id": "1", "name": "b.pdf", "state": "queued", "pages": 0, "done": 0, "total": 0, "error": ""}]
    text = command(kaistudy, "")[0]
    assert "知识库共 5 份资料，100 个片段" in text and "a.pdf（4 个片段）" in text and "b.pdf：解析中" in text


def test_without_the_knowledge_base():
    assert "没有启用" in asyncio.run(knowledge.command("", Toolbox()))[0]

    class Down(Connection):
        async def _connect(self):
            raise ConnectionError("拒绝连接")

    assert "没有连上" in asyncio.run(knowledge.command("", Toolbox([Server("kaistudy", Down(None))])))[0]

    async def outdated():
        box = Toolbox([Server("kaistudy", Connection(old_kaistudy))])
        try:
            return await knowledge.command("", box)
        finally:
            await box.close()

    assert "版本太旧" in asyncio.run(outdated())[0]


def test_the_model_cannot_see_or_call_the_admin_tools(kaistudy):
    async def go(box):
        names = [schema["function"]["name"] for schema in await box.schemas()]
        for name in ("kaistudy_admin_remove", "kaistudy_admin_add", "admin_remove", "mcp__kaistudy__admin_remove", "kaistudy_别的"):
            with pytest.raises(ValueError, match="没有这个工具"):
                await box.call(name, {"name": "a.pdf"})
        assert await box.call("kaistudy_search", {"query": "甲"}) == "原文"
        return names

    kaistudy.uploads = {"a.pdf": 4}
    names = run(kaistudy, go)
    assert not [name for name in names if "admin" in name] and "kaistudy_search" in names and kaistudy.uploads


def test_the_prompt_mentions_uploads_only_when_there_are_some(kaistudy):
    async def prompt(box):
        await box.schemas()
        return box.instructions, box.prompt

    assert run(kaistudy, prompt) == ("说明", "")
    assert prompts.system_prompt("说明", [""]) == prompts.system_prompt("说明", [])
    kaistudy.uploads = {"合同.pdf": 4, "论文.pdf": 2}
    assert "合同.pdf、论文.pdf" in run(kaistudy, prompt)[1]


def test_the_command_is_listed():
    assert "kb" in listed(Toolbox()) and asyncio.run(interpret('/kb add "D:/a b.pdf"', Toolbox())) == Notice("", "kb", 'add "D:/a b.pdf"')


@pytest.fixture
def client(kaistudy, monkeypatch):
    monkeypatch.setattr(api, "open_toolbox", lambda: Toolbox([Server("kaistudy", Connection(kaistudy.server()))]))
    monkeypatch.setattr(api.limiter, "enabled", False)
    monkeypatch.delenv("KAIGENT_API_KEY", raising=False)
    with TestClient(api.app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_the_api_uploads_lists_and_removes(client, kaistudy):
    job = client.post("/knowledge", files={"file": ("论文.pdf", io.BytesIO(b"x" * 1_200_000))}).json()
    assert job["state"] == "queued" and len(kaistudy.parts[job["id"]]) == 1_200_000
    while (now := client.get(f"/knowledge/jobs/{job['id']}").json())["state"] != "done":
        pass
    assert now["name"] == "论文.pdf" and [one["name"] for one in client.get("/knowledge").json()["uploads"]] == ["论文.pdf"]
    assert client.get("/knowledge/jobs/没有").status_code == 404
    refused = client.post("/knowledge", files={"file": ("a.exe", b"x")})
    assert refused.status_code == 409 and "只支持" in refused.json()["error"]
    assert client.delete("/knowledge/论文.pdf").json() == {"removed": "论文.pdf", "chunks": 4}
    assert client.delete("/knowledge/论文.pdf").status_code == 409
    assert "上传接口" in client.post("/runs", json={"question": "/kb add D:/a.pdf"}).json()["notice"]
    assert "知识库共 5 份" in client.post("/query", json={"question": "/kb"}).json()["answer"]


def test_the_api_needs_the_key_and_the_knowledge_base(client, monkeypatch):
    client.app.state.toolbox.servers.clear()
    assert client.get("/knowledge").status_code == 503
    monkeypatch.setenv("KAIGENT_API_KEY", "right")
    for method, path in (("GET", "/knowledge"), ("POST", "/knowledge"), ("DELETE", "/knowledge/a"), ("GET", "/knowledge/jobs/a")):
        assert client.request(method, path).status_code == 401
