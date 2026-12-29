import asyncio
import threading
import time

import httpx
import pytest
import uvicorn
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent import settings, trace
from agent.harness import chat, trash
from agent.harness.knowledge import KnowledgeBase
from agent.harness.toolbox import Toolbox, open_toolbox
from tests.fake_kaistudy import server
from tests.test_loop import model, says  # noqa: F401  model 是 fixture


@pytest.fixture
def phoenix(monkeypatch):
    """假的 Phoenix：calls 是收到的删除请求，status 可以改成其他状态码，None 表示没有启动。"""

    class Phoenix:
        calls: list[str] = []
        status: int | None = 204

    def delete(url, timeout):
        if Phoenix.status is None:
            raise httpx.ConnectError("没有启动")
        Phoenix.calls.append(url)
        return httpx.Response(Phoenix.status, request=httpx.Request("DELETE", url))

    Phoenix.calls = []
    monkeypatch.setattr(trace.httpx, "delete", delete)
    monkeypatch.setattr(trace, "ENABLED", True)
    monkeypatch.setattr(trace, "ENDPOINT", "http://phoenix:6006/v1/traces")
    return Phoenix


def ask_and_purge(session):
    asyncio.run(chat.chat(session, "你好", Toolbox()))
    trash.default_sessions().delete(session)
    trash.purge_session(session)


def test_every_span_of_a_question_belongs_to_its_session(model, monkeypatch):  # noqa: F811
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "_tracer", provider.get_tracer("test"))
    model(lambda messages, allow_tools: says("好"))
    asyncio.run(chat.chat("一", "你好", Toolbox()))
    spans = exporter.get_finished_spans()
    assert spans and {span.attributes["session.id"] for span in spans} == {"一"}


def test_purging_a_session_also_deletes_its_traces(model, phoenix):  # noqa: F811
    model(lambda messages, allow_tools: says("好"))
    ask_and_purge("a/b")
    assert phoenix.calls == ["http://phoenix:6006/v1/sessions/a%2Fb"]
    assert trash.default_sessions().traces_to_forget() == []


@pytest.mark.parametrize("status", [None, 500])
def test_traces_are_deleted_later_when_phoenix_is_down(model, phoenix, status):  # noqa: F811
    model(lambda messages, allow_tools: says("好"))
    phoenix.status = status
    ask_and_purge("一")
    assert trash.default_sessions().load("一") == [] and trash.default_sessions().traces_to_forget() == ["一"]
    phoenix.status = 404  # 本来就没有记录，也算删掉了
    trash.clean()
    assert trash.default_sessions().traces_to_forget() == []


def test_sessions_without_traces_never_contact_phoenix(model, phoenix, monkeypatch):  # noqa: F811
    monkeypatch.setattr(trace, "ENABLED", False)
    model(lambda messages, allow_tools: says("好"))
    ask_and_purge("一")
    assert phoenix.calls == []


class Served:
    """在后台线程里用 HTTP 启动假的知识库，和 KAIStudy 的启动方式一致。"""

    def __init__(self, port):
        app = server.streamable_http_app(stateless_http=True)
        self.server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))

    def __enter__(self):
        self.thread = threading.Thread(target=self.server.run)
        self.thread.start()
        while not self.server.started:
            time.sleep(0.05)
        return self

    def __exit__(self, *_):
        self.server.should_exit = True
        self.thread.join()


def test_knowledge_base_over_http_survives_a_restart(monkeypatch, unused_port):
    monkeypatch.setattr(settings, "KAISTUDY_URL", f"http://127.0.0.1:{unused_port}/mcp")

    async def go():
        toolbox = open_toolbox()
        try:
            assert toolbox.schemas and len(await toolbox.schemas()) == 8  # 还没启动，只有内置工具
            with Served(unused_port):
                assert "原文" in await toolbox.call("kaistudy_search", {"query": "a"})
            with pytest.raises(Exception):
                await toolbox.call("kaistudy_search", {"query": "b"})
            assert len(await toolbox.schemas()) == 8
            with Served(unused_port):
                assert len(await toolbox.schemas()) == 10
                assert "原文" in await toolbox.call("kaistudy_search", {"query": "c"})
        finally:
            await toolbox.close()

    asyncio.run(go())


@pytest.fixture
def unused_port():
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
