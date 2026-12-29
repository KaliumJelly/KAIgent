"""接入其他 MCP 服务器：配置、工具名、开关、确认，以及中断后不重跑。"""
import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp.server import MCPServer

from agent import settings
from agent.harness import chat, mcp, permission, prompts
from agent.harness.mcp import Connection, ResultUnknown, Server, ServerConfig, config, load_config, tool_name
from agent.harness.rules import RULES
from agent.harness.toolbox import BUILTIN_SCHEMAS, Toolbox, open_toolbox
from agent.harness.tools.page import PAGE_CHARS
from agent.runtime.control import Control, NeedsApproval
from agent.runtime.executor import UNKNOWN, Rule
from tests.fake_kaistudy import server as kaistudy
from tests.test_loop import call, says
from tests.test_resume import Killed, World

FAKE = str(Path(__file__).with_name("fake_kaistudy.py"))


def configure(**data):
    settings.MCP_FILE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    config.cache_clear()
    return load_config(settings.MCP_FILE)


def notes(log):
    """一个会改东西的服务器。"""
    server = MCPServer("notes", log_level="ERROR")

    @server.tool()
    async def add(text: str) -> str:
        """加一条"""
        log.append(text)
        return f"加好了 {text}"

    @server.tool()
    async def show(size: int = 1) -> str:
        """看全部"""
        return "字" * size + "末尾"

    return server


def names(schemas):
    return [schema["function"]["name"] for schema in schemas]


def test_reads_the_common_format(monkeypatch):
    monkeypatch.setenv("TOKEN_FOR_TEST", "秘密")
    found = configure(mcpServers={
        "local": {"command": "uvx", "args": ["a", "${NOT_SET:-默认}"], "env": {"T": "${TOKEN_FOR_TEST}"}, "timeout": 5, "readOnlyTools": ["show"]},
        "web": {"type": "http", "url": "https://a.test/mcp", "headers": {"Authorization": "Bearer ${TOKEN_FOR_TEST}"}, "description": "资料"},
        "later": {"command": "x", "enabled": False},
    }, disabledTools=["web_search"])  # fmt: skip
    local, web, later = found.servers
    assert (local.command, local.args, dict(local.env), local.timeout, local.read_only) == ("uvx", ("a", "默认"), {"T": "秘密"}, 5, ("show",))
    assert (web.url, dict(web.headers), web.description) == ("https://a.test/mcp", {"Authorization": "Bearer 秘密"}, "资料")
    assert not later.enabled and found.disabled == ("web_search",)


@pytest.mark.parametrize(
    "values, reason",
    [
        ({"command": "x", "url": "http://a"}, "只能写一个"),
        ({}, "只能写一个"),
        ({"command": "x", "env": {"A": "${NOT_SET_ANYWHERE}"}}, "没有设置环境变量 NOT_SET_ANYWHERE"),
        ({"command": "x", "arguments": []}, "不认识的项：arguments"),
        ({"command": ["x"]}, "command 的类型不对"),
        ({"command": "x", "timeout": True}, "timeout 的类型不对"),
        ({"type": "sse", "url": "http://a"}, "不支持 sse"),
        ("x", "要写成对象"),
    ],
)
def test_a_mistake_only_skips_that_server(caplog, values, reason):
    found = configure(mcpServers={"bad": values, "好的": {"command": "x"}, "good": {"command": "x"}})
    assert [one.name for one in found.servers] == ["good"]
    assert reason in caplog.text and "名称只能用" in caplog.text


def test_a_broken_file_keeps_the_knowledge_base(caplog, monkeypatch):
    monkeypatch.setattr(settings, "KAISTUDY_URL", "http://kb.test/mcp")
    settings.MCP_FILE.write_text("{坏的", encoding="utf-8")
    assert [(one.name, one.url) for one in load_config(settings.MCP_FILE).servers] == [("kaistudy", "http://kb.test/mcp")]
    assert "格式不对" in caplog.text
    settings.MCP_FILE.unlink()
    assert [one.name for one in load_config(settings.MCP_FILE).servers] == ["kaistudy"]


def test_the_shipped_file_only_has_the_knowledge_base(monkeypatch):
    monkeypatch.setattr(settings, "KAISTUDY_URL", "http://kb.test/mcp")
    found = load_config(settings.PROJECT_ROOT / "mcp.json")
    assert [one.name for one in found.servers] == ["kaistudy"] and found.disabled == ()


def test_tool_names_are_valid_and_never_clash():
    assert tool_name("notes", "add") == "mcp__notes__add" and tool_name("kaistudy", "search") == "kaistudy_search"
    odd = [tool_name("notes", name) for name in ("a.b", "a/b", "a_b", "查找", "x" * 80, "x" * 81)]
    assert len(set(odd)) == len(odd) and all(len(name) <= 64 and name.isascii() for name in odd)


def test_tools_from_several_servers():
    box = Toolbox([Server("kaistudy", Connection(kaistudy)), Server("notes", Connection(notes([])), ServerConfig("notes", description="笔记"))])

    async def go():
        try:
            return await box.schemas(), await box.call("mcp__notes__add", {"text": "甲"})
        finally:
            await box.close()

    schemas, result = asyncio.run(go())
    assert names(schemas) == ["kaistudy_search", "kaistudy_read", *names(BUILTIN_SCHEMAS), "mcp__notes__add", "mcp__notes__show"]
    assert result == "加好了 甲" and "- notes：笔记" in box.prompt


def test_one_broken_server_does_not_affect_the_others(caplog):
    box = Toolbox([Server("bad", Connection(mcp.StdioServerParameters(command="不存在的命令"))), Server("notes", Connection(notes([])))])

    async def go():
        try:
            return await box.schemas()
        finally:
            await box.close()

    assert "mcp__notes__add" in names(asyncio.run(go()))
    assert "MCP 服务器 bad 不可用" in caplog.text and box.servers[0].error and not box.servers[1].error


def test_a_slow_server_is_used_once_it_is_ready(monkeypatch):
    monkeypatch.setattr(settings, "MCP_CONNECT_S", 0.05)
    ready = asyncio.Event()

    class Slow(Connection):
        async def describe(self):
            await ready.wait()
            return await super().describe()

    box = Toolbox([Server("notes", Slow(notes([])))])

    async def go():
        try:
            first = await asyncio.gather(box.schemas(), box.schemas())  # 同时问的两个问题
            ready.set()
            await asyncio.sleep(0.3)
            return first, await box.schemas()
        finally:
            await box.close()

    first, later = asyncio.run(go())
    assert [names(one) for one in first] == [names(BUILTIN_SCHEMAS)] * 2 and "mcp__notes__add" in names(later)


def test_tools_can_be_turned_off(caplog):
    box = Toolbox([Server("notes", Connection(notes([])))], disabled=["web_search", "mcp__notes__add", "写错的", "memory_write"])

    async def go():
        try:
            schemas = await box.schemas()
            await box.schemas()
            with pytest.raises(ValueError, match="关掉"):
                await box.call("mcp__notes__add", {"text": "甲"})
            return schemas
        finally:
            await box.close()

    found = names(asyncio.run(go()))
    assert "web_search" not in found and "mcp__notes__add" not in found and "mcp__notes__show" in found
    assert caplog.text.count("写错的") == 1 and "memory_write" in caplog.text and "这个工具，或者它不能关：web_search" not in caplog.text
    system = prompts.system_prompt("", [box.prompt])
    assert "用户关掉了这些工具" in system and "web_search" in box.prompt
    assert Toolbox().prompt == "" and prompts.system_prompt("", [""]) == prompts.system_prompt("", [])


def test_open_toolbox_follows_the_file(monkeypatch):
    monkeypatch.setattr(settings, "KAISTUDY_URL", "http://127.0.0.1:9/mcp")
    configure(mcpServers={"off": {"command": "x", "enabled": False}, "fake": {"command": sys.executable, "args": [FAKE]}, "kaistudy": {"enabled": False}})
    box = open_toolbox()
    assert [one.name for one in box.servers] == ["fake"] and sorted(box.off) == ["kaistudy", "off"]
    assert [one.name for one in open_toolbox(extensions=False).servers] == ["kaistudy"]

    async def go():
        try:
            return names(await box.schemas()), await box.call("mcp__fake__search", {"query": "甲"})
        finally:
            await box.close()

    found, result = asyncio.run(go())
    assert found[-2:] == ["mcp__fake__search", "mcp__fake__read"] and "关于甲的原文" in result


def test_only_tools_the_user_calls_read_only_skip_the_question():
    configure(mcpServers={"notes": {"command": "x", "readOnlyTools": ["show"], "timeout": 5}})
    add, show, strange = (RULES.get(name, Rule()) for name in ("mcp__notes__add", "mcp__notes__show", "mcp__gone__x"))
    assert add.asks({}) and add.writes and not add.repeatable and add.timeout_s == 5
    assert show.asks is None and not show.writes and show.repeatable and show.timeout_s == 5
    assert strange.asks({}) and not strange.repeatable


class Notes(World):
    """真实的数据库，加上一个会改东西的 MCP 服务器。"""

    def __init__(self, folder, monkeypatch):
        super().__init__(folder, monkeypatch)
        self.log, self.sessions_started = [], self.sessions.start("占位", "建表", None)

    def go(self, begin, *args, **options):
        async def run():
            box = Toolbox([Server("notes", Connection(notes(self.log)))])
            try:
                return await begin("会话", *args, box, Control(self.events.append), **options)
            finally:
                await box.close()

        return asyncio.run(run())

    def pending(self):
        return permission.requests(self.sessions, "会话", self.sessions.load("会话")[-1].id)

    def pick(self, choice):
        permission.choose(self.sessions, "会话", self.sessions.load("会话")[-1].id, self.pending()[0], choice)


@pytest.fixture
def world(tmp_path, monkeypatch):
    configure(mcpServers={"notes": {"command": "x", "readOnlyTools": ["show"]}})
    return Notes(tmp_path, monkeypatch)


def add(text, id="1"):
    return call("mcp__notes__add", json.dumps({"text": text}), id)


def replies(*steps):
    return lambda messages: steps[sum(m["role"] == "assistant" for m in messages)]


def test_external_tools_ask_first_even_in_auto_mode(world):
    world.respond = replies(says("", add("甲"), call("mcp__notes__show", "{}", "2")), says("", add("乙")), says("好了"))
    world.sessions.start("会话", "占位", None)
    world.sessions.set_mode("会话", permission.AUTO)
    with pytest.raises(NeedsApproval):
        world.go(chat.chat, "记两条", attended=True)
    assert world.log == [] and [one.name for one in world.pending()] == ["mcp__notes__add"]
    world.pick(permission.ALWAYS)
    run = world.go(chat.resume, attended=True)  # 以后都允许，第二次不再问
    assert run.answer == "好了" and world.log == ["甲", "乙"]
    assert world.sessions.permission("会话")[1] == ["mcp__notes__add"]


def test_external_tools_are_refused_when_nobody_is_there(world):
    world.respond = replies(says("", add("甲")), says("做不了"))
    run = world.go(chat.chat, "记一条")
    assert run.answer == "做不了" and world.log == [] and run.steps[0]["tool_calls"][0]["permission"] == "unattended"


def test_an_interrupted_external_call_is_not_repeated(world, monkeypatch):
    world.respond = replies(says("", add("甲")), says("不确定有没有记上"))
    world.sessions.start("会话", "占位", None)
    world.sessions.allow_always("会话", "mcp__notes__add")
    real = Connection.call

    async def die(self, name, arguments, repeatable=True):
        await real(self, name, arguments, repeatable)  # 对方已经执行了
        raise Killed

    monkeypatch.setattr(Connection, "call", die)
    with pytest.raises(Killed):
        world.go(chat.chat, "记一条", attended=True)
    monkeypatch.setattr(Connection, "call", real)
    world.restart()
    run = world.go(chat.resume, attended=True)
    assert world.log == ["甲"] and run.answer == "不确定有没有记上"
    assert world.asked[-1][-1] == {"role": "tool", "tool_call_id": "1", "content": UNKNOWN}


def test_a_lost_connection_repeats_only_harmless_calls():
    calls = []

    class Flaky(Connection):
        async def _connect(self):
            class Client:
                async def call_tool(self, name, arguments):
                    calls.append(name)
                    raise mcp.ConnectionClosedError(-32000, "断了")

            return Client()

        async def _drop(self, client):
            pass

    async def go(repeatable, error):
        with pytest.raises(error):
            await Flaky(None).call("x", {}, repeatable)

    asyncio.run(go(False, ResultUnknown))
    assert len(calls) == 1
    asyncio.run(go(True, mcp.ConnectionClosedError))
    assert len(calls) == 3


def test_long_results_can_be_read_on(world):
    size = PAGE_CHARS + 500

    def respond(messages):
        done = [m for m in messages if m["role"] == "tool"]
        if not done:
            return says("", call("mcp__notes__show", json.dumps({"size": size}), "1"))
        if len(done) == 1:
            assert len(done[0]["content"]) < PAGE_CHARS + 200
            id = done[0]["content"].split("id：")[1][:12]
            return says("", call("history_read", json.dumps({"id": id, "start": PAGE_CHARS}), "2"))
        return says("看到末尾" if "末尾" in done[1]["content"] else "没看到")

    world.respond = respond
    assert world.go(chat.chat, "看全部").answer == "看到末尾"
