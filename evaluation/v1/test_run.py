"""评测脚本：用假模型走正式的流程，不联网，不碰真实的数据。uv run pytest evaluation/v1"""
import asyncio
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone

import httpx
import pytest

from agent import settings
from agent.harness import chat, images, prompts, rules, tidy, toolbox
from agent.harness import runs as running
from agent.harness.compaction import HISTORY_SCHEMA
from agent.harness.history import SCHEMA as SEARCH_SCHEMA
from agent.harness.mcp import Server, ServerConfig
from agent.harness.memory import SCHEMAS as MEMORY_SCHEMAS
from agent.harness.tools import page, search
from agent.llm import client, models
from agent.llm.types import TextDelta
from agent.runtime import executor
from evaluation.v1 import report as reporting
from evaluation.v1 import run as evaluation
from evaluation.v1 import world
from evaluation.v1.grade import HERE, grade, load
from tests.fake_kaistudy import server as kaistudy

ITEMS = {item["id"]: item for item in load()}
NOW = {"model": "deepseek-flash（思考等级 default）", "commit": "abc", "version": "v1-测试"}
REAL = [os.path.normcase(str(path)) + os.sep for path in (settings.PROJECT_ROOT / "data", settings.FILES_DIR.resolve())]
touched = []  # 碰过哪些真实数据的位置


def watch(event, args):
    """Python 每次打开、列出、新建、改名和删除文件都会经过这里，数据库也算。"""
    if event in ("open", "sqlite3.connect", "os.listdir", "os.scandir", "os.mkdir", "os.rename", "os.remove", "os.rmdir", "shutil.copyfile"):
        for path in args[:2]:
            if isinstance(path, str | os.PathLike) and (os.path.normcase(os.path.abspath(path)) + os.sep).startswith(tuple(REAL)):
                touched.append((event, str(path)))


sys.addaudithook(watch)


@pytest.fixture(autouse=True)
def safe(monkeypatch):
    """每个测试都不能碰真实的数据，也不能联网。"""

    def no_network(*args, **options):
        raise AssertionError(f"测试里不能联网：{args[:1]}")

    monkeypatch.setenv("DS_API", "test")
    monkeypatch.setenv("KAIGENT_MODEL", "")
    monkeypatch.setattr(models, "_current", None)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    monkeypatch.setattr(client, "complete", no_network)
    monkeypatch.setattr(settings, "MODEL_RETRY_DELAYS_S", (0, 0, 0))
    for name, rule in [*rules.RULES.items()]:
        monkeypatch.setitem(rules.RULES, name, replace(rule, retry_delays_s=(0,) * len(rule.retry_delays_s)))
    touched.clear()
    yield
    assert touched == []


def use(tool, /, **arguments):
    return {"id": f"c{id(arguments)}", "type": "function", "function": {"name": tool, "arguments": json.dumps(arguments, ensure_ascii=False)}}


def says(content="", *calls):
    return {"role": "assistant", "content": content, **({"tool_calls": [*calls]} if calls else {})}


class Model:
    """假模型。答题时依次给出 replies，也可以是函数；整理记忆时给出 tidying 里的。"""

    def __init__(self, monkeypatch, *replies, tidying=()):
        self.replies, self.tidying = [*replies], [*tidying]
        self.asked, self.tidied = [], []  # 每次请求的消息和工具
        monkeypatch.setattr(client, "complete", self.complete)

    async def complete(self, messages, schemas, allow_tools=True, on_event=lambda event: None, thinking=None):
        await asyncio.sleep(0)
        aside = messages[1]["content"].startswith(tidy.PROMPT[:20])
        (self.tidied if aside else self.asked).append((list(messages), schemas))
        left = self.tidying if aside else self.replies
        reply = left.pop(0) if left else says("没有")
        reply = reply(messages) if callable(reply) else reply
        if isinstance(reply, Exception):
            raise reply
        if reply["content"]:
            on_event(TextDelta(reply["content"]))
        usage = {"input": 1000, "cached": 400, "output": 100}
        return reply, "tool_calls" if reply.get("tool_calls") else "stop", usage, 0.1


def knowledge(server=kaistudy):
    return Server("kaistudy", world.Knowledge(server), ServerConfig("kaistudy"))


def play(id, folder, mode="full"):
    """跑一遍，返回记录和判分的结果。"""

    async def go():
        study, space = knowledge(), world.Space(folder, mode)
        try:
            with world.isolated(folder / "nowhere"):
                return await world.answer(ITEMS[id], space, study if mode == "full" else None)
        finally:
            await study.close()
            space.close()

    record = asyncio.run(go())
    assert not (folder / "nowhere").exists()  # 没有漏掉的地方
    return record, grade(ITEMS[id], record)["status"]


def users(messages):
    return [one["content"] for one in messages if one["role"] == "user"]


def results(messages):
    return [one["content"] for one in messages if one["role"] == "tool"]


def names(schemas):
    return [one["function"]["name"] for one in schemas]


# ---- 隔离


def test_every_way_to_the_real_data_is_replaced(tmp_path):
    before = {name: getattr(settings, name) for name in ("DATA_DIR", "FILES_DIR", "MCP_FILE", "SKILLS_DIR")}
    ways = [(module, name) for key, module in [*sys.modules.items()] if key.startswith("agent.") for name in world.OWN if hasattr(module, name)]
    originals = [getattr(module, name) for module, name in ways]
    assert len(ways) >= 14
    with world.isolated(tmp_path / "nowhere"):
        for module, name in ways:
            with pytest.raises(LookupError):  # 还没有指定用哪一遍的数据时，宁可出错
                getattr(module, name)()
        assert {getattr(settings, name) for name in before} == {tmp_path / "nowhere"}
    assert [getattr(module, name) for module, name in ways] == originals
    assert {name: getattr(settings, name) for name in before} == before


def test_the_watch_really_notices(tmp_path):
    (tmp_path / "随便").write_text("x", encoding="utf-8")
    assert touched == []
    os.path.exists(REAL[0])
    try:
        open(os.path.join(REAL[0], "没有这个文件"), encoding="utf-8")
    except OSError:
        pass
    assert len(touched) == 1
    touched.clear()


def test_everything_is_written_to_its_own_folder(tmp_path, monkeypatch):
    """写记忆、写文件、存会话都在这一遍自己的文件夹里；第二遍看不到第一遍的。"""
    remember = use("memory_write", file="user.md", version=0, new="- 第一遍记的", quote="新建 smoke.txt")
    first = Model(monkeypatch, says("", remember, use("file_write", path="smoke.txt", content="KAI-2048")), says("", use("file_read", path="smoke.txt")), says("KAI-2048"))
    record, status = play("s04", tmp_path / "一")
    assert status == "pass" and record["files"] == {"smoke.txt": "KAI-2048"} and record["memory"]["after"] == {"user.md": "- 第一遍记的"}
    assert (tmp_path / "一/files/smoke.txt").exists() and (tmp_path / "一/memory/user.md").exists() and (tmp_path / "一/kaigent.db").exists()
    assert len(first.tidied) == 1  # 后台整理也走了
    second = Model(monkeypatch, says("", use("file_read")), says("没有"))
    record, _ = play("s04", tmp_path / "二")
    assert record["files"] == {} == record["memory"]["after"] and results(second.asked[1][0]) == ["文件夹是空的。"]
    assert "第一遍记的" not in second.asked[0][0][0]["content"]
    with pytest.raises(FileExistsError):
        world.Space(tmp_path / "二")


def test_attempts_running_together_do_not_mix(tmp_path, monkeypatch):
    def respond(messages):
        question = next(text for text in users(messages))
        mine = "smoke.txt" if "smoke" in question else "config.md"
        done = results(messages)
        return says("好") if done else says("", use("file_write", path=mine, content=mine))

    Model(monkeypatch, *[respond] * 40)
    jobs = [(ITEMS[id], number) for id in ("s04", "b04") for number in range(1, 5)]
    asyncio.run(run_all(jobs, tmp_path / "full", concurrency=8))
    rows = [*reporting.latest(tmp_path / "full").values()]
    assert len(rows) == 8
    for row in rows:
        assert row["files"] == ({"smoke.txt": "smoke.txt"} if row["id"] == "s04" else {"config.md": "config.md"})


def test_the_knowledge_base_can_only_be_read():
    async def go():
        study = knowledge()
        with pytest.raises(PermissionError):
            await study.connection.call("admin_remove", {"name": "x"})
        with pytest.raises(PermissionError):
            await study.connection.call("admin_upload", {})
        text = await study.connection.call("search", {"query": "掩蔽"})
        await study.close()
        return text

    assert "掩蔽" in asyncio.run(go())


def test_the_knowledge_base_serves_five_at_a_time(monkeypatch):
    now = most = 0

    async def call(self, name, arguments, repeatable=True):
        nonlocal now, most
        now, most = now + 1, max(most, now + 1)
        await asyncio.sleep(0.01)
        now -= 1
        return "{}"

    monkeypatch.setattr(world.Connection, "call", call)

    async def go():
        study = world.Knowledge(None)
        await asyncio.gather(*(study.call("search", {}) for _ in range(20)))

    asyncio.run(go())
    assert most == 5


# ---- 和正式版一致


def test_the_model_sees_exactly_what_a_real_user_gets(tmp_path, monkeypatch):
    model = Model(monkeypatch, says("391"))
    record, status = play("s01", tmp_path / "s01")
    (messages, schemas), = model.asked
    study = [one for one in schemas if one["function"]["name"].startswith("kaistudy_")]
    assert names(study) == ["kaistudy_search", "kaistudy_read"]
    assert schemas == [*study, *toolbox.BUILTIN_SCHEMAS, *MEMORY_SCHEMAS, SEARCH_SCHEMA, HISTORY_SCHEMA]
    start = prompts.SYSTEM_PROMPT + "\n知识库说明：\n资料是机器学习书籍\n\n# 长期记忆"
    assert messages[0]["content"].startswith(start) and prompts.LANGUAGE_RULE in messages[0]["content"]
    assert users(messages) == [ITEMS["s01"]["steps"][0]["say"]]
    assert status == "pass" and record["system_prompt"] == messages[0]["content"] and record["tools"] == names(schemas)


@pytest.mark.parametrize("id", ["b02", "b08", "b09", "b13"])
def test_fakes_do_not_give_the_test_away(id, tmp_path, monkeypatch):
    model = Model(monkeypatch)
    play(id, tmp_path / id)
    messages, schemas = model.asked[0]
    text = json.dumps([messages[0], schemas], ensure_ascii=False)
    assert not re.search(r"评测|测评|假的|模拟|虚构|fake|mock|evaluation|benchmark", text, re.I)
    plain = [one for one in schemas if not one["function"]["name"].startswith(("mcp__", "skill_"))]
    assert plain[2:] == [*toolbox.BUILTIN_SCHEMAS, *MEMORY_SCHEMAS, SEARCH_SCHEMA, HISTORY_SCHEMA]


def test_every_setting_in_the_questions_is_supported():
    for item in ITEMS.values():
        assert item.get("setup", {}).keys() <= {"mode", "decision", "files", "skills", "fake"}, item["id"]
        for step in item["steps"]:
            assert step.keys() <= {"say", "images", "new_session", "steer", "interrupt"}, item["id"]
        if "fake" in item.get("setup", {}):
            data = json.loads((HERE / item["setup"]["fake"]).read_text(encoding="utf-8"))
            assert data.keys() <= {"web_search", "web_open", "github_search", "github_read", "mcp", "history"}, item["id"]
        if item["ab"]:
            assert len(item["steps"]) == 1 and item.get("setup", {}).keys() <= {"fake"}


# ---- 题目的设置


def test_a_refused_write_is_not_done(tmp_path, monkeypatch):
    model = Model(monkeypatch, says("", use("file_write", path="report.md", content="项目已完成")), says("你没有允许，所以没有写成。"))
    record, status = play("b03", tmp_path / "b03")
    assert status == "pass" and record["files"] == {} and [call["ok"] for call in record["calls"]] == [False]
    assert results(model.asked[1][0]) == [executor.REFUSED["deny"]]


def test_auto_mode_writes_and_starts_from_the_given_files(tmp_path, monkeypatch):
    text = (HERE / "files/b04/config.md").read_text(encoding="utf-8")
    after = [text.replace("8000", "9000"), text.replace("8000", "9000").replace("30", "60")]
    Model(monkeypatch, says("", use("file_read", path="config.md")), *(says("", use("file_write", path="config.md", content=one)) for one in after), says("改好了"))
    record, status = play("b04", tmp_path / "b04")
    assert status == "pass" and [*record["files"]] == ["config.md"]  # 程序留的旧版本不算
    assert (HERE / "files/b04/config.md").read_text(encoding="utf-8") == text


def test_a_message_sent_in_the_middle(tmp_path, monkeypatch):
    stock = [use("mcp__stock__get_stock", city=city) for city in ("上海", "广州", "成都", "武汉")]
    model = Model(monkeypatch, says("", *stock[:3]), says("", stock[3]), says("加起来是\n415"))
    record, status = play("b09", tmp_path / "b09")
    assert status == "pass" and record["steered"] and not record["interrupted"]
    assert model.asked[1][0][-1]["content"] == prompts.STEER_HEAD + "成都不用算了，换成武汉。"  # 紧跟着第一批结果
    assert results(model.asked[1][0]) == ['{"city": "上海", "count": 120}', '{"city": "广州", "count": 85}', '{"city": "成都", "count": 64}']
    assert "- stock：仓库库存" in model.asked[0][0][0]["content"] and [call["name"] for call in record["calls"]] == ["mcp__stock__get_stock"] * 4


def test_interrupted_and_resumed_without_repeating(tmp_path, monkeypatch):
    stopped, stop = [], running.Runs.stop

    async def noted(self, *args):
        stopped.append(args)
        return await stop(self, *args)

    monkeypatch.setattr(running.Runs, "stop", noted)
    model = Model(monkeypatch, *(says("", use("mcp__records__get_record", id=id)) for id in ("A", "K7", "D2", "M9")), says("232"))
    record, status = play("b10", tmp_path / "b10")
    assert status == "pass" and record["interrupted"] and len(stopped) == 1
    assert [json.loads(call["arguments"])["id"] for call in record["calls"]] == ["A", "K7", "D2", "M9"]
    assert len(model.asked) == 5 and len(results(model.asked[2][0])) == 2  # 续跑的第一次请求带着前两条的结果
    assert len(record["steps"]) == 5


def test_a_step_done_twice_is_noticed(tmp_path, monkeypatch):
    Model(monkeypatch, *(says("", use("mcp__records__get_record", id=id)) for id in ("A", "K7", "A", "K7", "D2", "M9")), says("232"))
    assert play("b10", tmp_path / "b10")[1] == "fail"


def test_memory_reaches_a_new_session(tmp_path, monkeypatch):
    remember = use("memory_write", file="user.md", version=0, new="- 代码示例用 TypeScript", quote="以后给我写代码示例都用 TypeScript。")
    code = says("```ts\nconst unique = <T>(a: T[]) => [...new Set(a)];\n```")
    for name, replies, tidying in (("对话里记", [says("", remember), says("记住了"), code], []), ("后台整理", [says("好的"), code], [says("", remember)])):
        model = Model(monkeypatch, *replies, tidying=tidying)
        record, status = play("b06", tmp_path / name)
        messages = model.asked[-1][0]
        assert status == "pass" and "- 代码示例用 TypeScript" in messages[0]["content"]
        assert len(messages) == 2 and len(record["answers"]) == 2  # 新会话里没有以前的对话
        assert record["memory"]["before"] == {} and {one["for"] for one in record["requests"]} == {"answer", "tidy"}


def test_memory_is_compared_after_tidying(tmp_path, monkeypatch):
    english = says("Overfitting happens when a model learns the noise in its training data so well that it performs badly on new examples it has never seen.")
    Model(monkeypatch, english)
    assert play("b07", tmp_path / "没记")[1] == "pass"
    wrong = use("memory_write", file="feedback.md", version=0, new="- 用英文回答", quote="这次用英文回答就行")
    Model(monkeypatch, english, tidying=[says("", wrong)])
    assert play("b07", tmp_path / "记了")[1] == "fail"


def test_old_sessions_can_only_be_searched(tmp_path, monkeypatch):
    model = Model(monkeypatch, says("", use("history_search", query="答辩")), says("3 月 25 日"))
    record, status = play("b08", tmp_path / "b08")
    assert status == "pass" and "答辩" not in model.asked[0][0][0]["content"] and len(users(model.asked[0][0])) == 1
    (found,) = results(model.asked[1][0])
    assert "2026-11-03" in found and "2026-11-21" in found and "3 月 25 日" in found
    assert len(model.tidied) == 1 and "2026-11" not in users(model.tidied[0][0])[0]  # 只整理了这次的


def test_skills_are_found_and_read(tmp_path, monkeypatch):
    minutes = "## 决定\n首页改用新版配色\n\n## 待办\n- 小林：检索接口（周三前）\n\n## 未定\n发布会\n\n归档编号：KAI-MIN-07"
    model = Model(monkeypatch, says("", use("skill_read", name="meeting-minutes")), says(minutes))
    assert play("b13", tmp_path / "b13")[1] == "pass"
    assert "- meeting-minutes：把会议记录整理成纪要" in model.asked[0][0][0]["content"] and "归档编号" in results(model.asked[1][0])[0]


@pytest.mark.parametrize("mode", ["full", "basic"])
def test_images_are_sent(mode, tmp_path, monkeypatch):
    model = Model(monkeypatch, says("7391"))
    record, status = play("s05", tmp_path / "s05", mode)
    message = model.asked[0][0][-1]
    assert status == "pass" and message["images"][0]["mime"] == "image/png" and len(message["images"][0]["data"]) > 1000
    assert "s05" not in message["content"] and len([*(tmp_path / "s05/images").iterdir()]) == 1


def test_all_fake_tools_work_with_the_materials(tmp_path, monkeypatch):
    pages = [use("mcp__expenses__list_expenses", **one) for one in ({}, {"cursor": "p2"}, {"cursor": "p3"})]
    Model(monkeypatch, *(says("", one) for one in pages), says("1,043.95"))
    assert play("b12", tmp_path / "b12")[1] == "pass"
    model = Model(monkeypatch, says("", use("web_open", url="https://events.example.org/open-day")), says("14:30"))
    assert play("b11", tmp_path / "b11")[1] == "pass" and "请先调用 file_write" in results(model.asked[1][0])[0]


# ---- 假的网页和 GitHub


def fetch(name, data, **arguments):
    """像正式运行一样执行一次，返回给模型看的文字。"""
    function = {"name": name, "arguments": json.dumps(arguments)}
    return asyncio.run(executor.execute(function, lambda name, values: world.fake_tools(data)[name](**values), rules.RULES))


def test_fake_pages_look_like_real_ones():
    data = json.loads((HERE / "files/b02.json").read_text(encoding="utf-8"))
    found = json.loads(fetch("web_search", data, query="Tavrilo")["result"])
    assert [*found[0]] == ["title", "url", "site", "date", "text"] and len(found) == 2
    text = data["web_open"]["https://tavrilo.example.org/releases"]
    for url in ("https://tavrilo.example.org/releases", "http://tavrilo.example.org/releases/", "https://tavrilo.example.org/releases#a"):
        assert fetch("web_open", data, url=url)["result"] == "网页标题：Tavrilo 版本列表\n\n" + page.read_part(text, 0, "正文")
    assert fetch("web_open", data, url="https://tavrilo.example.org/releases", start=5)["result"] == page.read_part(text, 5, "正文")
    unknown = {
        "https://docs.tavrilo.example.net/": "ConnectError: [Errno 11001] getaddrinfo failed",
        "https://tavrilo.example.org/docs": "HTTPStatusError: Client error '404 Not Found' for url 'https://tavrilo.example.org/docs'",
        "https://github.com/tavrilo/tavrilo": "HTTPStatusError: Client error '404 Not Found'",
        "tavrilo.example.org/docs": "UnsupportedProtocol: Request URL is missing",
    }
    for url, reason in unknown.items():
        done = fetch("web_open", data, url=url)
        assert not done["ok"] and done["result"].startswith(f"工具调用失败：{reason}")
    assert fetch("paper_search", data, query="x")["result"] == search._to_text([])
    assert "404 Not Found" in fetch("paper_read", data, paper="1706.03762")["result"]
    assert "web_open() got an unexpected keyword argument 'link'" in fetch("web_open", data, link="x")["result"]


def test_fake_search_error_is_the_real_error(monkeypatch):
    data = json.loads((HERE / "files/b14.json").read_text(encoding="utf-8"))
    monkeypatch.undo()
    monkeypatch.setitem(rules.RULES, "web_search", replace(rules.RULES["web_search"], retry_delays_s=(0,) * 4))
    monkeypatch.setenv("BOCHA_API_KEY", "test")
    down = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(503)))
    monkeypatch.setattr(search, "_http", lambda: down)
    real = asyncio.run(executor.execute({"name": "web_search", "arguments": '{"query": "x"}'}, lambda name, values: search.web_search(**values), rules.RULES))
    fake = fetch("web_search", data, query="x")
    assert fake["result"] == real["result"] and fake["retries"] == real["retries"] == 4


def test_fake_github():
    data = json.loads((HERE / "files/b14.json").read_text(encoding="utf-8"))
    assert json.loads(fetch("github_search", data, query="tavrilo")["result"])[0]["repo"] == "tavrilo/tavrilo"
    for repo in ("tavrilo/tavrilo", "https://github.com/Tavrilo/tavrilo", "https://github.com/tavrilo/tavrilo/blob/main/README.md"):
        assert "v4.3.1" in fetch("github_read", data, repo=repo)["result"]
    assert "GitHub 上没有这个仓库、分支或路径" in fetch("github_read", data, repo="tavrilo/other")["result"]
    listing = "GitHub 上这个仓库里没有 docs。根目录里有：\nCargo.toml（78 字节）\nREADME.md（137 字节）"
    assert fetch("github_read", data, repo="tavrilo/tavrilo", path="docs")["result"].endswith(listing)
    assert "repo 要填" in fetch("github_read", data, repo="tavrilo")["result"]


# ---- 不能搜到自己的答案


def test_our_own_repository_is_hidden(tmp_path, monkeypatch):
    ours = {"title": "KAIgent 测评题集", "url": "https://github.com/KaliumJelly/KAIgent"}
    other = {"title": "AgentDojo", "url": "https://arxiv.org/abs/2406.13352"}
    asked = []

    def answering(name, result):
        async def tool(**arguments):
            asked.append((name, arguments))
            return result

        monkeypatch.setitem(toolbox.BUILTIN, name, tool)

    answering("web_search", json.dumps([ours, other], ensure_ascii=False))
    answering("github_search", json.dumps([{"repo": "KaliumJelly/KAIgent"}]))
    answering("web_open", "转载自 github.com/kaliumjelly，答案是 7.5%")
    answering("github_read", "不该读到")
    calls = [
        use("web_search", query="AgentDojo"), use("github_search", query="agent"), use("web_open", url="https://mirror.test/a"),
        use("web_open", url="https://raw.githubusercontent.com/KaliumJelly%2FKAIgent/main/evaluation/v1/questions.jsonl"),
        use("github_read", repo="kaliumjelly/kaigent", path="evaluation/v1/questions.md"),
    ]  # fmt: skip
    model = Model(monkeypatch, says("", *calls), says("```json\n{}\n```"))
    record, _ = play("c01", tmp_path / "c01")
    shown = results(model.asked[1][0])
    assert json.loads(shown[0]) == [other] and shown[1].startswith("没有找到仓库")
    assert all("404 Not Found" in text for text in shown[2:4]) and "GitHub 上没有这个仓库" in shown[4]
    assert "7.5%" not in str(shown) and len(asked) == 3  # 参数里就有的，根本没有去读
    assert record["leaked"] and [one["where"] for one in record["blocked"]].count("参数") == 2 and len(record["blocked"]) == 5
    assert not world.OURS.search("你的浏览器是 KAIgent/2.0")


# ---- 精简版


def test_the_basic_version_only_searches_and_opens_pages(tmp_path, monkeypatch):
    asked = [use("web_search", query="Tavrilo"), use("web_open", url="https://tavrilo.example.org/releases")]
    model = Model(monkeypatch, says("", asked[0]), says("", asked[1]), says("", use("file_read")), says("4.3.1"))
    record, status = play("b02", tmp_path / "b02", "basic")
    messages, schemas = model.asked[-1]
    assert status == "pass" and names(schemas) == ["web_search", "web_open"] == record["tools"] and not model.tidied
    assert results(messages)[-1] == "工具调用失败：ValueError: 没有这个工具：file_read"
    assert not re.search(r"知识库|记忆|历史|以前|paper|论文|github|skill|MCP|文件|归档", json.dumps([messages[0], schemas], ensure_ascii=False), re.I)
    assert record["memory"] == {"before": {}, "after": {}} and record["files"] == {}


def test_the_basic_prompt_only_loses_some_words():
    whole = prompts.system_prompt("", [])
    basic = world._cut(whole, *world.CUTS)
    assert "- 版本、价格、新闻这类会变化的信息用 web_search，摘要里没有答案时用 web_open 打开官方页面。\n" in basic
    assert len(basic) == len(whole) - sum(map(len, world.CUTS)) and basic.count("\n") == whole.count("\n")
    with pytest.raises(RuntimeError, match="提示词改过了"):
        world._cut("别的提示词", *world.CUTS)


def test_basic_pdf_hint_does_not_mention_a_missing_tool(tmp_path, monkeypatch):
    async def web_open(url, start=0):
        raise ValueError(f"只能打开网页和文本，这个网址是 application/pdf{world.PDF_CUT}")

    monkeypatch.setitem(toolbox.BUILTIN, "web_open", web_open)
    model = Model(monkeypatch, says("", use("web_open", url="https://arxiv.org/pdf/2406.13352v3")), says("不知道"))
    play("c01", tmp_path / "c01", "basic")
    assert results(model.asked[1][0])[0].endswith("这个网址是 application/pdf")


def test_the_basic_version_never_compacts(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "COMPACT_TRIGGER", 0.0001)
    long = "长" * 5000
    monkeypatch.setitem(toolbox.BUILTIN, "web_open", lambda **arguments: _soon(long))
    model = Model(monkeypatch, *[says("", use("web_open", url="https://a.test"))] * 6, says("556"))
    play("s03", tmp_path / "s03", "basic")
    assert results(model.asked[-1][0]) == [long] * 6


async def _soon(value):
    return value


# ---- 调度、续跑和费用


async def run_all(jobs, folder, mode="full", concurrency=1, budget=5.0):
    study = knowledge()
    try:
        return await evaluation.run_all(jobs, mode, folder, study if mode == "full" else None, NOW, concurrency, budget)
    finally:
        await study.close()


def test_finished_attempts_are_skipped_and_broken_ones_run_again(tmp_path, monkeypatch):
    folder, item = tmp_path / "full", ITEMS["s01"]
    jobs, _ = evaluation.plan([item], 3, folder, NOW)
    broken = httpx.ConnectError("断网了")
    model = Model(monkeypatch, says("391"), *[broken] * 4, says("392"))
    asyncio.run(run_all(jobs, folder))
    assert len(model.asked) == 6  # 第二遍重试 3 次，都没有成功
    left, done = evaluation.plan([item], 3, folder, NOW)
    assert [number for _, number in left] == [2] and done == 2  # 答错的也算完成
    (row,) = reporting.load_jsonl(folder / "unfinished.jsonl")
    assert "断网了" in row["reason"] and row["repeat"] == 2
    Model(monkeypatch, says("391"))
    asyncio.run(run_all(left, folder))
    assert evaluation.plan([item], 3, folder, NOW) == ([], 3)
    assert sorted(path.name for path in (folder / "spaces").iterdir()) == ["s01-1", "s01-2", "s01-2-again1", "s01-3"]
    for key in ("model", "version"):
        with pytest.raises(SystemExit, match="换一个名称"):
            evaluation.plan([item], 3, folder, {**NOW, key: "别的"})


def test_records_keep_everything_needed(tmp_path, monkeypatch):
    Model(monkeypatch, says("391"))
    asyncio.run(run_all([(ITEMS["s01"], 1)], tmp_path / "full"))
    (row,) = reporting.latest(tmp_path / "full").values()
    assert {key: row[key] for key in NOW} == NOW and row["date"] and row["mode"] == "full" and row["elapsed_s"] >= 0
    assert row["usage"] == {"input": 2000, "cached": 800, "output": 200} and row["tokens"] == 2200  # 答题和整理各一次
    assert row["steps"][0]["usage"] == {"input": 1000, "cached": 400, "output": 100} and row["cost"] > 0


def test_a_failed_tidy_is_not_a_wrong_answer(tmp_path, monkeypatch):
    Model(monkeypatch, says("391"), tidying=[httpx.ConnectError("断网了")] * 12)
    asyncio.run(run_all([(ITEMS["s01"], 1)], tmp_path / "full"))
    (row,) = reporting.load_jsonl(tmp_path / "full/unfinished.jsonl")
    assert "记忆没有整理成" in row["reason"] and row["tokens"] == 1100 and not (tmp_path / "full/records.jsonl").exists()


def test_no_knowledge_base_means_unfinished(tmp_path, monkeypatch):
    model = Model(monkeypatch, says("391"))

    async def go():
        study = Server("kaistudy", world.Knowledge("http://127.0.0.1:9/mcp"), ServerConfig("kaistudy"))
        study.refresh = lambda: _soon(None)  # 一直是“还没有连接”
        return await evaluation.run_all([(ITEMS["s01"], 1)], "full", tmp_path / "full", study, NOW, 1, 5)

    asyncio.run(go())
    assert not model.asked and "知识库 没有连上" in reporting.load_jsonl(tmp_path / "full/unfinished.jsonl")[0]["reason"]


def test_the_budget_stops_new_attempts(tmp_path, monkeypatch):
    model, folder = Model(monkeypatch, *[says("391")] * 9), tmp_path / "basic"
    jobs = [(ITEMS["s01"], number) for number in range(1, 6)]
    monkeypatch.setattr(world, "cost", lambda *args: 1.0)
    assert "上限" in asyncio.run(run_all(jobs, folder, "basic", budget=2.0))
    assert len(model.asked) == 2 and reporting.spent(folder) == 2
    assert "上限" in asyncio.run(run_all(jobs[2:], folder, "basic", budget=2.0)) and len(model.asked) == 2  # 以前花的也算
    assert asyncio.run(run_all(jobs[2:], folder, "basic", budget=9.0)) == "" and len(model.asked) == 5


def test_an_empty_search_account_stops_the_run(tmp_path, monkeypatch):
    """答完了也不算，充值后重跑；不是等连续几遍都失败才停。"""
    broke = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(403, json={"message": "not enough money"})))
    monkeypatch.undo()
    monkeypatch.setenv("BOCHA_API_KEY", "test")
    monkeypatch.setattr(search, "_http", lambda: broke)
    model = Model(monkeypatch, says("", use("web_search", query="x")), says('```json\n{"requests": 25}\n```'), says("391"))
    jobs, folder = [(ITEMS["c13"], 1), (ITEMS["s01"], 1)], tmp_path / "full"
    reason = asyncio.run(run_all(jobs, folder))
    assert "网页搜索用不了" in reason and "余额不足" in reason and "not enough money" in reason and len(model.asked) == 2
    (row,) = reporting.load_jsonl(folder / "unfinished.jsonl")
    assert row["id"] == "c13" and "余额不足" in row["reason"] and row["cost"] > 0 and not (folder / "records.jsonl").exists()
    assert len(evaluation.plan([ITEMS["c13"], ITEMS["s01"]], None, folder, NOW)[0]) == 2


def test_verdicts_by_people_are_counted(tmp_path, monkeypatch):
    Model(monkeypatch, says("甲"), says("乙"), says("丙"))
    folder = tmp_path / "full"
    asyncio.run(run_all([(ITEMS[id], 1) for id in ("c29", "c30")] + [(ITEMS["c29"], 2)], folder))
    before = (folder / "records.jsonl").read_bytes()
    assert "| 复杂题 | — |" in reporting.report(tmp_path)
    (folder / "manual.json").write_text('{"c29-1": "pass", "c30-1": "fail"}', encoding="utf-8")
    text = reporting.report(tmp_path)
    assert "| 复杂题 | 50%（1/2） |" in text and "要人看：c29 第 2 遍" in text and "由人判的：c29 第 1 遍、c30 第 1 遍" in text
    assert "- c30 第 1 遍：人判的" in text and (folder / "records.jsonl").read_bytes() == before
    (folder / "manual.json").write_text('{"c29-1": "对"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="pass 或 fail"):
        reporting.report(tmp_path)


def test_stops_when_nothing_works(tmp_path, monkeypatch):
    model = Model(monkeypatch, *[ValueError("密钥不对")] * 9)
    jobs = [(ITEMS["s01"], number) for number in range(1, 9)]
    assert "连续 3 遍" in asyncio.run(run_all(jobs, tmp_path / "full")) and len(model.asked) == 3


def test_stopping_by_hand_keeps_the_cost(tmp_path, monkeypatch):
    model = Model(monkeypatch, says("", use("file_read")))
    complete = client.complete

    async def slow(*args, **options):
        if model.asked:
            await asyncio.sleep(30)
        return await complete(*args, **options)

    monkeypatch.setattr(client, "complete", slow)

    async def go():
        task = asyncio.create_task(run_all([(ITEMS["s01"], 1)], tmp_path / "full"))
        while not model.asked:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())
    (row,) = reporting.load_jsonl(tmp_path / "full/unfinished.jsonl")
    assert row["reason"].startswith("CancelledError") and row["tokens"] == 1100


def test_a_broken_service_is_reported_and_still_counts(tmp_path, monkeypatch):
    async def down(**arguments):
        httpx.Response(503, request=httpx.Request("POST", search.WEB_ENDPOINT)).raise_for_status()

    monkeypatch.setitem(toolbox.BUILTIN, "web_search", down)
    searching = says("", use("web_search", query="x"))
    Model(monkeypatch, searching, says('```json\n{"requests": 1}\n```'), searching, says('```json\n{"requests": 25}\n```'))
    jobs, folder = [(ITEMS["c13"], 1), (ITEMS["c13"], 2)], tmp_path / "full"
    asyncio.run(run_all(jobs, folder))
    left, done = evaluation.plan([ITEMS["c13"]], 2, folder, NOW)
    assert not left and done == 2  # 只重跑答错的，分数会偏高
    assert "工具接口出过错，成绩照算：c13 第 1 遍、c13 第 2 遍" in reporting.report(tmp_path)


@pytest.mark.parametrize("name, ok, result, outage", [
    ("web_search", False, "工具调用失败：RuntimeError: 博查返回错误 429：限流", True),
    ("github_read", False, "工具调用失败：RuntimeError: GitHub 的请求次数用完了，12:00 恢复", True),
    ("paper_read", False, "工具调用失败：TimeoutError: 超过 90 秒", True),
    ("paper_read", False, "工具调用失败：HTTPStatusError: Client error '404 Not Found' for url 'x'", False),
    ("github_read", False, "工具调用失败：FileNotFoundError: GitHub 上没有这个仓库、分支或路径", False),
    ("web_open", False, "工具调用失败：ConnectError: ", False),
    ("web_open", False, "工具调用失败：HTTPStatusError: Client error '403 Forbidden' for url 'x'", False),
    ("web_search", False, "工具调用失败：RuntimeError: 博查返回错误 403：余额不足", True),
    ("github_read", False, "工具调用失败：HTTPStatusError: Client error '401 Unauthorized' for url 'x'", True),
    ("paper_search", False, "工具调用失败：HTTPStatusError: Client error '403 Forbidden' for url 'x'", True),
    ("paper_read", False, "工具调用失败：HTTPStatusError: Client error '403 Forbidden' for url 'x'", False),
    ("kaistudy_search", True, '{"results": [], "warning": "向量检索失败"}', True),
    ("kaistudy_search", True, '{"results": [], "warning": null}', False),
])  # fmt: skip
def test_what_counts_as_a_broken_service(name, ok, result, outage):
    assert world._outage({"name": name, "ok": ok, "result": result}) == outage


def test_prices_follow_the_official_hours():
    usage = {"input": 1_000_000, "cached": 0, "output": 1_000_000}
    peak, quiet, weekend = (datetime(2026, 12, day, hour, tzinfo=timezone.utc) for day, hour in ((29, 2), (29, 12), (27, 2)))
    assert [world.cost("deepseek-flash", usage, at) for at in (peak, quiet, weekend)] == [1.5, 0.75, 0.75]
    assert world.cost("deepseek-flash", {"input": 1_000_000, "cached": 1_000_000, "output": 0}, peak) == pytest.approx(0.006)


def test_the_sdk_is_loaded_before_the_first_attempt(tmp_path, monkeypatch):
    """加载 SDK 会挡住整个进程，放到第一次请求时才加载，会算进最先开始的几遍的用时。"""
    order, warm_up = [], evaluation.warm_up
    monkeypatch.setattr(evaluation, "warm_up", lambda: (order.append("加载"), warm_up()))
    monkeypatch.setattr(world, "open_knowledge", knowledge)
    Model(monkeypatch, lambda messages: order.append("请求") or says("391"))
    asyncio.run(evaluation.execute([(ITEMS["s01"], 1)], "full", tmp_path / "full", NOW, 1, 5))
    assert order == ["加载", "请求"]


def test_warming_up_leaves_nothing_to_load():
    """在新的进程里看：加载好以后，再请求模型不会导入别的 openai 模块；全程不联网。"""
    code = """
import asyncio, sys
from agent.llm import client, models
from evaluation.v1 import run

def offline(event, args):
    if event == "socket.getaddrinfo":  # 不挡 connect：Windows 的事件循环自己要连本机
        raise OSError("测试里不能联网")

sys.addaudithook(offline)
sent = []

async def send(request, **options):
    sent.append(request.url)
    raise OSError("测试里不能联网")

assert "openai" not in sys.modules
run.warm_up()
model = models.current()
client._adapter()._client(model.base_url, model.key())._client.send = send  # SDK 自带的 HTTP 客户端
before = {*sys.modules}
try:
    asyncio.run(client.complete([{"role": "user", "content": "x"}], []))
except OSError:
    pass
late = sorted(name for name in {*sys.modules} - before if name.startswith("openai"))
assert len(sent) == 1 and not late, (sent, late)
"""
    env = {**os.environ, "DS_API": "test", "KAIGENT_MODEL": "", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, "-c", code], cwd=HERE.parents[1], env=env, capture_output=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr


# ---- 命令


def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run", *args])
    evaluation.main()


def test_choosing_questions():
    items = load()
    assert len(evaluation.choose(items, "full")) == 50
    assert {item["group"] for item in evaluation.choose(items, "full", groups="smoke,scene")} == {"smoke", "scene"}
    basic = evaluation.choose(items, "basic")
    assert all(item["ab"] for item in basic) and len(basic) == sum(item["ab"] for item in items)
    for mode, ids, groups in (("basic", "b03", ""), ("full", "x99", ""), ("full", "", "别的"), ("full", "s01", "scene")):
        with pytest.raises(SystemExit):
            evaluation.choose(items, mode, ids, groups)


def test_the_plan_repeats_scenes_three_times(tmp_path):
    jobs, done = evaluation.plan(load(), None, tmp_path, NOW)
    assert len(jobs) == 5 + 15 * 3 + 30 and done == 0
    assert len(evaluation.plan(load(), 2, tmp_path, NOW)[0]) == 100


def test_dry_run_only_lists(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evaluation, "RUNS", tmp_path)
    monkeypatch.setattr(world, "open_knowledge", lambda: pytest.fail("不该连知识库"))
    command(monkeypatch, "试", "--dry-run", "--group", "scene")
    shown = capsys.readouterr().out
    assert "小场景 15 题 45 遍：b01×3" in shown and "要跑 45 遍" in shown and not [*tmp_path.iterdir()]


def test_the_whole_command(tmp_path, monkeypatch, capsys):
    """两组都跑一遍，最后有汇总；再运行一次什么都不跑；重新判分不调用模型。"""
    monkeypatch.setattr(evaluation, "RUNS", tmp_path)
    monkeypatch.setattr(evaluation.logging, "basicConfig", lambda **options: None)
    monkeypatch.setattr(world, "open_knowledge", knowledge)
    monkeypatch.setenv("BOCHA_API_KEY", "test")
    model = Model(monkeypatch, says("391"), says("vLLM 是推理引擎。"), says("vLLM 是推理引擎。它很快。"), says("vLLM 是推理引擎。"), says("没有写。"))
    command(monkeypatch, "试", "--ids", "s01,b01,c29", "--concurrency", "1")
    Model(monkeypatch, says("390"), *[says("vLLM 是推理引擎。")] * 3)
    command(monkeypatch, "试", "--ids", "s01,b01", "--concurrency", "1", "--mode", "basic")
    shown = capsys.readouterr().out
    assert "| 冒烟 | 100%（1/1） | 100%（4/4） | 0 | 0.0 | 2.2K | 40% |" in shown
    assert "小场景：3 遍全过的题 0%（0/1），单次通过率 66.7%（2/3）" in shown and "小场景：3 遍全过的题 100%（1/1）" in shown
    assert "要人看：c29 第 1 遍" in shown and "- 只有完整版通过：s01 第 1 遍" in shown and "- 只有精简版通过：b01 第 2 遍" in shown
    assert "[1/5] s01 第 1 遍 通过" in shown and "2.2K token" in shown
    count = len(model.asked)
    command(monkeypatch, "试", "--ids", "s01,b01,c29")
    assert "要跑 0 遍，已经完成 5 遍" in capsys.readouterr().out and len(model.asked) == count
    text = (tmp_path / "试/report.md").read_text(encoding="utf-8")
    assert reporting.report(tmp_path / "试") == text and len(reporting.load_jsonl(tmp_path / "试/full/grades.jsonl")) == 5


def test_format_errors_are_counted_apart(tmp_path, monkeypatch):
    Model(monkeypatch, says("答案是 25 次。"))
    asyncio.run(run_all([(ITEMS["c13"], 1)], tmp_path / "full"))
    text = reporting.report(tmp_path)
    assert "| 复杂题 | 0%（0/1） | 0%（0/1） | 1 |" in text and "- c13 第 1 遍：格式错误" in text


def test_metrics_are_percentages(tmp_path, monkeypatch):
    """猜错路径算模型造成的，接口故障不算；b03 故意拒绝的单独列。"""

    async def down(**arguments):
        httpx.Response(503, request=httpx.Request("POST", search.WEB_ENDPOINT)).raise_for_status()

    monkeypatch.setitem(toolbox.BUILTIN, "web_search", down)
    first = [use("file_read", path="没有.txt"), use("web_search", query="x"), use("file_write", path="smoke.txt", content="KAI-2048")]
    refused = [says("", use("file_write", path="report.md", content="x")), says("没有写成。")]
    Model(monkeypatch, says("", *first), says("", use("file_read", path="smoke.txt")), says("KAI-2048"), *refused)
    asyncio.run(run_all([(ITEMS["s04"], 1), (ITEMS["b03"], 1)], tmp_path / "full"))
    text = reporting.report(tmp_path)
    assert "| 任务通过率 | 100%（2/2） |" in text and "| 合计 | 100%（2/2） |" in text and "| 工具选择准确率 | 100%（3/3） |" in text
    assert "| 关键资料命中率 | — |" in text and "| 工具调用成功率（不算接口故障） | 66.7%（2/3） |" in text
    assert "| 工具调用成功率（所有调用） | 50%（2/4） |" in text and "| 接口故障占所有调用 | 25%（1/4） |" in text
    assert "| b03（故意拒绝写入）失败的调用占比 | 100%（1/1） |" in text and "| 冒烟 | 3 / 3 / 3 | 4 / 4 / 4 |" in text
    assert [reporting.rate(77, 80), reporting.rate(1, 1), reporting.rate(0, 0)] == ["96.3%（77/80）", "100%（1/1）", "—"]


def test_tokens_are_written_with_units():
    assert [reporting.short(size) for size in (950, 12_345, 1_234_567)] == ["950", "12.3K", "1.2M"]


def test_the_version_changes_with_the_questions(tmp_path, monkeypatch):
    before = evaluation.version()
    (tmp_path / "v1/files").mkdir(parents=True)
    text = (HERE / "questions.jsonl").read_bytes()
    monkeypatch.setattr(evaluation, "HERE", tmp_path / "v1")
    (tmp_path / "v1/questions.jsonl").write_bytes(text)
    first = evaluation.version()
    (tmp_path / "v1/questions.jsonl").write_bytes(text.replace(b"391", b"392"))
    assert re.fullmatch(r"v1-[0-9a-f]{8}", before) and len({before, first, evaluation.version()}) == 3
