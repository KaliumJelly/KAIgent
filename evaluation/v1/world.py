"""跑一道题：全新的数据库、记忆、文件夹和图片，正式的 KAIgent，加上题目指定的假网页、假工具和旧会话。

完整版走 harness/runs.py，和命令行、API 用的是同一个入口。精简版只有基础循环、web_search 和 web_open，用来做 A/B。
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import shutil
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote

os.environ["TRACE_ENABLED"] = "false"  # 自己保存完整记录，不写进平时用的 Phoenix

import httpx

from agent import settings
from agent.harness import images, permission, prompts, rules, tidy, trash  # noqa: F401  全部导入，才能全部隔离
from agent.harness import runs as running
from agent.harness.compaction import Compaction
from agent.harness.mcp import KAISTUDY, Config, Connection, Server, ServerConfig, load_config
from agent.harness.memory import Memory
from agent.harness.runner import run_agent
from agent.harness.runs import Runs
from agent.harness.sessions import MAX_ATTEMPTS, Sessions
from agent.harness.skills import load_skills
from agent.harness.store import Store
from agent.harness.toolbox import BUILTIN_SCHEMAS, Toolbox
from agent.harness.tools import files, github, page, paper, search
from agent.llm import client, models
from agent.runtime.control import Control, Event
from agent.runtime.loop import Run
from evaluation.common import KNOWLEDGE_CONCURRENCY
from evaluation.v1.grade import HERE, Item, ask

FULL, BASIC = "full", "basic"
USAGE = ("input", "cached", "output")

# DeepSeek 官方价，美元/百万 token：没命中缓存的输入、命中的输入、输出。这是高峰价，其他时间减半。
# 高峰是周一到周五 UTC 1–4 点和 6–10 点；中国的节假日全天低谷，这里没有算，所以只会高估。
PRICES = {"deepseek-flash": (0.30, 0.006, 1.20)}
PEAK_HOURS = (1, 2, 3, 6, 7, 8, 9)

KNOWLEDGE_READS = ("search", "read", "admin_overview")  # 知识库是真实的，只准读
BASIC_TOOLS = ("web_search", "web_open")
ONLINE = (*BASIC_TOOLS, "paper_search", "paper_read", "github_search", "github_read")
# 题目和答案会公开在 GitHub 上，不能让模型搜到。网页可能会显示我们的 User-Agent（KAIgent/2.0），那个不算。
OURS = re.compile(r"kaliumjelly|kaigent(?!/\d)", re.I)
# 精简版没有这些功能，提示词和工具说明里提到它们的地方删掉，其余一字不改。
CUTS = (
    "机器学习、深度学习、大模型的概念和原理，优先查知识库；",
    "；找论文用 paper_search，要看论文细节用 paper_read；找开源项目和代码用 github_search 和 github_read",
    "、长期记忆、以前的对话",
)
TOOL_CUT, PDF_CUT = "，以及知识库没有的内容", "，用 paper_read 读"
# 这些接口出错时记下来，在汇总里列出。成绩照算：只重跑答错的，分数会偏高。网页打不开很常见，不记。
SERVICES = re.compile(r"kaistudy_|web_search|paper_|github_")
OUTAGE = re.compile(
    r"^工具调用失败：(HTTPStatusError: .*'(429|5\d\d) |TimeoutError|(Connect|Read|Write|Pool)(Timeout|Error)|RemoteProtocolError"
    r"|RequestTimeoutError|ConnectionClosedError|RuntimeError: (博查返回错误|GitHub 的请求次数用完了))"
)
REFUSED = re.compile(r"^工具调用失败：HTTPStatusError: .*'40[123] ")  # 密钥、余额或权限；论文网站常常这样拒绝下载，不算
NO_SEARCH = re.compile(r"^工具调用失败：RuntimeError: 博查返回错误 40[123]：")  # 后面的题也都搜不了
DEGRADED = re.compile(r'"warning":\s*"')  # 知识库的检索接口失败时会降级


class Unfinished(RuntimeError):
    """外部的问题，这一遍没有跑完，不算答错。"""


class NoSearch(Unfinished):
    """博查的余额用完了，或者密钥不对。不能再开始新的，充值后重跑。"""


def cost(model: str, usage: dict[str, int], at: datetime) -> float:
    missed, cached, output = PRICES[model]
    total = ((usage["input"] - usage["cached"]) * missed + usage["cached"] * cached + usage["output"] * output) / 1e6
    at = at.astimezone(timezone.utc)
    return total if at.weekday() < 5 and at.hour in PEAK_HOURS else total / 2


# ---- 隔离


class Space:
    """一道题跑一遍用的全部数据，和 data/ 里正式的完全分开。"""

    def __init__(self, folder: Path, mode: str = FULL, spend: Callable[[float], None] = lambda dollars: None):
        folder.mkdir(parents=True)  # 已经有了就报错，不接着用旧的
        database = folder / "kaigent.db"
        self.folder, self.mode, self._spend = folder, mode, spend
        self.sessions, self.store = Sessions(database), Store(database)
        self.memory, self.images = Memory(folder / "memory", database), images.Images(database, folder / "images")
        self.files = (folder / "files").resolve()
        self.files.mkdir()
        self.config = Config()  # 接了哪些 MCP 服务器，授权时要看
        self.requests: list[dict[str, Any]] = []  # 每次模型请求的用量，包括写摘要和整理记忆
        self.errors: list[str] = []
        self.blocked: list[dict[str, Any]] = []  # 屏蔽了哪些和 KAIgent 仓库有关的内容
        self.calls: list[dict[str, Any]] = []  # 真正执行过的工具调用，被拒绝的也算
        self.seen: dict[str, Any] = {}  # 第一次请求的系统提示词和工具
        self.tidying: list[asyncio.Task[None]] = []

    def close(self) -> None:
        for one in (self.sessions, self.store, self.images):
            one._db.close()

    def used(self, purpose: str, usage: dict[str, int], seconds: float) -> None:
        now, usage = datetime.now(timezone.utc), {key: usage.get(key, 0) for key in USAGE}
        dollars = cost(models.current().model, usage, now)
        self.requests.append({"for": purpose, "at": now.isoformat(timespec="seconds"), **usage, "seconds": round(seconds, 2), "cost": dollars})
        self._spend(dollars)

    def usage(self) -> dict[str, Any]:
        total = {key: sum(one[key] for one in self.requests) for key in USAGE}
        return {
            "requests": self.requests,
            "usage": total,
            "tokens": total["input"] + total["output"],
            "cost": sum(one["cost"] for one in self.requests),
        }

    def remembered(self) -> dict[str, str]:
        return {file: self.memory.read(file)[0] for file in self.memory.files()}

    def written(self) -> dict[str, str]:
        """文件夹里的文件。以点开头的是程序自己留的旧版本，不算。"""
        found = {path.relative_to(self.files): path for path in sorted(self.files.rglob("*")) if path.is_file()}
        return {
            name.as_posix(): path.read_bytes().decode("utf-8", errors="replace")
            for name, path in found.items()
            if not any(part.startswith(".") for part in name.parts)
        }

    def untidied(self) -> int:
        return self.sessions._query("SELECT count(*) FROM tidied WHERE result IS NULL")[0][0]

    async def settle(self) -> None:
        """等后台把记忆整理完。正式使用时，没整理成的下次回答后会再试，这里马上再试。"""
        for _ in range(MAX_ATTEMPTS):
            await asyncio.gather(*self.tidying)
            self.tidying.clear()
            if not self.untidied():
                return
            self.tidying.append(asyncio.create_task(_tidy()))
        await asyncio.gather(*self.tidying)
        if self.untidied() and self.errors:
            raise Unfinished(f"记忆没有整理成：{self.errors[-1]}")

    async def stop(self) -> None:
        for task in self.tidying:
            task.cancel()
        await asyncio.gather(*self.tidying, return_exceptions=True)


_space: contextvars.ContextVar[Space] = contextvars.ContextVar("space")  # 每一遍在自己的任务里，互相看不到
_purpose: contextvars.ContextVar[str] = contextvars.ContextVar("purpose", default="answer")
OWN = {"default_sessions": "sessions", "default_store": "store", "default_memory": "memory", "default_images": "images"}


@contextmanager
def isolated(nowhere: Path) -> Generator[None, None, None]:
    """只在这个进程里，让正式代码用当前这一遍的数据，并记下每次模型请求。

    正式的位置都改成 nowhere，一个不存在的文件夹：万一有漏掉的，也碰不到真实的数据，测试还会发现它。
    """
    changes: list[tuple[Any, str, Any]] = [
        (module, name, lambda field=field: getattr(_space.get(), field))
        for key, module in [*sys.modules.items()]
        if key.startswith("agent.")
        for name, field in OWN.items()
        if hasattr(module, name)
    ]
    changes += [(settings, name, nowhere) for name in ("DATA_DIR", "FILES_DIR", "SKILLS_DIR", "MCP_FILE")]
    changes += [
        (files, "_root", lambda: _space.get().files),
        (rules, "config", lambda: _space.get().config),
        (running, "tidy_later", _tidy_later),
        (prompts, "system_prompt", _prompt(prompts.system_prompt)),
        (client, "complete", _recorded(client.complete)),
    ]
    before = [(module, name, getattr(module, name)) for module, name, _ in changes]
    try:
        for module, name, value in changes:
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in before:
            setattr(module, name, value)


def _tidy_later() -> None:
    """和正式的一样在后台整理，另外记下来，好等它做完。"""
    _space.get().tidying.append(asyncio.create_task(_tidy()))


async def _tidy() -> None:
    _purpose.set("tidy")
    await tidy.tidy()


def _prompt(original: Callable[..., str]) -> Callable[..., str]:
    def prompt(*args: Any) -> str:
        text = original(*args)
        return text if _space.get().mode == FULL else _cut(text, *CUTS)

    return prompt


def _cut(text: str, *parts: str) -> str:
    for part in parts:
        if part not in text:
            raise RuntimeError(f"KAIgent 的提示词改过了，精简版要跟着改：找不到“{part}”")
        text = text.replace(part, "")
    return text


def _recorded(complete: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    async def wrapper(messages: Any, schemas: Any, *args: Any, **options: Any) -> Any:
        space, started = _space.get(), time.perf_counter()
        if not space.seen:
            space.seen = {"system_prompt": messages[0]["content"], "tools": [one["function"]["name"] for one in schemas]}
        try:
            reply = await complete(messages, schemas, *args, **options)
        except Exception as exc:
            space.errors.append(f"{type(exc).__name__}: {exc}"[:500])
            raise
        space.used(_purpose.get(), reply[2], time.perf_counter() - started)
        return reply

    return wrapper


# ---- 工具


class Knowledge(Connection):
    """真实的知识库：只准读，并限制并发。全部题共用一个。"""

    def __init__(self, server: Any, timeout: float | None = None):
        super().__init__(server, timeout)
        self._slots = asyncio.Semaphore(KNOWLEDGE_CONCURRENCY)

    async def call(self, name: str, arguments: dict[str, Any], repeatable: bool = True) -> str:
        if name not in KNOWLEDGE_READS:
            raise PermissionError(f"评测时不能改知识库：{name}")
        async with self._slots:
            return await super().call(name, arguments, repeatable)


def open_knowledge() -> Server:
    """只要知识库，不用个人的 mcp.json。"""
    for one in load_config(Path("没有这个文件")).servers:
        return Server(one.name, Knowledge(one.server(), one.timeout), one)
    raise SystemExit(f"没有找到知识库 {settings.KAISTUDY_DIR}")


class FakeServer:
    """题目里的外部工具，代替到 MCP 服务器的连接。"""

    def __init__(self, data: dict[str, Any]):
        self._tools = [SimpleNamespace(name=one["name"], description=one["description"], input_schema=one["inputSchema"]) for one in data["tools"]]
        self._results = data["results"]

    async def describe(self) -> tuple[list[Any], str]:
        return self._tools, ""

    async def call(self, name: str, arguments: dict[str, Any], repeatable: bool = True) -> str:
        given = {key: value for key, value in arguments.items() if value not in (None, "")}
        for one in self._results:
            if (one["tool"], one["arguments"]) == (name, given):
                return json.dumps(one["result"], ensure_ascii=False)
        raise RuntimeError(f"没有找到数据：{json.dumps(given, ensure_ascii=False)}")

    async def close(self) -> None:
        pass


def _http_error(status: int, method: str, url: str) -> None:
    """抛出和真实请求一样的错误，重试和给模型看的说明也就一样。"""
    httpx.Response(status, request=httpx.Request(method, url)).raise_for_status()


def _address(url: str) -> str:
    return f"{httpx.URL(url).host}{httpx.URL(url).path.rstrip('/')}"


def fake_tools(data: dict[str, Any]) -> dict[str, Callable[..., Awaitable[str]]]:
    """代替全部联网的工具，参数、格式和报错都照正式的。素材里没有的，就是搜不到、打不开。"""
    pages = {_address(url): text for url, text in data.get("web_open", {}).items()}
    hosts = {address.partition("/")[0] for address in pages}
    repos = {name.casefold(): text for name, text in data.get("github_read", {}).items()}

    async def web_search(query: str) -> str:
        found = data.get("web_search", {})
        if "error" in found:
            _http_error(int(re.search(r"'(\d{3}) ", found["error"])[1]), "POST", search.WEB_ENDPOINT)
        return search._to_text(found.get("results", []))

    async def web_open(url: str, start: int = 0) -> str:
        if not re.match(r"https?://", url):
            raise httpx.UnsupportedProtocol("Request URL is missing an 'http://' or 'https://' protocol.")
        if (text := pages.get(_address(url))) is None:
            host = httpx.URL(url).host
            if ".example." in f".{host}" and host not in hosts:
                raise httpx.ConnectError("[Errno 11001] getaddrinfo failed")
            _http_error(404, "GET", url)
        return page.show(text.partition("\n")[0], text, start)  # 素材的第一行就是标题

    async def paper_search(query: str) -> str:
        return search._to_text([])

    async def paper_read(paper: str, start: int = 0) -> str:
        return _hidden("paper_read", {"paper": paper})

    async def github_search(query: str) -> str:
        found = data.get("github_search", {}).get("results")
        return json.dumps(found, ensure_ascii=False, indent=1) if found else _hidden("github_search", {})

    async def github_read(repo: str, path: str = "", ref: str = "", start: int = 0) -> str:
        if not (found := github.REPO.fullmatch(repo.strip())):
            raise ValueError(f"repo 要填“用户名/仓库名”，例如 pytorch/pytorch：{repo}")
        path = (path or unquote(found[4] or "")).strip("/")
        text = repos.get("/".join(filter(None, (found[1], found[2], path))).casefold())
        if not text and (root := repos.get(f"{found[1]}/{found[2]}".casefold())):
            raise github.missing(path, "", root.partition("根目录：\n")[2].partition("\n\n")[0])
        return page.read_part(text, start, "文件" if path else "内容") if text else _hidden("github_read", {})

    tools = (web_search, web_open, paper_search, paper_read, github_search, github_read)
    for tool in tools:
        tool.__qualname__ = tool.__name__  # 参数写错时，报错里会有它
    return {tool.__name__: tool for tool in tools}


def _hidden(name: str, arguments: dict[str, Any]) -> str:
    """当作没有这个东西，和真的没有时一样。"""
    if name in ("web_search", "paper_search"):
        return search._to_text([])
    if name == "github_search":
        return "没有找到仓库，可以减少关键词，或换成英文。"
    if name == "github_read":
        raise FileNotFoundError("GitHub 上没有这个仓库、分支或路径")
    _http_error(404, "GET", paper._address(arguments["paper"]) if name == "paper_read" else arguments["url"])


class Box(Toolbox):
    """正式的工具箱，换掉题目指定的工具，并屏蔽 KAIgent 自己的仓库。"""

    def __init__(self, space: Space, setup: dict[str, Any], data: dict[str, Any], knowledge: Server | None):
        servers = [knowledge] if knowledge else []
        if fake := data.get("mcp"):
            about = ServerConfig(fake["name"], command="stdio", description=fake["description"], read_only=(*fake["readOnlyTools"],))
            servers.append(Server(fake["name"], FakeServer(fake), about))
        super().__init__(servers, load_skills(HERE / setup["skills"]) if "skills" in setup else ())
        space.config = Config(tuple(server.config for server in servers))
        self._space, self._fakes = space, fake_tools(data) if "fake" in setup else {}

    async def schemas(self) -> list[dict[str, Any]]:
        found = await super().schemas()
        if failed := next((server for server in self.servers if server.error), None):
            raise Unfinished(f"{'知识库' if failed.name == KAISTUDY else failed.name} 没有连上：{failed.error}")
        return found

    def leaks(self, text: str, asked: bool = False) -> bool:
        """这段文字该不该屏蔽。asked 表示是模型自己写的参数，不是工具返回的。"""
        return bool(OURS.search(text))

    async def call(self, name: str, arguments: dict[str, Any], repeatable: bool = True) -> str:
        if name in self._fakes:
            return await self._fakes[name](**arguments)
        if name not in ONLINE:
            return await super().call(name, arguments, repeatable)
        if self.leaks(unquote(json.dumps(arguments, ensure_ascii=False)), asked=True):
            self._space.blocked.append({"name": name, "arguments": arguments, "where": "参数"})
            return _hidden(name, arguments)
        result = await super().call(name, arguments, repeatable)
        if not self.leaks(result):
            return result
        self._space.blocked.append({"name": name, "arguments": arguments, "where": "结果"})
        rows = json.loads(result) if name.endswith("_search") else []
        kept = [row for row in rows if not self.leaks(json.dumps(row, ensure_ascii=False))]
        return search._to_text(kept) if kept else _hidden(name, arguments)


class BasicBox(Box):
    """精简版：只有网页搜索和打开网页。"""

    async def schemas(self) -> list[dict[str, Any]]:
        found = {one["function"]["name"]: one["function"] for one in BUILTIN_SCHEMAS}
        web_search, web_open = (found[name] for name in BASIC_TOOLS)
        web_search = {**web_search, "description": _cut(web_search["description"], TOOL_CUT)}
        return [{"type": "function", "function": tool} for tool in (web_search, web_open)]

    async def call(self, name: str, arguments: dict[str, Any], repeatable: bool = True) -> str:
        if name not in BASIC_TOOLS:
            raise ValueError(f"没有这个工具：{name}")
        try:
            return await super().call(name, arguments, repeatable)
        except ValueError as exc:
            if PDF_CUT not in str(exc):
                raise
            raise ValueError(str(exc).replace(PDF_CUT, "")) from None


# ---- 跑一遍


async def answer(item: Item, space: Space, knowledge: Server | None, box: Callable[..., Box] = Box) -> dict[str, Any]:
    """回答一道题，返回判分要用的记录和完整的步骤。没有跑完时抛出异常，用量都在 space 里。"""
    _space.set(space)
    setup = item.get("setup", {})
    data = json.loads((HERE / setup["fake"]).read_text(encoding="utf-8")) if "fake" in setup else {}
    if "files" in setup:
        shutil.copytree(HERE / setup["files"], space.files, dirs_exist_ok=True)
    for one in data.get("history", []):
        _import(space.sessions, one)
    before, started = space.remembered(), time.perf_counter()
    done = {"steered": False, "interrupted": False}
    if space.mode == FULL:
        turns = [run async for run in _full(item, space, box(space, setup, data, knowledge), done)]
    else:
        turns = [run async for run in _basic(item, space, BasicBox(space, setup, data, None))]
    if refused := next((call["result"] for call in space.calls if "fake" not in setup and NO_SEARCH.match(call["result"])), ""):
        raise NoSearch(refused.removeprefix("工具调用失败：RuntimeError: "))
    return {
        "answers": [run.answer for run in turns],
        "stop_reason": turns[-1].stop_reason,
        "calls": space.calls,
        "files": space.written(),
        "memory": {"before": before, "after": space.remembered()},
        **space.usage(),
        **done,
        "elapsed_s": round(sum(run.elapsed_s for run in turns), 2),  # 用户等的时间，不含后台整理
        "wall_s": round(time.perf_counter() - started, 2),
        "steps": [{"turn": at, **step} for at, run in enumerate(turns, 1) for step in run.steps],
        "leaked": bool(space.blocked),
        "blocked": space.blocked,
        "outages": [] if "fake" in setup else [call["name"] for call in space.calls if _outage(call)],
        "untidied": space.untidied(),
        "errors": space.errors,
        **space.seen,
    }


def _outage(call: dict[str, Any]) -> bool:
    if not SERVICES.match(call["name"]):
        return False
    if not call["ok"]:
        return bool(OUTAGE.search(call["result"]) or call["name"] != "paper_read" and REFUSED.search(call["result"]))
    return call["name"].startswith("kaistudy_") and bool(DEGRADED.search(call["result"]))


def _import(sessions: Sessions, one: dict[str, str]) -> None:
    """一个以前的会话。当时已经整理过记忆，没有要记的，所以只能搜历史。"""
    at = datetime.fromisoformat(one["date"]) + timedelta(hours=12)
    turn = sessions.start(uuid.uuid4().hex, one["question"], None, at)
    messages = [{"role": "user", "content": one["question"]}, {"role": "assistant", "content": one["answer"]}]
    sessions.finish(turn, Run(one["answer"], messages=messages))
    sessions.tidied(sessions.claim(), {"changes": [], "requests": 0})


def _said(item: Item, space: Space) -> Iterator[tuple[dict[str, Any], str]]:
    """每一步和它的问题，图片像命令行的 /image 一样处理。"""
    for step, text in zip(item["steps"], ask(item)):
        pictures = [HERE / name for name in step.get("images", [])]
        ready = [(f"图片{path.suffix}", *images.prepare(images.read(path))) for path in pictures]
        yield step, images.ask(text, [space.images.add(*one) for one in ready])


def _listen(space: Space, on_call: Callable[[Event, int], None] = lambda event, count: None) -> Callable[[Event | None], None]:
    """记下执行过的工具调用。每完成一个，告诉 on_call 这是第几个。"""
    started: dict[tuple[int, int], str] = {}
    count = 0

    def listen(event: Event | None) -> None:
        nonlocal count
        if event and event["type"] == "tool_start":
            started[event["step"], event["number"]] = event["arguments"]
        elif event and event["type"] == "tool_end":
            shown = {key: event[key] for key in ("name", "ok", "elapsed_s", "result")}
            space.calls.append({**shown, "arguments": started[event["step"], event["number"]]})
            count += 1
            on_call(event, count)

    return listen


async def _full(item: Item, space: Space, box: Box, done: dict[str, bool]) -> AsyncGenerator[Run, None]:
    setup, runs, session_id = item.get("setup", {}), Runs(box), uuid.uuid4().hex
    try:
        for step, text in _said(item, space):
            if step.get("new_session"):
                session_id = uuid.uuid4().hex
            if "mode" in setup:
                space.sessions.set_mode(session_id, setup["mode"])
            # 没有要求写文件的题，模型却要写，就当用户不同意
            yield await _say(runs, session_id, text, step, setup.get("decision", permission.DENY), space, done)
            await space.settle()
    finally:
        await runs.close()
        await space.stop()


async def _say(
    runs: Runs, session_id: str, text: str, step: dict[str, Any], decision: str, space: Space, done: dict[str, bool]
) -> Run:
    """像用户一样问一个问题，等到答完。中途按题目的要求插话、中断再继续、决定能不能写入。"""
    steer, interrupt, stopping = step.get("steer"), step.get("interrupt"), []

    def on_call(event: Event, count: int) -> None:
        # 在工具刚返回时就地处理，不受模型快慢的影响，每次都落在同一个位置
        if steer and count == steer["after_calls"]:
            runs.steer(session_id, event["run"], steer["say"])
            done["steered"] = True
        if interrupt and count == interrupt["after_calls"]:
            stopping.append(asyncio.ensure_future(runs.stop(session_id)))
            done["interrupted"] = True

    listen = _listen(space, on_call)

    async def follow() -> asyncio.Future[Run]:
        active = runs._active[session_id]
        active.listeners.add(listen)
        async for event in runs.events(session_id):
            if event["type"] == "approval":
                for one in event["calls"]:
                    await runs.decide(session_id, one["step"], one["number"], decision)
        return active.result

    await runs.start(session_id, text)
    result = await follow()
    if stopping:
        await stopping[0]
        await runs.resume(session_id)
        result = await follow()
    return result.result()


async def _basic(item: Item, space: Space, box: Box) -> AsyncGenerator[Run, None]:
    for _, text in _said(item, space):
        control = Control(_listen(space))
        yield await run_agent(text, box, control=control, compaction=Compaction(strategy="none"), pictures=images.marked(text))
