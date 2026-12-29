"""执行模型一次要求的所有工具：能同时跑的同时跑，动同一个文件的按顺序排队，超时和重试也在这里统一处理。"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Container, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from agent import files, settings
from agent.trace import span

logger = logging.getLogger(__name__)

Function = dict[str, str]  # 模型给出的工具名和 JSON 参数


@dataclass(frozen=True)
class Rule:
    """一个工具怎么执行。没有登记的工具当作只读，不重试。"""

    writes: bool = False
    # 根据参数说明要读写哪个文件，例如 ("memory", "user.md")；不碰文件的不填。
    target: Callable[[dict[str, Any]], tuple[str, ...]] | None = None
    # 断网、限流和服务端错误时重试，每次等这么久。写入的工具不要填：分不清上一次写成了没有。
    retry_delays_s: tuple[float, ...] = ()
    # 执行前要用户同意的工具填这个：参数正确、而且真的会改动时返回 True，参数不对时抛出原因。
    asks: Callable[[dict[str, Any]], bool] | None = None


def _memory(arguments: dict[str, Any]) -> tuple[str, ...]:
    return "memory", str(arguments["file"])


SEARCH = Rule(retry_delays_s=(1, 2, 4, 8))
RULES = {
    "web_search": SEARCH,
    "paper_search": SEARCH,
    "web_open": Rule(retry_delays_s=(1,)),  # 网址常常是模型猜的，不值得多等
    "paper_read": Rule(retry_delays_s=(1, 3)),
    "github_search": Rule(retry_delays_s=(1, 3)),
    "github_read": Rule(retry_delays_s=(1, 3)),
    "memory_read": Rule(target=_memory),
    "memory_write": Rule(writes=True, target=_memory),
    "memory_delete": Rule(writes=True, target=_memory),
    "file_read": Rule(target=files.target),
    "file_write": Rule(writes=True, target=files.target, asks=files.changes),
}


REFUSED = {
    "deny": "用户拒绝了，没有执行。不要再试同样的操作。可以问用户想怎么改，或者把内容直接写在回答里。",
    "unattended": "这个操作要用户在网页上确认，现在的入口确认不了，没有执行。把内容直接写在回答里。",
}


async def run_in_order(functions: Sequence[Function], run: Callable[[int, Function], Awaitable[Any]]) -> list[Any]:
    """同时执行，只有动同一个文件、而且其中有写入的，才按模型给出的顺序一个一个来。结果的顺序和 functions 一致。
    run 返回 None 表示要等用户决定，排在它后面的也一起等。"""
    uses = [_use(function) for function in functions]
    tasks: list[asyncio.Task[Any]] = []

    async def one(index: int, earlier: list[asyncio.Task[Any]]) -> Any:
        if None in await asyncio.gather(*earlier):
            return None
        return await run(index, functions[index])

    for index, use in enumerate(uses):
        earlier = [task for task, other in zip(tasks, uses) if _conflict(use, other)]
        tasks.append(asyncio.create_task(one(index, earlier)))
    return list(await asyncio.gather(*tasks))


def waiting(functions: Sequence[Function], finished: Container[int]) -> list[int]:
    """还没有结果的调用里，哪些要用户同意。排在同一个文件后面的先不算，轮到它时才知道会改什么。"""
    uses = [_use(function) for function in functions]
    left = [index for index in range(len(functions)) if index not in finished]
    return [
        index
        for index in left
        if not any(_conflict(uses[index], uses[other]) for other in left if other < index)
        and review(functions[index], lambda name: "ask")[0] == "ask"
    ]


def review(function: Function, permit: Callable[[str], str]) -> tuple[str | None, dict[str, Any] | None]:
    """执行前检查要不要用户同意。返回授权的结果（不用同意的是 None），以及不能执行时直接给模型的记录。"""
    name, asks = function["name"], RULES.get(function["name"], Rule()).asks
    if asks is None:
        return None, None
    try:
        if not asks(json.loads(function["arguments"] or "{}")):
            return None, None
    except Exception as exc:
        # 参数不对就到此为止，不能再去执行：没有经过用户同意。
        return None, _record(function, _failed(exc), False)
    permission = permit(name)
    refused = REFUSED.get(permission)
    return permission, _record(function, refused, False) if refused else None


async def execute(function: Function, call: Callable[[str, dict[str, Any]], Any]) -> dict[str, Any]:
    """执行一次工具调用，返回要存下的记录。出错时把原因交给模型，由它决定换个参数、换工具还是放弃。"""
    name, arguments = function["name"], function["arguments"]
    delays = [*RULES.get(name, Rule()).retry_delays_s]
    retries, started = 0, time.perf_counter()
    with span(name, "TOOL", arguments) as current:
        try:
            values = json.loads(arguments or "{}")
            async with asyncio.timeout(settings.TOOL_TIMEOUT_S) as limit:
                while True:
                    try:
                        result = call(name, values)
                        result, ok = await result if inspect.isawaitable(result) else result, True
                        break
                    except Exception as exc:
                        if retries == len(delays) or not _can_retry(exc):
                            raise
                        logger.warning("%s 失败，%s 秒后重试：%s: %s", name, delays[retries], type(exc).__name__, exc)
                    await asyncio.sleep(delays[retries])
                    retries += 1
        except TimeoutError as exc:
            reason = f"超过 {settings.TOOL_TIMEOUT_S} 秒没有完成" if limit.expired() else str(exc)
            result, ok = f"工具调用失败：TimeoutError: {reason}", False
        except Exception as exc:
            result, ok = _failed(exc), False
        current.set_attribute("output.value", result)
        current.set_attribute("tool.retries", retries)
    return _record(function, result, ok, retries, round(time.perf_counter() - started, 2))


def _record(function: Function, result: str, ok: bool, retries: int = 0, elapsed_s: float = 0.0) -> dict[str, Any]:
    return {**function, "result": result, "ok": ok, "retries": retries, "elapsed_s": elapsed_s}


def _failed(error: Exception) -> str:
    return f"工具调用失败：{type(error).__name__}: {error}"


def _use(function: Function) -> tuple[bool, tuple[str, ...]] | None:
    """会不会写，以及动哪个文件。参数有错的不会真正执行，不用排队。"""
    rule = RULES.get(function["name"], Rule())
    try:
        return (rule.writes, rule.target(json.loads(function["arguments"] or "{}"))) if rule.target else None
    except (ValueError, KeyError, TypeError):
        return None


def _conflict(one: tuple[bool, tuple[str, ...]] | None, other: tuple[bool, tuple[str, ...]] | None) -> bool:
    if one is None or other is None or not (one[0] or other[0]):
        return False
    # 短的包含长的：("file",) 是整个文件夹，和里面每个文件都冲突。
    return all(a == b for a, b in zip(one[1], other[1]))


def _can_retry(error: Exception) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 429 or error.response.status_code >= 500
    return isinstance(error, httpx.TransportError)
