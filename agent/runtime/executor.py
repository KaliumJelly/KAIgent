"""执行模型一次要求的所有工具：能同时跑的同时跑，动同一个文件的按顺序排队，超时和重试也在这里统一处理。"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Container, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from agent import settings
from agent.trace import span

logger = logging.getLogger(__name__)

Function = dict[str, str]  # 模型给出的工具名和 JSON 参数
Rules = Mapping[str, "Rule"]  # 每个工具的规则，由上层传进来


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
    # 重复执行会不会有问题。不能重复的，中断后不重跑，结果记成不知道。
    repeatable: bool = True
    timeout_s: float | None = None  # 不填就是 TOOL_TIMEOUT_S


UNKNOWN = "没有等到结果，不知道有没有执行成功。不要自动再试一次；告诉用户这个情况，由用户决定。"
REFUSED = {
    "deny": "用户拒绝了，没有执行。不要再试同样的操作。可以问用户想怎么改，或者把内容直接写在回答里。",
    "unattended": "这个操作要用户在网页上确认，现在的入口确认不了，没有执行。把内容直接写在回答里。",
}


async def run_in_order(
    functions: Sequence[Function], run: Callable[[int, Function], Awaitable[Any]], rules: Rules
) -> list[Any]:
    """同时执行，只有动同一个文件、而且其中有写入的，才按模型给出的顺序一个一个来。结果的顺序和 functions 一致。
    run 返回 None 表示要等用户决定，排在它后面的也一起等。"""
    uses = [_use(function, rules) for function in functions]
    tasks: list[asyncio.Task[Any]] = []

    async def one(index: int, earlier: list[asyncio.Task[Any]]) -> Any:
        if None in await asyncio.gather(*earlier):
            return None
        return await run(index, functions[index])

    for index, use in enumerate(uses):
        earlier = [task for task, other in zip(tasks, uses) if _conflict(use, other)]
        tasks.append(asyncio.create_task(one(index, earlier)))
    return list(await asyncio.gather(*tasks))


def waiting(functions: Sequence[Function], finished: Container[int], rules: Rules) -> list[int]:
    """还没有结果的调用里，哪些要用户同意。排在同一个文件后面的先不算，轮到它时才知道会改什么。"""
    uses = [_use(function, rules) for function in functions]
    left = [index for index in range(len(functions)) if index not in finished]
    return [
        index
        for index in left
        if not any(_conflict(uses[index], uses[other]) for other in left if other < index)
        and review(functions[index], lambda name: "ask", rules)[0] == "ask"
    ]


def review(
    function: Function, permit: Callable[[str], str], rules: Rules
) -> tuple[str | None, dict[str, Any] | None]:
    """执行前检查要不要用户同意。返回授权的结果（不用同意的是 None），以及不能执行时直接给模型的记录。"""
    name, asks = function["name"], rules.get(function["name"], Rule()).asks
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


def unknown(function: Function) -> dict[str, Any]:
    """不能重复的工具，执行前先记下这个，执行完再换成真正的结果。中途断了，留下的就是它。"""
    return {**_record(function, UNKNOWN, False), "unknown": True}


async def execute(function: Function, call: Callable[[str, dict[str, Any]], Any], rules: Rules) -> dict[str, Any]:
    """执行一次工具调用，返回要存下的记录。出错时把原因交给模型，由它决定换个参数、换工具还是放弃。"""
    name, arguments = function["name"], function["arguments"]
    rule = rules.get(name, Rule())
    delays, timeout = [*rule.retry_delays_s], rule.timeout_s or settings.TOOL_TIMEOUT_S
    retries, started = 0, time.perf_counter()
    with span(name, "TOOL", arguments) as current:
        try:
            values = json.loads(arguments or "{}")
            async with asyncio.timeout(timeout) as limit:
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
            reason = f"超过 {timeout} 秒没有完成" if limit.expired() else str(exc)
            reason += "" if rule.repeatable else f"。{UNKNOWN}"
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


def _use(function: Function, rules: Rules) -> tuple[bool, tuple[str, ...]] | None:
    """会不会写，以及动哪个文件。参数有错的不会真正执行，不用排队。"""
    rule = rules.get(function["name"], Rule())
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
