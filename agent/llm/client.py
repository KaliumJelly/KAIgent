"""请求模型：流式接收回复，断线、限流和服务端错误时重试，并统计用量。"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from functools import cache
from typing import Any

import httpx
from openai import APIConnectionError, APIError, APIStatusError, AsyncOpenAI

from agent import settings
from agent.trace import span

logger = logging.getLogger(__name__)

Message = dict[str, Any]


async def ask(
    messages: list[Message],
    schemas: list[dict[str, Any]],
    allow_tools: bool,
    on_text: Callable[[str], None] = lambda text: None,
    on_restart: Callable[[], None] = lambda: None,
) -> tuple[Message, str, dict[str, int], float]:
    """请求一次模型，断线、限流和服务端错误会重试。回复写到一半断了就整段重新生成：让模型接着写，偶尔会重复一行或写坏表格。"""
    shown = False

    def show(text: str) -> None:
        nonlocal shown
        shown = True
        on_text(text)

    delays = [*settings.MODEL_RETRY_DELAYS_S]
    while True:
        try:
            return await complete(messages, schemas, allow_tools, show)
        except Exception as exc:
            if not delays or not _can_retry(exc):
                raise
            logger.warning("模型请求失败，%s 秒后重试：%s: %s", delays[0], type(exc).__name__, exc)
        if shown:
            on_restart()
            shown = False
        await asyncio.sleep(delays.pop(0))


def _can_retry(error: BaseException) -> bool:
    """密钥错误、余额不足、参数错误这些，重试也没用。"""
    if isinstance(error, APIStatusError):
        return error.status_code in (408, 429) or error.status_code >= 500
    return isinstance(error, (Broken, APIConnectionError, APIError, httpx.TransportError))


@cache
def _client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.require_key(settings.MODEL_KEY),
        base_url=settings.MODEL_BASE_URL,
        timeout=settings.MODEL_TIMEOUT_S,
        max_retries=0,  # 由 ask 统一重试，免得两边的次数相乘
    )


class Broken(RuntimeError):
    """流没有报错，但回复没有结束就停了。"""


async def complete(
    messages: list[Message],
    schemas: list[dict[str, Any]],
    allow_tools: bool = True,
    on_text: Callable[[str], None] = lambda text: None,
) -> tuple[Message, str, dict[str, int], float]:
    """流式调用一次模型，正文每到一段就交给 on_text。返回完整的消息、结束原因、token 用量和 TTFT。"""
    started, ttft = time.perf_counter(), None
    text, reasoning, calls = [], None, {}
    finish_reason = usage = None
    # 没有工具时不能传空列表，接口会报错。
    tools = {"tools": schemas, "tool_choice": "auto" if allow_tools else "none"} if schemas else {}
    with span("model", "LLM", messages[-1]["content"]) as current:
        stream = await _client().chat.completions.create(
            model=settings.MODEL,
            messages=messages,
            **tools,
            max_tokens=settings.MODEL_MAX_TOKENS,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            usage = chunk.usage or usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            thought = getattr(choice.delta, "reasoning_content", None)
            if ttft is None and (thought or choice.delta.content or choice.delta.tool_calls):
                ttft = time.perf_counter() - started
            if thought is not None:
                reasoning = (reasoning or "") + thought
            if choice.delta.content:
                text.append(choice.delta.content)
                on_text(choice.delta.content)
            for part in choice.delta.tool_calls or []:
                call = calls.setdefault(part.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = part.id or call["id"]
                if part.function:
                    call["function"]["name"] += part.function.name or ""
                    call["function"]["arguments"] += part.function.arguments or ""
        if finish_reason is None or usage is None:
            raise Broken("模型的回复中途断开了")

        message: Message = {"role": "assistant", "content": "".join(text)}
        # DeepSeek 要求在带工具的多轮请求里传回 reasoning_content；已经答完的问题，压缩时会删掉。
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        if calls:
            message["tool_calls"] = [calls[index] for index in sorted(calls)]
        details = usage.prompt_tokens_details
        tokens = {
            "input": usage.prompt_tokens,
            "cached": (details.cached_tokens or 0) if details else 0,  # input 里命中缓存的部分
            "output": usage.completion_tokens,
        }
        current.set_attributes({
            "output.value": json.dumps(message, ensure_ascii=False),
            "llm.model_name": settings.MODEL,
            "llm.token_count.prompt": tokens["input"],
            "llm.token_count.prompt_details.cache_read": tokens["cached"],
            "llm.token_count.completion": tokens["output"],
            "llm.token_count.total": tokens["input"] + tokens["output"],
        })
    return message, finish_reason, tokens, round(ttft or 0.0, 2)
