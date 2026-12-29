"""请求模型：按配置选适配器，断线、限流和服务端错误时重试，并记录 Trace。"""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import time
from collections.abc import Callable
from typing import Any

from agent import settings
from agent.llm import models
from agent.llm.types import Message, Reply, StreamEvent, TextDelta
from agent.trace import span

logger = logging.getLogger(__name__)

# 每个模块有 stream（逐个给出 StreamEvent，最后一个是 Reply）和 can_retry。用到时才导入，SDK 导入比较慢。
ADAPTERS = {"openai": "agent.llm.openai_chat", "anthropic": "agent.llm.anthropic_messages"}


def _adapter() -> Any:
    return importlib.import_module(ADAPTERS[models.current().protocol])


async def ask(
    messages: list[Message],
    schemas: list[dict[str, Any]],
    allow_tools: bool,
    on_event: Callable[[StreamEvent], None] = lambda event: None,
    on_restart: Callable[[], None] = lambda: None,
    thinking: str = models.DEFAULT,
) -> Reply:
    """请求一次模型，断线、限流和服务端错误会重试。回复写到一半断了就整段重新生成：让模型接着写，偶尔会重复一行或写坏表格。"""
    shown = False

    def show(event: StreamEvent) -> None:
        nonlocal shown
        shown = shown or isinstance(event, TextDelta)
        on_event(event)

    delays = [*settings.MODEL_RETRY_DELAYS_S]
    while True:
        try:
            return Reply(*await complete(messages, schemas, allow_tools, show, thinking))
        except Exception as exc:
            if not delays or not _adapter().can_retry(exc):
                raise
            logger.warning("模型请求失败，%s 秒后重试：%s: %s", delays[0], type(exc).__name__, exc)
        if shown:
            on_restart()
            shown = False
        await asyncio.sleep(delays.pop(0))


async def complete(
    messages: list[Message],
    schemas: list[dict[str, Any]],
    allow_tools: bool = True,
    on_event: Callable[[StreamEvent], None] = lambda event: None,
    thinking: str = models.DEFAULT,
) -> Reply:
    """流式调用一次模型，收到的每一段都交给 on_event，返回完整的回复。"""
    model, started, ttft, reply = models.current(), time.perf_counter(), None, None
    with span("model", "LLM", messages[-1]["content"]) as current:
        async for event in _adapter().stream(model, messages, schemas, allow_tools, model.thinking_params(thinking)):
            if isinstance(event, Reply):
                reply = event
                continue
            if ttft is None:
                ttft = time.perf_counter() - started
            on_event(event)
        tokens = reply.usage
        current.set_attributes({
            "output.value": json.dumps(reply.message, ensure_ascii=False),
            "llm.model_name": model.model,
            "llm.token_count.prompt": tokens["input"],
            "llm.token_count.prompt_details.cache_read": tokens["cached"],
            "llm.token_count.completion": tokens["output"],
            "llm.token_count.total": tokens["input"] + tokens["output"],
        })
    return reply._replace(ttft_s=round(ttft or 0.0, 2))
