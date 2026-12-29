"""OpenAI Chat Completions 接口，以及兼容它的各家：DeepSeek、Qwen、OpenRouter、Ollama 等。"""
from __future__ import annotations

from collections.abc import AsyncGenerator
from functools import cache
from typing import Any

import httpx
from openai import APIConnectionError, APIError, APIStatusError, AsyncOpenAI

from agent import settings
from agent.llm.models import Model
from agent.llm.types import Broken, Message, Reply, StreamEvent, TextDelta, ThinkingDelta, ToolCallStart


TOOL_IMAGES = "（上面工具结果里的图片）"


@cache
def _client(base_url: str, key: str) -> AsyncOpenAI:
    # 重试统一在 client.ask 里做，免得两边的次数相乘
    return AsyncOpenAI(api_key=key, base_url=base_url, timeout=settings.MODEL_TIMEOUT_S, max_retries=0)


async def stream(
    model: Model, messages: list[Message], schemas: list[dict[str, Any]], allow_tools: bool, params: dict[str, Any]
) -> AsyncGenerator[StreamEvent, None]:
    text, reasoning, calls = [], None, {}
    finish_reason = usage = None
    # 没有工具时不能传空列表，接口会报错。
    tools = {"tools": schemas, "tool_choice": "auto" if allow_tools else "none"} if schemas else {}
    chunks = await _client(model.base_url, model.key()).chat.completions.create(
        model=model.model,
        messages=_outgoing(model, messages),
        **tools,
        **{model.max_tokens_field: settings.MODEL_MAX_TOKENS},
        stream=True,
        stream_options={"include_usage": True},
        **({"extra_body": params} if params else {}),
    )
    async for chunk in chunks:
        usage = chunk.usage or usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        finish_reason = choice.finish_reason or finish_reason
        thought = getattr(choice.delta, "reasoning_content", None)
        if thought is not None:
            reasoning = (reasoning or "") + thought
        if thought:
            yield ThinkingDelta(thought)
        if choice.delta.content:
            text.append(choice.delta.content)
            yield TextDelta(choice.delta.content)
        for part in choice.delta.tool_calls or []:
            started = part.index in calls
            call = calls.setdefault(part.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            call["id"] = part.id or call["id"]
            if part.function:
                call["function"]["name"] += part.function.name or ""
                call["function"]["arguments"] += part.function.arguments or ""
            if not started:
                yield ToolCallStart(call["function"]["name"])
    if finish_reason is None or usage is None:
        raise Broken("模型的回复中途断开了")

    message: Message = {"role": "assistant", "content": "".join(text)}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    details = usage.prompt_tokens_details
    tokens = {
        "input": usage.prompt_tokens,
        "cached": (details.cached_tokens or 0) if details else 0,
        "output": usage.completion_tokens,
    }
    yield Reply(message, finish_reason, tokens)


def _outgoing(model: Model, messages: list[Message]) -> list[Message]:
    """去掉这个模型不认识的内容。

    DeepSeek 开启思考时，正在回答的问题里，每条带工具调用的回复都要有 reasoning_content，否则报错。
    换过模型、或者刚从不思考换成思考时没有这一项，空的也可以；已经答完的问题，压缩时会删掉，不用补。
    """
    dropped = {"thinking_blocks"} if model.replay_reasoning else {"thinking_blocks", "reasoning_content"}
    answered = max((at for at, one in enumerate(messages) if one["role"] == "assistant" and not one.get("tool_calls")), default=-1)
    outgoing, images = [], []
    for at, message in enumerate(messages):
        if dropped & message.keys():
            message = {key: value for key, value in message.items() if key not in dropped}
        if model.replay_reasoning and at > answered and message.get("tool_calls") and "reasoning_content" not in message:
            message = {**message, "reasoning_content": ""}
        if images and message["role"] != "tool":
            outgoing.append(_with_images(TOOL_IMAGES, images))
            images = []
        if found := message.get("images"):
            message = {key: value for key, value in message.items() if key != "images"}
            if message["role"] == "tool":  # 这个接口的工具结果只能是文字，图片放到这一批结果后面
                images = [*images, *found]
            else:
                message = _with_images(message["content"], found)
        outgoing.append(message)
    return [*outgoing, _with_images(TOOL_IMAGES, images)] if images else outgoing


def _with_images(text: str, images: list[dict[str, str]]) -> Message:
    parts = [{"type": "image_url", "image_url": {"url": f"data:{one['mime']};base64,{one['data']}"}} for one in images]
    return {"role": "user", "content": [{"type": "text", "text": text}, *parts]}


def can_retry(error: BaseException) -> bool:
    """密钥错误、余额不足、参数错误这些，重试也没用。"""
    if isinstance(error, APIStatusError):
        return error.status_code in (408, 429) or error.status_code >= 500
    return isinstance(error, (Broken, APIConnectionError, APIError, httpx.TransportError))
