"""Anthropic Messages 接口。内部的消息只在收发时转换，数据库里仍然是统一的格式。

思考块带着签名，要原样传回去，模型才能接着以前的思路。它只对产生它的模型有效，而且前面的内容（系统提示词、工具说明和更早的消息）
一个字都不能变，否则 Claude 会拒绝整个请求。压缩、换日期都会改动前面的内容，所以存下思考块时，也记下当时前面内容的指纹；
发送前重新计算，对不上的就不发送。thinking_blocks 是：

    {"model": 产生它的模型, "prefix": 前面内容的指纹, "blocks": [思考块，以及正文和工具调用的位置]}
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncGenerator
from functools import cache
from typing import Any

import httpx2
from anthropic import APIConnectionError, APIStatusError, AsyncAnthropic

from agent import settings
from agent.llm.models import Model
from agent.llm.types import Broken, Message, Reply, StreamEvent, TextDelta, ThinkingDelta, ToolCallStart

STOP_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls", "max_tokens": "length"}
THINKING = ("thinking", "redacted_thinking")
CACHED = {"cache_control": {"type": "ephemeral"}}
# 回复开始以后才出的错，HTTP 状态已经是 200，只能看类型
TEMPORARY = ("overloaded_error", "api_error", "rate_limit_error", "timeout_error")

Block = dict[str, Any]


@cache
def _client(base_url: str, key: str) -> AsyncAnthropic:
    # 重试统一在 client.ask 里做，免得两边的次数相乘
    return AsyncAnthropic(api_key=key, base_url=base_url, timeout=settings.MODEL_TIMEOUT_S, max_retries=0)


async def stream(
    model: Model, messages: list[Message], schemas: list[dict[str, Any]], allow_tools: bool, params: dict[str, Any]
) -> AsyncGenerator[StreamEvent, None]:
    request, prefix = _request(model, messages, schemas)
    if schemas:
        request["tool_choice"] = {"type": "auto" if allow_tools else "none"}
    if params:
        request["extra_body"] = params
    finished = False
    async with _client(model.base_url, model.key()).messages.stream(
        model=model.model, max_tokens=settings.MODEL_MAX_TOKENS, **request
    ) as events:
        try:
            async for event in events:
                if event.type == "content_block_start" and event.content_block.type == "tool_use":
                    yield ToolCallStart(event.content_block.name)
                elif event.type == "content_block_delta":
                    if event.delta.type == "text_delta" and event.delta.text:
                        yield TextDelta(event.delta.text)
                    elif event.delta.type == "thinking_delta" and event.delta.thinking:
                        yield ThinkingDelta(event.delta.thinking)
                elif event.type == "message_stop":
                    finished = True
        except ValueError as exc:
            raise Broken(f"工具调用的参数不完整：{exc}") from exc
        if not finished:
            raise Broken("模型的回复中途断开了")
        final = await events.get_final_message()

    usage = final.usage
    cached = usage.cache_read_input_tokens or 0
    tokens = {
        "input": usage.input_tokens + cached + (usage.cache_creation_input_tokens or 0),  # 三项不重叠，加起来才是总长度
        "cached": cached,
        "output": usage.output_tokens,
    }
    yield Reply(_incoming(model, final, prefix), STOP_REASONS.get(final.stop_reason, final.stop_reason or "stop"), tokens)


def _incoming(model: Model, final: Any, prefix: str) -> Message:
    blocks = [block for block in final.content if block.type in ("text", "tool_use", *THINKING)]
    message: Message = {"role": "assistant", "content": "".join(block.text for block in blocks if block.type == "text")}
    # 其他原因停下时，最后一块可能只写了一半：工具不能执行，思考块也传不回去。
    whole = final.stop_reason in ("end_turn", "stop_sequence", "tool_use")
    if whole and any(block.type in THINKING for block in blocks):
        saved = [
            {"type": "text", "length": len(block.text)}
            if block.type == "text"
            else {"type": "tool_use"} if block.type == "tool_use" else block.to_dict()
            for block in blocks
        ]
        message["thinking_blocks"] = {"model": _identity(model), "prefix": prefix, "blocks": saved}
    calls = [block for block in blocks if block.type == "tool_use"]
    if calls and final.stop_reason == "tool_use":
        message["tool_calls"] = [
            {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.input, ensure_ascii=False)}}
            for call in calls
        ]
    return message


def _request(model: Model, messages: list[Message], schemas: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    """转换后的系统提示词、工具说明和消息，以及它们的指纹。"""
    system = "".join(message["content"] for message in messages if message["role"] == "system")
    tools = [
        {"name": one["name"], "description": one["description"], "input_schema": one["parameters"]}
        for one in (schema["function"] for schema in schemas)
    ]
    fingerprint = hashlib.sha256(_dump([system, tools]))
    wire: list[dict[str, Any]] = []

    def add(role: str, blocks: list[Block]) -> None:
        """同一方连续的内容合成一条：几个工具的结果必须放在一起。"""
        if not blocks:
            return
        if not wire or wire[-1]["role"] != role:
            wire.append({"role": role, "content": []})
        wire[-1]["content"] += blocks
        for block in blocks:
            if block["type"] not in THINKING:
                fingerprint.update(_dump([role, block]))
            else:
                fingerprint.update(_dump([block.get("signature"), block.get("data")]))

    for message in messages:
        if message["role"] == "assistant":
            add("assistant", _assistant(model, message, fingerprint.hexdigest()))
        elif message["role"] == "tool":
            result = {"type": "tool_result", "tool_use_id": _id(message["tool_call_id"]), "content": message["content"]}
            if message.get("images"):
                result["content"] = [*_text(message["content"]), *_images(message)]
            add("user", [result])
        elif message["role"] == "user":
            add("user", [*_text(message["content"]), *_images(message)])
    # 缓存到系统提示词和最后一条消息为止。标记不算内容，所以在算完指纹以后才加。
    wire[-1]["content"][-1] = {**wire[-1]["content"][-1], **CACHED}
    request: dict[str, Any] = {"messages": wire}
    if system:
        request["system"] = [{"type": "text", "text": system, **CACHED}]
    if tools:
        request["tools"] = tools
    return request, fingerprint.hexdigest()


def _assistant(model: Model, message: Message, prefix: str) -> list[Block]:
    content = message.get("content") or ""
    calls = [
        {"type": "tool_use", "id": _id(call["id"]), "name": call["function"]["name"], "input": _input(call["function"]["arguments"])}
        for call in message.get("tool_calls") or []
    ]
    saved = message.get("thinking_blocks")
    if not saved or saved["model"] != _identity(model) or saved["prefix"] != prefix:
        return [*_text(content), *calls]
    blocks, at, left = [], 0, iter(calls)
    for block in saved["blocks"]:
        if block["type"] == "text":
            blocks += _text(content[at : at + block["length"]])
            at += block["length"]
        elif block["type"] == "tool_use":
            blocks.append(next(left))
        else:
            blocks.append(block)
    return blocks


def _identity(model: Model) -> str:
    return f"{model.base_url} {model.model}"


def _text(text: str) -> list[Block]:
    """接口不接受空白的文字块。"""
    return [{"type": "text", "text": text}] if text.strip() else []


def _images(message: Message) -> list[Block]:
    return [
        {"type": "image", "source": {"type": "base64", "media_type": one["mime"], "data": one["data"]}}
        for one in message.get("images") or []
    ]


def _id(id: str) -> str:
    """别家模型的编号里可能有这里不接受的字符。"""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", id)


def _input(arguments: str) -> dict[str, Any]:
    """参数必须是对象。以前的模型写坏的参数，把原文放进去。"""
    try:
        value = json.loads(arguments or "{}")
    except ValueError:
        value = None
    return value if isinstance(value, dict) else {"invalid_arguments": arguments}


def _dump(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8", "surrogatepass")


def can_retry(error: BaseException) -> bool:
    """密钥错误、余额不足、参数错误这些，重试也没用。"""
    if isinstance(error, APIStatusError):
        if error.status_code == 200:
            return error.type in TEMPORARY
        return error.status_code in (408, 429) or error.status_code >= 500
    return isinstance(error, (Broken, APIConnectionError, httpx2.TransportError))
