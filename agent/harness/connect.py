"""接入新模型：保存到 data/models.toml，以及测试能不能连上。密钥只记环境变量的名称。"""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, fields, replace
from typing import Any
from urllib.parse import urlsplit

from agent.i18n import t
from agent.llm import client, models
from agent.llm.models import Model
from agent.llm.types import Message, Reply

CHECK_S = 45  # 一次测试请求最多等这么久
SHOWN_ERROR = 200
NAME = re.compile(r"[A-Za-z0-9][\w.-]{0,39}", re.A)
RESERVED = ("use", "add", "edit", "remove")
VARIABLE = re.compile(r"[A-Za-z_]\w{0,63}", re.A)
KEY_HEADS = ("sk-", "sk_", "gsk_", "aiza", "ghp_", "hf_", "xai-", "bearer")
PING = [{"role": "user", "content": "Reply with OK."}]
CALL = [{"role": "user", "content": "Call the tool get_time once."}]
TOOL = {
    "type": "function",
    "function": {"name": "get_time", "description": "Get the current time.", "parameters": {"type": "object", "properties": {}}},
}


@dataclass(frozen=True)
class Result:
    ok: bool
    text: str


# ---- 检查用户填的内容，有问题时返回原因


def name_problem(name: str, before: str = "") -> str:
    """before 是正在改的模型原来的名称。"""
    if not NAME.fullmatch(name) or name.lower() in RESERVED:
        return t("名称只能用英文字母、数字、点、- 和 _，最多 40 个字符，也不能叫 {words}。", words=" / ".join(RESERVED))
    if name != before and name in models.names():
        return t("已经有叫 {name} 的模型了，换一个名称。", name=name)
    return ""


def key_problem(name: str) -> str:
    """误填了密钥时不能把它显示出来。"""
    kinds = sum(bool(re.search(kind, name)) for kind in ("[a-z]", "[A-Z]", "[0-9]"))
    if name.lower().startswith(KEY_HEADS) or len(name) >= 20 and kinds == 3 or len(name) >= 24 and re.search("[a-z]", name) and re.search("[0-9]", name):
        return t("这看起来是密钥本身，没有保存。这里只填环境变量的名称，例如 OPENAI_API_KEY。")
    if not VARIABLE.fullmatch(name):
        return t("环境变量的名称只能用英文字母、数字和 _，例如 OPENAI_API_KEY。")
    return ""


def tidy_url(url: str, protocol: str) -> str:
    """SDK 会自己加上后面的路径，用户常常整个复制过来。"""
    url = url.strip().rstrip("/")
    url = re.sub(r"/(chat/completions|messages)$", "", url)
    return url.removesuffix("/v1") if protocol == "anthropic" else url


def url_problem(url: str) -> str:
    try:
        parts = urlsplit(url)
        good = parts.scheme in ("http", "https") and parts.hostname and not parts.username and not parts.query
    except ValueError:
        good = False
    return "" if good else t("地址要以 http:// 或 https:// 开头，例如 https://api.openai.com/v1，不能带用户名、密码和参数。")


def is_exposed(url: str) -> bool:
    """密钥和对话会不加密地经过网络。"""
    parts = urlsplit(url)
    return parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1", "::1")


def tokens(text: str) -> int | None:
    """128K、1M 或者 131072。"""
    found = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([km]?)", text.strip().replace(",", "").lower())
    size = round(float(found[1]) * {"": 1, "k": 1_000, "m": 1_000_000}[found[2]]) if found else 0
    return size if size > 0 else None


def short(size: int) -> str:
    """和 tokens 相反，不丢零头。"""
    for unit, name in ((1_000_000, "M"), (1_000, "K")):
        if size >= unit and size % (unit // 10) == 0:
            return f"{size / unit:g}{name}"
    return str(size)


# ---- 保存


def save(model: Model, before: str = "") -> None:
    """before 是改之前的名称。用户在文件里自己加的项，例如 thinking，原样留着。"""
    known = models.own()
    old = known.pop(before, {}) if before else {}
    defaults = {one.name: one.default for one in fields(Model)}
    values = {key: value for key, value in vars(model).items() if key not in ("name", "thinking")}
    known[model.name] = {**old, **{key: value for key, value in values.items() if key in old or value != defaults[key]}}
    _write(known)


def remove(name: str) -> None:
    known = models.own()
    del known[name]
    _write(known)


def _write(known: dict[str, dict[str, Any]]) -> None:
    lines = ["# " + t("自己接入的模型，写法和仓库里的 models.toml 一样。可以直接改，改完重启。密钥不要写在这里。")]
    for name, values in known.items():
        lines += ["", f"[models.{json.dumps(name)}]", *(f"{_key(key)} = {_value(value)}" for key, value in values.items())]
    path = models.own_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    draft.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    os.replace(draft, path)


def _key(key: str) -> str:
    return key if re.fullmatch(r"[\w-]+", key, re.A) else _value(key)


def _value(value: Any) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_key(key)} = {_value(one)}" for key, one in value.items()) + " }" if value else "{}"
    if isinstance(value, list):
        return f"[{', '.join(map(_value, value))}]"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    return str(value).lower() if isinstance(value, bool) else str(value)


# ---- 测试连接


async def check(model: Model) -> tuple[Model, list[Result]]:
    """先发一次很短的请求，再试一次工具调用。返回的模型可能换了参数名，有的接口只认新的。"""
    try:
        await _ask(model, PING, [])
    except Exception as exc:
        if model.protocol != "openai" or "max_completion_tokens" not in str(exc):
            return model, [Result(False, explain(exc, model))]
        model = replace(model, max_tokens_field="max_completion_tokens")
        try:
            await _ask(model, PING, [])
        except Exception as again:
            return model, [Result(False, explain(again, model))]
    results = [Result(True, t("能连上，也能正常回答。"))]
    try:
        reply = await _ask(model, CALL, [TOOL])
    except Exception as exc:
        advice = t("能回答，但用不了工具，不适合在这里用。换一个支持工具调用的模型。")
        return model, [*results, Result(False, f"{advice} ({_reason(exc)})")]
    if reply.message.get("tool_calls"):
        return model, [*results, Result(True, t("能使用工具。"))]
    return model, [*results, Result(False, t("模型没有按要求使用工具，搜索、读文件这些可能用不了。可以再试一次，或者换一个模型。"))]


async def _ask(model: Model, messages: list[Message], schemas: list[dict[str, Any]]) -> Reply:
    with models.pinned(model):
        async with asyncio.timeout(CHECK_S):
            return await client.complete(messages, schemas, True)


def explain(exc: Exception, model: Model) -> str:
    """连不上的原因，以及该改哪里。"""
    status, said = getattr(exc, "status_code", None), str(exc).lower()
    if status in (401, 403):
        advice = t("密钥不对，或者没有权限。检查环境变量 {key} 里的密钥。", key=model.key_env)
    elif status == 402 or status == 429:
        advice = t("额度不够，或者请求太频繁。到服务商那里看余额，或者过一会儿再试。")
    elif status in (400, 404, 422) and "model" in said:
        advice = t("模型名不对：{model}。到服务商的文档里核对。", model=model.model)
    elif status == 404:
        advice = t("地址不对：{url}。OpenAI 兼容的接口通常以 /v1 结尾。", url=model.base_url)
    elif status in (400, 422) and "token" in said:
        advice = t("回复长度的上限太大，把它改小：{size}。", size=model.max_output)
    elif status:
        advice = t("服务端返回了错误 {status}。", status=status)
    elif isinstance(exc, TimeoutError):
        advice = t("等了 {seconds} 秒没有回应。", seconds=CHECK_S)
    elif isinstance(exc, RuntimeError) and not model_key(model):
        return str(exc)
    elif "connection" in type(exc).__name__.lower() or "connect" in said:
        advice = t("连不上 {url}。检查地址、网络和代理。", url=model.base_url)
    else:
        advice = t("接口返回的内容看不懂，它可能不兼容所选的类型。")
    return f"{advice} ({_reason(exc)})"


def model_key(model: Model) -> str:
    return os.getenv(model.key_env, "").strip()


def _reason(exc: Exception) -> str:
    """服务端的原话，去掉可能带着的密钥。"""
    text = " ".join(str(exc).split())
    text = re.sub(r"(sk|gsk|key|xai)[-_][\w*.-]{6,}", "***", text, flags=re.I)
    return f"{type(exc).__name__}: {text[:SHOWN_ERROR]}"
