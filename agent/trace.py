"""可选的 Phoenix Trace。没有开启时，span 是空操作；Phoenix 没启动时只是没有记录，不影响回答。"""
from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import quote

import httpx
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from agent import settings  # noqa: F401  先加载 .env

ENABLED = os.getenv("TRACE_ENABLED", "false").lower() == "true"
ENDPOINT = os.getenv("PHOENIX_ENDPOINT") or "http://localhost:6006/v1/traces"
FORGET_TIMEOUT_S = 3

if ENABLED:
    _provider = TracerProvider(resource=Resource.create({"openinference.project.name": "kaigent"}))
    _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=ENDPOINT)))
    trace.set_tracer_provider(_provider)

_tracer = trace.get_tracer("kaigent")
_session: ContextVar[str] = ContextVar("session", default="")


@contextmanager
def session(session_id: str) -> Generator[None, None, None]:
    """里面的记录都归到这个会话，彻底删除会话时才能一起删掉。"""
    token = _session.set(session_id)
    try:
        yield
    finally:
        _session.reset(token)


def forget(session_id: str) -> None:
    """从 Phoenix 里删掉一个会话的全部记录，本来就没有也算成功。连不上时抛出异常。"""
    url = f"{ENDPOINT.removesuffix('/v1/traces')}/v1/sessions/{quote(session_id, safe='')}"
    reply = httpx.delete(url, timeout=FORGET_TIMEOUT_S)
    if reply.status_code != httpx.codes.NOT_FOUND:
        reply.raise_for_status()


@contextmanager
def span(name: str, kind: str, input_value: str) -> Generator[trace.Span, None, None]:
    """kind 是 Phoenix 识别的类型：AGENT、LLM 或 TOOL。"""
    attributes = {"openinference.span.kind": kind, "input.value": input_value}
    if session_id := _session.get():
        attributes["session.id"] = session_id
    with _tracer.start_as_current_span(name, attributes=attributes) as current:
        yield current
