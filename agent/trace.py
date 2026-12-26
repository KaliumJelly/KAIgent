"""可选的 Phoenix Trace。没有开启时，span 是空操作。"""
from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from agent import settings  # noqa: F401  先加载 .env

if os.getenv("TRACE_ENABLED", "false").lower() == "true":
    _provider = TracerProvider()
    _provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=os.getenv("PHOENIX_ENDPOINT", "http://localhost:6006/v1/traces")))
    )
    trace.set_tracer_provider(_provider)

_tracer = trace.get_tracer("kaigent")


@contextmanager
def span(name: str, kind: str, input_value: str) -> Generator[trace.Span, None, None]:
    """kind 是 Phoenix 识别的类型：AGENT、LLM 或 TOOL。"""
    attributes = {"openinference.span.kind": kind, "input.value": input_value}
    with _tracer.start_as_current_span(name, attributes=attributes) as current:
        yield current
