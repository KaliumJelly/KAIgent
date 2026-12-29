"""内置搜索工具：博查网页搜索和 Semantic Scholar 论文搜索。只负责请求和整理结果，重试的次数在 rules.py。"""
from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Iterable
from functools import cache
from typing import Any

import httpx

from agent import settings

WEB_ENDPOINT = "https://api.bochaai.com/v1/web-search"
PAPER_ENDPOINT = "https://api.semanticscholar.org/graph/v1/paper/search"
PAPER_FIELDS = "title,authors,year,venue,citationCount,abstract,url,externalIds,openAccessPdf"
MAX_RESULTS = 5
# Semantic Scholar 的 key 每秒只允许 1 次请求，留出网络波动的余量。
PAPER_INTERVAL_S = 1.5
_next_paper_at = 0.0


async def web_search(query: str) -> str:
    payload = await _request(
        "POST",
        WEB_ENDPOINT,
        headers={"Authorization": f"Bearer {settings.require_key('BOCHA_API_KEY')}"},
        json={"query": query, "summary": True, "count": MAX_RESULTS},
    )
    # 博查会用 HTTP 200 返回业务错误，真正的状态在 code 里。
    if payload.get("code") != 200:
        raise RuntimeError(f"博查返回错误 {payload.get('code')}：{payload.get('msg')}")
    pages = (payload["data"].get("webPages") or {}).get("value") or []
    return _to_text(
        {
            "title": page.get("name"),
            "url": page.get("url"),
            "site": page.get("siteName"),
            "date": page.get("datePublished"),
            "text": page.get("summary") or page.get("snippet"),
        }
        for page in pages
    )


async def paper_search(query: str) -> str:
    # 没有 key 时使用公开的限流版本。
    key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    await _wait_for_paper_slot()
    payload = await _request(
        "GET",
        PAPER_ENDPOINT,
        headers={"x-api-key": key} if key else {},
        params={"query": query, "limit": MAX_RESULTS, "fields": PAPER_FIELDS},
    )
    return _to_text(
        {
            "title": paper.get("title"),
            "authors": [author["name"] for author in paper.get("authors") or []],
            "year": paper.get("year"),
            "venue": paper.get("venue"),
            "citations": paper.get("citationCount"),
            "abstract": paper.get("abstract"),
            "url": paper.get("url"),
            "pdf": _pdf(paper),
        }
        for paper in payload.get("data") or []
    )


def _pdf(paper: dict[str, Any]) -> str | None:
    """能免费读全文的地址，交给 paper_read。"""
    if arxiv := (paper.get("externalIds") or {}).get("ArXiv"):
        return f"https://arxiv.org/pdf/{arxiv}"
    return (paper.get("openAccessPdf") or {}).get("url") or None


async def _wait_for_paper_slot() -> None:
    """模型常在一轮里同时查几篇论文，按间隔依次发送，避免触发限流。"""
    global _next_paper_at
    now = time.monotonic()
    start = max(now, _next_paper_at)
    _next_paper_at = start + PAPER_INTERVAL_S
    await asyncio.sleep(start - now)


def _to_text(results: Iterable[dict[str, Any]]) -> str:
    results = list(results)
    return json.dumps(results, ensure_ascii=False, indent=1) if results else "没有找到结果，可以换个查询词。"


@cache
def _http() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT_S)


async def _request(method: str, url: str, **kwargs: Any) -> dict[str, Any]:
    response = await _http().request(method, url, **kwargs)
    response.raise_for_status()
    return response.json()
