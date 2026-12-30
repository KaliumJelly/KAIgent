"""打开网页，取出正文。"""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from functools import cache
from typing import Any

import httpx
import trafilatura

from agent import settings

PAGE_CHARS = 20_000
TITLE_CHARS = 200
MAX_BYTES = 10_000_000
# 代理软件的虚拟 IP 用这一段，不是内网地址。
PROXY_NETWORK = ipaddress.ip_network("198.18.0.0/15")


async def web_open(url: str, start: int = 0) -> str:
    title, text = await _read(url)
    if not text:
        return "页面打开了，但没有取到正文，可能需要登录或由脚本加载。可以换一个网址。"
    return show(title, text, start)


def show(title: str, text: str, start: int) -> str:
    """从头读时，最前面加一行网页标题。它不算在正文里，所以 start 和字符数都只看正文。"""
    title = " ".join(title.split())[:TITLE_CHARS]  # 标题由网页决定，只留一行，不能太长
    return (f"网页标题：{title}\n\n" if title and not start else "") + read_part(text, start, "正文")


def read_part(text: str, start: int, label: str) -> str:
    """长内容分段返回，并说明读到了哪里。"""
    part = text[start : start + PAGE_CHARS]
    end = start + len(part)
    if not part:
        return f"start 超出范围，{label}共 {len(text)} 字符。"
    note = f"\n\n[{label}共 {len(text)} 字符，这里是第 {start}–{end} 字符"
    return part + note + (f"，往后读用 start={end}]" if end < len(text) else "]")


async def _read(url: str) -> tuple[str, str]:
    """返回标题和正文。不是网页的没有标题。"""
    kind, body, charset = await _fetch(url, MAX_BYTES, readable=True)
    if "html" in kind:
        # 解析大页面要一两秒，放到线程里，不挡住其他请求。
        return await asyncio.to_thread(_extract, body)
    return "", body.decode(charset, errors="replace")


def _extract(body: bytes) -> tuple[str, str]:
    tree = trafilatura.load_html(body)
    if tree is None:
        return "", ""
    title = tree.findtext(".//title") or ""  # 先取标题：取正文时会改动 tree
    return title, trafilatura.extract(tree, output_format="markdown") or ""


async def download(url: str, limit: int, **options: Any) -> tuple[str, bytes]:
    """下载不超过 limit 字节的内容，返回类型和内容。其他读网址的工具也用它，都不能访问内网。"""
    return (await _fetch(url, limit, **options))[:2]


async def _fetch(url: str, limit: int, readable: bool = False, **options: Any) -> tuple[str, bytes, str]:
    """返回类型、内容和编码。readable：只要网页和文本。"""
    async with _http().stream("GET", url, **options) as response:
        response.raise_for_status()
        kind = response.headers.get("content-type", "").partition(";")[0].strip().lower()
        if readable and not (kind.startswith("text/") or kind.endswith(("json", "xml"))):
            hint = "，用 paper_read 读" if "pdf" in kind else ""
            raise ValueError(f"只能打开网页和文本，这个网址是 {kind or '未知类型'}{hint}")
        body = bytearray()
        async for chunk in response.aiter_bytes():
            body += chunk
            if len(body) > limit:
                raise ValueError(f"内容超过 {limit // 1_000_000} MB，没有读取")
        return kind, bytes(body), response.encoding or "utf-8"


async def _refuse_private(request: httpx.Request) -> None:
    """网址由模型决定，可能来自网页里的恶意内容，所以不允许访问本机和内网。每次跳转也会检查。"""
    host = request.url.host
    try:
        found = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return  # 本机解析不了的域名交给代理或由请求本身报错
    for *_, address in found:
        ip = ipaddress.ip_address(address[0].partition("%")[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global and not (ip.version == 4 and ip in PROXY_NETWORK):
            raise ValueError(f"不能访问本机或内网地址：{host}")


@cache
def _http() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=settings.REQUEST_TIMEOUT_S,
        follow_redirects=True,
        headers={"User-Agent": "KAIgent/2.0"},
        event_hooks={"request": [_refuse_private]},
    )
