"""读论文全文：下载 PDF，取出文字，分段返回。"""
from __future__ import annotations

import asyncio
import re
import threading
from collections import OrderedDict

import pypdfium2

from agent.harness.tools.page import download, read_part

MAX_BYTES = 50_000_000
KEPT = 8  # 记住最近几篇，往后读时不用重新下载
ARXIV_ID = re.compile(r"(?:arxiv:|https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html)/)?(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?(?:\.pdf)?/?", re.I)  # fmt: skip
_texts: OrderedDict[str, str] = OrderedDict()
_pdfium = threading.Lock()  # PDFium 不能在多个线程里同时用


async def paper_read(paper: str, start: int = 0) -> str:
    url = _address(paper)
    if url not in _texts:
        kind, body = await download(url, MAX_BYTES)
        if b"%PDF-" not in body[:1024]:
            raise ValueError(f"这个网址给的不是 PDF，而是 {kind or '未知类型'}，可能要登录或付费。换一个网址，或者用 web_open 打开")
        _texts[url] = await asyncio.to_thread(_extract, body)
        while len(_texts) > KEPT:
            _texts.popitem(last=False)
    _texts.move_to_end(url)
    if not _texts[url]:
        return "PDF 打开了，但里面没有文字，可能是扫描件。"
    return read_part(_texts[url], start, "论文")


def _address(paper: str) -> str:
    paper = paper.strip()
    if found := ARXIV_ID.fullmatch(paper):
        return f"https://arxiv.org/pdf/{found[1]}{found[2] or ''}"
    if not re.match(r"https?://", paper):
        raise ValueError(f"paper 要填 arXiv 编号（例如 1706.03762）或 PDF 的网址：{paper}")
    return paper


def _extract(body: bytes) -> str:
    """每页前面标上页码，方便注明出处。"""
    pages = []
    with _pdfium:
        document = pypdfium2.PdfDocument(body)
        try:
            for number in range(len(document)):
                page = document[number]
                words = page.get_textpage()
                pages.append(_clean(words.get_text_range()))
                words.close()
                page.close()
        finally:
            document.close()
    if not any(pages):
        return ""
    return "\n\n".join(f"[第 {number} 页]\n{text}" for number, text in enumerate(pages, 1))


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\ufffe\x02]\n?", "", text)  # PDFium 用它们标出行末被拆开的单词，去掉后前后就连上了
    return re.sub(r"[\x00-\x08\x0b-\x1f]", "", text).strip()
