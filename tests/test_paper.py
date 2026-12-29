import asyncio

import httpx
import pytest

from agent.harness.tools import page, paper


def pdf(*pages):
    """手写一个最小的 PDF，每页一句英文。"""
    kids = " ".join(f"{4 + 2 * n} 0 R" for n in range(len(pages)))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for n, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET"
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * n} 0 R /Resources << /Font << /F1 3 0 R >> >> >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    body, offsets = "%PDF-1.4\n", []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    return (body + f"xref\n0 {size}\n0000000000 65535 f \n{table}trailer << /Size {size} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF").encode()


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setattr(paper, "_texts", type(paper._texts)())

    def install(response):
        asked = []

        def handle(request):
            asked.append(str(request.url))
            return response

        client = httpx.AsyncClient(transport=httpx.MockTransport(handle), event_hooks={"request": [page._refuse_private]})
        monkeypatch.setattr(page, "_http", lambda: client)
        return asked

    return install


def read(*args):
    return asyncio.run(paper.paper_read(*args))


def test_reads_the_text_page_by_page(site):
    asked = site(httpx.Response(200, content=pdf("Attention is all", "you need")))
    text = read("1706.03762")
    assert "[第 1 页]\nAttention is all" in text and "[第 2 页]\nyou need" in text
    assert "you need" in read("arXiv:1706.03762", 20)
    assert asked == ["https://arxiv.org/pdf/1706.03762"]  # 往后读不重新下载


@pytest.mark.parametrize(
    "given, address",
    [
        ("https://arxiv.org/abs/1706.03762v7", "https://arxiv.org/pdf/1706.03762v7"),
        ("http://arxiv.org/pdf/1706.03762.pdf", "https://arxiv.org/pdf/1706.03762"),
        ("cs/9901001", "https://arxiv.org/pdf/cs/9901001"),
        ("https://example.com/a.pdf", "https://example.com/a.pdf"),
    ],
)
def test_addresses(given, address):
    assert paper._address(given) == address


def test_other_text_is_refused():
    with pytest.raises(ValueError, match="arXiv 编号"):
        read("Attention is all you need")


def test_pages_that_are_not_pdf_are_reported(site):
    site(httpx.Response(200, html="<html>请登录</html>"))
    with pytest.raises(ValueError, match="text/html"):
        read("https://1.1.1.1/a.pdf")


def test_private_addresses_are_refused(site):
    site(httpx.Response(200, content=pdf("secret")))
    with pytest.raises(ValueError, match="内网"):
        read("http://127.0.0.1/a.pdf")


def test_scanned_papers_say_so(site):
    site(httpx.Response(200, content=pdf("")))
    assert "扫描件" in read("https://1.1.1.1/a.pdf")


def test_words_split_across_lines_are_joined():
    assert paper._clean("atten\ufffe\r\ntion \x02is\r\nall") == "attention is\nall"


def test_many_papers_at_once(site):
    site(httpx.Response(200, content=pdf(*["word"] * 30)))

    async def go():
        return await asyncio.gather(*(paper.paper_read(f"https://1.1.1.1/{n}.pdf") for n in range(12)))

    assert all("[第 30 页]" in text for text in asyncio.run(go())) and len(paper._texts) == paper.KEPT
