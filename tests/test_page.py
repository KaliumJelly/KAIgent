import asyncio

import httpx
import pytest

from agent.harness.tools import page


@pytest.fixture
def site(monkeypatch):
    """用固定的响应代替网络，保留真实客户端的跳转和地址检查。"""

    def install(routes):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: routes[str(request.url)]),
            follow_redirects=True,
            event_hooks={"request": [page._refuse_private]},
        )
        monkeypatch.setattr(page, "_http", lambda: client)

    return install


def open_page(*args):
    return asyncio.run(page.web_open(*args))


def test_html_is_reduced_to_its_text(site):
    body = "<p>" + "这是一段足够长的正文，用来说明最新版本。" * 10 + "</p>"
    html = f"<html><script>var x=1</script><body><article><h1>版本 6.34</h1>{body}</article></body></html>"
    site({"https://1.1.1.1/a": httpx.Response(200, html=html)})
    text = open_page("https://1.1.1.1/a")
    assert "最新版本" in text and "var x" not in text and "<p>" not in text


def test_long_pages_say_how_to_read_on(site, monkeypatch):
    monkeypatch.setattr(page, "PAGE_CHARS", 4)
    site({"https://1.1.1.1/a": httpx.Response(200, text="一二三四五六")})
    first = open_page("https://1.1.1.1/a")
    assert first.startswith("一二三四\n") and "共 6 字符" in first and "start=4" in first
    second = open_page("https://1.1.1.1/a", 4)
    assert second.startswith("五六\n") and "start=" not in second
    assert "超出范围" in open_page("https://1.1.1.1/a", 9)


@pytest.mark.parametrize("host", ["127.0.0.1:3425", "localhost", "192.168.1.1", "169.254.169.254", "[::1]", "[::ffff:127.0.0.1]"])
def test_private_addresses_are_refused(site, host):
    site({})
    with pytest.raises(ValueError, match="内网"):
        open_page(f"http://{host}/")


def test_redirects_to_private_addresses_are_refused(site):
    site({"https://1.1.1.1/a": httpx.Response(302, headers={"location": "http://127.0.0.1/"})})
    with pytest.raises(ValueError, match="内网"):
        open_page("https://1.1.1.1/a")


def test_errors_and_files_are_reported(site):
    site({
        "https://1.1.1.1/missing": httpx.Response(404),
        "https://1.1.1.1/pdf": httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}),
    })
    with pytest.raises(httpx.HTTPStatusError):
        open_page("https://1.1.1.1/missing")
    with pytest.raises(ValueError, match="application/pdf"):
        open_page("https://1.1.1.1/pdf")
