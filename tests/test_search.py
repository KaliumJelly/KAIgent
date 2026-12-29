import asyncio
import json
import time

import httpx
import pytest

from agent.harness.tools import search


@pytest.fixture
def http(monkeypatch):
    """用一组固定的响应代替网络。"""
    monkeypatch.setenv("BOCHA_API_KEY", "secret-key")
    monkeypatch.setattr(search, "PAPER_INTERVAL_S", 0)

    def install(*responses):
        requests, queue = [], list(responses)

        def handle(request):
            requests.append(request)
            return queue.pop(0)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        monkeypatch.setattr(search, "_http", lambda: client)
        return requests

    return install


def pages(*values):
    return httpx.Response(200, json={"code": 200, "data": {"webPages": {"value": list(values)}}})


def test_web_results_are_not_cut(http):
    http(pages({"name": "标题", "url": "https://a.com", "summary": "长" * 9000}))
    [result] = json.loads(asyncio.run(search.web_search("问题")))
    assert result["title"] == "标题" and len(result["text"]) == 9000


def test_other_errors_are_raised_without_the_key(http):
    requests = http(httpx.Response(401))
    with pytest.raises(httpx.HTTPStatusError) as error:
        asyncio.run(search.web_search("问题"))
    assert len(requests) == 1 and "secret-key" not in str(error.value)


def test_business_error_inside_http_200_is_raised(http):
    http(httpx.Response(200, json={"code": 403, "msg": "余额不足"}))
    with pytest.raises(RuntimeError, match="余额不足"):
        asyncio.run(search.web_search("问题"))


def test_empty_results_say_so(http):
    http(pages())
    assert "没有找到" in asyncio.run(search.web_search("问题"))


def test_paper_searches_in_one_turn_are_spaced_out(monkeypatch):
    monkeypatch.setattr(search, "PAPER_INTERVAL_S", 0.1)

    async def slot():
        await search._wait_for_paper_slot()
        return time.monotonic()

    async def go():
        return await asyncio.gather(*(slot() for _ in range(4)))

    started = asyncio.run(go())
    # Windows 的时钟精度约 16 毫秒，留出余量
    assert all(later - earlier > 0.06 for earlier, later in zip(started, started[1:]))
