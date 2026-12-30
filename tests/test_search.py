import asyncio
import json
import time
from collections import OrderedDict

import httpx
import pytest

from agent.harness.tools import search


@pytest.fixture
def http(monkeypatch):
    """用一组固定的响应代替网络。"""
    monkeypatch.setenv("BOCHA_API_KEY", "secret-key")
    monkeypatch.setattr(search, "PAPER_INTERVAL_S", 0)
    monkeypatch.setattr(search, "_papers", OrderedDict())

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
    requests = http(httpx.Response(400))
    with pytest.raises(httpx.HTTPStatusError) as error:
        asyncio.run(search.web_search("问题"))
    assert len(requests) == 1 and "secret-key" not in str(error.value)


@pytest.mark.parametrize("response, reason", [
    (httpx.Response(403, json={"code": "403", "message": "You do not have enough money"}), "403：余额不足，或密钥没有权限（You do not have enough money）"),
    (httpx.Response(401, json={"msg": "Invalid key secret-key"}), "401：密钥不对（Invalid key ***）"),
    (httpx.Response(402, text="<html>"), "402：余额不足"),
    (httpx.Response(403, json=["x"]), "403：余额不足，或密钥没有权限"),
])  # fmt: skip
def test_no_money_or_a_bad_key_is_explained(http, response, reason):
    http(response)
    with pytest.raises(RuntimeError) as error:
        asyncio.run(search.web_search("问题"))
    assert str(error.value) == f"博查返回错误 {reason}"


def papers(title):
    return httpx.Response(200, json={"data": [{"title": title}]})


def test_the_same_paper_search_is_sent_once(http):
    requests = http(papers("甲"), papers("乙"), papers("丙"))

    async def go():
        return await asyncio.gather(*(search.paper_search(query) for query in ("LoRA  tuning", "lora tuning", "DoRA")))

    asyncio.run(go())
    assert "甲" in asyncio.run(search.paper_search(" LoRA tuning")) and len(requests) <= 3
    sent = len(requests)
    asyncio.run(search.paper_search("dora"))
    assert len(requests) == sent
    at, found = search._papers["dora"]
    search._papers["dora"] = at - search.PAPERS_KEPT_S - 1, found
    http(papers("新的"))
    assert "新的" in asyncio.run(search.paper_search("DoRA"))  # 过期了重新查


def test_only_some_paper_searches_are_remembered(http, monkeypatch):
    monkeypatch.setattr(search, "PAPERS_KEPT", 2)
    http(*(papers(str(at)) for at in range(3)))
    for at in range(3):
        asyncio.run(search.paper_search(f"问题{at}"))
    assert [*search._papers] == ["问题1", "问题2"]


def test_failed_paper_searches_are_not_remembered(http):
    http(httpx.Response(429), papers("好了"))
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(search.paper_search("问题"))
    assert "好了" in asyncio.run(search.paper_search("问题"))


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
