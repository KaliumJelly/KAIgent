import asyncio
import base64
import json

import httpx
import pytest

from agent.harness.tools import github, page


@pytest.fixture
def api(monkeypatch):
    """routes：地址（不含域名）对应的响应；路径后面加 #raw 表示要原文的那种请求。"""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(github, "_public", set())

    def install(routes):
        asked = []

        def handle(request):
            asked.append(request)
            key = request.url.raw_path.decode() + ("#raw" if ".raw" in request.headers["accept"] else "")
            return routes.get(key) or httpx.Response(404, json={"message": "Not Found"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        monkeypatch.setattr(page, "_http", lambda: client)
        return asked

    return install


def about(private=False):
    return httpx.Response(200, json={
        "full_name": "a/b", "description": "简介", "stargazers_count": 7, "default_branch": "main", "pushed_at": "2026-12-01T00:00:00Z",
        "archived": False, "private": private,
    })  # fmt: skip


def entry(name, kind="file"):
    return {"name": name, "type": kind, "size": 3}


def content(text):
    return httpx.Response(200, json={"type": "file", "encoding": "base64", "content": base64.encodebytes(text.encode()).decode()})


def read(*args):
    return asyncio.run(github.github_read(*args))


def test_repository_overview(api):
    api({
        "/repos/a/b": about(),
        "/repos/a/b/contents/": httpx.Response(200, json=[entry("setup.py"), entry("src", "dir")]),
        "/repos/a/b/readme#raw": httpx.Response(200, text="# 说明"),
    })  # fmt: skip
    text = read("https://github.com/a/b")
    assert "7 星，默认分支 main" in text and "src/\nsetup.py（3 字节）" in text and "# 说明" in text


def test_missing_readme_is_not_an_error(api):
    api({"/repos/a/b": about(), "/repos/a/b/contents/": httpx.Response(200, json=[])})
    assert "没有 README" in read("a/b")


@pytest.mark.parametrize("args", [("a/b", "docs/说明 1.md", "dev"), ("https://github.com/a/b/blob/dev/docs/说明%201.md",)])
def test_reads_a_file(api, args):
    api({"/repos/a/b": about(), "/repos/a/b/contents/docs/%E8%AF%B4%E6%98%8E%201.md?ref=dev": content("正文")})
    assert read(*args).startswith("正文\n")


def test_json_files_are_not_mistaken_for_folders(api):
    api({"/repos/a/b": about(), "/repos/a/b/contents/list.json": content("[1, 2]")})
    assert read("a/b", "list.json").startswith("[1, 2]")


def test_folders_are_listed(api):
    api({"/repos/a/b": about(), "/repos/a/b/contents/src": httpx.Response(200, json=[entry("x.py")])})
    assert read("a/b", "src") == "a/b/src 目录：\nx.py（3 字节）"


def test_big_files_are_fetched_separately(api):
    api({
        "/repos/a/b": about(),
        "/repos/a/b/contents/big.txt": httpx.Response(200, json={"type": "file", "encoding": "none", "content": ""}),
        "/repos/a/b/contents/big.txt#raw": httpx.Response(200, text="很长的内容"),
    })  # fmt: skip
    assert read("a/b", "big.txt").startswith("很长的内容")


def test_private_repositories_are_refused(api, monkeypatch):
    asked = api({"/repos/a/b": about(private=True), "/repos/a/b/contents/x": content("秘密")})
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token")
    with pytest.raises(ValueError, match="私有"):
        read("a/b", "x")
    assert len(asked) == 1 and asked[0].headers["authorization"] == "Bearer secret-token"


def test_missing_paths_are_reported(api):
    api({"/repos/a/b": about()})
    with pytest.raises(FileNotFoundError, match="没有这个仓库"):
        read("a/b", "没有")


@pytest.mark.parametrize("args", [("pytorch",), ("https://example.com/a/b",), ("a/b", "../../user"), ("a/..", "x")])
def test_bad_addresses_are_refused(api, args):
    asked = api({})
    with pytest.raises(ValueError):
        read(*args)
    assert asked == []


def test_running_out_of_requests_says_when_it_recovers(api):
    api({"/repos/a/b": httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1798507689"})})
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
        read("a/b")


def test_search(api):
    repo = {
        "full_name": "a/b", "description": "向量库", "stargazers_count": 7, "language": "Rust", "topics": [], "license": None,
        "pushed_at": None, "archived": False, "html_url": "https://github.com/a/b", "private": False,
    }  # fmt: skip
    found = {"items": [repo, {**repo, "full_name": "me/secret", "private": True}]}
    api({"/search/repositories?q=vector+db&per_page=8": httpx.Response(200, json=found)})
    [result] = json.loads(asyncio.run(github.github_search("vector db")))
    assert result["repo"] == "a/b" and result["stars"] == 7
