"""GitHub：搜索公开仓库，读仓库的说明、目录和文件。"""
from __future__ import annotations

import base64
import json
import os
import re
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote, unquote

import httpx

from agent.harness.tools.page import download, read_part

API = "https://api.github.com"
MAX_BYTES = 5_000_000
MAX_RESULTS = 8
MAX_LISTED = 300
MAX_NEARBY = 100  # 路径不对时，最多列出上级目录里的多少个
REPO = re.compile(r"(?:https?://(?:www\.)?github\.com/)?([\w.-]+)/([\w.-]+?)(?:\.git)?(?:/(?:blob|tree)/([^/]+)(?:/(.*))?)?/?")
_public: set[str] = set()  # 确认过是公开的仓库


async def github_search(query: str) -> str:
    found = json.loads(await _get("/search/repositories", params={"q": query, "per_page": MAX_RESULTS}))["items"]
    if not found:
        return "没有找到仓库，可以减少关键词，或换成英文。"
    kept = [
        {
            "repo": repo["full_name"],
            "description": repo["description"],
            "stars": repo["stargazers_count"],
            "language": repo["language"],
            "topics": repo.get("topics"),
            "license": (repo.get("license") or {}).get("spdx_id"),
            "pushed": (repo.get("pushed_at") or "")[:10],
            "archived": repo["archived"],
            "url": repo["html_url"],
        }
        for repo in found
        if not repo.get("private")
    ]
    return json.dumps(kept, ensure_ascii=False, indent=1)


async def github_read(repo: str, path: str = "", ref: str = "", start: int = 0) -> str:
    found = REPO.fullmatch(repo.strip())
    if not found:
        raise ValueError(f"repo 要填“用户名/仓库名”，例如 pytorch/pytorch：{repo}")
    name = f"{found[1]}/{found[2]}"
    # 直接给了某个文件的网址时，从里面取分支和路径
    ref, path = ref or unquote(found[3] or ""), (path or unquote(found[4] or "")).strip("/")
    if ".." in path.split("/") or {found[1], found[2]} & {".", ".."}:
        raise ValueError(f"路径不对：{path}")
    about = await _about(name) if not path or name not in _public else ""
    params = {"ref": ref} if ref else {}
    if not path:
        listing = _listing(json.loads(await _get(f"/repos/{name}/contents/", params=params)))
        try:
            readme = (await _get(f"/repos/{name}/readme", "raw", params)).decode("utf-8", errors="replace")
        except FileNotFoundError:
            readme = "（没有 README）"
        return read_part(f"{about}\n\n根目录：\n{listing}\n\nREADME：\n{readme}", start, "内容")
    address = f"/repos/{name}/contents/{quote(path)}"
    try:
        entry = json.loads(await _get(address, params=params))
    except FileNotFoundError as exc:
        raise await _nearest(name, path, params) or exc from None
    if isinstance(entry, list):
        return f"{name}/{path} 目录：\n{_listing(entry)}"
    if entry["type"] == "submodule":
        raise ValueError(f"这是另一个仓库的链接，不是文件：{entry.get('submodule_git_url')}")
    # 超过 1 MB 的文件不会附在 JSON 里，要单独取
    body = base64.b64decode(entry["content"]) if entry.get("encoding") == "base64" else await _get(address, "raw", params)
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"这不是文本文件：{path}") from None
    return read_part(text, start, "文件") if text else "文件是空的。"


async def _nearest(name: str, path: str, params: dict[str, Any]) -> FileNotFoundError | None:
    """路径常常是模型猜的，找不到时告诉它最近的上级目录里有什么。最多多请求三次：上两级和根目录。"""
    parents = [parent.as_posix().removeprefix(".") for parent in PurePosixPath(path).parents]
    for parent in dict.fromkeys([*parents[:2], ""]):
        try:
            entries = json.loads(await _get(f"/repos/{name}/contents/{quote(parent)}", params=params))
        except FileNotFoundError:
            continue
        except (RuntimeError, httpx.HTTPError):  # 列目录只是帮忙，出错时照原来的报
            return None
        if isinstance(entries, list):
            return missing(path, parent, _listing(entries, MAX_NEARBY))
    return None


def missing(path: str, parent: str, listing: str) -> FileNotFoundError:
    return FileNotFoundError(f"GitHub 上这个仓库里没有 {path}。{f'{parent}/ 目录' if parent else '根目录'}里有：\n{listing}")


async def _about(name: str) -> str:
    """仓库简介。配置的 token 可能看得到私有仓库，这里确认是公开的才往下读。"""
    repo = json.loads(await _get(f"/repos/{name}"))
    if repo["private"]:
        raise ValueError(f"{name} 是私有仓库，只能读公开仓库")
    _public.add(name)
    return (
        f"{repo['full_name']}：{repo['description'] or '没有简介'}\n"
        f"{repo['stargazers_count']} 星，默认分支 {repo['default_branch']}，最近提交 {(repo['pushed_at'] or '')[:10]}"
        + ("，已归档" if repo["archived"] else "")
    )


def _listing(entries: list[dict[str, Any]], most: int = MAX_LISTED) -> str:
    entries = sorted(entries, key=lambda entry: (entry["type"] != "dir", entry["name"].lower()))
    lines = [entry["name"] + "/" if entry["type"] == "dir" else f"{entry['name']}（{entry['size']} 字节）" for entry in entries]
    more = [f"……还有 {len(lines) - most} 个没有列出"] if len(lines) > most else []
    return "\n".join([*lines[:most], *more])


async def _get(path: str, kind: str = "", params: dict[str, Any] | None = None) -> bytes:
    """kind 填 raw 时，返回文件原文而不是 JSON。"""
    headers = {"Accept": f"application/vnd.github.{kind}+json" if kind else "application/vnd.github+json"}
    if token := os.getenv("GITHUB_TOKEN", "").strip():
        headers["Authorization"] = f"Bearer {token}"
    try:
        return (await download(API + path, MAX_BYTES, headers=headers, params=params))[1]
    except httpx.HTTPStatusError as exc:
        status, limits = exc.response.status_code, exc.response.headers
        if status == 404:
            raise FileNotFoundError("GitHub 上没有这个仓库、分支或路径") from None
        if status in (403, 429) and limits.get("x-ratelimit-remaining") == "0":
            until = datetime.fromtimestamp(int(limits["x-ratelimit-reset"])).strftime("%H:%M")
            hint = "" if token else "。设置环境变量 GITHUB_TOKEN 可以提高次数"
            raise RuntimeError(f"GitHub 的请求次数用完了，{until} 恢复{hint}") from None
        raise
