"""管理知识库：添加、列出和删除自己上传的资料。

文件分段传给 KAIStudy，由它解析和入库，所以它在另一个容器里也能用。用到的都是 KAIStudy 不公开的管理工具，模型看不到，也调用不了。
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

from agent.harness.mcp import KAISTUDY
from agent.harness.toolbox import Toolbox
from agent.i18n import later, t

PART_BYTES = 512_000  # 换成 base64 以后不到 700 KB
POLL_S = 1
SECONDS_PER_PAGE = 3  # 解析 PDF 大约要这么久，只用来给用户一个预期
CONFIRM = "--yes"
STATES = {
    "queued": later("排队中"),
    "converting": later("解析中"),
    "embedding": later("向量化"),
    "saving": later("正在写入索引"),
    "done": later("已入库"),
    "failed": later("没有入库"),
}
USAGE = later("/kb 列出，/kb add 文件路径，/kb remove 名称")


class KnowledgeError(RuntimeError):
    """知识库用不了，或者拒绝了这个操作。内容可以直接给用户看。"""


class Unavailable(KnowledgeError):
    """知识库没有启用或者没连上。"""


async def overview(toolbox: Toolbox) -> dict[str, Any]:
    """uploads 是自己上传的，documents 和 chunks 是总数，jobs 是最近的处理进度。"""
    return await _call(toolbox, "admin_overview")


async def upload(toolbox: Toolbox, name: str, file: BinaryIO) -> dict[str, Any]:
    """传一份资料，返回处理进度。传完就开始在后台处理，用 overview 看结果。"""
    id, digest, offset = uuid.uuid4().hex, hashlib.sha256(), 0
    while (part := await asyncio.to_thread(file.read, PART_BYTES)) or not offset:
        digest.update(part)
        await _call(toolbox, "admin_upload", upload=id, offset=offset, data=base64.b64encode(part).decode())
        offset += len(part)
        if not part:
            break
    job = await _call(toolbox, "admin_add", upload=id, name=name, sha256=digest.hexdigest())
    if job["state"] == "failed":
        raise KnowledgeError(t("{name} 没有添加：{error}", name=job["name"], error=job["error"]))
    return job


async def remove(toolbox: Toolbox, name: str) -> dict[str, Any]:
    return await _call(toolbox, "admin_remove", repeatable=False, name=name)


async def job(toolbox: Toolbox, id: str) -> dict[str, Any] | None:
    return next((one for one in (await overview(toolbox))["jobs"] if one["id"] == id), None)


async def _call(toolbox: Toolbox, tool: str, repeatable: bool = True, **arguments: Any) -> Any:
    server = next((one for one in toolbox.servers if one.name == KAISTUDY), None)
    if server is None:
        raise Unavailable(t("知识库没有启用。检查 mcp.json 里的 kaistudy，以及 KAIStudy 的位置。"))
    try:
        text = await server.connection.call(tool, arguments, repeatable)
    except RuntimeError as exc:
        reason = re.sub(rf"^Error executing tool {tool}: ", "", str(exc))
        if "Unknown tool" in reason:
            raise Unavailable(t("KAIStudy 的版本太旧，不能添加和删除资料，请先更新它。")) from exc
        raise KnowledgeError(reason) from exc
    except Exception as exc:
        raise Unavailable(t("知识库没有连上：{error}", error=f"{type(exc).__name__}: {t(str(exc))}")) from exc
    return json.loads(text)


# ---- /kb 命令


async def command(rest: str, toolbox: Toolbox, local: bool = True) -> tuple[str, str | None]:
    """处理 /kb 后面的内容，返回要告诉用户的话，以及开始处理的资料编号。local：用户就在这台电脑上，可以直接填文件路径。"""
    action, _, value = rest.strip().partition(" ")
    value = value.strip()
    try:
        if action in ("", "list"):
            return describe(await overview(toolbox)), None
        if action == "add" and value:
            if not local:
                return t("这里不能填文件路径，请用上传接口 POST /knowledge。"), None
            return await _add(toolbox, _path(value))
        if action == "remove" and value:
            return await _remove(toolbox, value), None
    except KnowledgeError as exc:
        return str(exc), None
    return t("用法：{usage}", usage=t(USAGE)), None


async def _add(toolbox: Toolbox, path: Path) -> tuple[str, str | None]:
    try:
        with path.open("rb") as file:
            started = await upload(toolbox, path.name, file)
    except FileNotFoundError:
        return t("没有找到文件 {path}。KAIgent 在 Docker 里运行时看不到你电脑上的路径，要用上传接口。", path=path), None
    except OSError as exc:
        return t("打不开 {path}：{error}", path=path, error=exc.strerror or exc), None
    return t("开始处理 {name}，可以接着聊。输入 /kb 看进度。", name=started["name"]), started["id"]


async def _remove(toolbox: Toolbox, value: str) -> str:
    sure = value.endswith(CONFIRM)
    name = _unquote(value.removesuffix(CONFIRM).strip())
    if sure:
        gone = await remove(toolbox, name)
        return t("已从知识库删除 {name}，共 {chunks} 个片段。你电脑上原来的文件不受影响。", name=gone["removed"], chunks=gone["chunks"])
    found = next((one for one in (await overview(toolbox))["uploads"] if one["name"] == name), None)
    if found is None:
        return t("没有找到自己上传的资料：{name}。只能删除 /kb 里列出的，原来的资料不能在这里删除。", name=name)
    command = f"/kb remove {name} {CONFIRM}"
    return t("要从知识库删除 {name}（{chunks} 个片段）吗？确认就输入：{command}", name=name, chunks=found["chunks"], command=command)


def _unquote(text: str) -> str:
    """从资源管理器复制的路径带引号，拖进 PowerShell 的前面还有 &。"""
    text = text.removeprefix("& ").strip()
    return text[1:-1] if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'" else text


def _path(text: str) -> Path:
    return Path(_unquote(text)).expanduser()


def describe(found: dict[str, Any]) -> str:
    lines = [t("知识库共 {documents} 份资料，{chunks} 个片段。", documents=found["documents"], chunks=found["chunks"])]
    if found["uploads"]:
        lines.append(t("自己上传的："))
        lines += ["  " + t("{name}（{chunks} 个片段）", name=one["name"], chunks=one["chunks"]) for one in found["uploads"]]
    else:
        lines.append(t("还没有自己上传的资料。{usage}", usage=t(USAGE)))
    if jobs := [one for one in found["jobs"] if one["state"] != "done"]:
        lines.append(t("处理情况："))
        lines += [f"  {progress(one)}" for one in jobs]
    return "\n".join(lines)


def progress(job: dict[str, Any]) -> str:
    """一份资料处理到哪里。"""
    text = job["name"] + t("：") + t(STATES[job["state"]])
    if job["state"] == "converting" and job["pages"]:
        minutes = max(round(job["pages"] * SECONDS_PER_PAGE / 60), 1)
        return text + t("，{pages} 页，大约要 {minutes} 分钟", pages=job["pages"], minutes=minutes)
    if job["state"] == "embedding":
        return f"{text} {job['done']}/{job['total']}"
    if job["state"] == "done":
        return text + t("，{chunks} 个片段，现在就能搜到", chunks=job["total"])
    return text + t("，{error}", error=job["error"]) if job["error"] else text


async def follow(toolbox: Toolbox, id: str, show: Callable[[str], None]) -> None:
    """每到新的一步就告诉用户，直到处理完。"""
    seen = None
    while True:
        try:
            now = await job(toolbox, id)
        except KnowledgeError as exc:
            show(t("看不到进度了：{error}", error=exc))
            return
        if now is None:
            show(t("看不到进度了，知识库可能重启过。输入 /kb 看结果。"))
            return
        if (now["state"], now["pages"]) != seen:
            seen = now["state"], now["pages"]
            if now["state"] != "queued" and not (now["state"] == "converting" and not now["pages"]):
                show(progress(now))
        if now["state"] in ("done", "failed"):
            return
        await asyncio.sleep(POLL_S)
