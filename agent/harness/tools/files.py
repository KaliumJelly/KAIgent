"""读写一个指定文件夹里的文本文件。不能碰文件夹外面的任何东西；写入是原子的，重复执行不会写两遍。"""
from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from agent import settings
from agent.harness.tools.page import read_part

MAX_BYTES = 10_000_000
MAX_LISTED = 200
HISTORY = ".history"  # 整份覆盖之前，旧内容在这里留一份。以点开头的都不给模型看，也不能写
_lock = threading.Lock()


async def file_read(path: str = "", start: int = 0) -> str:
    file = _resolve(path)
    if file.is_dir() or not path.strip():
        return _listing(file)
    if not file.is_file():
        raise ValueError(f"没有这个文件：{path}")
    return read_part(_load(file), start, "文件")


async def file_write(path: str, content: str, start: int | None = None) -> str:
    with _lock:
        file = _resolve(path)
        before, after = _change(path, file, content, start)
        name = _name(file)
        if before == after:
            return f"{name} 已经是这个内容，没有改动。共 {len(after)} 字符。"
        if before and start is None:
            old = file.read_bytes()
            _replace(_root() / HISTORY / f"{name}.{datetime.now():%Y%m%d-%H%M%S-%f}", old)
        _replace(file, _encode(after, crlf=before is not None and b"\r\n" in file.read_bytes()))
    return f"已写入 {name}，现在共 {len(after)} 字符。要接着往后写，用 start={len(after)}。"


def preview(arguments: dict[str, Any]) -> tuple[str, str | None, str]:
    """这次写入会改什么：文件名、现在的内容（没有这个文件时是 None）和写入后的内容。参数不对时抛出原因。"""
    path, content, start = arguments["path"], arguments["content"], arguments.get("start")
    file = _resolve(path)
    return _name(file), *_change(path, file, content, start)


def changes(arguments: dict[str, Any]) -> bool:
    _, before, after = preview(arguments)
    return before != after


def target(arguments: dict[str, Any]) -> tuple[str, ...]:
    """用来判断是不是同一个文件。Windows 的文件名不分大小写，所以统一成小写。"""
    path = _resolve(arguments.get("path") or "")
    return "file", *(part.casefold() for part in path.relative_to(_root()).parts)


def _root() -> Path:
    return Path(settings.FILES_DIR).resolve()


def _name(file: Path) -> str:
    return file.relative_to(_root()).as_posix()


def _resolve(path: str) -> Path:
    """换成真实的位置，凡是可能跑到文件夹外面的都拒绝。"""
    if not isinstance(path, str):
        raise ValueError("path 要填文件名")
    text = path.strip().replace("\\", "/")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if text.startswith("/") or ":" in text or ".." in parts:
        raise ValueError(f"只能用文件夹里的相对路径，例如 笔记/注意力.md：{path}")
    for part in parts:
        if part.startswith(".") or part != part.rstrip(". ") or PureWindowsPath(part).is_reserved() or not part.isprintable():
            raise ValueError(f"不能用这个文件名：{part}")
        if set(part) & set('<>"|?*'):
            raise ValueError(f"文件名里不能有 < > \" | ? *：{part}")
    file = _root().joinpath(*parts).resolve()  # 文件夹里如果有指向外面的链接，这一步会现出原形
    if not file.is_relative_to(_root()):
        raise ValueError(f"这个路径指向文件夹外面：{path}")
    return file


def _change(path: str, file: Path, content: str, start: int | None) -> tuple[str | None, str]:
    """写入前和写入后的内容。"""
    if not isinstance(content, str):
        raise ValueError("content 要填文字")
    if file.is_dir():
        raise ValueError(f"path 要填文件名，这是文件夹：{path or '(空)'}")
    before, content = _load(file) if file.exists() else None, content.replace("\r\n", "\n")
    if start is None:
        return before, content
    text = before or ""
    if start == len(text) or text[start:] == content:  # 后一种是上次已经写好了，又执行了一遍
        return before, text[:start] + content
    raise ValueError(f"start 只能是文件末尾，{path} 现在共 {len(text)} 字符。要改前面的内容，就不填 start，重写整份")


def _load(file: Path) -> str:
    if file.stat().st_size > MAX_BYTES:
        raise ValueError(f"文件太大，没有读取：{file.name}")
    try:
        text = file.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"只能读 UTF-8 编码的文本文件：{file.name}") from None
    return text.replace("\r\n", "\n")


def _encode(text: str, crlf: bool) -> bytes:
    return (text.replace("\n", "\r\n") if crlf else text).encode("utf-8")


def _replace(file: Path, data: bytes) -> None:
    """先写到旁边的临时文件，写完整了再一次换过去，中途断掉不会留下半份。"""
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.parent / f".{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, file)
    finally:
        temporary.unlink(missing_ok=True)


def _listing(folder: Path) -> str:
    if not folder.is_dir():
        return "文件夹是空的。"
    found = []
    for file in sorted(folder.rglob("*")):
        inside = file.relative_to(_root())
        if file.is_file() and not file.is_symlink() and not any(part.startswith(".") for part in inside.parts):
            found.append(f"{inside.as_posix()}（{file.stat().st_size} 字节）")
    more = f"\n……还有 {len(found) - MAX_LISTED} 个没有列出" if len(found) > MAX_LISTED else ""
    return "\n".join(found[:MAX_LISTED]) + more if found else "文件夹是空的。"
