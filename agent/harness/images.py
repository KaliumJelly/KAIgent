"""用户上传的图片。文件在 data/images/ 下，数据库只记编号、原名和格式。

问题里用一段标记说明带了哪张图，例如“[图片 销售.png #1a2b3c4d5e6f]”，所以会话、排队、续跑和搜索都照常当文字处理。
消息的 images 只记编号，请求模型前才由 loaded 换成图片内容。
"""
from __future__ import annotations

import base64
import io
import re
import sqlite3
import uuid
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from agent import settings
from agent.i18n import later, listing, t
from agent.llm import models
from agent.llm.types import Message

MAX_BYTES = 20_000_000
MAX_PIXELS = 50_000_000
MAX_SIDE = 2000  # 模型自己也会缩小，再大只会让每次请求都多传很多
MAX_PNG_BYTES = 2_000_000  # 超过时改存 JPEG，多半是照片
MAX_IMAGES = 10  # 一个问题，或者一次取回，最多几张
UNUSED_DAYS = 1  # 上传后这么久没有用到就清掉
SUFFIXES = {"image/jpeg": ".jpg", "image/png": ".png"}
DEFAULT_QUESTION = later("说明这张图片的内容。")
USAGE = later("用法：/image 图片路径 问题。路径里有空格时加引号，可以连着写几张图的路径。")
MARK = re.compile(r"\[图片 [^\[\]\n]* #([0-9a-f]{12})\]")


class ImageError(ValueError):
    """图片用不了，原因可以直接告诉用户。"""


def prepare(data: bytes) -> tuple[bytes, str]:
    """检查并重新编码，返回内容和格式。只看内容不看文件名；大图缩小，按拍摄方向转正，去掉拍摄地点等附加信息。"""
    if len(data) > MAX_BYTES:
        raise ImageError(t("图片太大，最多 {size} MB", size=MAX_BYTES // 1_000_000))
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as opened:
            if opened.width * opened.height > MAX_PIXELS:
                now = f"{opened.width}×{opened.height}"
                raise ImageError(t("图片的像素太多：{now}，最多 {size}M 像素", now=now, size=MAX_PIXELS // 1_000_000))
            photo = opened.format not in ("PNG", "WEBP")
            image = ImageOps.exif_transpose(opened)
            image = image.convert("RGBA" if image.has_transparency_data else "RGB")
    except ImageError:
        raise
    except UnidentifiedImageError:
        raise ImageError(t("不是能识别的图片，只支持 JPG、PNG 和 WebP")) from None
    except Image.DecompressionBombError:
        raise ImageError(t("图片的像素太多，最多 {size}M 像素", size=MAX_PIXELS // 1_000_000)) from None
    except Exception as exc:  # 坏文件在解码时会抛出各种异常
        raise ImageError(t("图片已经损坏，打不开")) from exc
    image.info.clear()
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    if not photo:
        out = io.BytesIO()
        image.save(out, "PNG")
        if out.tell() <= MAX_PNG_BYTES:
            return out.getvalue(), "image/png"
    if image.mode == "RGBA":  # JPEG 没有透明，垫上白底
        white = Image.new("RGB", image.size, "white")
        white.paste(image, mask=image.getchannel("A"))
        image = white
    out = io.BytesIO()
    image.save(out, "JPEG", quality=90)
    return out.getvalue(), "image/jpeg"


class Images:
    def __init__(self, database: Path | str, folder: Path):
        if database != ":memory:":
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        self._folder = folder
        self._db = sqlite3.connect(database, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS images (id TEXT PRIMARY KEY, name TEXT NOT NULL, mime TEXT NOT NULL, created_at TEXT NOT NULL)"
        )

    def add(self, name: str, data: bytes, mime: str) -> str:
        """存下 prepare 处理过的图片，返回编号。"""
        id = uuid.uuid4().hex[:12]
        self._folder.mkdir(parents=True, exist_ok=True)
        (self._folder / f"{id}{SUFFIXES[mime]}").write_bytes(data)
        name = " ".join(re.sub(r"[\[\]\x00-\x1f]", " ", re.split(r"[/\\]", name)[-1]).split())[-80:] or "未命名"
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._db:
            self._db.execute("INSERT INTO images VALUES (?, ?, ?, ?)", (id, name, mime, now))
        return id

    def name(self, id: str) -> str | None:
        row = self._db.execute("SELECT name FROM images WHERE id = ?", (id,)).fetchone()
        return row[0] if row else None

    def file(self, id: str) -> tuple[Path, str] | None:
        """文件和格式。只认数据库里有的编号，所以读不到别的文件。"""
        row = self._db.execute("SELECT mime FROM images WHERE id = ?", (id,)).fetchone()
        path = self._folder / f"{id}{SUFFIXES[row[0]]}" if row else None
        return (path, row[0]) if path and path.is_file() else None

    def ids(self, before: str = "9999") -> list[str]:
        return [id for (id,) in self._db.execute("SELECT id FROM images WHERE created_at < ?", (before,))]

    def remove(self, id: str) -> None:
        if found := self.file(id):
            found[0].unlink()
        with self._db:
            self._db.execute("DELETE FROM images WHERE id = ?", (id,))

    def clean(self, used: Callable[[str], bool]) -> None:
        """清掉上传以后一直没有用到的。"""
        limit = (datetime.now(timezone.utc) - timedelta(days=UNUSED_DAYS)).isoformat(timespec="seconds")
        for id in self.ids(limit):
            if not used(id):
                self.remove(id)


@cache
def default_images() -> Images:
    return Images(settings.DATA_DIR / "kaigent.db", settings.DATA_DIR / "images")


def mark(id: str) -> str | None:
    """问题里代表这张图的标记；没有这张图时返回 None。"""
    name = default_images().name(id)
    return f"[图片 {name} #{id}]" if name else None


def marked(text: str) -> list[str]:
    """文字里提到的、还在的图片。"""
    found = dict.fromkeys(MARK.findall(text)) if "[图片 " in text else {}
    return [id for id in found if default_images().file(id)][:MAX_IMAGES]


def unmarked(text: str) -> str:
    return MARK.sub("", text).strip()


def check_model() -> None:
    model = models.current()
    if not model.vision:
        raise ImageError(t("现在的模型 {name} 不能看图，用 /model 换一个；它其实能看图时，在 models.toml 里加上 vision = true", name=model.name))


def ask(question: str, ids: Iterable[str]) -> str:
    """把图片加到问题里。"""
    ids = [*dict.fromkeys(ids)]
    if not ids:
        return question
    check_model()
    if len(ids) > MAX_IMAGES:
        raise ImageError(t("一个问题最多带 {count} 张图片", count=MAX_IMAGES))
    if missing := [id for id in ids if not default_images().file(id)]:
        raise ImageError(t("没有这张图片：{names}", names=listing(missing)))
    return "\n".join([f"{question}\n", *(mark(id) for id in ids)])


def parse(rest: str) -> tuple[list[Path], str]:
    """/image 后面的内容分成图片和问题。第一项一定是图片，后面的是存在的图片文件时也算。"""
    paths: list[Path] = []
    rest = rest.strip().removeprefix("& ")  # 拖进 PowerShell 的路径前面有 &
    while rest := rest.strip():
        found = re.match(r'"([^"]+)"|\'([^\']+)\'|(\S+)', rest)
        path = Path(found[1] or found[2] or found[3]).expanduser()
        if paths and not (path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and path.is_file()):
            break
        paths.append(path)
        rest = rest[found.end() :]
    if not paths:
        raise ImageError(t(USAGE))
    return paths, rest or t(DEFAULT_QUESTION)


def read(path: Path) -> bytes:
    """读本机的一个图片文件，只给命令行用。"""
    if not path.is_file():
        raise ImageError(t("没有这个文件：{path}。路径里有空格时要加引号", path=path))
    if path.stat().st_size > MAX_BYTES:
        raise ImageError(t("图片太大，最多 {size} MB", size=MAX_BYTES // 1_000_000))
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ImageError(t("读不了这个文件：{path}（{error}）", path=path, error=exc.strerror)) from None


def attached(message: Message, ids: list[str]) -> Message:
    return {**message, "images": ids} if ids else message


def loaded(messages: list[Message], known: dict[str, dict[str, Any]]) -> list[Message]:
    """发给模型的消息，图片编号换成内容。看不到的图片在文字里说明，不悄悄忽略。known 记着已经读过的。"""
    vision, out = models.current().vision, []
    for message in messages:
        if ids := message.get("images"):
            message = {key: value for key, value in message.items() if key != "images"}
            for id in ids if vision else ():
                if id not in known and (found := default_images().file(id)):
                    known[id] = {"mime": found[1], "data": base64.b64encode(found[0].read_bytes()).decode()}
            seen = [known[id] for id in ids if id in known] if vision else []
            if not vision:
                message["content"] += "\n\n（现在的模型不能看图，上面的图片没有发给你。需要看图才能回答时，告诉用户换一个能看图的模型。）"
            elif len(seen) < len(ids):
                message["content"] += "\n\n（上面有图片已经删除，看不到了。）"
            if seen:
                message["images"] = seen
        out.append(message)
    return out
