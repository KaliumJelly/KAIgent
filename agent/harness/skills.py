"""Skill：skills/名称/SKILL.md，按 Agent Skills 规范（agentskills.io）。

平时系统提示词里只有名称和简介，模型需要时用 skill_read 读全文和同目录下的文件。不执行 skill 自带的脚本。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from agent.harness.tools.page import read_part
from agent.i18n import t

logger = logging.getLogger(__name__)

SKILL_READ = "skill_read"
MAIN = "SKILL.md"
NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
FRONT = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)(.*)", re.S)
MAX_BYTES = 2_000_000
MAX_LISTED = 50
SCRIPTS = {".py", ".sh", ".bash", ".js", ".ts", ".mjs", ".ps1", ".bat", ".cmd", ".rb", ".pl"}

SCHEMA = {
    "type": "function",
    "function": {
        "name": SKILL_READ,
        "description": "读一个 skill 的说明，或者它附带的文本文件。任务符合某个 skill 的简介时，先读它的说明，再照着做。",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "skill 的名称"},
                "path": {"type": "string", "description": "说明里提到的附带文件，相对路径；不填就读说明"},
                "start": {"type": "integer", "description": "从第几个字符开始读，默认 0"},
            },
            "required": ["name"],
        },
    },
}
PROMPT = """
可以用的 skill，是用户准备好的做事方法。任务符合简介时，先用 skill_read 读它的说明，再照着做；不符合就不用管：
{skills}
"""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    folder: Path

    def text(self) -> str:
        """说明全文，加上附带哪些文件。"""
        body = FRONT.match(_load(self.folder / MAIN))[2].strip()
        files = [
            path.relative_to(self.folder).as_posix()
            for path in sorted(self.folder.rglob("*"))
            if path.is_file() and path != self.folder / MAIN and path.resolve().is_relative_to(self.folder)
        ]
        more = "" if len(files) <= MAX_LISTED else f"\n……还有 {len(files) - MAX_LISTED} 个"
        listed = f"\n\n[附带的文件，用 skill_read 读：\n{chr(10).join(files[:MAX_LISTED])}{more}]" if files else ""
        return body + listed

    def file(self, path: str) -> str:
        """附带的文件。不能读到 skill 的文件夹外面，指向外面的链接也不行。"""
        parts = path.replace("\\", "/")
        if parts.startswith("/") or ":" in parts:
            raise ValueError(f"只能用 skill 文件夹里的相对路径：{path}")
        target = (self.folder / parts).resolve()
        if not target.is_relative_to(self.folder):
            raise ValueError(f"这个路径在 skill 文件夹外面：{path}")
        if not target.is_file():
            raise ValueError(f"这个 skill 里没有文件 {path}")
        text = _load(target)
        if target.suffix.lower() in SCRIPTS or text.startswith("#!"):
            return f"[这是脚本，KAIgent 不能运行它，只能当资料看。]\n\n{text}"
        return text


def load_skills(root: Path) -> tuple[Skill, ...]:
    """读取全部 skill。格式不对的跳过，并说明原因。"""
    found = []
    for path in sorted(root.glob(f"*/{MAIN}")):
        try:
            found.append(_skill(path))
        except (ValueError, OSError, yaml.YAMLError) as exc:
            logger.warning("跳过 skill %s：%s", path.parent.name, exc)
    unique = {skill.name: skill for skill in reversed(found)}
    if len(unique) < len(found):
        logger.warning("有重名的 skill，只用了排在前面的")
    return tuple(unique[name] for name in sorted(unique))


def _skill(path: Path) -> Skill:
    try:
        front = FRONT.match(_load(path))
    except ValueError as exc:
        raise ValueError(t("文件太大，或者不是 UTF-8 编码")) from exc
    values = yaml.safe_load(front[1]) if front else None
    if not isinstance(values, dict):
        raise ValueError(t("开头要有用 --- 包起来的 name 和 description"))
    name, description = values.get("name"), values.get("description")
    if not isinstance(name, str) or not NAME.fullmatch(name) or len(name) > 64:
        raise ValueError(t("name 只能用小写字母、数字和单个 -，最多 64 个字符：{name}", name=name))
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise ValueError(t("description 要写清楚它做什么、什么时候用，最多 1024 个字符"))
    return Skill(name, " ".join(description.split()), path.parent.resolve())


def _load(path: Path) -> str:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"文件太大，没有读取：{path.name}")
    try:
        return path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError:
        raise ValueError(f"只能读 UTF-8 编码的文本文件：{path.name}") from None


class SkillTools:
    """一次运行里用的 skill：系统提示词里的目录，和 skill_read 工具。"""

    schemas = [SCHEMA]

    def __init__(self, skills: tuple[Skill, ...]):
        self._skills = {skill.name: skill for skill in skills}
        self.prompt = PROMPT.format(skills="\n".join(f"- {skill.name}：{skill.description}" for skill in skills))

    async def refresh(self) -> None:
        pass

    def accepts(self, name: str, arguments: dict[str, Any]) -> bool:
        return name == SKILL_READ

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        skill = self._skills.get(arguments["name"])
        if skill is None:
            raise ValueError(f"没有这个 skill：{arguments['name']}")
        path = arguments.get("path") or MAIN
        text = skill.text() if path == MAIN else skill.file(path)
        return read_part(text, arguments.get("start", 0), "文件")
