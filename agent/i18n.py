"""界面文字的两种语言。代码里直接写中文，英文在 texts.py 里；给模型看的内容不经过这里。"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from agent import prefs
from agent.texts import ENGLISH


def t(text: str, /, **values: Any) -> str:
    """按现在的界面语言给出这段文字，{名称} 换成 values 里的值。没有译文的原样返回。"""
    found = text if prefs.load()["language"] == "zh" else ENGLISH.get(text, text)
    return found.format(**values) if values else found


def later(text: str) -> str:
    """标出要翻译、但显示时才用 t 翻译的文字，例如模块里的常量。"""
    return text


def listing(items: Iterable[str]) -> str:
    return t("、").join(items)


def seconds(value: float) -> str:
    """5s、1m 05s，两种语言一样。"""
    whole = int(value)
    return f"{whole}s" if whole < 60 else f"{whole // 60}m {whole % 60:02}s"
