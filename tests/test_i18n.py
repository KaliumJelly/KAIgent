"""界面文字的两种语言：没有漏译，占位符一致，设置能保存。"""
import ast
import json
import re
import string
from pathlib import Path

import pytest

from agent import prefs, settings
from agent.i18n import seconds, t
from agent.texts import ENGLISH

ROOT = Path(__file__).parents[1]
CHINESE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
SOURCES = [*(ROOT / "agent").rglob("*.py"), ROOT / "api" / "server.py"]
# 这些文件里的中文都是给用户看的，不能有直接写出来、没有翻译的
SCREENS = ["agent/cli.py", "agent/terminal.py", "agent/dialogs.py", "agent/harness/commands.py", "agent/harness/connect.py", "agent/harness/knowledge.py", "agent/__main__.py", "api/server.py"]
# commands.py 里展开 /mcp 和 /skills 的几句，以及 cli.py 里用来认出工具结果的开头，都是给模型看的
FOR_MODEL = ("（用户指定", "按这个 skill 的说明开始。", "工具调用失败：", "、")


def calls(tree, *names):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ""
            if name in names:
                yield node


def marked():
    """代码里要翻译的全部文字，以及会显示在屏幕上的警告。"""
    for path in SOURCES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in calls(tree, "t", "later", "warning"):
            if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                yield node.args[0].value


def fields(text):
    return sorted(name for _, name, _, _ in string.Formatter().parse(text) if name is not None) + re.findall(r"%[sd]", text)


def test_everything_is_translated():
    missing = sorted({text for text in marked() if CHINESE.search(text) and text not in ENGLISH})
    assert missing == []
    assert sorted(set(ENGLISH) - set(marked())) == []  # 也没有用不到的


@pytest.mark.parametrize("chinese, english", ENGLISH.items())
def test_translations_match(chinese, english):
    assert fields(chinese) == fields(english) or sorted(fields(chinese)) == sorted(fields(english))
    assert not CHINESE.search(english) and english.strip()


@pytest.mark.parametrize("path", SCREENS)
def test_no_text_is_left_out(path):
    tree, fine = ast.parse((ROOT / path).read_text(encoding="utf-8")), set()
    for node in calls(tree, "t", "later", "warning", "error", "exception"):
        fine.add(id(node.args[0]))
    for node in ast.walk(tree):  # 说明文字
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and isinstance(node.body[0], ast.Expr):
            fine.add(id(node.body[0].value))
    left = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in fine and re.search(r"[\u4e00-\u9fff]", node.value)
    ]
    assert [text for text in left if not text.startswith(FOR_MODEL) and "说明到此结束" not in text and "的工具：" not in text and "下面是它的说明" not in text and "中文" != text] == []


def test_english_is_the_default_and_the_choice_is_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(prefs, "_known", None)
    assert t("设置") == "Settings" and not prefs.file().exists()
    prefs.save("language", "zh")
    assert t("设置") == "设置" and t("没有 {name}。", name="{x}") == "没有 {x}。"
    monkeypatch.setattr(prefs, "_known", None)  # 重新启动
    assert t("设置") == "设置" and json.loads(prefs.file().read_text("utf-8"))["language"] == "zh"


@pytest.mark.parametrize("text", ["{坏了", "[]", '{"language": "fr"}', '{"language": 1}'])
def test_a_broken_file_is_kept_aside(monkeypatch, text):
    monkeypatch.setattr(prefs, "_known", None)
    monkeypatch.setattr(prefs, "broken", False)
    prefs.file().write_text(text, encoding="utf-8")
    assert t("设置") == "Settings" and prefs.broken
    prefs.save("language", "zh")
    assert not prefs.broken and prefs.file().with_suffix(".json.bad").read_text("utf-8") == text


def test_seconds():
    assert [seconds(value) for value in (0.2, 59.9, 65)] == ["0s", "59s", "1m 05s"]


def test_the_real_settings_are_not_used_here():
    assert not prefs.file().is_relative_to(settings.PROJECT_ROOT)
