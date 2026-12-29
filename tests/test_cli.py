"""命令行：连续对话、插话、排队、停止、继续和确认。"""
import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from agent import cli
from agent.cli import Chat, talk
from tests.test_loop import FakeToolbox, says
from tests.test_permission import write, written
from tests.test_runs import Stage, look, script, users


@pytest.fixture
def stage(tmp_path, monkeypatch):
    stage = Stage(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "default_sessions", lambda: stage.sessions)
    return stage


class Terminal:
    def __init__(self, stage):
        self.lines, self.tail = [], ""
        self.runs = stage.runs()
        self.chat = Chat(self.runs, FakeToolbox(stage.lookup), self.lines.append, self.live)

    def live(self, text):
        self.tail = text

    async def type(self, text):
        await self.chat.enter(text)

    async def done(self):
        await asyncio.wait_for(self.chat.quiet(), 5)

    @property
    def text(self):
        return "\n".join(self.lines)


def questions(stage, session_id):
    return [turn.question for turn in stage.sessions.load(session_id)]


def test_a_conversation_goes_on(stage):
    async def play():
        terminal = Terminal(stage)
        stage.respond = script(says("第一行\n第二行", look("甲", "1")), says("答完"), says("还记得"))
        await terminal.type("第一问")
        await terminal.done()
        await terminal.type("第二问")
        await terminal.done()
        return terminal

    terminal = asyncio.run(play())
    assert terminal.lines[:4] == ["第一行", "第二行", '  · lookup {"key": "甲"}', "答完"] and "还记得" in terminal.lines
    assert questions(stage, terminal.chat.session_id) == ["第一问", "第二问"] and terminal.tail == ""


def test_typing_during_an_answer(stage):
    async def play():
        terminal = Terminal(stage)
        stage.hold("模型1")
        await terminal.type("第一问")
        await stage.at("模型1")
        await terminal.type("补充一句")
        await terminal.type("+ 下一个问题")
        await terminal.type("/compact")
        await terminal.type("/new")
        await terminal.type("/没有这个")
        await terminal.type("/home/user 也是插话")
        stage.gates["模型1"].set()
        await terminal.done()
        return terminal

    terminal = asyncio.run(play())
    assert [text.split("\n\n")[-1] for text in users(stage.asked[1])] == ["第一问", "补充一句", "/home/user 也是插话"]
    assert questions(stage, terminal.chat.session_id) == ["第一问", "下一个问题", "/compact"]
    assert "先按 Ctrl+C" in terminal.text and "没有 /没有这个" in terminal.text and "› 下一个问题" in terminal.lines


def test_ctrl_c_stops_first_and_leaves_when_idle(stage):
    async def play():
        terminal = Terminal(stage)
        stage.hold("模型1")
        typed = iter(["第一问", KeyboardInterrupt, "/resume", None, "/resume", KeyboardInterrupt])

        async def read():
            text = next(typed)
            if text is None:
                await terminal.done()
                text = next(typed)
            if text is KeyboardInterrupt:
                if terminal.chat.state == "running":
                    await stage.at("模型1")
                    stage.gates.clear()
                raise KeyboardInterrupt
            return text

        await asyncio.wait_for(talk(terminal.chat, read), 5)
        return terminal

    terminal = asyncio.run(play())
    assert "已停止" in terminal.text and "继续：第一问" in terminal.text and "已经答完" in terminal.text
    assert stage.sessions.load(terminal.chat.session_id)[0].run.answer == "好"


def test_resume_goes_back_to_the_latest_conversation(stage):
    async def play():
        first = Terminal(stage)
        await first.type("旧问题")
        await first.done()
        later = Terminal(stage)
        await later.type("/resume")
        assert later.chat.session_id == first.chat.session_id and "回到会话：旧问题" in later.text
        await later.type("/new")
        assert later.chat.session_id != first.chat.session_id

    asyncio.run(play())


def test_writes_are_confirmed_one_by_one(stage):
    async def play():
        terminal = Terminal(stage)
        stage.respond = script(says("", write("a.md", "甲\n乙", "1"), write("b.md", "丙", "2")), says("写好了"))
        await terminal.type("写文件")
        await terminal.done()
        assert "要新建文件 a.md" in terminal.text and "    乙" in terminal.lines and "b.md" not in terminal.text
        await terminal.type("随便说点什么")
        assert "先选 y、a 或 n" in terminal.text and written() == {}
        await terminal.type("y")
        assert "要新建文件 b.md" in terminal.text
        await terminal.type("N")
        await terminal.done()
        return terminal

    terminal = asyncio.run(play())
    assert written() == {"a.md": "甲\n乙"} and "写好了" in terminal.lines


def test_the_thinking_level_is_remembered(stage):
    async def play():
        terminal = Terminal(stage)
        await terminal.type("/think high")
        assert terminal.chat.thinking == "high" and stage.asked == []

    asyncio.run(play())


def test_piped_input_works_with_chinese(tmp_path):
    """真的启动一次：没有问题时不请求模型，中文不乱码，输入结束就退出。"""
    code = f"import runpy, sys; from pathlib import Path; from agent import settings; settings.DATA_DIR = settings.FILES_DIR = Path({str(tmp_path)!r}); settings.MCP_FILE = settings.SKILLS_DIR = Path({str(tmp_path / 'none')!r}); settings.KAISTUDY_DIR = settings.MCP_FILE; settings.KAISTUDY_URL = ''; sys.argv = ['agent']; runpy.run_module('agent', run_name='__main__')"
    done = subprocess.run(
        [sys.executable, "-c", code], input="/help\n/查 注意力\n".encode(), capture_output=True, cwd=Path(__file__).parents[1], timeout=60
    )
    text = done.stdout.decode("utf-8")
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert "/compact  压缩这个会话的上下文" in text and "没有 /查 这个命令" in text
