"""命令行：连续对话、插话、排队、停止、继续和确认。"""
import asyncio
import re
import subprocess
import sys
from pathlib import Path

import pytest

from agent import cli
from agent.cli import Chat, talk
from agent.harness import commands
from agent.harness.chat import SessionDeleted
from agent.harness.skills import load_skills
from agent.terminal import Terminal as Window, by_words, last_rows, safe, shortened
from tests.test_loop import FakeToolbox, call, says
from tests.test_permission import write, written
from tests.test_runs import Stage, look, script, users


@pytest.fixture
def stage(tmp_path, monkeypatch):
    stage = Stage(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "default_sessions", lambda: stage.sessions)
    return stage


class Terminal:
    def __init__(self, stage, blocks=False, dialog=None):
        """blocks：像真实终端那样按块显示 Markdown，这里在每块外面加上尖括号。"""
        self.lines, self.tail = [], ""
        self.runs = stage.runs()
        block = (lambda text: self.lines.append(f"<{text}>")) if blocks else None
        self.doing, self.notes, self.dialog = [], [], dialog
        more = (self.doing.append, self.notes.append, dialog)
        self.chat = Chat(self.runs, FakeToolbox(stage.lookup), self.lines.append, self.live, block, *more)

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
    assert "已停止" in terminal.text and "继续：第一问" in terminal.text and "最近的会话" in terminal.text
    assert stage.sessions.load(terminal.chat.session_id)[0].run.answer == "好"


def test_resume_lists_the_recent_conversations_and_opens_one(stage):
    async def play():
        first = Terminal(stage)
        await first.type("旧问题")
        await first.done()
        second = Terminal(stage)
        stage.hold("模型2")
        await second.type("没答完的")
        await stage.at("模型2")
        await second.chat.interrupt()
        stage.gates.clear()

        later = Terminal(stage)
        await later.type("/resume 1")  # 还没看过列表，不能凭序号选
        assert later.chat.session_id not in (first.chat.session_id, second.chat.session_id)
        shown = [re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d", "时间", line) for line in later.lines[1:4]]
        assert shown == ["   1  时间  没答完的（没答完）", "   2  时间  旧问题", "   3  时间  建表（没答完）"]
        await first.type("旧会话有了新问题")  # 列表的顺序变了，序号仍然按显示的算
        await first.done()
        await later.type("/resume 1")
        assert later.chat.session_id == second.chat.session_id and "› 没答完的" in later.lines and "没有答完" in later.lines[-1]
        await later.type("/resume")
        await later.done()
        assert stage.sessions.load(second.chat.session_id)[-1].run.answer == "好"
        await later.type("/resume 2")
        assert later.chat.session_id == first.chat.session_id and later.lines[-3:] == ["› 旧会话有了新问题", "好", ""]
        await later.type("/resume 9")
        await later.type("/resume 一")
        assert "没有第 9 个" in later.text and "没有第 一 个" in later.text and later.chat.session_id == first.chat.session_id
        await later.type("/resume")
        assert "旧问题（当前）" in later.text
        stage.sessions.delete(second.chat.session_id)
        await later.type("/resume 2")
        assert "已经删除，打不开" in later.text and later.chat.session_id == first.chat.session_id
        await later.type("/new")
        assert later.chat.session_id != first.chat.session_id

    asyncio.run(play())


def test_the_list_is_limited(stage):
    for number in range(12):
        stage.sessions.start(f"会话{number}", f"问题{number}", None)
    found = stage.sessions.latest(10)
    assert [one.title for one in found] == [f"问题{number}" for number in range(11, 1, -1)] and {one.state for one in found} == {"stopped"}


def test_exit(stage):
    async def play():
        terminal = Terminal(stage)
        typed = iter(["/exit", "不会读到这里"])

        async def read():
            return next(typed)

        await talk(terminal.chat, read)
        assert next(typed) == "不会读到这里"
        stage.hold("模型1")
        busy = Terminal(stage)
        await busy.type("问题")
        await stage.at("模型1")
        await busy.type("/exit")
        assert not busy.chat.leaving and "先按 Ctrl+C" in busy.text
        await busy.chat.interrupt()

    asyncio.run(play())


def test_the_mode_is_kept_for_this_conversation_only(stage):
    async def play():
        terminal = Terminal(stage)
        await terminal.type("/mode")
        assert "现在是 Manual" in terminal.lines[-1]
        await terminal.type("/mode AUTO")  # 还没有提问过
        assert "外部 MCP 工具不包括在内" in terminal.lines[-1] and "Auto" in terminal.chat.status()
        stage.respond = script(says("", write("a.md", "甲", "1")), says("写好了"), says("", write("b.md", "乙", "2")), says("也写好了"))
        await terminal.type("写文件")
        await terminal.done()
        assert written() == {"a.md": "甲"} and "允许吗" not in terminal.text
        await terminal.type("/mode 随便")
        assert "没有换" in terminal.lines[-1]
        other = Terminal(stage)
        await other.type("写文件")
        await other.done()
        assert other.chat.state == "approval" and "Manual" in other.chat.status()
        await other.type("/think")  # 等确认时也能用命令
        assert "现在是 default" in other.lines[-1] and other.chat.state == "approval"
        await other.type("/new")
        assert "先选 y、a 或 n" in other.lines[-1]
        await other.type("/mode auto")  # 等于同意
        await other.done()
        assert "也写好了" in other.lines and set(written()) == {"a.md", "b.md"}
        await terminal.type("/new")
        assert "Manual" in terminal.chat.status()

    asyncio.run(play())


def test_auto_still_asks_for_external_tools(stage):
    async def play():
        terminal = Terminal(stage)
        stage.respond = script(says("", write("a.md", "甲", "1"), call("mcp__别的__删除", "{}", "2")), says("好了"))
        await terminal.type("问题")
        await terminal.done()
        await terminal.type("/mode auto")
        assert terminal.chat.state == "approval" and "要使用 mcp__别的__删除" in terminal.text and written() == {}
        await terminal.type("n")
        await terminal.done()
        assert written() == {"a.md": "甲"} and "好了" in terminal.lines

    asyncio.run(play())


def test_menus_do_the_same_as_typing_the_command(stage, monkeypatch):
    from tests.test_connect import Script
    from tests.test_skills import make

    make("notes")

    async def play():
        terminal = Terminal(stage, dialog=Script("notes", "整理", "use claude", None))
        terminal.chat._toolbox.skills = load_skills(cli.settings.SKILLS_DIR)
        await terminal.type("/skills")
        await terminal.done()
        assert "› /skills notes 整理" in terminal.lines and questions(stage, terminal.chat.session_id) == ["/skills notes 整理"]
        monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
        await terminal.type("/model")
        assert "claude-opus-5-6" in terminal.chat.status() and cli.prefs.load()["model"] == "claude"
        await terminal.type("/model")  # Esc

    asyncio.run(play())


def test_memory_can_be_read(stage):
    async def play():
        terminal = Terminal(stage)
        await terminal.type("/memory")
        assert terminal.lines == ["还没有长期记忆。"]
        memory = commands.memory.default_memory()
        memory.edit("user.md", 0, "- 在学注意力\n- 喜欢简短")
        memory.edit("project/论文.md", 0, "# 论文：在写第二章\n\n- 待办")
        await terminal.type("/memory")
        assert "  project/论文.md  论文：在写第二章" in terminal.lines[-1] and "  user.md  2 行" in terminal.lines[-1]
        for name in ("user.md", "USER", "论文", "project/论文"):
            await terminal.type(f"/memory {name}")
            assert ("- 待办" if "论文" in name else "- 喜欢简短") in terminal.lines[-1]
        await terminal.type("/memory ../kaigent")
        assert "没有 ../kaigent" in terminal.lines[-1] and stage.asked == []

    asyncio.run(play())


def test_markdown_is_shown_block_by_block(stage):
    async def play():
        terminal = Terminal(stage, blocks=True)
        stage.respond = script(says("先查。\n\n- 甲\n- 乙", look("甲", "1")), says("# 结论\n\n第一段\n接着\n\n```\n代码\n\n还有"))
        await terminal.type("问题")
        await terminal.done()
        return terminal

    terminal = asyncio.run(play())
    assert terminal.lines == [
        "<先查。>", "", "<- 甲\n- 乙>", '  · lookup {"key": "甲"}',
        "<# 结论>", "", "<第一段\n接着>", "", "<```\n代码\n\n还有>", "",
    ]  # fmt: skip
    assert terminal.tail == ""


def test_a_restarted_reply_drops_the_unfinished_block(stage):
    async def play():
        return Terminal(stage, blocks=True)

    terminal = asyncio.run(play())
    terminal.chat._start_work = lambda work: None  # 计时要有事件循环
    for event in ({"type": "text", "text": "# 完\n\n半"}, {"type": "restart"}, {"type": "text", "text": "重来"}):
        terminal.chat._show(event)
    terminal.chat._end_line()
    assert terminal.lines == ["<# 完>", "  连接断开，重新生成，刚才这段作废。", "<重来>"]


def test_the_status_bar(stage, monkeypatch):
    usage = {"input": 1, "output": 1}
    monkeypatch.setattr(stage.sessions, "usage", lambda session_id: usage)

    async def play():
        terminal = Terminal(stage)
        assert terminal.chat.status() == ["deepseek-flash", "思考 default", "Manual"]  # 还没有数据
        await terminal.type("/think high")
        for tokens, shown in ((850, "851"), (12_345, "12.3K"), (999_999, "1M"), (1_250_000, "1.3M")):
            usage["input"] = tokens
            await terminal.type("问题")
            await terminal.done()
            assert terminal.chat.status() == ["deepseek-flash", "思考 high", "Manual", f"上下文 {shown} / 1M"]

    asyncio.run(play())


def test_context_usage_comes_from_the_last_request(stage):
    async def play():
        terminal = Terminal(stage)
        id = terminal.chat.session_id
        assert stage.sessions.usage(id) is None
        stage.respond = script(says("", look("甲", "1")), says("好"), says("已经压缩"), says("好"))
        stage.hold("甲")
        await terminal.type("问题")
        await stage.at("甲")
        assert stage.sessions.usage(id) == {"input": 1, "output": 1}  # 还没答完时，看已经存下的步骤
        stage.gates["甲"].set()
        await terminal.done()
        assert stage.sessions.usage(id) == {"input": 1, "output": 1} and terminal.chat.used == 2
        await terminal.type("/compact")
        await terminal.done()
        assert stage.sessions.usage(id) is None and terminal.chat.used is None
        assert any("压缩" in line for line in terminal.lines)  # 结果要告诉用户

    asyncio.run(play())


def test_problems_do_not_end_the_program(stage, monkeypatch):
    async def play():
        terminal = Terminal(stage)
        await terminal.type("问题")
        await terminal.done()
        stage.sessions.delete(terminal.chat.session_id)
        await terminal.type("再问")  # 在别的窗口里删掉了
        assert "已经删除" in terminal.lines[-1] and issubclass(SessionDeleted, ValueError)
        await terminal.type("/new")

        async def broken(*args):
            raise OSError("磁盘满了")

        monkeypatch.setattr(terminal.runs, "start", broken)
        await terminal.type("又问")
        assert terminal.lines[-1] == "没有做成：OSError: 磁盘满了" and terminal.chat.state == "idle"

    asyncio.run(play())


def test_a_slow_command_does_not_block_typing(stage, monkeypatch):
    async def play():
        terminal, started = Terminal(stage), []

        async def slow(*args):
            started.append(args)
            await asyncio.sleep(30)

        monkeypatch.setattr(cli.knowledge, "command", slow)
        typed = iter(["/kb add 大文件.pdf", "接着问", KeyboardInterrupt, "再问", None, KeyboardInterrupt])

        async def read():
            text = next(typed)
            if text is None:
                await terminal.done()
                text = next(typed)
            if text is KeyboardInterrupt:
                raise KeyboardInterrupt
            return text

        await asyncio.wait_for(talk(terminal.chat, read, 0.05), 5)
        assert len(started) == 1 and "这条没有处理" in terminal.text and "已取消" in terminal.text
        assert questions(stage, terminal.chat.session_id) == ["再问"]

    asyncio.run(play())


def test_the_state_is_shown_at_once_and_timed(stage, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(cli, "clock", lambda: now[0])

    async def play():
        terminal = Terminal(stage)
        stage.respond = script(says("先查", look("甲", "1"), look("乙", "2")), says("答完"))
        for name in ("模型1", "甲", "模型2"):
            stage.hold(name)
        await terminal.type("问题")
        assert terminal.doing == ["思考中… 0s"]  # 还没有收到任何内容
        await stage.at("模型1")
        now[0] += 65
        terminal.chat._show_work()
        assert terminal.doing[-1] == "思考中… 1m 05s"
        stage.gates["模型1"].set()
        await stage.at("甲")
        await asyncio.sleep(0.01)
        assert terminal.notes == ["  思考了 1m 05s"] and terminal.doing[-2:] == ["回答中… 0s", "使用工具中… 0s"]
        stage.gates["甲"].set()  # 两个工具都跑完，才轮到模型，重新计时
        await stage.at("模型2")
        assert terminal.doing[-1] == "思考中… 0s" and terminal.doing.count("思考中… 0s") == 2
        now[0] += 0.5  # 太短，不留
        stage.gates["模型2"].set()
        await terminal.done()
        assert terminal.notes == ["  思考了 1m 05s"] and terminal.doing[-1] == ""
        await asyncio.wait_for(terminal.chat._ticking, 2)  # 不再计时

    asyncio.run(play())


def test_nothing_is_timed_after_stopping_or_while_waiting(stage):
    async def play():
        terminal = Terminal(stage)
        stage.respond = script(says("", write("a.md", "甲", "1")), says("好"))
        await terminal.type("写文件")
        await terminal.done()
        assert terminal.chat.state == "approval" and terminal.doing[-1] == ""
        await terminal.type("n")
        await terminal.done()
        assert "  × file_write：你没有允许，没有执行" in terminal.lines  # 不显示写给模型看的话
        stage.hold(f"模型{len(stage.asked) + 1}")
        await terminal.type("再问")
        await terminal.chat.interrupt()
        assert terminal.doing[-1] == "" and not terminal.chat._work

    asyncio.run(play())


def test_what_is_being_written_is_folded_to_the_window():
    assert last_rows("一二三四五", 4, 9) == "一二\n三四\n五" and last_rows("一二三四五", 4, 2) == "三四\n五"
    assert last_rows("ab\n\n中c", 3, 9) == "ab\n\n中c" and last_rows("", 5, 3) == ""
    assert shortened("一二三", 6) == "一二三" and shortened("一二三四", 6) == "一二…"


def test_long_english_is_wrapped_between_words():
    assert by_words("  one two three", 9) == "  one two\n  three" and by_words("    code stays as it is", 9) == "    code stays as it is"
    assert by_words("中文 不管 多长 都不动", 9) == "中文 不管 多长 都不动" and by_words("a\n\nb", 9) == "a\n\nb"


def test_menus_and_fields_with_real_keys():
    """真的按键：默认停在第一项，除非另外指定；Esc 返回，Ctrl+C 取消，都不影响正在读的输入行。"""
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    async def play():
        with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
            window = Window(lambda typed: {}, lambda: ["状态"], lambda: True)
            reading = asyncio.create_task(window.read())

            async def answer(waiting, *typed):
                task = asyncio.create_task(waiting)
                for key in typed:
                    await asyncio.sleep(0.03)
                    keys.send_text(key)
                return await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 3)

            choices = {"yes": "换", "": "不换", "c": "丙"}
            assert await answer(window.choose("题", choices), "\r") == ["yes"]
            assert await answer(window.choose("题", choices, ""), "\r") == [""]
            assert await answer(window.choose("题", choices), "打字", "\x1b[A", "\r") == ["c"]
            assert await answer(window.choose("题", choices), "\x1b[B", "\x1b[B", "\x1b[B", "\r") == ["yes"]
            assert await answer(window.choose("题", choices), "\x1b") == [None]
            assert await answer(window.ask("题", "已经填好"), "了", "\r") == ["已经填好了"]
            assert await answer(window.ask("题"), "\r") == [""] and await answer(window.ask("题", "x"), "\x1b") == [None]
            (cancelled,) = await answer(window.choose("题", choices), "\x03")
            assert isinstance(cancelled, asyncio.CancelledError) and not reading.done() and not window.asking.is_set()
            keys.send_text("普通输入\r")
            assert await asyncio.wait_for(reading, 3) == "普通输入"

    asyncio.run(play())


def test_control_characters_never_reach_the_screen():
    assert safe("第一行\n\t假\x1b[2K\x1b[1A的\r\x07\u202e") == "第一行\n\t假[2K[1A的"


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


def test_the_version_is_the_same_everywhere():
    from api.server import app

    done = subprocess.run([sys.executable, "-m", "agent", "--version"], capture_output=True, text=True, cwd=Path(__file__).parents[1], timeout=60)
    shown = []
    cli._greet(shown.append, FakeToolbox(None))
    version = cli.settings.VERSION
    assert re.fullmatch(r"\d+\.\d+\.\d+", version) and app.version == version
    assert done.stdout.strip() == f"KAIgent v{version}" and shown[0].startswith(f"KAIgent v{version} · ")


def test_piped_input_works_with_chinese(tmp_path):
    """真的启动一次：没有问题时不请求模型，中文不乱码，输入结束就退出。"""
    code = f"import runpy, sys; from pathlib import Path; from agent import settings; settings.DATA_DIR = settings.FILES_DIR = Path({str(tmp_path)!r}); settings.MCP_FILE = settings.SKILLS_DIR = Path({str(tmp_path / 'none')!r}); settings.KAISTUDY_DIR = settings.MCP_FILE; settings.KAISTUDY_URL = ''; sys.argv = ['agent']; runpy.run_module('agent', run_name='__main__')"
    done = subprocess.run(
        [sys.executable, "-c", code], input="/help\n/查 注意力\n".encode(), capture_output=True, cwd=Path(__file__).parents[1], timeout=60
    )
    text = done.stdout.decode("utf-8")
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert "/compact  Compact the context" in text and "There is no command /查" in text  # 默认是英文
    assert "SOCKS" not in done.stderr.decode(errors="replace")
