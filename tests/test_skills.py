"""Skill 和“/”命令。"""
import asyncio
import os

import pytest

from agent import settings
from agent.harness import chat
from agent.harness import commands
from agent.harness.commands import Ask, Notice, expand, listed, options, overview
from agent.harness.mcp import Connection, Server
from agent.harness.skills import SkillTools, load_skills
from agent.harness.toolbox import Toolbox
from agent.llm import models
from tests.fake_kaistudy import server as kaistudy
from tests.test_loop import FakeToolbox, call, says
from tests.test_resume import World


def interpret(*args):
    return asyncio.run(commands.interpret(*args))


def make(name, description="写笔记时用", body="第一步，读 模板.md。", files=(), front=None):
    folder = settings.SKILLS_DIR / name
    folder.mkdir(parents=True)
    front = f"name: {name}\ndescription: {description}" if front is None else front
    (folder / "SKILL.md").write_text(f"---\n{front}\n---\n\n{body}\n", encoding="utf-8")
    for path, text in dict(files).items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text, encoding="utf-8")
    return folder


def read(**arguments):
    return SkillTools(load_skills(settings.SKILLS_DIR)).call("skill_read", arguments)


def test_reads_the_text_and_its_files():
    make("notes", files={"模板.md": "模板内容", "scripts/run.py": "print(1)"})
    text = read(name="notes")
    assert "第一步，读 模板.md。" in text and "description" not in text and "scripts/run.py" in text
    assert "模板内容" in read(name="notes", path="模板.md")
    script = read(name="notes", path="scripts/run.py")
    assert "不能运行" in script and "print(1)" in script


@pytest.mark.parametrize("path", ["../别的/SKILL.md", "/etc/passwd", "C:/Windows/win.ini", "a/../../x", "没有.md", "scripts"])
def test_only_files_inside_the_skill_can_be_read(path):
    make("notes", files={"scripts/a.txt": "x"})
    make("other")
    (settings.SKILLS_DIR / "x").write_text("外面", encoding="utf-8")
    with pytest.raises(ValueError):
        read(name="notes", path=path)


def test_links_to_the_outside_are_refused(tmp_path):
    folder = make("notes")
    (tmp_path / "秘密.txt").write_text("秘密", encoding="utf-8")
    try:
        os.symlink(tmp_path / "秘密.txt", folder / "链接.txt")
    except OSError:
        pytest.skip("这台电脑不能建符号链接")
    assert "链接.txt" not in read(name="notes")
    with pytest.raises(ValueError, match="外面"):
        read(name="notes", path="链接.txt")


@pytest.mark.parametrize(
    "front, reason",
    [
        ("name: Bad Name\ndescription: x", "name 只能用"),
        ("name: bad", "description 要写"),
        ("name: [", "跳过 skill bad"),
        ("只有一句话", "开头要有"),
        (f"name: bad\ndescription: {'长' * 1025}", "最多 1024"),
    ],
)
def test_a_broken_skill_is_skipped_with_a_reason(caplog, front, reason):
    make("bad", front=front)
    make("good")
    assert [skill.name for skill in load_skills(settings.SKILLS_DIR)] == ["good"]
    assert reason in caplog.text


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def talk(world, *questions, skills=()):
    async def go():
        for question in questions:
            box = FakeToolbox(world.lookup)
            box.skills = skills
            await chat.chat("会话", question, box)

    asyncio.run(go())


def test_the_model_sees_only_names_until_it_reads(world):
    make("notes")
    seen = []

    def respond(messages):
        seen.append(world.asked[-1])
        return says("", call("skill_read", '{"name": "notes"}', "1")) if messages[-1]["role"] == "user" else says("好")

    world.respond = respond
    talk(world, "帮我写笔记", skills=load_skills(settings.SKILLS_DIR))
    assert "- notes：写笔记时用" in seen[0][0]["content"] and "第一步" not in str(seen[0])
    assert "第一步" in seen[1][-1]["content"]
    talk(world, "没有 skill")
    assert "skill" not in world.asked[-1][0]["content"]


def test_a_named_skill_is_loaded_but_the_history_keeps_the_users_words(world):
    make("notes")
    world.respond = lambda messages: says("好")
    talk(world, "/skills notes 整理这篇", skills=load_skills(settings.SKILLS_DIR))
    sent = world.asked[0][-1]["content"]
    assert "第一步，读 模板.md。" in sent and sent.endswith("整理这篇")
    assert world.sessions.load("会话")[0].question == "/skills notes 整理这篇"


@pytest.fixture
def box():
    make("notes", "写笔记")
    make("help", "和内置命令重名")

    class Broken(Connection):
        async def describe(self):
            raise ConnectionError("连不上")

    server, down, clash = Server("kaistudy", Connection(kaistudy)), Server("Down", Broken(None)), Server("notes", Broken(None))
    box = Toolbox([server, down, clash], load_skills(settings.SKILLS_DIR), off=["unused"])
    asyncio.run(server.refresh())
    asyncio.run(down.refresh())
    return box


@pytest.mark.parametrize("text", ["普通问题", "/home/user 里有什么", "/api/v1 报错", "1/2 是多少", "看看 /help"])
def test_ordinary_text_is_left_alone(box, text):
    assert interpret(text, box) == Ask(text) and expand(text, box) == text


def test_builtin_commands(box):
    assert interpret(" /compact ", box) == Ask("/compact") and expand("/compact", box) == "/compact"
    assert [interpret(text, box).action for text in ("/new", "/resume", "/think high")] == ["new", "resume", "think"]
    assert interpret("/think medium", box).value == "high" and "不支持" in interpret("/think medium", box).text
    assert "没有换" in interpret("/think 很深", box).text and "现在是 high" in interpret("/think", box, "high").text
    for text in ("/", "/help", "/HELP"):
        assert interpret(text, box) == Notice(overview())


def test_unknown_commands_are_not_sent_to_the_model(box):
    said = interpret("/nots 整理", box)
    assert isinstance(said, Notice) and "没有 /nots" in said.text and said.action is None


def test_server_commands(box):
    assert interpret("/mcp kaistudy 注意力是什么", box) == Ask("/mcp kaistudy 注意力是什么")
    names = [name for name in box.servers[0].tools]
    assert expand("/mcp KAIStudy  注意力 是什么\n第二行", box) == f"（用户指定这个问题优先用 kaistudy 的工具：{'、'.join(names)}。）\n\n注意力 是什么\n第二行"
    assert "kaistudy_search" in interpret("/mcp kaistudy", box).text
    assert "连不上" in interpret("/mcp down 问题", box).text and "没有启用" in interpret("/mcp unused 问题", box).text
    assert "没有 MCP 服务器 别的" in interpret("/mcp 别的", box).text and expand("/mcp 别的 问题", box) == "/mcp 别的 问题"
    shown = interpret("/mcp", box)
    assert shown.action == "mcp" and f"kaistudy  可用，{len(names)} 个工具" in shown.text and "unused  没有启用" in shown.text and "Down  用不了" in shown.text


def test_skill_commands(box):
    assert interpret("/skills notes 问题", box) == Ask("/skills notes 问题")
    text = expand("/skills notes 问题", box)
    assert text.startswith("（用户指定用 skill notes，下面是它的说明，照着做。）") and text.endswith("（说明到此结束，下面是用户的问题。）\n\n问题")
    assert expand("/skills notes", box).endswith("按这个 skill 的说明开始。")
    assert "没有 skill 别的" in interpret("/skills 别的 问题", box).text
    assert "notes  写笔记" in interpret("/skills", box).text and "help  和内置命令重名" in interpret("/skills", box).text


def test_nothing_connected_yet():
    for command in ("/mcp", "/skills"):
        said = interpret(command, Toolbox())
        assert "docs/extensions.md" in said.text and said.action is None


def test_names_are_only_under_mcp_and_skills(box):
    for text in ("/kaistudy 问题", "/notes 问题"):
        assert "没有 /" in interpret(text, box).text and expand(text, box) == text
    assert not {"kaistudy", "notes"} & set(listed()) and listed()["help"].startswith("列出")


def test_a_server_that_came_back_is_noticed():
    down = Server("kaistudy", Connection(kaistudy))
    down.error = "启动时没连上"
    text = "/mcp kaistudy 注意力是什么"
    assert interpret(text, Toolbox([down])) == Ask(text) and not down.error


def test_what_can_come_next(box):
    assert set(options("/m", box)) == {"/model", "/mode", "/mcp", "/memory"}
    assert [*options("/mcp ", box)] == ["kaistudy", "Down", "notes"] and [*options("/mcp d", box)] == ["Down"]
    assert [*options("/skills n", box)] == ["notes"]
    assert [*options("/model ", box)] == ["deepseek", "claude", "use", "add", "edit", "remove"] and options("/model edit ", box) == {}
    assert [*options("/mode ", box)] == ["auto", "manual"] and "high" in options("/think ", box)
    assert [*options("/setting ", box)] == ["language"] and [*options("/setting language ", box)] == ["en", "zh"]
    assert set(options("/kb ", box)) == {"add", "remove", "list"}
    for text in ("", "普通", "/kb add D:/", "/mcp kaistudy 问", "/home/user", "/mode auto\n"):
        assert options(text, box) == {}


def test_the_language_can_be_changed(box):
    assert "中文" in interpret("/setting", box).text and "没有 theme" in interpret("/setting theme", box).text
    assert "只能是 en 或 zh" in interpret("/setting language fr", box).text
    assert interpret("/setting language EN", box).text == "The language is now English."
    assert "There is no command" in interpret("/nots", box).text and listed()["new"] == "Start a new conversation"
    assert interpret("/setting language zh", box).text == "界面语言换成 中文。"


def test_changing_the_model(box, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    shown = interpret("/model", box).text
    assert "deepseek  deepseek-flash  (正在用)" in shown and "(没有设置 ANTHROPIC_API_KEY)" in shown
    assert "没有配置 ANTHROPIC_API_KEY" in interpret("/model claude", box).text and models.current().name == "deepseek"
    assert "没有模型 gpt" in interpret("/model gpt", box).text
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    with models.pinned(models.current()):  # 正在进行的运行
        interpret("/model claude", box)
        assert models.current().name == "deepseek"
    assert models.current().name == "claude"
