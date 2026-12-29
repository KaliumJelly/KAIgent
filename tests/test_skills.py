"""Skill 和“/”命令。"""
import asyncio
import os

import pytest

from agent import settings
from agent.harness import chat
from agent.harness import commands
from agent.harness.commands import Ask, Notice, expand, listed, overview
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
    talk(world, "/notes 整理这篇", skills=load_skills(settings.SKILLS_DIR))
    sent = world.asked[0][-1]["content"]
    assert "第一步，读 模板.md。" in sent and sent.endswith("整理这篇")
    assert world.sessions.load("会话")[0].question == "/notes 整理这篇"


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
        assert interpret(text, box) == Notice(overview(box))


def test_unknown_commands_are_not_sent_to_the_model(box):
    said = interpret("/nots 整理", box)
    assert isinstance(said, Notice) and "没有 /nots" in said.text and said.action is None


def test_server_commands(box):
    assert interpret("/kaistudy 注意力是什么", box) == Ask("/kaistudy 注意力是什么")
    asked = expand("/kaistudy 注意力是什么", box)
    assert "kaistudy_search" in asked and asked.endswith("注意力是什么")
    assert "kaistudy_search" in interpret("/kaistudy", box).text
    assert "连不上" in interpret("/down 问题", box).text and "没有启用" in interpret("/unused 问题", box).text


def test_a_server_that_came_back_is_noticed():
    down = Server("kaistudy", Connection(kaistudy))
    down.error = "启动时没连上"
    assert interpret("/kaistudy 注意力是什么", Toolbox([down])) == Ask("/kaistudy 注意力是什么") and not down.error


def test_builtin_wins_over_skills_and_skills_over_servers(box):
    assert listed(box)["help"].startswith("列出") and listed(box)["notes"] == "skill：写笔记"
    assert "写笔记" not in interpret("/help", box).text.split("重名")[1] and "help、notes" in overview(box)
    assert "第一步" in expand("/notes 问题", box)


def test_changing_the_model(box, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert "deepseek、claude" in interpret("/model", box).text
    assert "没有配置 ANTHROPIC_API_KEY" in interpret("/model claude", box).text and models.current().name == "deepseek"
    assert "没有模型 gpt" in interpret("/model gpt", box).text
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    with models.pinned(models.current()):  # 正在进行的运行
        interpret("/model claude", box)
        assert models.current().name == "deepseek"
    assert models.current().name == "claude"
