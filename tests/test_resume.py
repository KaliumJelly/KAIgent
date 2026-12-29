"""断点续跑：在每个存盘点前后各中断一次，检查接着跑的结果和没有中断时一样。"""
import asyncio
import functools
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from agent import settings
from agent.harness import chat, prompts, runner, sessions as sessions_module
from agent.harness.compaction import NOTE_HEAD, Compaction
from agent.harness.memory import Memory
from agent.harness.sessions import Sessions
from agent.harness.store import Store
from agent.llm import client as llm
from agent.llm.types import Broken, TextDelta
from agent.runtime.control import Control
from tests.test_loop import FakeToolbox, call, says

QUOTE = "记住我喜欢简短的回答"
REMEMBER = {"file": "user.md", "version": 0, "new": "- 喜欢简短的回答", "quote": QUOTE}


class Killed(BaseException):
    """模拟程序被杀：不会被当成工具出错。"""


class World:
    """一套真实的数据库和记忆，加上假的模型和工具。restart 相当于重新启动程序。"""

    def __init__(self, folder, monkeypatch):
        self.folder, self.patch = folder, monkeypatch
        self.moments, self.kill_at = 0, None
        self.asked, self.looked, self.events = [], [], []
        self.respond = plan
        policy = Compaction(window=20_000, trigger=0.5, keep_steps=1)
        monkeypatch.setattr(chat, "run_agent", functools.partial(runner.run_agent, compaction=policy))
        monkeypatch.setattr(llm, "complete", self.complete)
        self.restart()

    def restart(self):
        self.sessions = Sessions(self.folder / "kaigent.db")
        self.memory = Memory(self.folder / "memory", self.folder / "kaigent.db")
        store = Store(self.folder / "kaigent.db")
        self.patch.setattr(chat, "default_sessions", lambda: self.sessions)
        self.patch.setattr(chat, "default_memory", lambda: self.memory)
        self.patch.setattr(chat, "default_store", lambda: store)
        # _record 前后是写记忆的半路上：文件已经换了，数据库还没记
        parts = [(self.sessions, "save_progress"), (self.sessions, "save_tool"), (self.sessions, "finish"), (self.memory, "write"), (self.memory, "_record")]
        for thing, name in parts:
            setattr(thing, name, self.breakable(getattr(thing, name)))

    def breakable(self, action):
        def run(*args, **options):
            self.moment()
            result = action(*args, **options)
            self.moment()
            return result

        return run

    def moment(self):
        self.moments += 1
        if self.moments == self.kill_at:
            raise Killed

    async def complete(self, messages, schemas, allow_tools, on_event=lambda event: None, thinking=None):
        self.moment()
        self.asked.append(list(messages))
        reply = self.respond(messages[1:])
        self.moment()
        if reply["content"]:
            on_event(TextDelta(reply["content"]))
        return reply, "tool_calls" if reply.get("tool_calls") else "stop", {"input": 1, "output": 1}, 0.0

    async def lookup(self, key, size=10):
        self.moment()
        self.looked.append(key)
        self.moment()
        return f"{key}的资料" + "。" * size

    def start(self, question=QUOTE):
        return asyncio.run(chat.chat("会话", question, FakeToolbox(self.lookup), Control(self.events.append)))

    def resume(self):
        return asyncio.run(chat.resume("会话", FakeToolbox(self.lookup), Control(self.events.append)))


def plan(messages):
    """先同时查两份，再记住用户的偏好，接着查两份很长的（会触发压缩），最后回答。"""
    done = sum(message["role"] == "assistant" for message in messages)
    long = [json.dumps({"key": key, "size": 9000}) for key in "丙丁"]
    steps = [
        says("", call("lookup", '{"key": "甲"}', "1"), call("lookup", '{"key": "乙"}', "2")),
        says("", call("memory_write", json.dumps(REMEMBER), "3")),
        says("", call("lookup", long[0], "4")),
        says("", call("lookup", long[1], "5")),
        says("答完"),
    ]
    return steps[done]


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def plain(messages):
    """去掉每次都不同的归档编号；写记忆被重跑时，结果会说明已经是新版本，这一条不比较。"""
    text = json.dumps([m for m in messages if m.get("tool_call_id") != "3"], ensure_ascii=False)
    return re.sub(r"[0-9a-f]{12}", "编号", text)


def test_killed_at_any_moment_and_resumed(tmp_path, monkeypatch):
    whole = World(tmp_path / "whole", monkeypatch)
    expected = whole.start()
    assert whole.looked == ["甲", "乙", "丙", "丁"] and NOTE_HEAD in str(expected.messages)
    before_finish = whole.moments - 1  # 最后一个时刻，答案已经存好
    assert before_finish > 30
    for moment in range(1, before_finish + 1):
        world = World(tmp_path / str(moment), monkeypatch)
        world.kill_at = moment
        with pytest.raises(Killed):
            world.start()
        world.restart()
        run = world.resume()
        assert run.answer == "答完" and plain(run.messages) == plain(expected.messages), moment
        assert [[c["name"] for c in step["tool_calls"]] for step in run.steps] == [
            [c["name"] for c in step["tool_calls"]] for step in expected.steps
        ]
        # 只有中断时没有结果的那一次会重跑
        assert len(world.looked) <= 4 + 2 and set(world.looked) == set("甲乙丙丁"), moment
        assert len(world.asked) <= len(whole.asked) + 1, moment
        text, version = world.memory.read("user.md")
        assert text == "- 喜欢简短的回答" and version == 1, moment
        (turn,) = world.sessions.load("会话")
        assert turn.run.answer == "答完" and world.sessions.progress(turn.id) is None


def test_finished_tools_are_not_run_again(world):
    async def lookup(key, size=10):
        if key == "乙" and "乙" not in world.looked:
            world.looked.append(key)
            await asyncio.sleep(0.05)
            raise Killed
        return await World.lookup(world, key, size)

    world.lookup = lookup
    with pytest.raises(Killed):
        world.start()
    world.restart()
    world.events.clear()
    world.resume()
    assert world.looked == ["甲", "乙", "乙", "丙", "丁"]
    assert '{"key": "甲"}' not in [event.get("arguments") for event in world.events]


def test_stopping_keeps_what_was_found(world):
    async def stop():
        task = asyncio.create_task(chat.chat("会话", QUOTE, FakeToolbox(slow)))
        await asyncio.sleep(0.1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def slow(key, size=10):
        if key == "乙":
            await asyncio.sleep(5)
        return await World.lookup(world, key, size)

    asyncio.run(stop())
    (turn,) = world.sessions.load("会话")
    assert turn.run is None and list(world.sessions.progress(turn.id).finished) == [0]
    assert world.resume().answer == "答完" and world.looked == ["甲", "乙", "丙", "丁"]


def test_steps_add_up_across_resumes(world, monkeypatch):
    """一共最多四步：中断前走了两步，续跑只剩两步，断线重试的不算。"""
    monkeypatch.setattr(settings, "MAX_STEPS", 4)
    monkeypatch.setattr(settings, "MODEL_RETRY_DELAYS_S", (0, 0, 0))
    failures = []

    def respond(messages):
        if len(world.asked) in (2, 3):
            failures.append(1)
            raise Broken
        return says("只查到这些") if messages[-1]["content"] == prompts.LIMIT_NOTICES["step_limit"] else plan(messages)

    async def lookup(key, size=10):
        if key == "丙" and "丙" not in world.looked:
            world.looked.append(key)
            raise Killed
        return await World.lookup(world, key, size)

    world.respond, world.lookup = respond, lookup
    with pytest.raises(Killed):
        world.start()
    world.restart()
    run = world.resume()
    assert len(failures) == 2 and (run.answer, run.stop_reason, len(run.steps)) == ("只查到这些", "step_limit", 4)


def test_nothing_to_resume(world):
    with pytest.raises(chat.NothingToResume):
        world.resume()
    world.start()
    with pytest.raises(chat.NothingToResume):
        world.resume()


def test_question_killed_before_it_started(world):
    world.sessions.start("会话", QUOTE, None)
    assert world.resume().answer == "答完"


def test_only_one_page_can_resume(world, monkeypatch):
    turn = world.sessions.start("会话", QUOTE, None)
    other = Sessions(world.folder / "kaigent.db")
    assert other.take(turn) and not world.sessions.take(turn) and world.sessions.is_running(turn)
    monkeypatch.setattr(sessions_module, "ALIVE_S", -1)  # 占用过期，说明那边已经退出
    assert world.sessions.take(turn)
    other.stopped(turn)
    assert not world.sessions.is_running(turn)


def interrupted(world):
    """甲查完了，乙没查完就被杀了。"""

    async def lookup(key, size=10):
        if key == "乙":
            await asyncio.sleep(0.05)
            raise Killed
        return await World.lookup(world, key, 500)

    world.lookup = lookup
    with pytest.raises(Killed):
        world.start("比较甲和乙")
    del world.lookup
    world.restart()
    world.asked.clear()


def test_next_question_can_use_the_unfinished_one(world):
    interrupted(world)

    def respond(messages):
        return says("", call("lookup", '{"key": "乙"}', "9")) if messages[-1]["role"] == "user" else says("两个都查完了")

    world.respond = respond
    run = world.start("根据刚才的比较，我该选哪个")
    first = world.asked[0][1:]
    assert [m["role"] for m in first] == ["user", "assistant", "tool", "tool", "user"]
    assert first[2]["content"].startswith("甲的资料") and first[3]["content"] == chat.NO_RESULT
    assert world.asked[1][3]["content"].startswith("甲的资料")  # 没答完的问题查到的内容，暂时不折叠
    assert first[4]["content"].startswith(chat.UNFINISHED) and first[4]["content"].endswith("我该选哪个")
    assert run.answer == "两个都查完了" and world.looked == ["甲", "乙"]
    # 答完之后和平常一样，下一个问题开始时折叠
    world.asked.clear()
    world.respond = lambda messages: says("好")
    world.start("谢谢")
    assert world.asked[0][3]["content"].startswith(NOTE_HEAD) and chat.UNFINISHED not in world.asked[0][-1]["content"]
    assert [turn.run is None for turn in world.sessions.load("会话")] == [True, False, False]


def test_a_question_still_running_elsewhere_is_left_alone(world):
    interrupted(world)
    (turn,) = world.sessions.load("会话")
    assert world.sessions.take(turn.id)
    world.respond = lambda messages: says("好")
    world.start("别的问题")
    assert [m["role"] for m in world.asked[0]] == ["system", "user"] and chat.UNFINISHED not in world.asked[0][-1]["content"]


def test_purge_also_removes_the_progress(world):
    interrupted(world)
    world.sessions.delete("会话")
    world.sessions.purge("会话")
    for table in sessions_module.PROGRESS_TABLES:
        assert world.sessions._query(f"SELECT count(*) FROM {table}")[0][0] == 0


SCRIPT = """
import os, sys
from pathlib import Path
import pytest
from tests.test_resume import World, QUOTE

world = World(Path(sys.argv[1]), pytest.MonkeyPatch())
async def lookup(key, size=10):
    if key == "丙":
        os._exit(9)
    return await World.lookup(world, key, size)
world.lookup = lookup
world.start()
"""


def test_a_process_that_really_dies(tmp_path, monkeypatch):
    done = subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path)], cwd=Path(__file__).parents[1], capture_output=True)
    assert done.returncode == 9, done.stderr.decode(errors="replace")
    world = World(tmp_path, monkeypatch)
    with pytest.raises(chat.NothingToResume):  # 刚退出，还不能确定它已经停了
        world.resume()
    monkeypatch.setattr(sessions_module, "ALIVE_S", -1)
    run = world.resume()
    assert run.answer == "答完" and world.looked == ["丙", "丁"] and len(run.steps) == 5
    assert world.memory.read("user.md") == ("- 喜欢简短的回答", 1)
