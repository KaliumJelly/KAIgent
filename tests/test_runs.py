"""后台的运行：插话、排队、停止、继续、确认写入，以及断开后重新连接。"""
import asyncio
import json

import pytest

from agent import settings
from agent.harness import chat, prompts, runs as runs_module
from agent.harness.compaction import NOTE_HEAD, SUMMARY_HEAD, Compaction, Compactor
from agent.harness.runs import Conflict, Runs
from agent.harness.store import Store
from agent.runtime.control import Control
from tests.test_loop import FakeToolbox, call, says
from tests.test_permission import write, written
from tests.test_resume import Killed, World

HEAD = prompts.STEER_HEAD


class Stage(World):
    """模型和工具都能在指定的地方停住，等测试放行。"""

    def __init__(self, folder, monkeypatch):
        super().__init__(folder, monkeypatch)
        self.gates, self.reached = {}, {}
        self.respond = lambda messages: says("好")
        self.sessions.start("占位", "建表", None)

    def restart(self):
        super().restart()
        self.patch.setattr(runs_module, "default_sessions", lambda: self.sessions)

    def hold(self, name):
        self.gates[name], self.reached[name] = asyncio.Event(), asyncio.Event()

    async def at(self, name):
        await asyncio.wait_for(self.reached[name].wait(), 5)

    async def passing(self, name):
        if name in self.gates:
            self.reached[name].set()
            await self.gates[name].wait()

    async def complete(self, messages, *args, **options):
        await self.passing(f"模型{len(self.asked) + 1}")
        return await super().complete(messages, *args, **options)

    async def lookup(self, key, size=10):
        await self.passing(key)
        return await super().lookup(key, size)

    def runs(self):
        return Runs(FakeToolbox(self.lookup))


@pytest.fixture
def stage(tmp_path, monkeypatch):
    return Stage(tmp_path, monkeypatch)


def look(key, id):
    return call("lookup", json.dumps({"key": key}), id)


def script(*replies):
    left = list(replies)
    return lambda messages: left.pop(0)


async def collect(runs, session_id="会话"):
    return [event async for event in runs.events(session_id)]


def watch(runs, session_id="会话"):
    return asyncio.create_task(collect(runs, session_id))


async def idle(runs):
    async def wait():
        while runs._active:
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), 5)


def types(events):
    return [event["type"] for event in events]


def last(stage, session_id="会话"):
    return stage.sessions.load(session_id)[-1]


def users(messages):
    return [message["content"] for message in messages if message["role"] == "user"]


def test_steering_waits_for_the_running_tools_and_comes_before_the_next_request(stage):
    async def play():
        stage.respond = script(says("先查", look("甲", "1"), look("乙", "2")), says("答完"))
        stage.hold("乙")
        runs = stage.runs()
        run = await runs.start("会话", "问题")
        await stage.at("乙")
        events = watch(runs)
        runs.steer("会话", run, "只要乙的")
        await asyncio.sleep(0.02)
        assert len(stage.asked) == 1 and runs._active["会话"].control.steers == ["只要乙的"]
        stage.gates["乙"].set()
        return await events

    events = asyncio.run(play())
    first, second = stage.asked
    assert [m["role"] for m in second[1:]] == ["user", "assistant", "tool", "tool", "user"]
    assert second[: len(first)] == first and second[-1]["content"] == HEAD + "只要乙的"  # 前面的内容一点没变
    assert types(events) == ["snapshot", "tool_end", "steer", "text", "run_end"] and events[2]["text"] == "只要乙的"
    run = last(stage).run
    assert run.answer == "答完" and [step.get("steer") for step in run.steps] == [None, ["只要乙的"]]


def test_steering_just_before_the_end_adds_one_more_step(stage):
    async def play():
        stage.respond = script(says("第一答"), says("补充的回答"))
        stage.hold("模型1")
        runs = stage.runs()
        run = await runs.start("会话", "问题")
        await stage.at("模型1")
        runs.steer("会话", run, "再说说缺点")
        runs.steer("会话", run, "简短些")
        stage.gates["模型1"].set()
        await idle(runs)

    asyncio.run(play())
    assert users(stage.asked[1])[1:] == [HEAD + "再说说缺点", HEAD + "简短些"]
    run = last(stage).run
    assert run.answer == "第一答\n\n补充的回答" and run.steps[1]["steer"] == ["再说说缺点", "简短些"]


def test_steering_is_refused_once_it_cannot_be_delivered(stage):
    async def play():
        runs = stage.runs()
        run = await runs.start("会话", "问题")
        with pytest.raises(Conflict):
            runs.steer("会话", "别的运行", "插错了")
        await idle(runs)
        for run_id in (run, "别的运行"):
            with pytest.raises(Conflict):
                runs.steer("会话", run_id, "太晚了")

    asyncio.run(play())
    control = Control()
    control.close()
    assert not control.steer("太晚了") and control.steers == []


def test_steering_at_the_step_limit_becomes_the_next_question(stage, monkeypatch):
    monkeypatch.setattr(settings, "MAX_STEPS", 1)

    async def play():
        stage.hold("模型1")
        runs = stage.runs()
        run = await runs.start("会话", "问题")
        await stage.at("模型1")
        runs.steer("会话", run, "来不及了")
        stage.gates["模型1"].set()
        await idle(runs)

    asyncio.run(play())
    assert [turn.question for turn in stage.sessions.load("会话")] == ["问题", "来不及了"]


def test_queued_questions_run_in_order_as_new_ones(stage):
    async def play():
        stage.hold("模型1")
        runs = stage.runs()
        first = await runs.start("会话", "甲")
        await stage.at("模型1")
        events = watch(runs)
        assert await runs.queue("会话", "乙") == {"run_id": first, "queued": 1}
        assert (await runs.queue("会话", "丙"))["queued"] == 2
        stage.gates["模型1"].set()
        events = await events
        assert (await runs.queue("会话", "丁"))["queued"] == 0  # 已经停下来，马上开始
        await idle(runs)
        return events

    events = asyncio.run(play())
    assert [turn.question for turn in stage.sessions.load("会话")] == ["甲", "乙", "丙", "丁"]
    assert [event["question"] for event in events if event["type"] == "run_start"] == ["乙", "丙"]
    assert len({event["run"] for event in events}) == 3 and types(events)[-1] == "run_end"
    assert HEAD not in json.dumps(stage.asked, ensure_ascii=False)


@pytest.mark.parametrize("where", ["模型2", "乙"])
def test_stopping_keeps_finished_work_and_gives_back_what_was_waiting(stage, where):
    async def play():
        replies = [says("", look("甲", "1")), says("", look("乙", "2")), says("答完")]
        stage.respond = lambda messages: replies[sum(m["role"] == "assistant" for m in messages)]
        stage.hold(where)
        runs = stage.runs()
        run = await runs.start("会话", "问题")
        await stage.at(where)
        events = watch(runs)
        await asyncio.sleep(0)
        runs.steer("会话", run, "插话")
        await runs.queue("会话", "排队")
        assert await asyncio.wait_for(runs.stop("会话", run), 1) == {"steers": ["插话"], "queued": ["排队"]}
        end = (await events)[-1]
        assert (end["type"], end["reason"], end["steers"], end["queued"]) == ("run_end", "stopped", ["插话"], ["排队"])
        assert last(stage).run is None and not runs._active
        with pytest.raises(Conflict):
            await runs.stop("会话")
        stage.gates.clear()
        await runs.resume("会话")
        await idle(runs)

    asyncio.run(play())
    assert last(stage).run.answer == "答完" and stage.looked == ["甲", "乙"]
    assert HEAD not in json.dumps(stage.asked, ensure_ascii=False) and len(stage.sessions.load("会话")) == 1


def test_stopping_the_wrong_run_does_nothing(stage):
    async def play():
        stage.hold("模型1")
        runs = stage.runs()
        await runs.start("会话", "问题")
        with pytest.raises(Conflict):
            await runs.stop("会话", "以前的运行")
        stage.gates["模型1"].set()
        await idle(runs)

    asyncio.run(play())
    assert last(stage).run.answer == "好"


def test_delivered_steering_survives_a_crash(stage):
    def respond(messages):
        if messages[-1]["content"] == HEAD + "插话" and not died:
            died.append(1)
            raise Killed
        return says("", look("甲", "1")) if messages[-1]["role"] == "user" and len(messages) == 1 else says("答完")

    async def play():
        control = Control()

        async def lookup(key):
            control.steer("插话")
            return await stage.lookup(key)

        await chat.chat("会话", "问题", FakeToolbox(lookup), control)

    died, stage.respond = [], respond
    with pytest.raises(Killed):
        asyncio.run(play())
    stage.restart()
    run = stage.resume()
    assert run.answer == "答完" and stage.looked == ["甲"]
    assert users(stage.asked[-1]) == ["问题", HEAD + "插话"] and [step.get("steer") for step in run.steps] == [None, ["插话"]]


def test_reconnecting_shows_everything_once(stage):
    """一个从头听到尾，一个在每个事件之后都重新连接一次：快照加上后面的事件，正好拼成完整的一份。"""

    async def slow(messages, schemas, allow_tools, on_event, thinking):
        from agent.llm.types import TextDelta, ThinkingDelta

        done = sum(m["role"] == "assistant" for m in messages)
        parts = [ThinkingDelta("想"), TextDelta("我先"), TextDelta("查")] if done == 0 else [TextDelta("答"), TextDelta("完了")]
        for part in parts:
            on_event(part)
            await asyncio.sleep(0.002)
        reply = says("我先查", look("甲", "1"), look("乙", "2")) if done == 0 else says("答完了")
        return reply, "stop", {"input": 1, "output": 1}, 0.0

    async def play():
        from agent.llm import client as llm

        stage.patch.setattr(llm, "complete", slow)
        runs = stage.runs()
        await runs.start("会话", "问题")
        whole, joined = watch(runs), []
        while runs._active:
            joined.append(watch(runs))
            await asyncio.sleep(0.0005)
        return await whole, [await one for one in joined]

    def view(events):
        """客户端应该看到的：每一步的正文，和每个工具的结果。"""
        snapshot, *events = events
        texts = [step["text"] for step in snapshot["steps"]]
        tools = {(at, n): c["result"] for at, step in enumerate(snapshot["steps"]) for n, c in enumerate(step["tool_calls"])}
        tools |= {(c["step"], c["number"]): c["result"]["result"] for c in snapshot["calls"] if c["result"]}
        writing = snapshot["text"]
        seqs = [snapshot["seq"], *(event["seq"] for event in events)]
        assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))
        for event in events:
            if event["type"] == "text":
                writing += event["text"]
            elif event["type"] == "tool_start" and writing:
                texts, writing = [*texts, writing], ""
            elif event["type"] == "tool_end":
                assert (event["step"], event["number"]) not in tools
                tools[event["step"], event["number"]] = event["result"]
        return [*texts, writing] if writing else texts, tools

    whole, joined = asyncio.run(play())
    expected = (["我先查", "答完了"], {(0, 0): "甲的资料。。。。。。。。。。", (0, 1): "乙的资料。。。。。。。。。。"})
    assert view(whole) == expected and len(joined) > 5
    assert all(view(events) == expected for events in joined)


def test_leaving_does_not_stop_the_run_and_everyone_sees_the_same(stage):
    async def play():
        stage.hold("模型1")
        runs = stage.runs()
        await runs.start("会话", "问题")
        await stage.at("模型1")
        leaving = runs.events("会话")
        assert (await anext(leaving))["state"] == "running"
        await leaving.aclose()
        both = [watch(runs), watch(runs)]
        await asyncio.sleep(0)
        stage.gates["模型1"].set()
        one, other = [await task for task in both]
        assert one == other and types(one) == ["snapshot", "text", "run_end"]
        (after,) = await collect(runs)
        assert (after["state"], after["answer"], after["run"]) == ("idle", "好", None)

    asyncio.run(play())


def test_only_one_run_per_session(stage):
    async def play():
        stage.hold("模型1")
        runs = stage.runs()
        await runs.start("会话", "问题")
        for again in (runs.start("会话", "又一个"), runs.resume("会话")):
            with pytest.raises(Conflict):
                await again
        await runs.start("别的会话", "不受影响")
        stage.gates["模型1"].set()
        await idle(runs)

    asyncio.run(play())
    assert [turn.question for turn in stage.sessions.load("会话")] == ["问题"] and last(stage, "别的会话").run


def test_errors_end_the_run_and_give_back_the_queue(stage):
    async def play():
        def fail(messages):
            raise RuntimeError("坏了")

        stage.respond = fail
        stage.hold("模型1")
        runs = stage.runs()
        await runs.start("会话", "问题")
        await stage.at("模型1")
        events = watch(runs)
        await runs.queue("会话", "排队")
        stage.gates["模型1"].set()
        end = (await events)[-1]
        assert (end["reason"], end["error"], end["queued"]) == ("error", "RuntimeError", ["排队"]) and not runs._active

    asyncio.run(play())
    assert len(stage.sessions.load("会话")) == 1


def test_writes_wait_for_a_decision(stage):
    async def play():
        stage.respond = script(says("", write("a.md", "甲", "1"), write("b.md", "乙", "2")), says("写好了"))
        runs = stage.runs()
        run = await runs.start("会话", "写文件")
        events = watch(runs)
        await asyncio.wait_for(runs._active["会话"].paused.wait(), 5)
        runs.steer("会话", run, "写完告诉我")  # 等确认时的插话先留着
        (snapshot,) = [event async for event in only_first(runs)]
        assert snapshot["state"] == "approval" and [(one["step"], one["number"]) for one in snapshot["approval"]] == [(0, 0), (0, 1)]
        assert snapshot["steers"] == ["写完告诉我"] and written() == {}
        with pytest.raises(Conflict):
            await runs.decide("会话", 0, 5, "once")
        with pytest.raises(Conflict):
            await runs.ask("会话", "没有人在场的提问")
        assert (await runs.decide("会话", 0, 0, "once"))["waiting"] == 1
        assert await runs.decide("会话", 0, 1, "deny") == {"run_id": run, "waiting": 0}
        return await events

    async def only_first(runs):
        events = runs.events("会话")
        yield await anext(events)
        await events.aclose()

    events = asyncio.run(play())
    assert written() == {"a.md": "甲"} and last(stage).run.answer == "写好了"
    assert types(events) == [
        "snapshot", "approval", "tool_start", "tool_end", "tool_start", "tool_end", "steer", "text", "run_end",
    ]  # fmt: skip
    assert len({event["run"] for event in events}) == 1 and [e["ok"] for e in events if e["type"] == "tool_end"] == [True, False]


def test_decisions_work_after_a_restart_and_a_new_question_skips_them(stage):
    async def play():
        stage.respond = script(says("", write("a.md", "甲", "1")), says("", write("b.md", "乙", "2")), says("写好了"), says("不写了"))
        runs = stage.runs()
        await runs.start("会话", "写文件")
        await asyncio.wait_for(runs._active["会话"].paused.wait(), 5)
        await runs.close()
        runs = stage.runs()
        ((snapshot),) = await collect(runs)
        assert snapshot["state"] == "idle" and len(snapshot["approval"]) == 1
        assert (await runs.decide("会话", 0, 0, "once"))["waiting"] == 0
        await asyncio.wait_for(runs._active["会话"].paused.wait(), 5)
        events = watch(runs)
        await asyncio.sleep(0)
        await runs.start("会话", "算了，问别的")
        await idle(runs)
        return await events

    events = asyncio.run(play())
    assert written() == {"a.md": "甲"}
    assert [event["reason"] for event in events if event["type"] == "run_end"][0] == "abandoned"
    assert [turn.question for turn in stage.sessions.load("会话")] == ["写文件", "算了，问别的"]


def test_asking_without_anyone_there_refuses_writes_and_stops_with_the_caller(stage):
    async def play():
        stage.respond = script(says("", write("a.md", "甲", "1")), says("写不了"), says("用不到"))
        runs = stage.runs()
        assert (await runs.ask("会话", "写文件")).answer == "写不了" and written() == {}
        stage.hold("模型3")
        asking = asyncio.create_task(runs.ask("会话", "再问"))
        await stage.at("模型3")
        asking.cancel()
        await asyncio.gather(asking, return_exceptions=True)
        assert not runs._active and last(stage).run is None
        stage.hold("模型3")
        asking = asyncio.create_task(runs.ask("会话", "又问"))
        await stage.at("模型3")
        await runs.stop("会话")  # 别的客户端停的
        with pytest.raises(Conflict):
            await asking

    asyncio.run(play())


def test_steering_counts_as_the_users_words(stage):
    """可以记进记忆，能搜到，也会出现在以前会话的原文里。"""
    remember = {"file": "user.md", "version": 0, "new": "- 不吃香菜", "quote": "我不吃香菜"}

    async def play():
        stage.respond = script(says("第一答"), says("", call("memory_write", json.dumps(remember), "1")), says("记住了"))
        stage.hold("模型1")
        runs = stage.runs()
        run = await runs.start("会话", "推荐一道菜")
        await stage.at("模型1")
        runs.steer("会话", run, "对了，我不吃香菜")
        stage.gates["模型1"].set()
        await idle(runs)

    asyncio.run(play())
    assert stage.memory.read("user.md") == ("- 不吃香菜", 1)
    (found,) = stage.sessions.search("香菜", 10)
    assert found.question == "推荐一道菜\n（中途补充）对了，我不吃香菜"


def compactor(messages, question, **policy):
    async def summarize(covered):
        return "摘要", {"input": 1, "cached": 0, "output": 1}

    limits = {"strategy": "lazy", "window": 10_000, "trigger": 0.3, "target": 0.2, "full_trigger": 0.5, "keep_steps": 0, "keep_rounds": 1}
    return Compactor(Compaction(**{**limits, **policy}), Store(":memory:"), messages, question, "", summarize)


def user(text):
    return {"role": "user", "content": text}


def test_a_summary_never_starts_in_the_middle_of_a_steered_question():
    old = [user("甲"), says("a" * 12_000), user(HEAD + "补充"), says("甲答")]
    messages = [*old, user("乙"), says("乙答"), user("丙")]
    assert asyncio.run(compactor(messages, 6, full_trigger=100).compact())["level"] == 2
    assert messages[0]["content"].startswith(SUMMARY_HEAD) and users(messages)[1:] == ["乙", "丙"]


def test_steering_is_kept_word_for_word_when_everything_is_summarized():
    long = "很长的资料" * 3000
    messages = [
        user("问题"), says("", look("甲", "1")), {"role": "tool", "tool_call_id": "1", "content": "短"},
        user(HEAD + "只要重点"), says("b" * 30_000, look("乙", "2")), {"role": "tool", "tool_call_id": "2", "content": long},
    ]  # fmt: skip
    context = compactor(messages, 0)
    assert asyncio.run(context.compact())["level"] == 3
    assert users(messages)[1:] == ["问题", HEAD + "只要重点"] and context.question == 1
    assert NOTE_HEAD not in users(messages)[1]
