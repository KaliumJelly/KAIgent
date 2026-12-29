import asyncio
import json
import sqlite3

import pytest

from agent.harness import prompts, runner
from agent.harness.compaction import ARCHIVE_ID, HISTORY_READ, NOTE_HEAD, SUMMARY_HEAD, Compaction, Compactor, _message_tokens, estimate_tokens
from agent.harness.store import Store
from agent.harness.tools.page import PAGE_CHARS
from agent.llm import client as llm
from tests.test_loop import FakeToolbox, call, model, says  # noqa: F401  model 是 fixture


def asked(name, text):
    return {"role": "user", "content": f"{name}{text}"}


def turn(name, result, arguments="{}"):
    """一个答完的问题：提问、调用一次工具、回答。"""
    return [
        asked(name, "的问题"),
        {**says("", call("web_open", arguments, id=name)), "reasoning_content": f"{name}的思考"},
        {"role": "tool", "tool_call_id": name, "content": result},
        {**says(f"{name}的回答"), "reasoning_content": f"{name}的总结"},
    ]


async def no_summary(messages):
    raise AssertionError("这里不应该写摘要")


def compactor(messages, question=None, store=None, summarize=no_summary, **policy):
    """默认窗口 1 万，只在 7000 时做一级压缩。"""
    question = len(messages) - 1 if question is None else question
    limits = {"trigger": 0.7, "full_trigger": 100, "keep_steps": 0}
    policy = Compaction(**{"strategy": "lazy", "window": 10_000, **limits, **policy})
    return Compactor(policy, store or Store(":memory:"), messages, question, "", summarize)


def compact(context, **options):
    return asyncio.run(context.compact(**options))


def results(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def folded(messages):
    return [content.startswith(NOTE_HEAD) for content in results(messages)]


def archived_id(note):
    return ARCHIVE_ID.findall(note)[-1]


def three_turns():
    # 每个结果约 3000 token。
    return [*turn("甲", "a" * 10_000), *turn("乙", "b" * 10_000), *turn("丙", "c" * 10_000), asked("丁", "的问题")]


def test_nothing_happens_below_the_threshold():
    messages = three_turns()
    before = list(messages)
    assert compact(compactor(messages, window=100_000)) is None
    assert messages == before


def test_everything_but_the_latest_steps_is_folded_at_once():
    messages = three_turns()
    # 回答也算一步，最近两步里只有丙的结果
    done = compact(compactor(messages, keep_steps=2))
    assert folded(messages) == [True, True, False]
    assert (done["level"], done["folded"], done["summary_usage"]) == (1, 2, []) and done["after"] < 7000 < done["before"]


def test_latest_steps_are_folded_when_still_too_long():
    messages = three_turns()
    compact(compactor(messages, keep_steps=2, trigger=0.2))
    assert folded(messages) == [True] * 3


def test_questions_answers_and_calls_are_kept_but_old_reasoning_is_dropped():
    messages = three_turns()
    before = list(messages)
    compact(compactor(messages))
    assert folded(messages) == [True] * 3
    for old, new in zip(before, messages, strict=True):
        assert not new.get("reasoning_content")
        if old["role"] != "tool":
            assert without_ids(new) == without_ids({key: value for key, value in old.items() if key != "reasoning_content"})


def without_ids(message):
    calls = [{**call, "id": None} for call in message.get("tool_calls") or []]
    return {**message, "tool_call_id": None, "tool_calls": calls}


def call_ids(messages):
    """每个工具调用后面紧跟着自己的结果，返回全部编号。"""
    found = []
    for index, message in enumerate(messages):
        ids = [c["id"] for c in message.get("tool_calls") or []]
        assert [m.get("tool_call_id") for m in messages[index + 1 : index + 1 + len(ids)]] == ids
        found += ids
    assert len(set(found)) == len(found) == len(results(messages))
    return found


def parallel_turn(reasoning="想一想"):
    return [
        asked("戊", "的问题"),
        {**says("", call("web_open", id="1"), call("web_open", id="2")), "reasoning_content": reasoning},
        {"role": "tool", "tool_call_id": "1", "content": "一" * 3000},
        {"role": "tool", "tool_call_id": "2", "content": "二" * 3000},
        says("戊的回答"),
    ]


def test_call_ids_change_together_when_old_reasoning_is_dropped():
    # 前面一轮没有思考内容，编号不换；当前问题也不换
    messages = [*parallel_turn(""), *turn("甲", "a" * 3000), *parallel_turn(), asked("现在", "的问题")]
    messages[1]["tool_calls"] = [{**c, "id": f"旧{c['id']}"} for c in messages[1]["tool_calls"]]
    for message in messages[2:4]:
        message["tool_call_id"] = "旧" + message["tool_call_id"]
    now = [{**says("", call("web_open", id="9")), "reasoning_content": "当前的思考"}, {"role": "tool", "tool_call_id": "9", "content": "新"}]
    before = [*messages, *now]
    original = json.dumps(before)
    context = compactor(messages, strategy="aggressive", window=1_000_000)
    context.add(*now)
    compact(context)
    ids = call_ids(messages)
    assert ids[:2] == ["旧1", "旧2"] and ids[-1] == "9" and messages[-2] == now[0]
    assert not {"甲", "1", "2"} & set(ids)
    assert json.dumps(before) == original
    # 折叠说明按各自的结果写，落盘的原文按编号读得回来
    for content, char in zip(results(messages)[:5], "一二a一二", strict=True):
        assert content.startswith(NOTE_HEAD) and context.read(archived_id(content)).startswith(char * 3000)
    # 再压缩一次，编号不再变
    compact(context, force=True)
    assert call_ids(messages) == ids


def test_nothing_is_renamed_without_compaction():
    messages = [*parallel_turn(), asked("现在", "的问题")]
    before = json.dumps(messages)
    assert compact(compactor(messages, strategy="none", window=10)) is None and json.dumps(messages) == before


def test_history_given_by_the_caller_is_not_modified():
    history = three_turns()
    original = json.dumps(history)
    compact(compactor(list(history)))
    assert json.dumps(history) == original


def test_unread_results_and_current_reasoning_are_protected():
    messages = [
        asked("甲", "的问题"),
        {**says("", call("web_open", id="1")), "reasoning_content": "先打开第一页"},
        {"role": "tool", "tool_call_id": "1", "content": "a" * 3000},
        {**says("", call("web_open", id="2"), call("web_open", id="3")), "reasoning_content": "再打开两页"},
        {"role": "tool", "tool_call_id": "2", "content": "b" * 3000},
        {"role": "tool", "tool_call_id": "3", "content": "c" * 3000},
    ]
    compact(compactor(messages, question=0, window=1000))
    assert folded(messages) == [True, False, False]
    assert messages[1]["reasoning_content"] == "先打开第一页"


def test_aggressive_folds_every_finished_question():
    messages = three_turns()
    compact(compactor(messages, strategy="aggressive", window=1_000_000))
    assert folded(messages) == [True] * 3


def test_aggressive_keeps_long_results_while_answering():
    messages = [asked("甲", "的问题")]
    context = compactor(messages, question=0, strategy="aggressive", window=1_000_000, keep_steps=0)
    for step in ("1", "2", "3"):
        context.add(says("", call("web_open", id=step)), {"role": "tool", "tool_call_id": step, "content": "长" * 9000})
    assert compact(context) is None and folded(messages) == [False] * 3


def test_none_never_folds_and_offers_no_history_tool():
    messages = three_turns()
    context = compactor(messages, strategy="none", window=10)
    assert compact(context) is None and context.schemas == [] and context.overflowed
    assert folded(messages) == [False] * 3


def test_folding_twice_changes_nothing_more():
    messages = three_turns()
    context = compactor(messages)
    compact(context)
    once = list(messages)
    assert compact(context) is None and messages == once


def test_original_can_be_read_back_in_parts():
    original = "".join(str(i % 10) for i in range(PAGE_CHARS + 500))
    messages = [*turn("甲", original), asked("乙", "的问题")]
    context = compactor(messages, window=1000)
    compact(context)
    id = archived_id(results(messages)[0])
    first, second = context.read(id), context.read(id, PAGE_CHARS)
    assert first.startswith(original[:PAGE_CHARS]) and f"start={PAGE_CHARS}" in first
    assert second.startswith(original[PAGE_CHARS:] + "\n")


def test_other_conversations_cannot_be_read():
    store = Store(":memory:")
    theirs = [*turn("甲", "x" * 5000), asked("乙", "的问题")]
    compact(compactor(theirs, store=store, window=1000))
    ours = compactor([asked("丙", "的问题")], store=store)
    with pytest.raises(ValueError, match="没有这个归档"):
        ours.read(archived_id(results(theirs)[0]))


def test_result_read_back_points_to_the_first_original():
    messages = [*turn("甲", "x" * 5000), asked("乙", "的问题")]
    context = compactor(messages, window=1000)
    compact(context)
    id = archived_id(results(messages)[0])
    context.add(says("", call("history_read", json.dumps({"id": id}), id="再读")))
    context.add({"role": "tool", "tool_call_id": "再读", "content": context.read(id)})
    context.add_reply(says("答案"), {"input": 3000, "output": 10})
    compact(context)
    assert [archived_id(content) for content in results(messages)] == [id, id]


def test_result_is_kept_when_the_original_cannot_be_saved(monkeypatch):
    store = Store(":memory:")

    def fail(*args):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(store, "save", fail)
    messages = three_turns()
    compact(compactor(messages, store=store))
    assert folded(messages) == [False] * 3


def test_short_results_are_not_folded():
    messages = [*turn("甲", "没有找到结果"), asked("乙", "的问题")]
    compact(compactor(messages, window=1))
    assert results(messages) == ["没有找到结果"]


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ([{"title": "标题", "url": "https://a.com", "text": "字" * 900}], "- 标题，https://a.com"),
        ({"results": [{"id": "书.md#3", "source": "书.md", "heading": "第一章", "text": "字" * 900}]}, "- 第一章，书.md#3"),
        ({"source": "书.md", "heading": "第二章", "first_id": "书.md#4", "last_id": "书.md#6", "text": "字" * 900}, "- 第二章，书.md#4 到 书.md#6"),
    ],
)
def test_note_lists_titles_and_sources(result, expected):
    messages = [*turn("甲", json.dumps(result, ensure_ascii=False)), asked("乙", "的问题")]
    compact(compactor(messages, window=1))
    note = results(messages)[0]
    assert expected in note and "只是目录" in note and "字字" not in note


def test_note_keeps_document_ids_and_openings():
    hits = [{"docid": str(70 + n), "score": 9.5, "snippet": f"---\ntitle: 第{n}篇\n---\n" + "字" * 900} for n in range(5)]
    messages = [*turn("甲", json.dumps(hits)), asked("乙", "的问题")]
    context = compactor(messages, window=1)
    compact(context)
    note = results(messages)[0]
    assert all(f"- {70 + n}：--- title: 第{n}篇 --- 字" in note for n in range(5)) and "共 5 条" in note
    assert len(note) < 1000 and "字" * 121 not in note
    assert context.read(archived_id(note)).startswith(json.dumps(hits)[:1000])


def test_plain_text_note_keeps_the_opening():
    messages = [*turn("甲", "页面标题\n\n正文" + "字" * 3000), asked("乙", "的问题")]
    compact(compactor(messages, window=1000))
    assert "其余在原文里：页面标题 正文" in results(messages)[0]


def test_store_survives_a_restart(tmp_path):
    id = Store(tmp_path / "data" / "a.db").save("web_open", "{}", "原文")
    assert Store(tmp_path / "data" / "a.db").load(id) == "原文"


def test_token_estimate():
    assert estimate_tokens("a" * 100) == 30 and estimate_tokens("字" * 100) == 60


def english(name, chars=10_000):
    return turn(name, "word " * (chars // 5))


def test_real_length_is_carried_into_the_next_question():
    # 英文实际只有估算的 0.75 倍
    messages = [*english("a"), *english("b"), asked("c", "?")]
    first = compactor(messages, window=1_000_000)
    real = round(first.tokens * 0.75)
    first.add_reply(says("answer"), {"input": real, "output": 60})
    assert first.tokens == real + 60 and first.scale == pytest.approx(0.75, abs=0.02)
    messages.append(asked("d", "?"))
    second = Compactor(Compaction("lazy"), Store(":memory:"), messages, len(messages) - 1, "", no_summary, first.scale)
    assert 0 < second.tokens - (real + 60) < 100
    # 不传比例时，和以前一样按固定系数估
    assert compactor(messages, window=1_000_000).tokens > 1.2 * real


def test_length_after_folding_follows_the_real_scale_and_never_drops_below_the_prefix():
    messages = [asked("a", "?")]
    context = Compactor(Compaction("lazy", window=20_000, trigger=0.5, keep_steps=0), Store(":memory:"), messages, 0, "p" * 1000, no_summary)
    folds = []
    for step in map(str, range(40)):
        context.add(says("", call("web_open", id=step)), {"role": "tool", "tool_call_id": step, "content": "word " * 1200})
        done = compact(context)
        # 接口报告的真实长度，始终是同一份内容估算值的 0.6 倍
        real = 0.6 * (300 + sum(map(_message_tokens, messages)))
        if done:
            folds.append(done["after"])
            if len(folds) > 1:
                assert done["after"] == pytest.approx(real, rel=0.02)
        assert context.tokens >= 0.6 * 300
        context.add_reply(says("继续"), {"input": round(real), "output": 30})
    assert len(folds) > 3


@pytest.mark.parametrize("used", [0, 1, 1_000_000])
def test_implausible_usage_is_ignored(used):
    context = compactor([asked("a", "?")], question=0)
    context.add_reply(says("answer"), {"input": used, "output": 0})
    assert context.scale == 1.0 and context.tokens > 0


def summarizer(text="摘要正文"):
    seen = []

    async def summarize(messages):
        seen.append(list(messages))
        return text, {"input": 100, "cached": 90, "output": 10}

    return summarize, seen


def chat(count):
    """没有工具结果的纯问答，每轮约 1100 token。"""
    return [m for i in range(count) for m in (asked(f"第{i}问", "字" * 850), says(f"第{i}答" + "字" * 850))]


def test_old_rounds_become_a_summary_and_recent_rounds_stay():
    messages = [*chat(8), asked("现在", "的问题")]
    recent = messages[10:]
    summarize, seen = summarizer()
    context = compactor(messages, summarize=summarize, full_trigger=0.8)
    done = compact(context)
    assert done["level"] == 2 and done["summary_usage"] == [{"input": 100, "cached": 90, "output": 10}]
    assert messages[0]["role"] == "user" and messages[0]["content"].startswith(SUMMARY_HEAD) and "摘要正文" in messages[0]["content"]
    assert messages[1:] == recent
    assert len(seen[0]) == 11 and "正在回答的问题" not in seen[0][-1]["content"]
    original = context.read(archived_id(messages[0]["content"]))
    assert "用户：第0问" in original and "助手：第4答" in original and "第5问" not in original


def test_only_as_many_old_rounds_as_needed_are_summarized():
    messages = [*chat(40), asked("现在", "的问题")]
    summarize, seen = summarizer("字" * 3000)
    context = compactor(messages, summarize=summarize, window=60_000, target=0.5)
    before = context.tokens
    done = compact(context)
    assert before > 42_000 and 28_000 < done["after"] <= 30_000
    # 压掉一半左右就停，不是只留三轮；下一次检查不会马上再压
    assert 20 < sum(m["content"].startswith("第") and m["role"] == "user" for m in messages) < 30
    assert compact(context) is None and len(seen) == 1


def test_previous_summary_is_merged_into_the_next_one():
    messages = [*chat(8), asked("现在", "的问题")]
    store = Store(":memory:")
    summarize, seen = summarizer()
    compact(compactor(messages, store=store, summarize=summarize))
    messages += [says("答"), *chat(6), asked("后来", "的问题")]
    context = compactor(messages, store=store, summarize=summarize)
    compact(context)
    assert seen[1][0]["content"].startswith(SUMMARY_HEAD)
    assert sum(m["content"].startswith(SUMMARY_HEAD) for m in messages) == 1
    # 从新摘要的原文里，还能找到上一份摘要的原文
    outer = context.read(archived_id(messages[0]["content"]))
    context.add(says("", call("history_read", id="读")), {"role": "tool", "tool_call_id": "读", "content": outer})
    assert "第0问" in context.read(archived_id(outer))


def test_everything_becomes_a_summary_when_one_round_is_too_long():
    messages = [*chat(1), asked("现在", "的问题"), says("", call("web_open", id="1"), call("web_open", id="2"))]
    summarize, seen = summarizer("已经查到甲")
    context = compactor(messages, question=2, summarize=summarize, full_trigger=0.8)
    context.add(*({"role": "tool", "tool_call_id": id, "content": id + "页" * 9000} for id in "12"))
    done = compact(context)
    assert (done["level"], len(messages)) == (3, 2) and done["after"] < 1000
    assert "已经查到甲" in messages[0]["content"] and messages[1] == asked("现在", "的问题")
    # 写摘要的模型看得到还没读过的原文，要求里也包括正在回答的问题
    assert seen[0][-2]["content"].startswith("2页") and "正在回答的问题" in seen[0][-1]["content"]
    # 先读对话原文，再按里面的 id 读工具结果
    transcript = context.read(archived_id(messages[0]["content"]))
    context.add(says("", call("history_read", id="读")), {"role": "tool", "tool_call_id": "读", "content": transcript})
    assert [context.read(id)[0] for id in ARCHIVE_ID.findall(transcript)] == ["1", "2"]


def test_unread_results_are_kept_when_they_fit():
    messages = [*chat(1), asked("现在", "的问题")]
    summarize, seen = summarizer()
    context = compactor(messages, question=2, summarize=summarize, full_trigger=0.8)
    for id in "123":
        context.add(says("想" * 5000, call("web_open", id=id)), {"role": "tool", "tool_call_id": id, "content": id + "页" * 5000})
    assert compact(context)["level"] == 3
    assert [m["role"] for m in messages] == ["user", "user", "assistant", "tool"]
    assert messages[1] == asked("现在", "的问题") and messages[3]["content"] == "3" + "页" * 5000
    assert all(not m["content"].startswith("3") for m in seen[0])


def test_ids_quoted_by_the_summary_can_be_read():
    store = Store(":memory:")
    id = store.save("web_open", "{}", "原文内容")
    messages = [{"role": "user", "content": f"{SUMMARY_HEAD} 出处见手册（归档 id {id}）"}, asked("现在", "的问题")]
    assert compactor(messages, store=store).read(id).startswith("原文内容")


def test_only_one_summary_is_written_when_old_rounds_are_not_the_problem():
    messages = [*chat(5), asked("现在", "的问题"), says("", call("web_open", id="1"))]
    summarize, seen = summarizer()
    context = compactor(messages, question=10, summarize=summarize, window=20_000, full_trigger=0.8)
    context.add({"role": "tool", "tool_call_id": "1", "content": "页" * 30_000})
    assert compact(context)["level"] == 3 and len(seen) == 1


def test_later_levels_are_skipped_when_folding_is_enough():
    messages = [*three_turns()[:-1], *chat(4), asked("现在", "的问题")]
    assert compact(compactor(messages, full_trigger=0.8))["level"] == 1


def test_conversation_is_kept_when_the_summary_fails():
    tried = []

    async def fail(messages):
        tried.append(1)
        raise RuntimeError("断开了")

    messages = [*chat(8), asked("现在", "的问题")]
    before = list(messages)
    context = compactor(messages, summarize=fail, full_trigger=0.8)
    assert compact(context) is None and compact(context) is None
    assert messages == before and tried == [1]


def test_forced_compaction_ignores_thresholds_and_does_nothing_twice():
    messages = [*turn("甲", "a" * 5000), *chat(4)]
    summarize, seen = summarizer()
    context = compactor(messages, question=len(messages), summarize=summarize, window=1_000_000, keep_steps=3)
    assert compact(context) is None
    assert compact(context, force=True)["level"] == 2 and len(messages) == 7
    assert compact(context, force=True) is None and len(seen) == 1


def run(question, lookup, history=None, **policy):
    return asyncio.run(
        runner.run_agent(question, FakeToolbox(lookup), history, compaction=Compaction(**{"window": 100_000, **policy}))
    )


def test_agent_reads_back_what_was_folded(model):  # noqa: F811
    async def lookup():
        return "开头" + "无关" * 5000 + "暗号是芝麻"

    def respond(messages, allow_tools):
        last = messages[-1]
        if last["role"] == "tool" and last["content"].startswith("开头"):
            return says("第一答") if "芝麻" in last["content"] else says(last["content"][-5:])
        if last["content"] == "第一问":
            return says("", call("lookup", id="1"))
        if last["content"] == "第二问":
            note = next(m["content"] for m in messages if m["role"] == "tool")
            assert note.startswith(NOTE_HEAD) and "芝麻" not in note
            return says("", call("history_read", json.dumps({"id": archived_id(note), "start": 10_000}), id="2"))
        return says("芝麻" if "芝麻" in last["content"] else "没找到")

    model(respond)
    first = run("第一问", lookup, strategy="aggressive")
    second = run("第二问", lookup, first.messages, strategy="aggressive")
    assert (first.answer, second.answer) == ("第一答", "芝麻")
    assert second.steps[0]["compacted"]["folded"] == 1
    assert first.steps[0]["tool_calls"][0]["result"].endswith("芝麻")  # 运行记录里仍是原文


def test_finished_questions_are_folded_by_default(model):  # noqa: F811
    async def lookup():
        return "资料" * 1000

    model(lambda messages, allow_tools: says("", call("lookup")) if messages[-1]["content"] == "第一问" else says("回答"))
    second = run("第二问", lookup, run("第一问", lookup).messages)
    assert folded(second.messages) == [True]


def test_context_limit_makes_the_agent_answer(model):  # noqa: F811
    async def lookup():
        return "资料" * 1000

    seen = model(lambda messages, allow_tools: says("", call("lookup")) if allow_tools else says("根据已有资料回答"))
    result = run("问题", lookup, strategy="none", window=2200)
    assert (result.answer, result.stop_reason, len(result.steps)) == ("根据已有资料回答", "context_limit", 2)
    assert not seen[-1][1]
    assert seen[-1][0][-1]["content"] == prompts.LIMIT_NOTICES["context_limit"]
    assert prompts.LIMIT_NOTICES["context_limit"] not in [m["content"] for m in result.messages]  # 不带进下一个问题


def test_compact_command(model):  # noqa: F811
    replies = iter([says("", call("lookup")), says("这是摘要")])
    seen = model(lambda messages, allow_tools: next(replies))
    history = chat(5)
    result = run("/compact", None, history)
    # 第一次去调用工具了，禁用工具再要求一次
    assert [allow_tools for _, allow_tools in seen] == [True, False]
    assert result.stop_reason == "compact" and result.answer.startswith("已压缩")
    assert "这是摘要" in result.messages[0]["content"] and result.messages[1:] == history[4:] and len(history) == 10
    assert run("/compact", None, result.messages).answer == "没有可以压缩的内容。"


def test_compact_command_reports_a_failed_summary(model):  # noqa: F811
    def fail(messages, allow_tools):
        raise RuntimeError("断开了")

    model(fail)
    result = run("/compact", None, chat(5))
    assert "没有写成摘要" in result.answer and result.messages == chat(5)


def test_summary_requests_offer_the_same_tools_as_normal_ones(monkeypatch):
    """系统提示词和工具说明都和平时一样，写摘要时才能用上前面的缓存。"""
    requests = []

    async def complete(messages, schemas, allow_tools, on_event=lambda event: None, thinking=None):
        requests.append((messages[0], [schema["function"]["name"] for schema in schemas]))
        return says("好"), "stop", {"input": 1, "output": 1}, 0.0

    monkeypatch.setattr(llm, "complete", complete)
    history = [message for number in range(6) for message in (asked(f"第{number}问", ""), says("答"))]
    run("新的问题", None, history)
    assert run("/compact", None, history).stop_reason == "compact"
    assert len(requests) == 2 and requests[0] == requests[1] and HISTORY_READ in requests[0][1]
