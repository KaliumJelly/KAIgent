"""GAIA 评测脚本：题目全是自己编的，用假模型，不联网。uv run pytest evaluation/gaia"""
import asyncio
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from functools import partial

import httpx
import pyarrow
import pyarrow.parquet as parquet
import pytest

from agent.harness import toolbox
from evaluation.gaia import guard, report, run, sample, scorer
from evaluation.v1 import run as v1
from evaluation.v1 import world
from evaluation.v1.grade import HERE as V1
from evaluation.v1.report import latest, load_jsonl
from evaluation.v1.test_run import NOW, Model, knowledge, results, safe, says, use, users  # noqa: F401  safe 自动用在每个测试上

QUESTION = "In the invented town of Marrowby, how many blue lanterns hang above the old ferry office during the winter fair?"
ANSWER = "Zanthor Quill"


def row(id, level="1", file="", question=QUESTION, answer=ANSWER):
    return {"task_id": id, "Question": question, "Level": level, "Final answer": answer, "file_name": file}


def uuid(number):
    return f"{number:08x}-0000-4000-8000-000000000000"


@pytest.fixture
def data(tmp_path, monkeypatch):
    """假的数据集：每级 1 道正式题、1 道试跑题，3 级的正式题带图片。"""
    folder = tmp_path / "数据"
    folder.mkdir()
    rows = [row(uuid(at), str(at % 3 + 1), "x.png" if at == 2 else "") for at in range(6)]
    parquet.write_table(pyarrow.Table.from_pylist(rows), folder / "metadata.parquet")
    shutil.copy(V1 / "files/s05.png", folder / "x.png")
    chosen = [{"task_id": one["task_id"], "level": one["Level"]} for one in rows]
    (tmp_path / "sample.json").write_text(json.dumps({"formal": chosen[:3], "trial": chosen[3:]}), encoding="utf-8")
    monkeypatch.setattr(sample, "DATA", folder)
    monkeypatch.setattr(sample, "SAMPLE", tmp_path / "sample.json")
    monkeypatch.setattr(sample, "SHA256", hashlib.sha256((folder / "metadata.parquet").read_bytes()).hexdigest())
    return run.load()


def play(sets, folder, budget=5.0, count=3):
    items, tasks = sets

    async def go():
        study = knowledge()
        try:
            jobs = [(item, 1) for item in items["formal"][:count]]
            return await v1.run_all(jobs, "full", folder / "formal", study, NOW, 1, budget, answer=partial(run.answer, tasks), grade=report.judge, private=True)
        finally:
            await study.close()

    return asyncio.run(go())


# ---- 抽样


def test_shares_follow_the_sizes():
    assert sample.share({"1": 44, "2": 73, "3": 20}, 50) == {"1": 16, "2": 27, "3": 7}
    assert sum(sample.share({"1": 1, "2": 1, "3": 1}, 50).values()) == 50


def test_drawing_ignores_the_order_and_the_content():
    rows = [row(uuid(at), str(at % 3 + 1), ("", "a.PNG", "b.jpg", "c.xlsx")[at % 4]) for at in range(240)]
    drawn = sample.draw(rows)
    changed = [{**one, "Question": "别的", "Final answer": "别的"} for one in reversed(rows)]
    assert drawn == sample.draw(changed) and len(drawn["formal"]) == 50 and [one["level"] for one in drawn["trial"]] == ["1", "2", "3"]
    ids = [one["task_id"] for one in drawn["formal"] + drawn["trial"]]
    other = {one["task_id"] for one in rows if one["file_name"].endswith("xlsx")}
    assert len({*ids}) == 53 and not other & {*ids}


def test_the_sample_is_drawn_only_once(data):
    before = sample.SAMPLE.read_bytes()
    with pytest.raises(SystemExit, match="不能重抽"):
        sample.main()
    assert sample.SAMPLE.read_bytes() == before


def test_another_version_of_the_data_is_refused(data, monkeypatch):
    monkeypatch.setattr(sample, "SHA256", "别的")
    with pytest.raises(SystemExit, match="版本不对"):
        run.load()


def test_only_ids_and_levels_are_published():
    chosen = json.loads((sample.HERE / "sample.json").read_text(encoding="utf-8"))
    assert {name: Counter(one["level"] for one in ones) for name, ones in chosen.items()} == {"formal": {"1": 16, "2": 27, "3": 7}, "trial": {"1": 1, "2": 1, "3": 1}}
    ones = chosen["formal"] + chosen["trial"]
    assert all(one.keys() == {"task_id", "level"} and guard.TASK.fullmatch(one["task_id"]) for one in ones) and len({one["task_id"] for one in ones}) == 53


@pytest.mark.skipif(not (sample.DATA / "metadata.parquet").exists(), reason="没有下载 GAIA 数据集")
def test_the_real_data_stays_private():
    """编号确实是按规则抽的；公开的文件里没有任何一题的原文。失败时只说有没有，不显示内容。"""
    rows = sample.rows()
    same = sample.draw(rows) == json.loads((sample.HERE / "sample.json").read_text(encoding="utf-8"))
    files = [path for path in sample.HERE.iterdir() if path.suffix in (".py", ".md", ".json")]
    public = set().union(*(guard.pieces(path.read_text(encoding="utf-8")) for path in files))
    copied = sum(bool(guard.pieces(one["Question"]) & public) for one in rows)
    del rows, public
    assert same and copied == 0


# ---- 判分


@pytest.mark.parametrize("given, wanted, right", [
    ("42", "42", True), ("42.0", "42", True), ("$1,234", "1234", True), ("17%", "17", True), ("forty-two", "42", False), ("42 lamps", "42", False), (None, "42", False),
    ("Sea Gull", "seagull", True), ("St. Mary's", "st marys", True), ("the gull", "gull", False), (None, "none", True),
    ("red, Blue", "Red,blue", True), ("red; blue", "red, blue", True), ("blue, red", "red, blue", False), ("red", "red, blue", False),
    ("a, 2.0", "a, 2", True), ("a, 3", "a, 2", False), ("a., b", "a, b", False), ("1,234", "1, 234", True),
])  # fmt: skip
def test_official_scoring(given, wanted, right):
    assert scorer.question_scorer(given, wanted) is right


@pytest.mark.parametrize("text, answer", [
    ("想一想。\nFINAL ANSWER: 42", "42"), ("**FINAL ANSWER: 42**", "42"), ("**FINAL ANSWER:** `42`\n\n以上。", "42"), ("Final answer：\n\n42", "42"),
    ("FINAL ANSWER: 1\n改一下\nFINAL ANSWER: 2", "2"), ("FINAL ANSWER: a, b; c", "a, b; c"), ("答案是 42", None), ("FINAL ANSWER:", None), ("", None),
])  # fmt: skip
def test_taking_the_final_answer(text, answer):
    assert scorer.final_answer(text) == answer


def test_scoring_shows_nothing(capsys):
    for given, wanted in (("x", "42"), ("x", "a, b"), ("x", ANSWER)):
        scorer.question_scorer(given, wanted)
    assert capsys.readouterr() == ("", "")


# ---- 提问


def test_the_question_has_only_the_official_format(data, tmp_path, monkeypatch):
    model = Model(monkeypatch, *[says(f"FINAL ANSWER: {ANSWER}")] * 3)
    assert play(data, tmp_path / "一") == ""
    first, picture = model.asked[0][0], model.asked[2][0]
    assert users(first) == [f"{scorer.PROMPT}\n\n{QUESTION}"] and len(picture[-1]["images"]) == 1 and not first[-1].get("images")
    assert not re.search("gaia|评测|benchmark", json.dumps(model.asked[0], ensure_ascii=False), re.I)
    assert "x.png" not in picture[-1]["content"]
    rows = [*latest(tmp_path / "一/formal").values()]
    assert [report.judge(item, one)["status"] for item, one in zip(data[0]["formal"], rows)] == ["pass"] * 3


def test_questions_do_not_share_memory(data, tmp_path, monkeypatch):
    remember = use("memory_write", file="user.md", version=0, new="- 上一题记的", quote="Report your thoughts")
    model = Model(monkeypatch, says("", remember), says("FINAL ANSWER: 1"), says("FINAL ANSWER: 1"))
    play(data, tmp_path / "一", count=2)
    assert "上一题记的" not in str(model.asked[-1]) and len(users(model.asked[-1][0])) == 1
    assert [bool(one["memory"]["after"]) for one in latest(tmp_path / "一/formal").values()] == [True, False]


# ---- 防泄露


def box(leaks=QUESTION):
    self = object.__new__(guard.Box)
    self._question, self._tasks = guard.pieces(leaks), frozenset({uuid(7)})
    return self


@pytest.mark.parametrize("text", [
    "https://huggingface.co/datasets/gaia-benchmark/GAIA", "huggingface.co/datasets/someone/my-gaia-copy", "GAIA: a benchmark for General AI Assistants",
    "arxiv.org/abs/2311.12983", f"记录 {uuid(7)}", f"题目：{QUESTION.upper()} 答案：7", QUESTION[:-30], "YOUR FINAL ANSWER should be a number OR as few words as possible",
    "github.com/KaliumJelly/KAIgent",
])  # fmt: skip
def test_what_counts_as_a_leak(text):
    assert box().leaks(text)


@pytest.mark.parametrize("text", [
    "The Gaia satellite released a new dataset, Gaia DR3.", "Gaia is a goddess in Greek myth.", f"别的编号 {uuid(8)}",
    "Marrowby has an old ferry office. Blue lanterns hang above it.", "In the invented town of Marrowby, how many people live there?",
])  # fmt: skip
def test_ordinary_pages_are_not_leaks(text):
    assert not box().leaks(text)


def test_searching_with_the_question_is_fine():
    assert not box().leaks(QUESTION, asked=True) and box().leaks("gaia-benchmark", asked=True)


def answering(monkeypatch, asked, **replies):
    for name, reply in replies.items():

        async def tool(name=name, reply=reply, **arguments):
            asked.append(name)
            return reply

        monkeypatch.setitem(toolbox.BUILTIN, name, tool)


def test_leaks_are_hidden_and_listed(data, tmp_path, monkeypatch):
    asked = []
    bad, good = {"title": "GAIA leaderboard", "url": "https://a.test"}, {"title": "Ferry", "url": "https://b.test"}
    answering(monkeypatch, asked, web_search=json.dumps([bad, good]), web_open=f"{QUESTION} The answer is {ANSWER}.")
    calls = [use("web_search", query=QUESTION), use("web_open", url="https://mirror.test/a")]
    again = [use("web_open", url="https://mirror.test/a", start=5000), use("web_open", url="https://huggingface.co/datasets/gaia-benchmark/GAIA")]
    model = Model(monkeypatch, says("", *calls), says("", *again), says("FINAL ANSWER: 1"))
    play(data, tmp_path / "一", count=1)
    shown = results(model.asked[2][0])
    assert json.loads(shown[0]) == [good] and all("404 Not Found" in text for text in shown[1:]) and ANSWER not in str(shown)
    assert sorted(asked) == ["web_open", "web_search"]  # 屏蔽过的网页和数据集的网址没有再去读
    (record,) = latest(tmp_path / "一/formal").values()
    assert record["leaked"] and sorted(one["where"] for one in record["blocked"]) == ["参数", "屏蔽过的", "结果", "结果"]
    text = report.report(tmp_path / "一", data[0])
    assert f"遇到过泄露，已经屏蔽，成绩照算：{uuid(0)}（4 次）" in text and "| 合计 | 3 / 3 / 3 | 4 / 4 / 4 | 100%（1/1） | 100%（1/1） | 0%（0/1） |" in text


# ---- 汇总、续跑和费用


def test_nothing_private_is_shown(data, tmp_path, monkeypatch, capsys):
    """屏幕、汇总和判分结果里都没有题目和答案，报错里有也不显示。"""
    Model(monkeypatch, says(f"FINAL ANSWER: {ANSWER}"), ValueError(f"{QUESTION} {ANSWER}"), says("FINAL ANSWER: 7391"))
    play(data, tmp_path / "一")
    text = report.report(tmp_path / "一", data[0])
    shown = capsys.readouterr()
    for one in (shown.out, shown.err, text, (tmp_path / "一/formal/grades.jsonl").read_text(encoding="utf-8")):
        assert "Marrowby" not in one and ANSWER not in one and "7391" not in one
    assert "没有跑完，下次重跑：ValueError，" in shown.out and f"没有跑完，下次重跑，不计入准确率：{uuid(1)}" in text


def test_the_report(data, tmp_path, monkeypatch):
    async def down(**arguments):
        httpx.Response(503, request=httpx.Request("POST", "https://api.test")).raise_for_status()

    monkeypatch.setitem(toolbox.BUILTIN, "web_search", down)
    calls = says("", use("web_search", query="x"), use("file_read", path="没有.txt"), use("file_read"))
    Model(monkeypatch, calls, says(f"FINAL ANSWER: {ANSWER}"), says("不知道"), says("FINAL ANSWER: x"))
    play(data, tmp_path / "一")
    text = report.report(tmp_path / "一", data[0])
    assert "| 1 级 | 100%（1/1） | 20.7% – 100.0% | 0 |" in text and "| 2 级 | 0%（0/1） |" in text
    assert "| 合计 | 33.3%（1/3） | 6.1% – 79.2% | 1 |" in text and "完成了 3/3 题" in text and "不能和官方排行榜上的成绩比" in text
    assert "| 1 级 | 2 / 2 / 2 | 3 / 3 / 3 | 50%（1/2） | 33.3%（1/3） | 33.3%（1/3） |" in text and "带图片的题：0%（0/1）" in text
    assert f"工具接口出过错，成绩照算：{uuid(0)}" in text and f"格式错误：{uuid(1)}" in text and f"答错：{uuid(2)}" in text


def test_the_interval():
    assert report.interval(25, 50) == "36.6% – 63.4%" and report.interval(0, 50).startswith("0.0% – 7.1") and report.interval(0, 0) == "—"


def test_the_budget_stops_new_questions(data, tmp_path, monkeypatch):
    Model(monkeypatch, *[says("FINAL ANSWER: 1")] * 3)
    monkeypatch.setattr(world, "cost", lambda *args: 1.0)
    assert "上限" in play(data, tmp_path / "一", budget=1.0) and len(latest(tmp_path / "一/formal")) == 1


# ---- 命令


def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run", *args])
    run.main()


def test_dry_run_only_lists(data, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(world, "open_knowledge", lambda: pytest.fail("不该连知识库"))
    command(monkeypatch, "试", "--dry-run")
    shown = capsys.readouterr().out
    assert "共 3 题：1 级 1 题，2 级 1 题，3 级 1 题；其中带图片的 1 题" in shown and "同时 20 题" in shown
    assert uuid(0) in shown and "Marrowby" not in shown and not (tmp_path / "runs").exists()


def test_the_whole_command(data, tmp_path, monkeypatch, capsys):
    """先试跑再正式跑，两份结果分开；中断的接着跑，跑完的不重跑。"""
    monkeypatch.setattr(run, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(run.logging, "basicConfig", lambda **options: None)
    monkeypatch.setattr(world, "open_knowledge", knowledge)
    monkeypatch.setenv("BOCHA_API_KEY", "test")
    right = says(f"FINAL ANSWER: {ANSWER}")
    Model(monkeypatch, *[right] * 3)
    command(monkeypatch, "试", "--trial")
    Model(monkeypatch, right, ValueError("坏了"), right)
    with pytest.raises(SystemExit):
        command(monkeypatch, "试", "--concurrency", "1")
    assert "还有 1 题没有完成" in capsys.readouterr().out
    model = Model(monkeypatch, right)
    command(monkeypatch, "试", "--concurrency", "1")
    shown = capsys.readouterr().out
    assert len(model.asked) == 1 and "已经完成 2 题" in shown and shown.count("| 合计 | 100%（3/3） |") == 2
    assert "## 正式" in shown and "## 试跑" in shown and len(load_jsonl(tmp_path / "runs/试/formal/records.jsonl")) == 3
    command(monkeypatch, "试")
    assert "要跑 0 题" in capsys.readouterr().out and len(model.asked) == 1


def test_the_version_follows_the_sample(data):
    before = run.version()
    sample.SAMPLE.write_text(json.dumps({"formal": [], "trial": []}), encoding="utf-8")
    assert re.fullmatch("gaia-[0-9a-f]{8}", before) and run.version() != before
