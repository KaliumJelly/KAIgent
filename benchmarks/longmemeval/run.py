"""用 LongMemEval 测长期记忆：把每题的历史对话导入一份独立的数据库，再用 KAIgent 正式的记忆和搜索回答。

先检查，不调用模型：
  uv run python -m benchmarks.longmemeval.run 名称 --types multi-session,knowledge-update --each 1 --dry-run
正式运行去掉 --dry-run；中断后用同一条命令继续，整理过的会话和答完的题不会重做。

三组：
- memory：按日期逐个导入历史会话，每个会话导入后自动整理一次长期记忆，最后开新会话提问。
- search：同样的提示词和工具，但是不整理，长期记忆是空的，只能搜索历史。
- full：不用记忆，全部历史放进官方的答题提示词，只请求一次。

默认只能用调试题，出成绩的题要写 --split report（100 题）或 report200（再补 100 题）。屏幕上只有题号和数字；题目、答案和对话只在 datasets/ 和 runs/ 里。
整理结果保存在 runs/<名称>/memory/<题号>/，只改了搜索或答题时，用 --memory-from 旧名称 直接复用。
"""
from __future__ import annotations

import argparse
import asyncio
import contextvars
import json
import logging
import os
import re
import shutil
import signal
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from contextlib import closing
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent import settings
from agent.harness import chat, prompts, runner, tidy
from agent.harness.compaction import HISTORY_READ, estimate_tokens
from agent.harness.history import HISTORY_SEARCH, TURN_ID
from agent.harness.memory import Memory
from agent.harness.sessions import MAX_ATTEMPTS, Sessions
from agent.harness.store import Store
from agent.harness.toolbox import Toolbox
from agent.llm import client as llm
from benchmarks.browsecomp_plus import formal
from benchmarks.browsecomp_plus import run as running
from benchmarks.browsecomp_plus.formal import Cell, Control, Screen, Stopped, clock, pad
from benchmarks.browsecomp_plus.judge import cost
from benchmarks.browsecomp_plus.run import Recorder, append, load_jsonl, share
from benchmarks.longmemeval import judge as judging
from benchmarks.longmemeval.retrieval import (
    DATA, by_date, import_id, import_session, load_history, parse_date, report200, split, unanswerable,
)  # fmt: skip

RUNS = Path(__file__).parent / "runs"
MODES = {"memory": "整理 + 搜索", "search": "只用搜索", "full": "全部历史"}
MAX_REQUESTS = 30  # 每次整理、每道题各自最多请求几次
JUDGES = 2
USAGE = ("input", "cached", "output")

# 官方 src/generation/run_generation.py 里直接给全部历史时的提示词，MIT License，Copyright (c) 2024 Di Wu。
FULL_PROMPT = (
    "I will give you several history chats between you and a user. Please answer the question based on the relevant chat history."
    "\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer:"
)
FULL_SESSION = "\n### Session {}:\nSession Date: {}\nSession Content:\n{}\n"
# 评测时没有网页、论文和知识库，系统提示词里去掉说到它们的几行，其余和正式的一样。
RESEARCH = ("web_search", "先查再答", "逐项查", "换个工具")


class NoTools(Toolbox):
    async def schemas(self) -> list[dict[str, Any]]:
        return []


class Space:
    """一道题自己的数据库、长期记忆和日期，和 data/ 里的正式数据完全分开。"""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.database = folder / "kaigent.db"
        self.sessions, self.store = Sessions(self.database), Store(self.database)
        self.memory = Memory(folder / "memory", self.database)
        self.today = date.today()

    def close(self) -> None:
        self.sessions._db.close()
        self.store._db.close()

    def forget_failures(self) -> None:
        """没有整理成的，当作没试过。"""
        self.sessions._change("DELETE FROM tidied WHERE result IS NULL")

    def failures(self) -> int:
        return self.sessions._query("SELECT count(*) FROM tidied WHERE result IS NULL")[0][0]

    def remembered(self) -> tuple[int, int, set[str]]:
        """现在记了几份、多少 token，以及哪些会话写过记忆。"""
        self.memory.versions()  # 没有写过时，先建好表
        texts = [self.memory.read(file)[0] for file in self.memory.files()]
        with closing(sqlite3.connect(self.database)) as db:
            sources = {id for (id,) in db.execute("SELECT DISTINCT session_id FROM memory_versions")}
        return len(texts), sum(map(estimate_tokens, texts)), sources


_space: contextvars.ContextVar[Space] = contextvars.ContextVar("space")


def isolate(complete: Any = None) -> None:
    """只在这个进程里，让正式代码使用当前这道题的数据库、记忆和日期，并换成评测用的模型。"""
    prompt = "".join(line for line in prompts.SYSTEM_PROMPT.splitlines(True) if not any(word in line for word in RESEARCH))
    rule = prompts.LANGUAGE_RULE
    running.use_gateway(complete)
    prompts.SYSTEM_PROMPT, prompts.LANGUAGE_RULE = prompt, rule
    today = SimpleNamespace(date=SimpleNamespace(today=lambda: _space.get().today))
    prompts.datetime = chat.datetime = today
    runner.default_store = chat.default_store = lambda: _space.get().store
    chat.default_sessions = tidy.default_sessions = lambda: _space.get().sessions
    chat.default_memory = tidy.default_memory = lambda: _space.get().memory
    settings.MEMORY_TIDY = True
    tidy.TIMEOUT_S = None  # 等额度的时间也会算进去，所以不限时；单次请求仍然有超时


class Board(Control):
    """进度里另外显示各组答完几题、判对和判错几题。"""

    units, hint = ("步", "题"), "按 Ctrl+C 停下，再运行同一条命令接着跑"

    def __init__(self, *args: Any):
        super().__init__(*args)
        self.verdicts: dict[str, Counter[bool]] = {mode: Counter() for mode in self.names}

    def status(self) -> list[str]:
        lines = []
        for mode, name in self.names.items():
            states = [cell.state for (group, _), cell in self.cells.items() if group == mode]
            right, wrong = self.verdicts[mode][True], self.verdicts[mode][False]
            lines.append(f"{name}：答完 {states.count('完成')}/{len(states)}，判对 {right}，判错 {wrong}")
        return lines


def new_recorder(id: str) -> Recorder:
    recorder = Recorder(id, SimpleNamespace(most_repeated=0), MAX_REQUESTS, max_context=None)
    running._recorder.set(recorder)
    return recorder


def usage(recorder: Recorder) -> dict[str, int]:
    return {"requests": len(recorder.requests), **{key: sum(r[key] for r in recorder.requests) for key in USAGE}}


async def build_memory(item: dict[str, Any], folder: Path, control: Control, cell: Cell) -> None:
    """从早到晚导入会话，每导入一个就整理一次。整理过的跳过。"""
    log, space = folder / "tidy.jsonl", Space(folder)
    _space.set(space)
    try:
        space.forget_failures()
        done = {row["index"] for row in load_jsonl(log) if not row["stopped"]}
        for index in by_date(item):
            import_session(space.sessions, item, index)
            if index in done:
                continue
            space.today = parse_date(item["haystack_dates"][index]).date()
            recorder, started = new_recorder(f"{item['question_id']}/{index}"), time.perf_counter()
            for _ in range(MAX_ATTEMPTS):
                await tidy.tidy()  # 出错时不会抛出来，留到下次再试
                if control.reason or not space.failures():
                    break
            failed = space.failures()
            # 接口出错或者要停下来时，这个会话下次重新整理；其他原因和正式使用时一样，试够次数就放弃。
            stopped = bool(failed and (control.reason or recorder.errors))
            files, tokens, _ = space.remembered()
            append(log, {
                "index": index, "stopped": stopped, "failed_turns": failed, **usage(recorder),
                "seconds": round(time.perf_counter() - started - recorder.waited, 1), "files": files, "memory_tokens": tokens,
            })  # fmt: skip
            if stopped:
                raise Stopped(control.reason) if control.reason else running.TrialStopped(recorder.errors[-1])
            space.forget_failures()
            control.question_done(cell, cell.done + 1)
    finally:
        space.close()


async def ask(item: dict[str, Any], folder: Path) -> dict[str, Any]:
    """在 folder 里的数据库上开新会话提问。folder 是用完就删的副本，答题时改了记忆也不影响保存的那份。"""
    space = Space(folder)
    _space.set(space)
    try:
        turns = load_history(space.sessions, item)
        files, tokens, sources = space.remembered()
        space.today = parse_date(item["question_date"]).date()
        run = await chat.chat("question", item["question"], NoTools())
        evidence = item["answer_session_ids"]
        calls = [call for step in run.steps for call in step["tool_calls"]]
        found, opened = [], []
        for call in calls:
            if call["name"] == HISTORY_SEARCH:
                found += [turns[int(id)][0] for id in TURN_ID.findall(call["result"]) if int(id) in turns]
            elif call["name"] == HISTORY_READ and call["ok"]:
                id = TURN_ID.fullmatch(json.loads(call["arguments"]).get("id", ""))
                opened += [turns[int(id[1])][0]] if id and int(id[1]) in turns else []
        ids = {source: import_id(item, index) for index, source in enumerate(item["haystack_session_ids"])}
        return {
            "answer": run.answer,
            "stop_reason": run.stop_reason,
            "seconds": run.elapsed_s,  # 不含导入历史的时间
            "tools": dict(Counter(call["name"] for call in calls)),
            "failed_calls": sum(not call["ok"] for call in calls),
            "memory_files": files,
            "memory_tokens": tokens,
            "evidence_remembered": share([ids[source] for source in evidence], list(sources)),
            "evidence_found": share(evidence, found),
            "evidence_opened": share(evidence, opened),
            "steps": run.steps,
        }
    finally:
        space.close()


def full_prompt(item: dict[str, Any]) -> str:
    """has_answer 是证据标注，和官方一样去掉。"""
    parts = []
    for number, index in enumerate(by_date(item), 1):
        messages = [{"role": m["role"], "content": m["content"]} for m in item["haystack_sessions"][index]]
        parts.append(FULL_SESSION.format(number, item["haystack_dates"][index], "\n" + json.dumps(messages)))
    return FULL_PROMPT.format("".join(parts), item["question_date"], item["question"])


async def answer(item: dict[str, Any], mode: str, root: Path, memory_root: Path, control: Control, cell: Cell) -> dict[str, Any]:
    id, built = item["question_id"], memory_root / item["question_id"]
    if mode == "memory":
        await build_memory(item, built, control, cell)
    recorder, started = new_recorder(id), time.perf_counter()
    try:
        if mode == "full":
            reply, reason, _, _ = await llm.complete([{"role": "user", "content": full_prompt(item)}], [])
            result = {"answer": reply["content"], "stop_reason": "answer" if reason == "stop" else reason, "tools": {}}
        else:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
                folder = Path(temporary) / "copy"
                if mode == "memory":
                    shutil.copytree(built, folder)
                result = await ask(item, folder)
    except Exception:
        if recorder.requests:
            append(root / mode / "failed.jsonl", {"id": id, **usage(recorder), "errors": recorder.errors})
        raise
    seconds = result.pop("seconds", time.perf_counter() - started)
    log = load_jsonl(built / "tidy.jsonl") if mode == "memory" else []
    return {
        "id": id,
        "type": item["question_type"],
        "mode": mode,
        "model": running.MODEL,
        **result,
        **usage(recorder),
        "peak_context": max(r["input"] + r["output"] for r in recorder.requests),
        "elapsed_s": round(seconds - recorder.waited, 1),
        "tidy": {key: sum(row[key] for row in log) for key in ("requests", *USAGE, "failed_turns", "seconds")},
        "errors": recorder.errors,
    }


async def answer_all(
    items: list[dict[str, Any]], modes: list[str], control: Control, root: Path, memory_root: Path
) -> None:
    async def one(mode: str, number: int, item: dict[str, Any]) -> None:
        key, cell = (mode, number), control.cells[mode, number]
        formal._key.set(key)
        while control.reason is None and len(control.running) >= control.allowed:
            await asyncio.sleep(formal.REFRESH_S)
        if control.reason:
            return
        control.running.append(key)
        cell.state = "运行"
        try:
            record = await answer(item, mode, root, memory_root, control, cell)
        except Exception as error:
            control.session_failed(key, error)
            return
        finally:
            control.running.remove(key)
        append(root / mode / "answers.jsonl", record)
        control.question_done(cell, cell.total)
        cell.state = "完成"

    await asyncio.gather(*(
        one(mode, number, item) for number, item in enumerate(items, 1) for mode in modes if control.cells[mode, number].state != "完成"
    ))  # fmt: skip


async def judge_all(items: dict[str, dict[str, Any]], modes: list[str], root: Path, control: Board) -> int:
    """判过的跳过，返回没判成的数量。额度用完和限流时，和答题一样原地等。"""
    slots, left = asyncio.Semaphore(JUDGES), 0

    async def one(mode: str, record: dict[str, Any]) -> None:
        nonlocal left
        key, attempt = ("判分", f"{mode}/{record['id']}"), 0
        formal._key.set(key)
        async with slots:
            while True:
                while not control.reason and (control.waiting() or time.monotonic() < control._retry_at.get(key, 0)):
                    await asyncio.sleep(formal.REFRESH_S)
                if control.reason:
                    left += 1
                    return
                try:
                    verdict = await judging.judge(items[record["id"]], record["answer"])
                    break
                except Exception as exc:
                    attempt += formal.quota_wait(exc) is None  # 等额度不算重试
                    delay = control.retry_delay(None, exc, attempt)
                    if delay is None:
                        left += 1
                        control.event(f"{MODES[mode]} {record['id']} 判分失败：{type(exc).__name__}")
                        return
                    await asyncio.sleep(delay)
        append(root / mode / "judgments.jsonl", verdict)
        control.verdicts[mode][verdict["correct"]] += 1

    todo = []
    for mode in modes:
        judged = {row["id"] for row in load_jsonl(root / mode / "judgments.jsonl")}
        todo += [(mode, row) for row in load_jsonl(root / mode / "answers.jsonl") if row["id"] in items and row["id"] not in judged]
    control.event(f"判分 {len(todo)} 个答案")
    await asyncio.gather(*(one(mode, record) for mode, record in todo))
    return left


def why(record: dict[str, Any], correct: bool) -> str:
    """按程序记录粗分错因，只看证据会话有没有到模型面前。"""
    if correct:
        return "对"
    if record["mode"] == "full":
        return "错：看到了全部历史"
    if unanswerable(record["id"]):
        return "错：没提过却回答了"
    if max(record["evidence_found"], record["evidence_opened"]) == 1:
        return "错：证据都搜到了"
    if record["evidence_remembered"] == 1:
        return "错：证据会话都写过记忆，没搜全"
    return "错：没记全也没搜全"


def wrong_language(question: str, answer: str) -> bool:
    """用英文提问，回答里却有中文，引号里引用的原话不算。题目都是英文的，所以只查这一种。"""
    chinese = re.compile(r"[\u4e00-\u9fff]")
    answer = re.sub(r"“[^”\n]*”|\"[^\"\n]*\"", "", answer)
    return bool(chinese.search(answer)) and not chinese.search(question)


def detail(r: dict[str, Any], verdicts: dict[str, bool]) -> str:
    tools = " ".join(f"{name}×{count}" for name, count in r["tools"].items()) or "没用工具"
    return (
        f"{MODES[r['mode']]} | {r['id']} | {r['type']} | {why(r, verdicts[r['id']]) if r['id'] in verdicts else '未判'}"
        f" | 整理 {r['tidy']['requests']} 次 {cost(r['tidy']):.3f} 元 {r['tidy']['seconds']:.0f}s"
        f" | 答题 {r['requests']} 次 {cost(r):.3f} 元 {r['elapsed_s']:.0f}s | 上下文 {r['peak_context']:,}"
        f" | 记忆 {r.get('memory_files', 0)} 份 {r.get('memory_tokens', 0):,}"
        f" | 证据 记 {r.get('evidence_remembered')} 搜 {r.get('evidence_found')} 读 {r.get('evidence_opened')} | {tools}"
    )


def report(items: list[dict[str, Any]], modes: list[str], root: Path) -> str:
    """只有题号和数字。"""
    ids, details, columns = {item["question_id"]: item["question"] for item in items}, [], []
    for mode in modes:
        records = [row for row in load_jsonl(root / mode / "answers.jsonl") if row["id"] in ids]
        verdicts = {row["id"]: row["correct"] for row in load_jsonl(root / mode / "judgments.jsonl")}
        details += [detail(record, verdicts) for record in records]

        def correct(kind: str = "") -> str:
            chosen = [r for r in records if not kind or r["type"] == kind]
            return f"{sum(verdicts.get(r['id'], False) for r in chosen)}/{len(chosen)}"

        count = max(len(records), 1)
        tidying, answering = sum(cost(r["tidy"]) for r in records), sum(map(cost, records))
        columns.append({
            "答对": correct(),
            **{f"  {kind}": correct(kind) for kind in sorted({item["question_type"] for item in items})},
            "整理费用（元）": f"{tidying:.3f}",
            "答题费用（元）": f"{answering:.3f}",
            "平均每题（元）": f"{(tidying + answering) / count:.3f}",
            "整理 / 答题请求": f"{sum(r['tidy']['requests'] for r in records)} / {sum(r['requests'] for r in records)}",
            "回答语言不对": str(sum(wrong_language(ids[r["id"]], r["answer"]) for r in records)),
            "没整理成的轮数": str(sum(r["tidy"]["failed_turns"] for r in records)),
            "答题平均用时": clock(sum(r["elapsed_s"] for r in records) / count),
        })  # fmt: skip
    table = [pad("", 32) + "".join(pad(MODES[mode], 18) for mode in modes)]
    table += [pad(row, 32) + "".join(pad(column[row], 18) for column in columns) for row in columns[0]]
    return "\n".join([*details, "", *table])


def spent_before(root: Path) -> float:
    """这个名称下已经花掉的，包括中断的。"""
    paths = [*root.glob("*/answers.jsonl"), *root.glob("*/failed.jsonl"), *root.glob("memory/*/tidy.jsonl")]
    return sum(cost(row) for path in paths for row in load_jsonl(path))


def make_cells(items: list[dict[str, Any]], modes: list[str], root: Path, memory_root: Path) -> dict[formal.Key, Cell]:
    cells = {}
    for mode in modes:
        done = {row["id"] for row in load_jsonl(root / mode / "answers.jsonl")}
        for number, item in enumerate(items, 1):
            cell = cells[mode, number] = Cell(1 + (len(item["haystack_sessions"]) if mode == "memory" else 0))
            if item["question_id"] in done:
                cell.done, cell.state = cell.total, "完成"
            elif mode == "memory":
                cell.done = sum(not row["stopped"] for row in load_jsonl(memory_root / item["question_id"] / "tidy.jsonl"))
    return cells


async def execute(
    items: list[dict[str, Any]], modes: list[str], root: Path, memory_root: Path, budget: float, concurrency: int
) -> str | None:
    """答题、判分、汇总。没有全部完成时返回原因。"""
    for mode in modes:
        (root / mode).mkdir(parents=True, exist_ok=True)
    log = logging.FileHandler(root / "tidy.log", encoding="utf-8")
    tidy.logger.addHandler(log)
    tidy.logger.propagate = False
    cells = make_cells(items, modes, root, memory_root)
    control = Board(budget, spent_before(root), min(concurrency, len(cells)), cells, {mode: MODES[mode] for mode in modes})
    ids = {item["question_id"]: item for item in items}
    for mode in modes:
        control.verdicts[mode].update(row["correct"] for row in load_jsonl(root / mode / "judgments.jsonl") if row["id"] in ids)
    screen = Screen(control, live=sys.stdout.isatty())
    running.monitor = control

    def interrupt(*_: Any) -> None:
        if control.reason:
            raise KeyboardInterrupt
        control.reason = "按了 Ctrl+C"

    async def refresh() -> None:
        while True:
            screen.draw()
            await asyncio.sleep(formal.REFRESH_S)

    previous, ticking, left = signal.signal(signal.SIGINT, interrupt), asyncio.create_task(refresh()), 0
    try:
        await answer_all(items, modes, control, root, memory_root)
        if not control.reason:
            left = await judge_all(ids, modes, root, control)
    finally:
        ticking.cancel()
        screen.close()
        signal.signal(signal.SIGINT, previous)
        tidy.logger.removeHandler(log)
        tidy.logger.propagate = True
        log.close()
    if not control.reason and any(cell.state != "完成" for cell in cells.values()):
        control.reason = "有题出错，没有全部答完"
    if left and not control.reason:
        control.reason = f"{left} 个答案没判成"
    print(report(items, modes, root))
    return control.reason


def fake_model() -> tuple[Any, Any]:
    """演示用的假模型和假判分，不联网：整理时什么都不记，答题时搜一次再回答。"""

    async def complete(messages: Any, schemas: Any, allow_tools: bool = True, on_event: Any = lambda event: None, thinking: Any = None) -> Any:
        await asyncio.sleep(0.01)
        spent = {"input": sum(len(m.get("content") or "") for m in messages) // 4, "cached": 0, "output": 50}
        searching = any(schema["function"]["name"] == HISTORY_SEARCH for schema in schemas)
        if searching and messages[-1]["role"] == "user":
            function = {"name": HISTORY_SEARCH, "arguments": json.dumps({"query": messages[-1]["content"][:200]})}
            calls = [{"id": "c1", "type": "function", "function": function}]
            return {"role": "assistant", "content": "", "tool_calls": calls}, "tool_calls", spent, 0.0
        return {"role": "assistant", "content": "没有"}, "stop", spent, 0.0

    async def judge(item: dict[str, Any], response: str) -> dict[str, Any]:
        return {"id": item["question_id"], "judge": "demo", "correct": True, "raw": ""}

    return complete, judge


def choose(items: list[dict[str, Any]], allowed: list[str], types: str, each: int | None, ids: str) -> list[dict[str, Any]]:
    """按抽题名单里的顺序选题。"""
    questions, wanted = {item["question_id"]: item for item in items}, set(filter(None, ids.split(",")))
    if unknown := wanted - set(allowed):
        raise SystemExit(f"这些题不在选定的名单里：{sorted(unknown)}")
    chosen = [questions[id] for id in allowed if not wanted or id in wanted]
    kinds = list(filter(None, types.split(","))) or sorted({item["question_type"] for item in chosen})
    if unknown := set(kinds) - set(judging.PROMPTS):
        raise SystemExit(f"没有这些题型：{sorted(unknown)}")
    return [item for kind in kinds for item in [one for one in chosen if one["question_type"] == kind][:each]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="结果目录名")
    parser.add_argument("--split", choices=("debug", "report", "report200"), default="debug", help="用哪份题，默认调试题")
    parser.add_argument("--types", default="", help="逗号分隔的题型，默认全部")
    parser.add_argument("--each", type=int, help="每种题型最多几题，按名单里的顺序取")
    parser.add_argument("--ids", default="", help="逗号分隔的题号")
    parser.add_argument("--modes", default="memory,search,full", help="跑哪几组")
    parser.add_argument("--budget", type=float, default=5, help="折算费用的上限，单位元，默认 5，包括以前跑过的，不含判分")
    parser.add_argument("--concurrency", type=int, default=9, help="最多同时进行几道")
    parser.add_argument("--memory-from", default="", help="复用另一个名称下的整理结果")
    parser.add_argument("--dry-run", action="store_true", help="用假模型走一遍，不联网，不写正式结果")
    parser.add_argument("--check", action="store_true", help="只核对题目、已有结果和网关，不答题")
    args = parser.parse_args()
    modes = args.modes.split(",")
    if set(modes) - set(MODES):
        parser.error(f"--modes 只能是 {','.join(MODES)}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stdout.isatty():
        os.system("")  # 让 Windows 终端识别刷新用的控制符

    data = json.loads(DATA.read_text(encoding="utf-8"))
    allowed = report200(data) if args.split == "report200" else split(data)[args.split]
    items = choose(data, allowed, args.types, args.each, args.ids)
    if not items:
        raise SystemExit("没有选中任何题")
    root = RUNS / args.name
    print(f"{args.split} {len(items)} 题 × {len(modes)} 组，已花 {spent_before(root):.2f} 元，上限 {args.budget:g} 元")
    if args.check:
        counts = Counter(item["question_type"] for item in items)
        print("，".join(f"{kind} {count}" for kind, count in sorted(counts.items())))
        print(f"没有答案的 {sum(unanswerable(item['question_id']) for item in items)} 题，题号不重复 {len({item['question_id'] for item in items})} 个")
        for mode in modes:
            print(f"{MODES[mode]}：已答 {len(load_jsonl(root / mode / 'answers.jsonl'))} 题，已判 {len(load_jsonl(root / mode / 'judgments.jsonl'))} 题")
        formal.check_gateway()
        print("网关正常，两个模型都在。没有答题。")
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        complete = None
        if args.dry_run:
            root = Path(temporary) / args.name
            complete, judging.judge = fake_model()
        else:
            formal.check_gateway()
        memory_root = (RUNS / args.memory_from if args.memory_from and not args.dry_run else root) / "memory"
        isolate(complete)
        try:
            reason = asyncio.run(execute(items, modes, root, memory_root, args.budget, args.concurrency))
        except KeyboardInterrupt:
            reason = "连按两次 Ctrl+C，已立即退出"
    if reason:
        print(f"没有全部完成：{reason}。再次运行同一条命令即可继续。")
        raise SystemExit(1)
    print("演示完成。" if args.dry_run else f"全部完成，结果在 {root}")


if __name__ == "__main__":
    main()
