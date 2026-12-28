"""一条命令跑完正式测试：50 题和 30 道回头问，不压缩、惰性、激进三组，每组 10 个会话，最后自动判分。

第一次先检查，不调用模型：
  uv run python -m benchmarks.browsecomp_plus.formal --dry-run
正式运行；中断后用同一条命令继续，已答完的题不会重做：
  uv run python -m benchmarks.browsecomp_plus.formal

- 按一次 Ctrl+C：不再发新请求，等已发出的请求返回，存好进度后退出。再按一次立即退出，正在答的题的用量不会记下来。
- 三组折算费用合计到上限时，用同样的方式停下，包括以前跑过的部分。
- 遇到限流会等待重试，并减少同时进行的会话。
- 每个会话里的题必须按顺序答，所以最多同时进行 30 个会话。
- 结果在 runs/<名称>-none、-lazy、-aggressive 里。屏幕上只有编号和数字，没有题目和答案。
"""
from __future__ import annotations

import argparse
import asyncio
import contextvars
import datetime
import json
import os
import random
import shutil
import signal
import sys
import tempfile
import time
import unicodedata
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import RateLimitError

from agent import loop
from agent.knowledge import KnowledgeBase
from agent.store import Store
from benchmarks.browsecomp_plus import judge as judging
from benchmarks.browsecomp_plus import run as running
from benchmarks.browsecomp_plus.retrieval import INDEX, OFFICIAL_REPO, SERVER_ENV, LargeMessages, TrialStopped, bm25_server
from benchmarks.browsecomp_plus.run import RUNS, SAMPLE, Recorder, load_jsonl, session_id

FOLLOWUPS = SAMPLE.with_name("browsecomp_followups_report.jsonl")
NAMES = {"none": "不压缩", "lazy": "惰性", "aggressive": "激进"}
TURNS, SESSIONS, QUESTIONS, FOLLOWUPS_EACH = 5, 10, 50, 3
JUDGES = 2
MAX_FAILED = 3  # 连续这么多个会话出错，就全部停下
RATE_ATTEMPTS, RATE_DELAY_S, RATE_DELAY_MAX_S = 7, 10, 120
REFRESH_S, PLAIN_S = 1, 30

Key = tuple[str, int]
_key: contextvars.ContextVar[Key] = contextvars.ContextVar("key")


class Stopped(TrialStopped):
    """整次运行要停下来：到了费用上限、按了 Ctrl+C，或者出了别的问题。"""


@dataclass
class Cell:
    """一个会话的显示内容。"""

    total: int
    done: int = 0
    state: str = "等待"
    requests: int = 0
    context: int = 0
    last: float = 0.0

    def text(self) -> str:
        if self.state != "运行":
            return f"{self.state} {self.done}/{self.total}"
        ago = f"{time.monotonic() - self.last:.0f}s前" if self.last else "刚开始"
        return f"第{self.done + 1}/{self.total}题 #{self.requests} {self.context / 10_000:.1f}万 {ago}"


class Control(running.Monitor):
    """每次请求前后都经过这里：累计费用、决定要不要停、控制同时进行的会话数。"""

    def __init__(self, budget: float, spent: float, allowed: int, cells: dict[Key, Cell]):
        self.budget, self.spent, self.allowed, self.cells = budget, spent, allowed, cells
        self.reason: str | None = None
        self.running: list[Key] = []
        self.failed = 0
        self.input = self.cached = self.requests = self.answered = 0
        self.event: Callable[[str], None] = print
        self._cut_at = float("-inf")

    def stop(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason
            self.event(f"正在停下：{reason}。等已发出的请求返回……")

    async def before(self, recorder: Recorder) -> None:
        key = _key.get()
        cell = self.cells[key]
        while self.reason is None and self.running.index(key) >= self.allowed:
            cell.state = "暂停"
            await asyncio.sleep(REFRESH_S)
        cell.state = "运行"
        if self.spent >= self.budget:
            self.stop(f"折算费用到了上限 {self.budget:g} 元")
        if self.reason:
            raise Stopped(self.reason)

    def after(self, recorder: Recorder) -> None:
        usage, cell = recorder.requests[-1], self.cells[_key.get()]
        self.spent += judging.cost(usage)
        self.input, self.cached, self.requests = self.input + usage["input"], self.cached + usage["cached"], self.requests + 1
        cell.requests, cell.context, cell.last = len(recorder.requests), usage["input"] + usage["output"], time.monotonic()

    def retry_delay(self, recorder: Recorder, error: Exception, attempt: int) -> float | None:
        if not isinstance(error, RateLimitError):
            return running.RETRY_DELAY_S * attempt if attempt < running.ATTEMPTS else None
        # 同一阵限流会打到很多会话，只减一次。
        if time.monotonic() - self._cut_at > RATE_DELAY_S * 3:
            self._cut_at = time.monotonic()
            self.allowed = max(1, min(self.allowed, len(self.running)) * 2 // 3)
            self.event(f"遇到限流，同时进行的会话减到 {self.allowed} 个")
        if attempt >= RATE_ATTEMPTS:
            return None
        return min(RATE_DELAY_S * 2 ** (attempt - 1), RATE_DELAY_MAX_S) * random.uniform(0.8, 1.2)

    def question_done(self, cell: Cell, done: int) -> None:
        self.failed, cell.done, cell.requests = 0, done, 0
        self.answered += 1

    def session_failed(self, key: Key, error: Exception) -> None:
        self.cells[key].state = "停下"
        if isinstance(error, Stopped):
            return
        self.failed += 1
        self.event(f"{NAMES[key[0]]} 会话 {key[1]} 出错停下：{error}")
        if isinstance(error, running.LowCache) or self.failed >= MAX_FAILED:
            self.stop(str(error) if isinstance(error, running.LowCache) else f"连续 {self.failed} 个会话出错，最近一次是 {error}")


class Screen:
    """在终端底部原地刷新的进度；不支持原地刷新时，隔一段时间打印一行。"""

    def __init__(self, control: Control, live: bool):
        self.control, self.live = control, live
        self.started, self._lines, self._printed = time.monotonic(), 0, float("-inf")
        control.event = self.event

    def event(self, text: str) -> None:
        self._clear()
        print(f"[{datetime.datetime.now():%H:%M:%S}] {text}", flush=True)
        self.draw()

    def draw(self) -> None:
        if not self.live:
            if time.monotonic() - self._printed >= PLAIN_S:
                self._printed = time.monotonic()
                print(self.summary(), flush=True)
            return
        size = shutil.get_terminal_size((100, 30))
        lines = [fit(line, size.columns - 1) for line in self.lines()][: max(size.lines - 1, 1)]
        self._clear()
        sys.stdout.write("\n".join(lines) + "\n")
        sys.stdout.flush()
        self._lines = len(lines)

    def close(self) -> None:
        self._printed = float("-inf")
        self.draw()
        self._lines = 0

    def _clear(self) -> None:
        if self._lines:
            sys.stdout.write(f"\x1b[{self._lines}F\x1b[J")
            self._lines = 0

    def summary(self) -> str:
        c, cells = self.control, self.control.cells.values()
        done, total = sum(cell.done for cell in cells), sum(cell.total for cell in cells)
        elapsed = time.monotonic() - self.started
        left = f"，约剩 {clock(elapsed / c.answered * (total - done))}" if c.answered >= 10 and done < total else ""
        filled = round(20 * done / total)
        return (
            f"{'█' * filled}{'░' * (20 - filled)} {done}/{total} 题 | 会话 {sum(cell.done == cell.total for cell in cells)}/{len(cells)}"
            f" | 费用 {c.spent:.2f}/{c.budget:g} 元 | 命中 {c.cached / max(c.input, 1):.1%} | 用时 {clock(elapsed)}{left}"
        )

    def lines(self) -> list[str]:
        cells = self.control.cells
        numbers = sorted({number for _, number in cells})
        rows = [self.summary(), "会话  " + "".join(pad(name, 30) for name in NAMES.values())]
        rows += [pad(str(number), 6) + "".join(pad(cells[strategy, number].text(), 30) for strategy in NAMES) for number in numbers]
        return [*rows, f"正在停下：{self.control.reason}" if self.control.reason else "按 Ctrl+C 停下，之后可以继续"]


def clock(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02}:{seconds:02}"


def width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)


def pad(text: str, columns: int) -> str:
    return text + " " * max(columns - width(text), 1)


def fit(text: str, columns: int) -> str:
    while width(text) > columns:
        text = text[:-1]
    return text


def directory(root: Path, name: str, strategy: str) -> Path:
    return root / f"{name}-{strategy}"


def state_path(root: Path, name: str, strategy: str, items: list[dict[str, Any]]) -> Path:
    return directory(root, name, strategy) / "state" / f"{session_id(items)}.json"


def save_state(path: Path, state: dict[str, Any]) -> None:
    """先写临时文件再替换，中途断电也不会留下半个文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    os.replace(draft, path)


def load_state(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def spent_before(root: Path, name: str) -> float:
    """以前运行的全部费用：答完的会话、答了一部分的会话，以及出错时没答完的题。"""
    total = 0.0
    for strategy in NAMES:
        folder = directory(root, name, strategy)
        records = [*load_jsonl(folder / "answers.jsonl"), *load_jsonl(folder / "failed.jsonl")]
        for path in folder.glob("state/*.json"):
            records += load_state(path)["records"]
        total += sum(map(judging.cost, records))
    return total


def fix_date(path: Path) -> None:
    """系统提示词里有当天日期。固定成第一次运行的日期，跨过零点或改天继续时，各组的提示词仍然一样。"""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(datetime.date.today().isoformat(), encoding="utf-8")
    day = datetime.date.fromisoformat(path.read_text(encoding="utf-8").strip())
    loop.datetime = SimpleNamespace(date=SimpleNamespace(today=lambda: day))


async def answer_all(
    sessions: list[list[dict[str, Any]]], server: Any, control: Control, screen: Screen, root: Path, name: str, max_requests: int
) -> None:
    """三组交错排队，全部会话答完或停下时返回。"""
    stores = {}
    for strategy in NAMES:
        directory(root, name, strategy).mkdir(parents=True, exist_ok=True)
        stores[strategy] = Store(directory(root, name, strategy) / "history.db")

    async def one(strategy: str, number: int, items: list[dict[str, Any]]) -> None:
        key, cell = (strategy, number), control.cells[strategy, number]
        _key.set(key)
        folder, path = directory(root, name, strategy), state_path(root, name, strategy, items)
        while control.reason is None and len(control.running) >= control.allowed:
            await asyncio.sleep(REFRESH_S)
        if control.reason:
            return
        control.running.append(key)
        cell.state = "运行"

        def on_question(state: dict[str, Any]) -> None:
            save_state(path, state)
            control.question_done(cell, len(state["records"]))

        try:
            records, error = await running.answer_session(
                items, server, strategy, stores[strategy], max_requests=max_requests, max_context=None,
                saved=load_state(path), on_question=on_question,
            )  # fmt: skip
        finally:
            control.running.remove(key)
        if error is not None:
            if records[-1]["requests"]:
                running.append(folder / "failed.jsonl", records[-1])
            control.session_failed(key, error)
            return
        lines = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        with (folder / "answers.jsonl").open("a", encoding="utf-8") as file:
            file.write(lines)
        path.unlink(missing_ok=True)
        cell.state = "完成"
        control.event(f"{NAMES[strategy]} 会话 {number} 完成，{sum(r['requests'] for r in records)} 次请求，{sum(map(judging.cost, records)):.2f} 元")

    async def refresh() -> None:
        while True:
            screen.draw()
            await asyncio.sleep(REFRESH_S)

    jobs = [
        one(strategy, number, items)
        for number, items in enumerate(sessions, 1)
        for strategy in NAMES
        if control.cells[strategy, number].state != "完成"
    ]
    ticking = asyncio.create_task(refresh())
    try:
        await asyncio.gather(*jobs)
    finally:
        ticking.cancel()
        screen.close()


async def judge_all(items: dict[str, dict[str, Any]], root: Path, name: str, control: Control) -> bool:
    """给三组判分，已经判过的跳过。返回是否全部判完。"""
    slots, left = asyncio.Semaphore(JUDGES), 0
    todo = []
    for strategy in NAMES:
        folder = directory(root, name, strategy)
        judged = {result["id"] for result in load_jsonl(folder / "judgments.jsonl")}
        answers = load_jsonl(folder / "answers.jsonl")
        todo += [(folder, record) for record in answers if record["id"] not in judged and record["answer"] is not None]
    finished = 0

    async def one(folder: Path, record: dict[str, Any]) -> None:
        nonlocal finished, left
        async with slots:
            for attempt in range(1, running.ATTEMPTS + 1):
                if control.reason:
                    left += 1
                    return
                try:
                    running.append(folder / "judgments.jsonl", await judging.judge(items[record["id"]], record["answer"]))
                    break
                except Exception as exc:
                    if attempt == running.ATTEMPTS:
                        left += 1
                        print(f"\n{folder.name} {record['id']} 判分失败：{type(exc).__name__}", flush=True)
                        return
                    await asyncio.sleep(running.RETRY_DELAY_S * attempt)
        finished += 1
        if sys.stdout.isatty():
            print(f"\r判分 {finished}/{len(todo)}", end="", flush=True)
        elif finished % 20 == 0 or finished == len(todo):
            print(f"判分 {finished}/{len(todo)}", flush=True)

    print(f"开始判分，{len(todo)} 个答案，同时 {JUDGES} 个", flush=True)
    await asyncio.gather(*(one(folder, record) for folder, record in todo))
    print(flush=True)
    return left == 0


def comparison(root: Path, name: str) -> str:
    """三组并列的汇总，每题的明细写到各组的 summary.txt。"""
    columns = []
    for strategy in NAMES:
        folder = directory(root, name, strategy)
        records = load_jsonl(folder / "answers.jsonl")
        verdicts = {result["id"]: result["correct"] for result in load_jsonl(folder / "judgments.jsonl")}
        (folder / "summary.txt").write_text(judging.report(records, verdicts) + "\n", encoding="utf-8")
        main, extra = [r for r in records if not r["followup"]], [r for r in records if r["followup"]]
        total = {key: sum(r[key] for r in records) for key in ("requests", "input", "cached", "output", "history_reads", "elapsed_s")}
        tools = Counter()
        for r in records:
            tools.update(r["tools"])
        levels = Counter(c["level"] for r in records for c in r["compactions"])
        price, missed = sum(map(judging.cost, records)), total["input"] - total["cached"]
        columns.append({
            "原题答对": f"{sum(verdicts.get(r['id'], False) for r in main)}/{len(main)}",
            "回头问答对": f"{sum(verdicts.get(r['id'], False) for r in extra)}/{len(extra)}",
            "没答完": str(sum(r["answer"] is None for r in records)),
            "请求次数": f"{total['requests']:,}",
            "搜索 / 打开": f"{tools['search']:,} / {tools['get_document']:,}",
            "总输入（万 token）": f"{total['input'] / 10_000:,.0f}",
            "缓存命中率": f"{total['cached'] / max(total['input'], 1):.1%}",
            "折算费用（元）": f"{price:.2f}",
            "  命中 + 未命中 + 输出": " + ".join(
                f"{tokens * judging.PRICES[kind] / 1_000_000:.2f}"
                for kind, tokens in (("cached", total["cached"]), ("missed", missed), ("output", total["output"]))
            ),
            "平均每次请求（元）": f"{price / max(total['requests'], 1):.4f}",
            "上下文最高": f"{max((r['peak_context'] for r in records), default=0):,}",
            "压缩次数 一/二/三级": " / ".join(str(levels[level]) for level in (1, 2, 3)),
            "history_read 次数": str(total["history_reads"]),
            "到上下文上限的题": str(sum(r["stop_reason"] == "context_limit" for r in records)),
            "答题累计用时": clock(total["elapsed_s"]),
        })  # fmt: skip
    lines = [pad("", 26) + "".join(pad(title, 24) for title in NAMES.values())]
    lines += [pad(row, 26) + "".join(pad(column[row], 24) for column in columns) for row in columns[0]]
    return "\n".join(lines)


def load_sessions() -> list[list[dict[str, Any]]]:
    sample = [item for item in load_jsonl(SAMPLE) if item["split"] == "report"]
    sessions = running.make_sessions(sample, [item["query_id"] for item in sample], TURNS, load_jsonl(FOLLOWUPS))
    sizes = [len(items) for items in sessions]
    if len(sample) != QUESTIONS or sizes != [TURNS + FOLLOWUPS_EACH] * SESSIONS:
        raise SystemExit(f"题目数量不对：{len(sample)} 题，各会话 {sizes} 道")
    return sessions


def make_cells(sessions: list[list[dict[str, Any]]], root: Path, name: str) -> dict[Key, Cell]:
    cells = {}
    for strategy in NAMES:
        done = {record["session"] for record in load_jsonl(directory(root, name, strategy) / "answers.jsonl")}
        for number, items in enumerate(sessions, 1):
            cell = cells[strategy, number] = Cell(len(items))
            if session_id(items) in done:
                cell.done, cell.state = len(items), "完成"
            elif state := load_state(state_path(root, name, strategy, items)):
                cell.done = len(state["records"])
    return cells


def check_files() -> None:
    needed = [SAMPLE, FOLLOWUPS, INDEX, OFFICIAL_REPO / "searcher" / "mcp_server.py", SERVER_ENV / "Scripts" / "python.exe"]
    if missing := [str(path) for path in needed if not path.exists()]:
        raise SystemExit("缺少这些文件：\n" + "\n".join(missing))


def check_gateway() -> None:
    """只读模型列表，不调用模型。"""
    try:
        with urllib.request.urlopen(f"{running.GATEWAY}/models", timeout=10) as response:
            listed = {model["id"] for model in json.load(response)["data"]}
    except OSError as exc:
        raise SystemExit(f"连不上 magpie（{running.GATEWAY}）：{exc}。请先打开 magpie。") from exc
    if missing := {running.MODEL, judging.JUDGE_MODEL} - listed:
        raise SystemExit(f"magpie 里没有这些模型：{sorted(missing)}")


async def execute(
    sessions: list[list[dict[str, Any]]], server: Any, root: Path, name: str, budget: float, concurrency: int, max_requests: int
) -> str | None:
    """答题、判分、汇总。没有全部完成时返回原因。"""
    cells = make_cells(sessions, root, name)
    control = Control(budget, spent_before(root, name), min(concurrency, len(cells)), cells)
    screen = Screen(control, live=sys.stdout.isatty())
    running.monitor = control

    def interrupt(*_: Any) -> None:
        if control.reason:
            raise KeyboardInterrupt
        control.reason = "按了 Ctrl+C"  # 信号处理里不刷新屏幕，下一次刷新会显示

    previous = signal.signal(signal.SIGINT, interrupt)
    try:
        await answer_all(sessions, server, control, screen, root, name, max_requests)
        if not control.reason and any(cell.state != "完成" for cell in cells.values()):
            control.reason = "有会话出错，没有全部答完"
        if not control.reason:
            items = {item["query_id"]: item for session in sessions for item in session}
            if not await judge_all(items, root, name, control):
                control.reason = control.reason or "有答案没判完"
    finally:
        signal.signal(signal.SIGINT, previous)
        await server.close()
    if not control.reason:
        print(comparison(root, name))
    return control.reason


def fake_model(seconds: float) -> tuple[Any, Any]:
    """演示用的假模型和假判分，不联网。每题搜两次再回答，费用很小。"""
    words = "river town music bridge museum harbor garden railway poet market".split()

    async def complete(messages: Any, schemas: Any, allow_tools: bool = True, on_text: Any = lambda text: None) -> Any:
        await asyncio.sleep(random.uniform(0.5, 1.5) * seconds)
        size = sum(len(message.get("content") or "") for message in messages) // 4
        usage = {"input": size, "cached": round(size * 0.95), "output": 200}
        asked = max(index for index, message in enumerate(messages) if message["role"] == "user")
        if sum(message["role"] == "assistant" for message in messages[asked:]) >= 2 or not allow_tools:
            return {"role": "assistant", "content": "Exact Answer: demo"}, "stop", usage, 0.0
        function = {"name": "search", "arguments": json.dumps({"query": " ".join(random.sample(words, 3))})}
        calls = [{"id": f"call_{random.getrandbits(64):x}", "type": "function", "function": function}]
        return {"role": "assistant", "content": "", "tool_calls": calls}, "tool_calls", usage, 0.0

    async def judge(item: dict[str, Any], response: str) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return {"id": item["query_id"], "judge": "demo", "correct": True, "raw": ""}

    return complete, judge


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="report", help="结果目录名的开头，默认 report")
    parser.add_argument("--concurrency", type=int, default=50, help="最多同时进行几个会话，默认 50，实际不超过 30")
    parser.add_argument("--budget", type=float, default=90, help="三组折算费用合计的上限，单位元，默认 90")
    parser.add_argument("--max-requests", type=int, default=running.MAX_REQUESTS, help="每题最多请求几次模型，默认 100")
    parser.add_argument("--dry-run", action="store_true", help="只检查，并用假模型演示进度，不调用模型，不写正式结果")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency 至少是 1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stdout.isatty():
        os.system("")  # 让 Windows 终端识别刷新用的控制符

    check_files()
    sessions = load_sessions()
    check_gateway()
    cells = make_cells(sessions, RUNS, args.name)
    spent, done = spent_before(RUNS, args.name), sum(cell.done for cell in cells.values())
    print(f"{QUESTIONS} 题 + {SESSIONS * FOLLOWUPS_EACH} 道回头问，{SESSIONS} 个会话 × {len(NAMES)} 组，共 {len(cells) * (TURNS + FOLLOWUPS_EACH)} 道")
    print(f"已答完 {done} 道，已花 {spent:.2f} 元，上限 {args.budget:g} 元；最多同时 {min(args.concurrency, len(cells))} 个会话")
    if args.dry_run:
        print("文件、题目数量和 magpie 都正常。下面用假模型演示，结果写在临时目录，用完删除。")

    root, name = RUNS, args.name
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        if args.dry_run:
            root = Path(temporary)
            complete, judging.judge = fake_model(0.3)
            running.use_gateway(complete)
        else:
            running.use_gateway()
        folder = directory(root, name, "none")
        folder.mkdir(parents=True, exist_ok=True)
        fix_date(root / f"{name}-date.txt")
        print("正在启动检索服务……", flush=True)
        with bm25_server(folder / "server.log") as url:
            try:
                server = KnowledgeBase(LargeMessages(url))
                reason = asyncio.run(execute(sessions, server, root, name, args.budget, args.concurrency, args.max_requests))
            except KeyboardInterrupt:
                reason = "连按两次 Ctrl+C，已立即退出"
    if reason:
        print(f"没有全部完成：{reason}。\n再次运行同一条命令即可继续，已答完的题不会重做。")
        raise SystemExit(1)
    print("演示完成，可以正式运行了。" if args.dry_run else f"全部完成，每题明细在 {RUNS} 下各组的 summary.txt")


if __name__ == "__main__":
    main()
