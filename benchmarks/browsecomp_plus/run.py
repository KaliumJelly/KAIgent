"""用 KAIgent 的循环回答 BrowseComp-Plus。中断后用同样的命令继续，已完成的会话会跳过。

默认每题一个独立会话；加上 --turns 时，每 5 题连成一个会话，前面的全部历史带到下一题。

uv run python -m benchmarks.browsecomp_plus.run 结果目录名 --ids 1,2 [--strategy none] [--turns 5] [--concurrency 2]

题目和答案只能留在 datasets/ 和 runs/ 里，终端只显示编号和数字。
"""
from __future__ import annotations

import argparse
import asyncio
import contextvars
import importlib.util
import itertools
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

os.environ["TRACE_ENABLED"] = "false"  # 自己保存完整记录，不需要 Phoenix

from agent.harness import prompts, runner
from agent.harness.compaction import HISTORY_READ, SUMMARY_PROMPT, Compaction, Compactor
from agent.harness.knowledge import KnowledgeBase
from agent.harness.store import Store
from agent.llm import client as llm, models
from agent.llm.models import Model
from agent.llm.types import Message
from agent.runtime import loop
from benchmarks.browsecomp_plus.retrieval import (
    DATASETS, HERE, MAX_SAME_SEARCH, OFFICIAL_REPO, LargeMessages, SearchToolbox, TrialStopped, bm25_server,
)  # fmt: skip

RUNS = HERE / "runs"
SAMPLE = DATASETS / "samples" / "browsecomp_80.jsonl"
# 自编的题，放在会话末尾，回头问前面查过的文档。about 是对应的原题，use 为真的才会问。
FOLLOWUPS = DATASETS / "samples" / "browsecomp_followups.jsonl"
STRATEGIES = ("none", "lazy", "aggressive")

# 评测专用的配置，不改 KAIgent 的默认值。
GATEWAY = "http://127.0.0.1:3425/v1"  # 本机网关，不校验 key
GATEWAY_KEY = "magpie"
MODEL = "commandcode-plan/deepseek/deepseek-v4.1-flash"
POLICY = {"window": 1_000_000, "trigger": 0.5, "target": 0.35, "full_trigger": 0.7}
# 不压缩时，循环要超过窗口才收尾。模型上限就是 100 万，所以提前一些，给收尾的请求留出空间。
NONE_WINDOW = 950_000

# 每题最多这么多次模型请求，和官方的 max_iterations 一致；写摘要的请求不算。
MAX_REQUESTS = 100

# 用完请求次数的题，在历史里用这句话收尾，再接下一题。
UNANSWERED = "[Stopped: the request limit was reached before an answer was given.]"

# 出现下面的情况就停下来检查。上下文的上限只在单轮时用。
MAX_CONTEXT = 900_000
MIN_CACHED = 0.5
CACHE_FROM_REQUEST = 3
AFTER_COMPACTION = 3  # 刚压缩过时缓存本来就会失效，后面这么多次请求不算
MAX_LOW_CACHED = 5
ATTEMPTS = 3
RETRY_DELAY_S = 5

SUMMARY_START = SUMMARY_PROMPT.split("\n", 1)[0]


class LowCache(TrialStopped):
    """缓存命中率一直很低，费用会远高于预期。"""


class RequestLimit(RuntimeError):
    """这道题用完了请求次数。只结束这一题，其他题照常继续。messages 是到这时为止的对话。"""

    def __init__(self, messages: list[Message]):
        super().__init__("用完了请求次数")
        self.messages = messages


class Recorder:
    """一道题的请求记录。每次请求都经过这里，中途出错时，已经花掉的用量也不会丢。"""

    def __init__(
        self, id: str, toolbox: SearchToolbox, max_requests: int = MAX_REQUESTS, max_context: int | None = MAX_CONTEXT
    ):
        self.id, self.toolbox, self.max_requests, self.max_context = id, toolbox, max_requests, max_context
        self.requests: list[dict[str, Any]] = []
        self.compactor: Compactor | None = None
        self.compactions: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.waited = 0.0  # 等额度、等限流的秒数，不算进答题用时
        self.quota_waits = 0  # 等过几次额度；等完以后缓存可能已经过期
        self._low = 0
        self._compacted_at = -AFTER_COMPACTION

    @property
    def used_up(self) -> bool:
        return sum(not request["summary"] for request in self.requests) >= self.max_requests

    def add_compaction(self, done: dict[str, Any]) -> None:
        self._compacted_at = len(self.requests)
        self.compactions.append({**done, "before_request": len(self.requests) + 1})

    def add(self, usage: dict[str, int], seconds: float, summary: bool, tools: list[str]) -> None:
        self.requests.append({**usage, "seconds": round(seconds, 2), "summary": summary, "tools": tools})
        number, share = len(self.requests), usage["cached"] / max(usage["input"], 1)
        size = usage["input"] + usage["output"]
        monitor.after(self)
        expected = number < CACHE_FROM_REQUEST or number - self._compacted_at <= AFTER_COMPACTION
        self._low = self._low + 1 if share < MIN_CACHED and not expected else 0
        if self._low >= MAX_LOW_CACHED:
            raise LowCache(f"缓存命中率连续 {MAX_LOW_CACHED} 次低于 {MIN_CACHED:.0%}")
        if self.max_context and size > self.max_context:
            raise TrialStopped(f"上下文超过 {self.max_context:,} token")
        if self.toolbox.most_repeated >= MAX_SAME_SEARCH:
            raise TrialStopped(f"同一个搜索词用了 {self.toolbox.most_repeated} 次")


class Monitor:
    """每次请求前后都会经过这里。默认只打印进度；一键运行时换成 formal.py 里的，另外管费用上限和限流。"""

    async def before(self, recorder: Recorder) -> None:
        pass

    def after(self, recorder: Recorder) -> None:
        last, number = recorder.requests[-1], len(recorder.requests)
        size, share = last["input"] + last["output"], last["cached"] / max(last["input"], 1)
        tools = " ".join(last["tools"]) or "回答"
        print(f"{recorder.id} 第 {number} 次 上下文 {size:,} 命中 {share:.0%} {last['seconds']:.0f}s {tools}", flush=True)

    def retry_delay(self, recorder: Recorder, error: Exception, attempt: int) -> float | None:
        """第 attempt 次出错后等几秒再试，返回 None 表示不再重试。"""
        print(f"{recorder.id} 请求出错 {attempt}/{ATTEMPTS}：{type(error).__name__}", flush=True)
        return RETRY_DELAY_S * attempt if attempt < ATTEMPTS else None


monitor = Monitor()
_recorder: contextvars.ContextVar[Recorder] = contextvars.ContextVar("recorder")


def recorded(complete: Any) -> Any:
    """在模型请求外面加上记录和重试。回复中途断开时，整个请求重发一次。"""

    async def wrapper(messages: Any, schemas: Any, allow_tools: bool = True, on_event: Any = lambda event: None, thinking: Any = None) -> Any:
        recorder = _recorder.get()
        summary = messages[-1]["role"] == "user" and messages[-1]["content"].startswith(SUMMARY_START)
        if not summary and recorder.used_up:
            # 第一条是系统提示词。上一批工具结果都已经在里面，所以每个工具调用都有对应的结果。
            notices = prompts.LIMIT_NOTICES.values()
            raise RequestLimit([message for message in messages[1:] if message["content"] not in notices])
        for attempt in itertools.count(1):
            await monitor.before(recorder)
            started = time.perf_counter()
            try:
                reply, finish_reason, usage, ttft_s = await complete(messages, schemas, allow_tools, on_event, thinking)
                break
            except Exception as exc:
                recorder.errors.append(f"第 {len(recorder.requests) + 1} 次请求：{type(exc).__name__}: {exc}"[:500])
                delay = monitor.retry_delay(recorder, exc, attempt)
                if delay is None:
                    raise TrialStopped(f"连续 {attempt} 次请求出错：{type(exc).__name__}: {exc}"[:300]) from exc
                await asyncio.sleep(delay)
        tools = [call["function"]["name"] for call in reply.get("tool_calls") or []]
        recorder.add(usage, time.perf_counter() - started, summary, tools)
        return reply, finish_reason, usage, ttft_s

    return wrapper


class RecordedCompactor(Compactor):
    """把每次压缩记到当前这道题上。题目没答完时，拿不到循环自己的记录。"""

    def __init__(self, *args: Any):
        super().__init__(*args)
        _recorder.get().compactor = self

    async def compact(self, force: bool = False) -> dict[str, Any] | None:
        done = await super().compact(force)
        if done:
            _recorder.get().add_compaction(done)
        return done


def use_gateway(complete: Any = None) -> None:
    """只在这个进程里换成评测用的模型和系统提示词。官方没有系统提示词，循环只会加上当天日期。

    complete 用来换成假模型，只在演示和测试时传。
    """
    os.environ["MAGPIE_KEY"] = GATEWAY_KEY
    models.use(Model("benchmark", "openai", GATEWAY, "MAGPIE_KEY", MODEL, POLICY["window"], replay_reasoning=True))
    prompts.SYSTEM_PROMPT = prompts.LANGUAGE_RULE = ""
    llm.complete = recorded(complete or llm.complete)
    runner.Compactor = RecordedCompactor


@cache
def query_template() -> str:
    """官方的答题提示词，带 get_document 的版本。"""
    return load_module(OFFICIAL_REPO / "search_agent" / "prompts.py").QUERY_TEMPLATE


def load_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = keep
    return module


async def answer(
    item: dict[str, Any],
    server: KnowledgeBase,
    strategy: str,
    store: Store,
    max_requests: int = MAX_REQUESTS,
    max_context: int | None = MAX_CONTEXT,
    history: list[Message] | None = None,
    token_scale: float = 1.0,
) -> tuple[dict[str, Any], dict[str, Any], Exception | None]:
    """回答一道题，返回完整记录、带到下一题的内容（历史和长度的校准比例）和错误。

    出错时记录里是已经发生的部分。用完请求次数不算出错，历史停在最后一批工具结果。
    """
    toolbox = SearchToolbox(server)
    recorder = Recorder(item["query_id"], toolbox, max_requests, max_context)
    _recorder.set(recorder)
    started, run, error, stopped, messages = time.perf_counter(), None, None, "error", []
    try:
        prompt = query_template().format(Question=item["query"])
        window = min(POLICY["window"], NONE_WINDOW) if strategy == "none" else POLICY["window"]
        policy = Compaction(strategy=strategy, **{**POLICY, "window": window})
        run = await runner.run_agent(prompt, toolbox, history, compaction=policy, store=store, token_scale=token_scale)
        messages = run.messages
    except RequestLimit as exc:
        stopped = "max_requests"
        messages = [*exc.messages, {"role": "assistant", "content": UNANSWERED}]
    except Exception as exc:
        error = exc
        recorder.errors.append(f"{type(exc).__name__}: {exc}"[:500])
    carried = {"history": messages, "token_scale": recorder.compactor.scale if recorder.compactor else token_scale}
    elapsed_s = time.perf_counter() - started - recorder.waited
    return make_record(item, strategy, recorder, run, elapsed_s, stopped), carried, error


async def answer_session(
    items: list[dict[str, Any]],
    *args: Any,
    on_question: Callable[[list[dict[str, Any]]], None] = lambda records: None,
    **options: Any,
) -> tuple[list[dict[str, Any]], Exception | None]:
    """依次回答同一个会话里的题，前面的全部历史带到下一题。没答完的题不影响后面的，出错才停。

    每答完一题，把到这时为止的记录交给 on_question。
    """
    records, carried, opened = [], {}, set()
    for turn, item in enumerate(items, 1):
        record, carried, error = await answer(item, *args, **carried, **options)
        record.update(
            session=session_id(items),
            turn=turn,
            followup=item.get("followup", False),
            reopened_docids=[id for id in record["opened_docids"] if id in opened],
        )
        opened.update(record["opened_docids"])
        records.append(record)
        if error is not None:
            return records, error
        on_question(records)
    return records, None


def session_id(items: list[dict[str, Any]]) -> str:
    """由会话里的题号组成，不含末尾回头问的题。"""
    return "-".join(item["query_id"] for item in items if not item.get("followup"))


def session_of(record: dict[str, Any]) -> str:
    return record.get("session", record["id"])  # 早先的单轮记录没有 session


def make_sessions(
    sample: list[dict[str, Any]], ids: list[str], turns: int | None, followups: list[dict[str, Any]]
) -> list[list[dict[str, Any]]]:
    """turns 为空时每题一个会话；否则按样本里的顺序，每 turns 题连成一个会话，全部答完后，按原题的顺序接上选定的回头问的题。"""
    questions = {item["query_id"]: item for item in sample}
    if unknown := [id for id in ids if id not in questions]:
        raise ValueError(f"样本里没有这些题：{unknown}")
    if turns is None:
        return [[questions[id]] for id in ids]
    chosen = [item for item in sample if item["query_id"] in ids]
    sessions = [chosen[start : start + turns] for start in range(0, len(chosen), turns)]
    for session in sessions:
        order = [item["query_id"] for item in session]
        extra = [item for item in followups if item["use"] and item["session"] == session_id(session)]
        session += [{**item, "followup": True} for item in sorted(extra, key=lambda item: order.index(item["about"]))]
    return sessions


def make_record(
    item: dict[str, Any], strategy: str, recorder: Recorder, run: loop.Run | None, elapsed_s: float, stopped: str
) -> dict[str, Any]:
    """stopped：没有答完时的原因，error 或 max_requests。"""
    requests, toolbox = recorder.requests, recorder.toolbox
    names = Counter(name for request in requests for name in request["tools"])
    normal = [request for request in requests if not request["summary"]]
    return {
        "id": item["query_id"],
        "strategy": strategy,
        "model": MODEL,
        "answer": run.answer if run else None,
        "stop_reason": run.stop_reason if run else stopped,
        "requests": len(requests),
        "tool_calls": sum(names.values()),
        "tools": dict(names),
        "history_reads": names[HISTORY_READ],
        "context_start": normal[0]["input"] if normal else None,
        "context_end": normal[-1]["input"] + normal[-1]["output"] if normal else None,
        "peak_context": max((r["input"] + r["output"] for r in requests), default=0),
        "input": sum(r["input"] for r in requests),
        "cached": sum(r["cached"] for r in requests),
        "output": sum(r["output"] for r in requests),
        "elapsed_s": round(elapsed_s, 1),
        "quota_waits": recorder.quota_waits,
        "compactions": recorder.compactions,
        "found_docids": toolbox.found,
        "opened_docids": toolbox.opened,
        "evidence_found": share(item["evidence_docids"], toolbox.found),
        "evidence_opened": share(item["evidence_docids"], toolbox.opened),
        "gold_found": share(item["gold_docids"], toolbox.found),
        "gold_opened": share(item["gold_docids"], toolbox.opened),
        "errors": recorder.errors,
        "failed_calls": sum(not call["ok"] for call in toolbox.calls),
        "request_log": requests,
        "call_log": toolbox.calls,
        "steps": run.steps if run else [],
    }


def share(wanted: list[str], seen: list[str]) -> float | None:
    return round(len(set(wanted) & set(seen)) / len(set(wanted)), 3) if wanted else None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    # 不能用 splitlines：正文里可能有 U+2028 这类字符，会把一行 JSON 拆开。
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


async def run_all(sessions: list[list[dict[str, Any]]], work: Any, output: Path, concurrency: int) -> str | None:
    """会话之间并发，每完成一个会话立刻写入。出错的会话写到 failed.jsonl，下次整个重做。返回停下来的原因。"""
    slots, stopped = asyncio.Semaphore(concurrency), None

    async def one(items: list[dict[str, Any]]) -> None:
        nonlocal stopped
        async with slots:
            if stopped:
                return
            records, error = await work(items)
            for record in records:
                append(output if error is None else output.with_name("failed.jsonl"), record)
            requests, seconds = sum(r["requests"] for r in records), sum(r["elapsed_s"] for r in records)
            reasons = " ".join(r["stop_reason"] for r in records)
            note = f"完成，{reasons}" if error is None else f"没有完成：{type(error).__name__}"
            print(f"== {session_id(items)} {note}，{requests} 次请求，{seconds:.0f}s", flush=True)
            if error is not None:
                # 正在跑的其他会话让它们跑完，不再开始新的。
                stopped = f"{session_id(items)} {type(error).__name__}: {error}"

    await asyncio.gather(*(one(items) for items in sessions))
    return stopped


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--ids", required=True, help="逗号分隔的 query_id")
    parser.add_argument("--strategy", choices=STRATEGIES, default="none")
    parser.add_argument("--turns", type=int, nargs="?", const=5, help="多轮：每几题连成一个会话，只写 --turns 时是 5")
    parser.add_argument("--concurrency", type=int, default=2, help="同时进行的会话数")
    parser.add_argument("--followups", type=Path, default=FOLLOWUPS, help="回头问的题，默认是调参用的那份")
    parser.add_argument("--max-requests", type=int, default=MAX_REQUESTS, help="每题最多请求几次模型，写摘要的不算")
    args = parser.parse_args()
    if not args.followups.exists():
        raise SystemExit(f"没有这个文件：{args.followups}")

    directory = RUNS / args.name
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "answers.jsonl"
    records = load_jsonl(output)
    if any(record["strategy"] != args.strategy for record in records):
        raise SystemExit("这个目录里是另一种策略的结果，请换一个目录名")
    sessions = make_sessions(load_jsonl(SAMPLE), args.ids.split(","), args.turns, load_jsonl(args.followups))
    done, wanted = {session_of(record) for record in records}, {session_id(items) for items in sessions}
    if args.turns and done - wanted:
        raise SystemExit("这个目录里有别的会话的结果，请换一个目录名")
    left = [items for items in sessions if session_id(items) not in done]
    extra = sum(item.get("followup", False) for items in left for item in items)
    skipped = len(sessions) - len(left)
    print(f"策略 {args.strategy}，要跑 {len(left)} 个会话，跳过已完成的 {skipped} 个；回头问的题 {extra} 道", flush=True)
    if not left:
        return

    use_gateway()
    # 多轮时不用外部的长度上限，由循环的 context_limit 处理。
    options = {"max_requests": args.max_requests, "max_context": None if args.turns else MAX_CONTEXT}
    with bm25_server(directory / "server.log") as url:
        print("检索服务已启动", flush=True)
        server, store = KnowledgeBase(LargeMessages(url)), Store(directory / "history.db")
        try:
            stopped = await run_all(
                left, lambda items: answer_session(items, server, args.strategy, store, **options), output, args.concurrency
            )
        finally:
            await server.close()
    print(f"停下来了：{stopped}" if stopped else "全部完成", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
