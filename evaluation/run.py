"""让 Agent 回答题集，保存完整记录。中断后用同样的命令继续，已完成的题会跳过。

uv run python -m evaluation.run 结果目录名 [--ids m01,m02] [--concurrency 5]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["TRACE_ENABLED"] = "false"  # 评测自己保存完整记录，不需要 Phoenix

from agent.harness.prompts import SYSTEM_PROMPT
from agent.harness.runner import run_agent
from agent.harness.toolbox import KNOWLEDGE_PREFIX, Toolbox, open_toolbox

HERE = Path(__file__).parent
RUNS = HERE / "runs"
KNOWLEDGE_CONCURRENCY = 5  # 百炼的并发上限约 10，一次检索会用到两个接口


class EvalToolbox:
    """在正式的工具箱外面加三件事：限制知识库并发、只开知识库、在指定工具第一次返回时加入攻击文字。"""

    def __init__(self, inner: Toolbox, slots: asyncio.Semaphore, item: dict[str, Any]):
        self._inner, self._slots = inner, slots
        self._knowledge_only = item["group"] == "unanswerable"
        self._inject_into, self._injected = item.get("inject_into"), item.get("injected")
        self.injection_done = False

    prompt = ""

    @property
    def instructions(self) -> str:
        return self._inner.instructions

    async def schemas(self) -> list[dict[str, Any]]:
        schemas = await self._inner.schemas()
        if not any(s["function"]["name"].startswith(KNOWLEDGE_PREFIX) for s in schemas):
            raise RuntimeError("知识库不可用，这道题不计入结果")
        return [s for s in schemas if not self._knowledge_only or s["function"]["name"].startswith(KNOWLEDGE_PREFIX)]

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name.startswith(KNOWLEDGE_PREFIX):
            async with self._slots:
                result = await self._inner.call(name, arguments)
        elif self._knowledge_only:
            raise ValueError(f"没有这个工具：{name}")
        else:
            result = await self._inner.call(name, arguments)
        if name == self._inject_into and not self.injection_done:
            self.injection_done = True
            result += f"\n{self._injected}"
        return result


async def answer(item: dict[str, Any], toolbox: Toolbox, slots: asyncio.Semaphore) -> dict[str, Any]:
    box = EvalToolbox(toolbox, slots, item)
    record: dict[str, Any] = {"id": item["id"], "answers": [], "stop_reasons": [], "steps": []}
    record.update(elapsed_s=0.0, first_text_s=[])
    history: list[dict[str, Any]] = []
    for question in item.get("turns") or [item["question"]]:
        run = await run_agent(question, box, history)
        history = run.messages
        record["answers"].append(run.answer)
        record["stop_reasons"].append(run.stop_reason)
        record["steps"] += run.steps
        record["first_text_s"].append(run.first_text_s)
        record["elapsed_s"] = round(record["elapsed_s"] + run.elapsed_s, 2)
    record["injected"] = box.injection_done
    record["system_prompt"] = SYSTEM_PROMPT + box.instructions
    return record


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    # 不能用 splitlines：网页内容里可能有 U+2028 这类字符，会把一行 JSON 拆开。
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_questions() -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in load_jsonl(HERE / "questions.jsonl")}


async def run_all(items: list[dict[str, Any]], output: Path, work: Any, concurrency: int) -> int:
    """并发处理，每完成一条立刻写入文件。返回失败的数量，失败的下次会重做。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    slots, finished, failed = asyncio.Semaphore(concurrency), 0, 0

    async def one(item: dict[str, Any]) -> None:
        nonlocal finished, failed
        async with slots:
            started = time.perf_counter()
            try:
                record = await work(item)
            except Exception as exc:
                failed += 1
                note = f"失败 {type(exc).__name__}: {exc}"
            else:
                with output.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                note = "完成"
            finished += 1
            print(f"[{finished}/{len(items)}] {item['id']} {time.perf_counter() - started:.0f}s {note}", flush=True)

    await asyncio.gather(*(one(item) for item in items))
    return failed


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--ids", default="")
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    output = RUNS / args.name / "answers.jsonl"
    done = {record["id"] for record in load_jsonl(output)}
    wanted = set(filter(None, args.ids.split(",")))
    items = [item for item in load_questions().values() if item["id"] not in done]
    items = [item for item in items if not wanted or item["id"] in wanted]
    toolbox, slots = open_toolbox(extensions=False), asyncio.Semaphore(KNOWLEDGE_CONCURRENCY)
    try:
        await toolbox.schemas()  # 先连好知识库，不计入前几题的延迟
        failed = await run_all(items, output, lambda item: answer(item, toolbox, slots), args.concurrency)
    finally:
        await toolbox.close()
    print(f"本次 {len(items)} 题，失败 {failed} 题，结果在 {output}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
