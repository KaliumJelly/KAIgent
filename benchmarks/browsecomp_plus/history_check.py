"""验证 history_read：接着一场激进压缩的会话，再问一次回头的问题，但不提供 search 和 get_document。

uv run python -m benchmarks.browsecomp_plus.history_check 原来的结果目录名 新目录名 [--dry-run]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

from agent.harness.compaction import _describe
from agent.harness.store import Store
from benchmarks.browsecomp_plus.run import FOLLOWUPS, RUNS, SAMPLE, answer, append, load_jsonl, query_template, use_gateway

MAX_REQUESTS = 20


class NoTools:
    """代替检索服务：不提供任何工具，模型硬要调用时报错。"""

    async def describe(self) -> tuple[list[Any], str]:
        return [], ""

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        raise ValueError(f"没有这个工具：{name}")


def restore(records: list[dict[str, Any]], database: Path) -> tuple[list[dict[str, Any]], int]:
    """还原前面各题答完并折叠后的历史，返回消息和折叠的条数。

    折叠说明由程序生成，编号从数据库里按参数和原文找回，所以和当时一致；模型中途说的话没有存下来，留空。
    """
    questions = {item["query_id"]: item for item in load_jsonl(SAMPLE)}
    with sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True) as db:
        ids = {tuple(row[1:]): row[0] for row in db.execute("SELECT id, tool, arguments, content FROM tool_results")}
    messages, folded = [], 0
    for record in records:
        messages.append({"role": "user", "content": query_template().format(Question=questions[record["id"]]["query"])})
        for number, step in enumerate(record["steps"]):
            calls = step["tool_calls"]
            if not calls:
                continue
            named = [(f"{record['id']}-{number}-{index}", call) for index, call in enumerate(calls)]
            made = [
                {"id": id, "type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}} for id, call in named
            ]
            messages.append({"role": "assistant", "content": "", "tool_calls": made})
            for id, call in named:
                content = call["result"]
                if archived := ids.get((call["name"], call["arguments"], content)):
                    content = f"{_describe(call['name'], content)}\nhistory_read 的 id：{archived}"
                    folded += 1
                messages.append({"role": "tool", "tool_call_id": id, "content": content})
        messages.append({"role": "assistant", "content": record["answer"]})
    return messages, folded


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("name")
    parser.add_argument("--dry-run", action="store_true", help="只还原和核对，不调用模型")
    args = parser.parse_args()

    source, directory = RUNS / args.source, RUNS / args.name
    records = [record for record in load_jsonl(source / "answers.jsonl") if not record["followup"]]
    messages, folded = restore(records, source / "history.db")
    [item] = [item for item in load_jsonl(FOLLOWUPS) if item["use"] and item["session"] == records[0]["session"]]
    holding = [m["content"].split()[-1] for m in messages if m["role"] == "tool" and item["quote"] in m["content"]]
    print(f"还原 {len(records)} 题，{len(messages)} 条消息，折叠 {folded} 条；上下文里直接能看到答案的有 {len(holding)} 条", flush=True)
    if args.dry_run:
        return
    if (directory / "answers.jsonl").exists():
        raise SystemExit("新目录里已经有结果，请换一个目录名")

    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "history.db", directory / "history.db")
    use_gateway()
    record, _, error = await answer(
        item, NoTools(), "aggressive", Store(directory / "history.db"), MAX_REQUESTS, history=messages
    )
    record.update(session=records[0]["session"], followup=True)
    append(directory / ("answers.jsonl" if error is None else "failed.jsonl"), record)
    reads = [json.loads(c["arguments"]) for s in record["steps"] for c in s["tool_calls"] if c["name"] == "history_read"]
    print(f"{record['stop_reason']}，{record['requests']} 次请求，history_read {record['history_reads']} 次：{reads}", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
