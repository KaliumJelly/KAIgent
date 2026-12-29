"""用 RAGAS 给知识库题打分：Faithfulness 和 Context Recall。

uv run --group eval python -m evaluation.ragas_scores 结果目录名 [--concurrency 5]
"""
from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
from typing import Any

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from agent.harness.toolbox import KNOWLEDGE_PREFIX
from evaluation.judge import JUDGE_MODEL, _client, tool_calls
from evaluation.run import RUNS, load_jsonl, load_questions, run_all

MAX_TOKENS = 16384  # 思考内容也算在内


def build_metrics() -> dict[str, Any]:
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRecall, Faithfulness

    llm = llm_factory(JUDGE_MODEL, client=_client(), max_tokens=MAX_TOKENS)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


def number(value: float) -> float | None:
    return None if math.isnan(value) else round(float(value), 3)


async def score(item: dict[str, Any], record: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    question, answer, reference = item["question"], record["answers"][0], item["answer"]
    contexts = [call["result"] for call in tool_calls(record) if call["ok"] and call["name"].startswith(KNOWLEDGE_PREFIX)]
    everything = [call["result"] for call in tool_calls(record) if call["ok"]]
    # 忠实度对照所有成功的工具结果，网页和论文也算，一条都没有时没有定义；覆盖率只看知识库，没有查到资料时是 0。
    faithfulness, context_recall = None, 0.0
    if everything:
        result = await metrics["faithfulness"].ascore(
            user_input=question, response=answer, retrieved_contexts=everything
        )
        faithfulness = number(result.value)
    if contexts:
        result = await metrics["context_recall"].ascore(
            user_input=question, retrieved_contexts=contexts, reference=reference
        )
        context_recall = number(result.value)
    return {
        "id": item["id"],
        "faithfulness": faithfulness,
        "context_recall": context_recall,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    directory, questions, metrics = RUNS / args.name, load_questions(), build_metrics()
    records = {record["id"]: record for record in load_jsonl(directory / "answers.jsonl")}
    output = directory / "ragas.jsonl"
    done = {result["id"] for result in load_jsonl(output)}
    items = [questions[id] for id in records if id not in done]
    items = [item for item in items if item["group"] == "main" and item["section"] == "知识库"]
    failed = await run_all(items, output, lambda item: score(item, records[item["id"]], metrics), args.concurrency)
    print(f"RAGAS：本次 {len(items)} 题，失败 {failed} 题，结果在 {output}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
