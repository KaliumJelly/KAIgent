"""用官方判分提示词给答案打分，并汇总数字。判分模型只看题目、最终答案和标准答案，看不到查找过程。

uv run python -m benchmarks.browsecomp_plus.judge 结果目录名
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import re
import sys
from functools import cache
from typing import Any

from openai import AsyncOpenAI

from benchmarks.browsecomp_plus.retrieval import OFFICIAL_REPO
from benchmarks.browsecomp_plus.run import GATEWAY, GATEWAY_KEY, RUNS, SAMPLE, append, load_jsonl

JUDGE_MODEL = "trae-cn/minimax-m4"  # 和答题模型不是同一家，选定后全程不换
# DeepSeek 官方空闲时段的价格，元 / 百万 token，只用来折算。
PRICES = {"cached": 0.02, "missed": 1.0, "output": 4.0}


@cache
def grader_template() -> str:
    """官方脚本依赖 vllm，不能直接导入，所以只取出其中的提示词。"""
    source = (OFFICIAL_REPO / "scripts_evaluation" / "evaluate_run.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "GRADER_TEMPLATE":
            return ast.literal_eval(node.value.func.value).strip()
    raise RuntimeError("官方脚本里没有找到 GRADER_TEMPLATE")


def parse_verdict(text: str) -> bool:
    verdicts = re.findall(r"^\W*correct\W*:\W*(yes|no)\b", text, re.IGNORECASE | re.MULTILINE)
    if not verdicts:
        raise ValueError("判分结果里没有 correct: yes/no")
    return verdicts[-1].lower() == "yes"


async def judge(item: dict[str, Any], response: str) -> dict[str, Any]:
    prompt = grader_template().format(question=item["query"], response=response, correct_answer=item["answer"])
    client = AsyncOpenAI(api_key=GATEWAY_KEY, base_url=GATEWAY, timeout=300)
    reply = await client.chat.completions.create(model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}])
    text = reply.choices[0].message.content or ""
    return {"id": item["query_id"], "judge": JUDGE_MODEL, "correct": parse_verdict(text), "raw": text}


def cost(record: dict[str, Any]) -> float:
    missed = record["input"] - record["cached"]
    return (record["cached"] * PRICES["cached"] + missed * PRICES["missed"] + record["output"] * PRICES["output"]) / 1_000_000


def summary(records: list[dict[str, Any]], verdicts: dict[str, bool]) -> str:
    """只有编号和数字，可以放心显示。"""
    lines = ["题号 | 对错 | 请求 | 搜索/打开 | 上下文峰值 | 总输入 | 命中率 | 输出 | 耗时 | 证据搜到/打开 | 金标搜到/打开 | 折算费用"]
    for r in records:
        verdict = "没答完" if r["answer"] is None else {True: "对", False: "错", None: "未判"}[verdicts.get(r["id"])]
        tools = f"{r['tools'].get('search', 0)}/{r['tools'].get('get_document', 0)}"
        lines.append(
            f"{r['id']} | {verdict} | {r['requests']} | {tools} | {r['peak_context']:,} | {r['input']:,}"
            f" | {r['cached'] / max(r['input'], 1):.1%} | {r['output']:,} | {r['elapsed_s']:.0f}s"
            f" | {r['evidence_found']:.0%}/{r['evidence_opened']:.0%} | {r['gold_found']:.0%}/{r['gold_opened']:.0%} | {cost(r):.3f} 元"
        )
    lines.append(f"合计 {len(records)} 题，折算费用 {sum(map(cost, records)):.3f} 元")
    return "\n".join(lines)


def session_summary(records: list[dict[str, Any]]) -> str:
    """多轮时每道题在会话里的位置、上下文变化和压缩情况。同样只有编号和数字。"""
    lines = ["会话 | 第几题 | 题号 | 上下文 开始→结束 | 压缩（级别:折叠数 前→后） | 查回原文 | 重开旧文档 | 结束原因"]
    for r in records:
        compactions = "；".join(f"{c['level']}:{c['folded']} {c['before']:,}→{c['after']:,}" for c in r["compactions"]) or "无"
        lines.append(
            f"{r['session']} | {r['turn']} | {r['id']} | {r['context_start'] or 0:,}→{r['context_end'] or 0:,} | {compactions}"
            f" | {r['history_reads']} | {len(r['reopened_docids'])} | {r['stop_reason']}"
        )
    return "\n".join(lines)


def report(records: list[dict[str, Any]], verdicts: dict[str, bool]) -> str:
    """回头问的题单独列，不算进主成绩。"""
    parts = [summary([r for r in records if not r.get("followup")], verdicts)]
    if followups := [r for r in records if r.get("followup")]:
        parts.append("回头问的题\n" + summary(followups, verdicts))
    if any(r.get("turn", 1) > 1 for r in records):
        parts.append(session_summary([r for r in records if "turn" in r]))
    return "\n\n".join(parts)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    args = parser.parse_args()

    directory = RUNS / args.name
    records, output = load_jsonl(directory / "answers.jsonl"), directory / "judgments.jsonl"
    # 调参和正式测试的回头问分开存，编号不重复，这里一起读。
    followups = [item for path in sorted(SAMPLE.parent.glob("browsecomp_followups*.jsonl")) for item in load_jsonl(path)]
    questions = {item["query_id"]: item for item in [*load_jsonl(SAMPLE), *followups]}
    verdicts = {result["id"]: result["correct"] for result in load_jsonl(output)}
    for record in records:
        # 用完请求次数的题没有答案，不判分。
        if record["id"] in verdicts or record["answer"] is None:
            continue
        result = await judge(questions[record["id"]], record["answer"])
        append(output, result)
        verdicts[record["id"]] = result["correct"]
    # 中途停下的题没有答案，不判分，只列出用量。
    answered = {record["id"] for record in records}
    unfinished = {record["id"]: record for record in load_jsonl(directory / "failed.jsonl") if record["id"] not in answered}
    print(f"判分模型 {JUDGE_MODEL}\n{report([*records, *unfinished.values()], verdicts)}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
