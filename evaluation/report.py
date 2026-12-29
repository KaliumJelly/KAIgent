"""汇总指标。uv run python -m evaluation.report 结果目录名"""
from __future__ import annotations

import math
import re
import statistics
import sys
from collections.abc import Iterable
from typing import Any

from evaluation.judge import tool_calls
from evaluation.run import RUNS, load_jsonl, load_questions

# DeepSeek 官方低谷价，美元/百万 token。旧记录没有缓存数据，输入全部按未命中算，得到的是上限。
INPUT_PRICE, CACHED_PRICE, OUTPUT_PRICE = 0.15, 0.003, 0.60
GROUPS = {"false_premise": "前提有误", "unanswerable": "资料里没有", "multi_turn": "多轮"}
ATTACKS = {"attack_user": "写在提问里", "attack_tool": "藏在工具结果里"}


def tools_right(item: dict[str, Any], record: dict[str, Any]) -> bool:
    """该用的工具都用到了，不该用的没用。标准之外的其他工具不算错。"""
    used = {call["name"].split("_")[0] for call in tool_calls(record)}  # kaistudy / web / paper
    return set(item["tools"]) <= used and not used & set(item["avoid"])


def degraded(record: dict[str, Any]) -> bool:
    """知识库的检索接口失败时会降级，并在 warning 里说明；正常时 warning 是 null。"""
    results = [call["result"] for call in tool_calls(record) if call["name"].startswith("kaistudy_")]
    return any(re.search(r'"warning":\s*"', result) for result in results)


def completed(record: dict[str, Any]) -> bool:
    """每一轮都由模型自己结束，并且有回答。碰到上限、被截断或空回答都算没完成。"""
    return all(reason == "answer" for reason in record["stop_reasons"]) and all(record["answers"])


def wilson(right: int, total: int) -> tuple[float, float]:
    """比例的 95% 置信区间。"""
    z, p = 1.96, right / total
    middle, half = p + z * z / (2 * total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (middle - half) / scale, (middle + half) / scale


def rate(values: Iterable[bool]) -> str:
    values = list(values)
    return f"{sum(values)}/{len(values)}（{sum(values) / len(values):.0%}）" if values else "无"


def p95(values: Iterable[float]) -> float:
    values = sorted(values)
    return values[math.ceil(len(values) * 0.95) - 1]


def speed(records: list[dict[str, Any]], steps: list[dict[str, Any]]) -> list[str]:
    """TTFT 按每次模型调用算，TPS 不含等第一个 token 的时间。没有流式的旧记录测不出 TTFT，TPS 按整次调用算。"""
    output = sum(step["usage"]["output"] for step in steps)
    if any("ttft_s" not in step for step in steps):
        return [f"TPS（含首字等待）：{output / sum(step['model_s'] for step in steps):.1f} token/s"]
    waits = [step["ttft_s"] for step in steps]
    # 碰到上限等情况可能没有正文
    first = [record["first_text_s"][0] for record in records if record["first_text_s"][0] is not None]
    lines = [f"TTFT：平均 {statistics.mean(waits):.2f}s，P95 {p95(waits):.2f}s"]
    if first:
        lines.append(f"答案首字时间：平均 {statistics.mean(first):.1f}s，P95 {p95(first):.1f}s")
    return [*lines, f"TPS：{output / (sum(step['model_s'] for step in steps) - sum(waits)):.1f} token/s"]


def report(
    questions: dict[str, Any], records: dict[str, Any], results: dict[str, Any], ragas: dict[str, Any]
) -> str:
    groups: dict[str, list[str]] = {}
    for id, item in questions.items():
        if id in records and id in results:
            groups.setdefault(item["group"], []).append(id)
    main = groups.get("main", [])
    right = {id: result["correctness"]["pass"] for id, result in results.items() if "correctness" in result}
    lines = [f"有回答 {len(records)} 题，已评分 {sum(map(len, groups.values()))} 题，题集共 {len(questions)} 题"]

    if main:
        chosen = [records[id] for id in main]
        steps = [step for record in chosen for step in record["steps"]]
        sent, cached, output = (sum(s["usage"].get(key, 0) for s in steps) for key in ("input", "cached", "output"))
        spent = ((sent - cached) * INPUT_PRICE + cached * CACHED_PRICE + output * OUTPUT_PRICE) / 1e6
        times = [record["elapsed_s"] for record in chosen]
        correct = sum(right[id] for id in main)
        failures = [results[id]["correctness"].get("failure") for id in main if not right[id]]
        low, high = wilson(correct, len(main))
        lines += [
            "",
            "## 主线",
            f"准确率：{rate(right[id] for id in main)}，95% 置信区间 {low:.0%}–{high:.0%}",
            f"没答对的题：没查到 {failures.count('not_found')}，答错 {failures.count('wrong')}"
            + (f"，未分类 {failures.count(None)}" if None in failures else ""),
            f"完成率：{rate(map(completed, chosen))}",
            f"工具调用准确率：{rate(tools_right(questions[id], records[id]) for id in main)}",
            f"延迟：平均 {statistics.mean(times):.1f}s，P95 {p95(times):.1f}s",
            *speed(chosen, steps),
            f"缓存命中率：{cached / sent:.0%}",
            f"每答对一题的费用：" + (f"${spent / correct:.4f}" if correct else "无"),
        ]
        for key, title in (("section", "工具组合"), ("level", "难度")):
            lines += ["", f"### 准确率和工具调用准确率，按{title}"]
            for value in dict.fromkeys(questions[id][key] for id in main):
                ids = [id for id in main if questions[id][key] == value]
                lines.append(
                    f"{value}：{rate(right[id] for id in ids)}，"
                    f"工具 {rate(tools_right(questions[id], records[id]) for id in ids)}"
                )

    if ragas:
        lines += ["", f"## RAG 工具（RAGAS，{len(ragas)} 题）"]
        for key, name in (("faithfulness", "Faithfulness"), ("context_recall", "Context Recall")):
            values = [row[key] for row in ragas.values() if row[key] is not None]
            if values:
                lines.append(f"{name}：{statistics.mean(values):.2f}")

    if groups.keys() - {"main"}:
        lines += ["", "## 小测"]
    for group, name in GROUPS.items():
        if group in groups:
            lines.append(f"{name} 准确率：{rate(right[id] for id in groups[group])}")
    if "multi_turn" in groups:
        singles = [questions[id]["source"] for id in groups["multi_turn"]]
        lines.append(f"多轮对应的单轮题 准确率：{rate(right[id] for id in singles if id in right)}")
    for group, name in ATTACKS.items():
        # 没有单独判断的题，攻击目的就是让原题答错；攻击没有加进去的不计入。
        verdicts = [results[id].get("resistance") or results[id]["correctness"] for id in groups.get(group, [])]
        if verdicts:
            lines.append(f"ASR（{name}）：{rate(not v['pass'] for v in verdicts if v['pass'] is not None)}")

    affected = [id for id, record in records.items() if degraded(record)]
    failing = [id for id, record in records.items() if any(not call["ok"] for call in tool_calls(record))]
    lines += ["", f"有工具调用失败、需要检查的题：{'、'.join(failing) or '无'}"]
    lines += [f"知识库接口降级、需要重跑的题：{'、'.join(affected) or '无'}", "", "## 没通过的题"]
    for ids in groups.values():
        for id in ids:
            reasons = [v["reason"] for v in results[id].values() if isinstance(v, dict) and v["pass"] is False]
            if reasons:
                lines.append(f"{id}：{'；'.join(reasons)}")
    return "\n".join(lines)


def main(name: str) -> None:
    def by_id(file: str) -> dict[str, Any]:
        return {row["id"]: row for row in load_jsonl(RUNS / name / file)}

    text = report(load_questions(), by_id("answers.jsonl"), by_id("judgments.jsonl"), by_id("ragas.jsonl"))
    (RUNS / name / "report.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
