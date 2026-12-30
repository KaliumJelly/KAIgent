"""给 GAIA 的结果判分并汇总，不调用模型，可以反复判：uv run python -m evaluation.gaia.report 名称

汇总里只有编号和数字，没有题目和答案。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

from evaluation.common import RUNS, load_jsonl
from evaluation.gaia.sample import LEVELS, REVISION
from evaluation.gaia.scorer import final_answer, question_scorer
from evaluation.v1 import tools
from evaluation.v1.report import _numbers, latest, rate, spent

SETS = {"formal": "正式", "trial": "试跑"}
NOTES = (
    "从 GAIA validation（公开答案的 165 题）里抽题，只抽没有附件或附件是图片的，其他附件都排除了，所以不能和官方排行榜上的成绩比",
    "每题只跑 1 遍；95% 区间用 Wilson 方法算，题少，区间很宽",
    "没有写 FINAL ANSWER 的算格式错误，也算答错",
    "工具调用成功率：成功的调用占多少。限流、超时、连不上和网站的 5xx 错误算接口故障；网站拒绝访问、网页不存在算普通失败；因为防泄露而屏蔽的调用不计入",
    "步数：请求模型的次数，不含后台整理记忆",
)
Item = dict[str, Any]
Record = dict[str, Any]


def judge(item: Item, record: Record) -> dict[str, Any]:
    given = final_answer((record["answers"] or [""])[-1])
    status = "format" if given is None else "pass" if question_scorer(given, item["answer"]) else "fail"
    return {"id": item["id"], "level": item["group"], "status": status}


def interval(right: int, total: int, z: float = 1.96) -> str:
    """Wilson 95% 区间。"""
    if not total:
        return "—"
    p, scale = right / total, 1 + z * z / total
    middle, half = p + z * z / (2 * total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    low, high = max(middle - half, 0) / scale, min((middle + half) / scale, 1)
    return f"{low:.1%} – {high:.1%}"


def allowed(record: Record) -> Record:
    """去掉被屏蔽的调用：它们显示成 404，不是模型猜错了。"""
    hidden = {(one["name"], json.dumps(one["arguments"], sort_keys=True)) for one in record["blocked"]}

    def key(call: dict[str, Any]) -> tuple[str, str]:
        try:
            return call["name"], json.dumps(json.loads(call["arguments"] or "{}"), sort_keys=True)
        except ValueError:
            return call["name"], ""

    return {**record, "calls": [call for call in record["calls"] if call["ok"] or key(call) not in hidden]}


def one_set(title: str, items: dict[str, Item], folder: Path) -> list[str]:
    records = {id: row for (id, _), row in latest(folder).items() if id in items}
    graded = {id: judge(items[id], row) for id, row in records.items()}
    (folder / "grades.jsonl").write_text("".join(json.dumps(one) + "\n" for one in graded.values()), encoding="utf-8")
    rows = [*records.values()]

    def listed(ids: list[str]) -> str:
        return "、".join(sorted(ids)) or "无"

    lines = [f"## {title}", ""]
    for name, key in (("模型", "model"), ("代码", "commit"), ("题集", "version")):
        lines.append(f"- {name}：{'、'.join(sorted({row[key] for row in rows})) or '—'}")
    lines += [f"- 日期：{'、'.join(sorted({row['date'][:10] for row in rows})) or '—'}", f"- 完成了 {len(rows)}/{len(items)} 题，累计 ${spent(folder):.3f}，包括没跑完和重跑的", ""]
    lines += ["| 级别 | 准确率 | 95% 区间 | 格式错误 | 工具调用 | token | 缓存命中 | 费用 | 用时 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    steps = [f"| 级别 | 步数（中位 / P90 / 最多） | 调用次数（中位 / P90 / 最多） | {' | '.join(name for name, _, _ in tools.rates(0, 0, 0))} |", "|---|---:|---:|---:|---:|---:|"]
    for level, name in [*((level, f"{level} 级") for level in LEVELS), ("", "合计")]:
        ids = [id for id in records if level in ("", items[id]["group"])]
        if not ids:
            continue
        chosen, statuses = [records[id] for id in ids], [graded[id]["status"] for id in ids]
        right = statuses.count("pass")
        lines.append(f"| {name} | {rate(right, len(ids))} | {interval(right, len(ids))} | {statuses.count('format')} | {_numbers(chosen)} |")
        shares = " | ".join(rate(part, whole) for _, part, whole in tools.rates(*tools.failed(map(allowed, chosen))))
        spreads = " | ".join(tools.spread([len(row[key]) for row in chosen]) for key in ("steps", "calls"))
        steps.append(f"| {name} | {spreads} | {shares} |")
    lines += ["", "工具调用、token、费用和用时都是平均每题的；token 是输入加输出，包括写摘要和整理记忆。", "", *steps, ""]
    broken = {row["id"] for row in load_jsonl(folder / "unfinished.jsonl")} - records.keys()
    leaked = [f"{id}（{len(row['blocked'])} 次）" for id, row in records.items() if row["leaked"]]
    pictures = [id for id in records if items[id]["steps"][0]["images"]]
    return [
        *lines,
        f"- 带图片的题：{rate(sum(graded[id]['status'] == 'pass' for id in pictures), len(pictures))}",
        f"- 没有跑完，下次重跑，不计入准确率：{listed([*broken])}",
        f"- 遇到过泄露，已经屏蔽，成绩照算：{listed(leaked)}",
        f"- 工具接口出过错，成绩照算：{listed([id for id, row in records.items() if row['outages']])}",
        f"- 格式错误：{listed([id for id, one in graded.items() if one['status'] == 'format'])}",
        f"- 答错：{listed([id for id, one in graded.items() if one['status'] == 'fail'])}",
        "",
    ]


def report(folder: Path, sets: dict[str, list[Item]]) -> str:
    lines = [f"# GAIA 评测结果：{folder.name}", "", *(f"- {note}" for note in NOTES), f"- 数据集版本：{REVISION}", ""]
    found = [(name, title) for name, title in SETS.items() if any((folder / name / file).exists() for file in ("records.jsonl", "unfinished.jsonl"))]
    if not found:
        raise SystemExit("还没有结果")
    for name, title in found:
        lines += one_set(title, {item["id"]: item for item in sets[name]}, folder / name)
    text = "\n".join(lines)
    (folder / "report.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    from evaluation.gaia.run import load

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(report(RUNS / sys.argv[1], load()[0]))
