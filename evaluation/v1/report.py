"""给一次评测判分并汇总，不调用模型，可以反复判：uv run python -m evaluation.v1.report 名称"""
from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from evaluation.common import RUNS, load_jsonl
from evaluation.v1 import tools
from evaluation.v1.grade import Item, grade, load
from evaluation.v1.make_questions import GROUPS

MODES = {"full": "完整版", "basic": "精简版"}
Record = dict[str, Any]
Key = tuple[str, int]  # 题号和第几遍


def judge(item: Item, record: Record) -> dict[str, Any]:
    return {**grade(item, record), "repeat": record["repeat"]}


def verdicts(folder: Path) -> dict[str, str]:
    """人判的结果，写在 manual.json 里，例如 {"c29-1": "pass", "c30-1": "fail"}，数字是第几遍。原始记录不动。"""
    path = folder / "manual.json"
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if wrong := {*found.values()} - {"pass", "fail"}:
        raise SystemExit(f"{path} 里只能写 pass 或 fail：{'、'.join(map(str, wrong))}")
    return found


def latest(folder: Path) -> dict[Key, Record]:
    """每道题每一遍的记录，重跑过的以最后一次为准。"""
    return {(row["id"], row["repeat"]): row for row in load_jsonl(folder / "records.jsonl")}


def spent(folder: Path) -> float:
    """这一组花掉的全部费用，包括没跑完和重跑的。"""
    return sum(row["cost"] for name in ("records.jsonl", "unfinished.jsonl") for row in load_jsonl(folder / name))


def short(tokens: float) -> str:
    for size, unit in ((1e6, "M"), (1e3, "K")):
        if tokens >= size:
            return f"{tokens / size:.1f}{unit}"
    return f"{tokens:.0f}"


def rate(right: int, total: int) -> str:
    """四舍五入的百分比，括号里是分数。"""
    return f"{math.floor(right / total * 1000 + 0.5) / 10:g}%（{right}/{total}）" if total else "—"


def names(keys: Iterable[Key]) -> str:
    return "、".join(f"{id} 第 {repeat} 遍" for id, repeat in keys) or "无"


def _numbers(records: list[Record]) -> str:
    """工具调用、token、缓存命中、费用和用时，都是平均每遍的。"""
    count = max(len(records), 1)
    sent, cached = (sum(one["usage"][key] for one in records) for key in ("input", "cached"))
    cells = [
        f"{sum(len(one['calls']) for one in records) / count:.1f}",
        short(sum(one["tokens"] for one in records) / count),
        f"{cached / max(sent, 1):.0%}",
        f"${sum(one['cost'] for one in records) / count:.4f}",
        f"{sum(one['elapsed_s'] for one in records) / count:.0f}s",
    ]
    return " | ".join(cells)


def _scenes(items: dict[str, Item], graded: dict[Key, dict[str, Any]]) -> list[str]:
    """小场景每题跑几遍，看稳不稳定。没跑满的不算在“全过”里。"""
    found: dict[str, list[str]] = {}
    for (id, _), one in graded.items():
        if items[id]["group"] == "scene":
            found.setdefault(id, []).append(one["status"])
    if not found:
        return []
    whole = {id: statuses for id, statuses in found.items() if len(statuses) >= items[id]["repeat"]}
    steady = sum({*statuses} == {"pass"} for statuses in whole.values())
    every = [status for statuses in found.values() for status in statuses]
    lines = [f"小场景：3 遍全过的题 {rate(steady, len(whole))}，单次通过率 {rate(every.count('pass'), len(every))}。", ""]
    if left := sorted(found.keys() - whole.keys()):
        lines += [f"没跑满 3 遍，不算在“全过”里：{'、'.join(left)}", ""]
    return lines


def _metrics(items: dict[str, Item], records: list[Record], passed: str) -> list[str]:
    """任务通过率、工具用得对不对，走了多少步。"""
    chosen = [right for row in records for right in tools.chosen(row)]
    found = [right for row in records for right in tools.found(items[row["id"]], row)]
    model, service, count = tools.failed(row for row in records if row["id"] not in tools.RULES["apart"])
    apart = [(id, *tools.failed(row for row in records if row["id"] == id)) for id in tools.RULES["apart"]]
    lines = ["### 指标", "", *(f"- {one}" for one in tools.DEFINITIONS), "", "| 指标 | 结果 |", "|---|---:|"]
    lines += [f"| 任务通过率 | {passed} |", f"| 工具选择准确率 | {rate(sum(chosen), len(chosen))} |"]
    lines += [f"| 关键资料命中率 | {rate(sum(found), len(found))} |"]
    lines += [f"| {name} | {rate(part, whole)} |" for name, part, whole in tools.rates(model, service, count)]
    lines += [f"| {id}（{tools.RULES['apart'][id]}）失败的调用占比 | {rate(bad + broken, all)} |" for id, bad, broken, all in apart if all]
    lines += ["", "| 组别 | 步数（中位 / P90 / 最多） | 调用次数（中位 / P90 / 最多） |", "|---|---:|---:|"]
    for group, (title, _) in GROUPS.items():
        if rows := [row for row in records if row["group"] == group]:
            lines.append(f"| {title} | {tools.spread([len(row['steps']) for row in rows])} | {tools.spread([len(row['calls']) for row in rows])} |")
    return [*lines, ""]


def one_mode(mode: str, items: dict[str, Item], folder: Path) -> tuple[list[str], dict[Key, dict[str, Any]]]:
    records = {key: row for key, row in latest(folder).items() if key[0] in items}
    graded, manual = {key: judge(items[key[0]], row) for key, row in records.items()}, verdicts(folder)
    judged = [key for key, one in graded.items() if one["status"] == "manual" and f"{key[0]}-{key[1]}" in manual]
    for key in judged:
        graded[key]["status"] = manual[f"{key[0]}-{key[1]}"]
    (folder / "grades.jsonl").write_text("".join(json.dumps(one, ensure_ascii=False) + "\n" for one in graded.values()), encoding="utf-8")

    def those(*statuses: str) -> list[Key]:
        return sorted(key for key, one in graded.items() if one["status"] in statuses)

    lines = [
        f"## {MODES[mode]}",
        "",
        "| 组别 | 任务通过率 | 要点得分率 | 格式错误 | 工具调用 | token | 缓存命中 | 费用 | 用时 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    passed = "—"
    for group, title in [*((group, title) for group, (title, _) in GROUPS.items()), ("", "合计")]:
        keys = [key for key in graded if group in ("", items[key[0]]["group"])]
        counted = [graded[key] for key in keys if graded[key]["status"] != "manual"]
        if keys:
            statuses = [one["status"] for one in counted]
            points = rate(sum(one["right"] for one in counted), sum(one["total"] for one in counted))
            numbers = _numbers([records[key] for key in keys])
            passed = rate(statuses.count("pass"), len(counted))
            lines.append(f"| {title} | {passed} | {points} | {statuses.count('format')} | {numbers} |")
    lines += ["", "工具调用、token、费用和用时都是平均每遍的；token 是输入加输出，包括写摘要和整理记忆。", "", *_scenes(items, graded)]

    if mode == "full" and records:  # 规则是按完整版的工具写的
        lines += _metrics(items, [*records.values()], passed)  # 上面最后一行是合计
    broken = {(row["id"], row["repeat"]) for row in load_jsonl(folder / "unfinished.jsonl")} - records.keys()
    lines += [
        f"- 跑了 {len(records)} 遍，累计 ${spent(folder):.3f}，包括没跑完和重跑的",
        f"- 要人看：{names(those('manual'))}",
        f"- 由人判的：{names(sorted(judged))}",
        f"- 没有跑完，下次重跑：{names(sorted(broken))}",
        f"- 工具接口出过错，成绩照算：{names(sorted(key for key, row in records.items() if row['outages']))}",
        f"- 屏蔽过 KAIgent 自己的仓库：{names(sorted(key for key, row in records.items() if row['leaked']))}",
        "",
        "没通过的：",
        "",
    ]
    for key in those("fail", "format"):
        wrong = [point for point, right in graded[key]["points"].items() if not right]
        lines.append(f"- {names([key])}：{'格式错误' if graded[key]['status'] == 'format' else '，'.join(wrong) or '人判的'}")
    return [*lines, *([] if those("fail", "format") else ["- 无"]), ""], graded


def compare(items: dict[str, Item], graded: dict[str, dict[Key, dict[str, Any]]], folder: Path) -> list[str]:
    """两组都跑过、都由程序判的 A/B 题。"""
    counted = [{key for key, one in all.items() if one["status"] != "manual"} for all in graded.values()]
    keys = sorted(key for key in set.intersection(*counted) if items[key[0]]["ab"])
    passed = {mode: {key for key in keys if graded[mode][key]["status"] == "pass"} for mode in MODES}
    lines = ["## A/B", "", "| | 任务通过率 | 工具调用 | token | 缓存命中 | 费用 | 用时 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, title in MODES.items():
        records = latest(folder / mode)
        lines.append(f"| {title} | {rate(len(passed[mode]), len(keys))} | {_numbers([records[key] for key in keys])} |")
    only = [f"- 只有{MODES[a]}通过：{names(sorted(passed[a] - passed[b]))}" for a, b in (("full", "basic"), ("basic", "full"))]
    return [*lines, "", *only, ""]


def report(folder: Path) -> str:
    items = {item["id"]: item for item in load()}
    lines, graded = [f"# 评测结果：{folder.name}", ""], {}
    for mode, title in MODES.items():
        rows = [*latest(folder / mode).values()]
        if not rows and not (folder / mode / "unfinished.jsonl").exists():
            continue
        for name, key in (("模型", "model"), ("代码", "commit"), ("题集", "version")):
            lines.append(f"- {title}的{name}：{'、'.join(sorted({row[key] for row in rows})) or '—'}")
        dates = sorted({row["date"][:10] for row in rows})
        lines += [f"- {title}的日期：{'、'.join(dates) or '—'}", ""]
        found, graded[mode] = one_mode(mode, items, folder / mode)
        lines += found
    if not graded:
        raise SystemExit(f"{folder} 里还没有结果")
    if len(graded) == len(MODES):
        lines += compare(items, graded, folder)
    text = "\n".join(lines)
    (folder / "report.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(report(RUNS / sys.argv[1]))
