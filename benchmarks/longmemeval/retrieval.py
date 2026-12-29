"""用 LongMemEval 的证据标注测 history_search 能不能搜到，不调用模型。

uv run python -m benchmarks.longmemeval.retrieval

把每题的历史对话导入内存里的临时数据库，用原问题直接搜。只用调试集的 30 题；出成绩用的 100 题只记题号，这里不碰。
屏幕上只有数字，没有题目和答案。
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent.harness.sessions import Sessions
from agent.runtime.loop import Run

DATASETS = Path(__file__).resolve().parents[2] / "datasets"
DATA = DATASETS / "longmemeval" / "longmemeval_s_cleaned.json"
SPLIT = DATASETS / "samples" / "longmemeval_split.json"
SEED, DEBUG, REPORT, EXTRA = 20261227, 30, 100, 100
CUTS = (5, 10)


def shares(types: Counter[str], size: int) -> dict[str, int]:
    """每种题型抽几题：按比例分，余数大的先补一题。"""
    exact = {kind: size * count / types.total() for kind, count in types.items()}
    result = {kind: int(value) for kind, value in exact.items()}
    for kind in sorted(exact, key=lambda kind: result[kind] - exact[kind])[: size - sum(result.values())]:
        result[kind] += 1
    return result


def split(items: list[dict[str, Any]]) -> dict[str, list[str]]:
    """固定种子抽题，两份互不重复。第一次运行时写下题号，之后一直用那一份。"""
    if not SPLIT.exists():
        types, groups = Counter(item["question_type"] for item in items), defaultdict(list)
        for item in items:
            groups[item["question_type"]].append(item["question_id"])
        chosen, rng = {"debug": [], "report": []}, random.Random(SEED)
        debug, report = shares(types, DEBUG), shares(types, REPORT)
        for kind in sorted(groups):
            ids = rng.sample(sorted(groups[kind]), debug[kind] + report[kind])
            chosen["debug"] += ids[: debug[kind]]
            chosen["report"] += ids[debug[kind] :]
        SPLIT.write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def unanswerable(id: str) -> bool:
    return id.endswith("_abs")


def draw_extra(items: list[dict[str, Any]], chosen: dict[str, list[str]]) -> list[str]:
    """再补 EXTRA 道出成绩的题，和名单里的都不重复。

    连同原来的，各题型的数量和无答案题的总数都和完整题集同比例；补的无答案题按它们在各题型里的分布分配。题型内固定种子随机抽。
    """
    types, size = {item["question_id"]: item["question_type"] for item in items}, REPORT + EXTRA
    have, used = Counter(types[id] for id in chosen["report"]), {*chosen["debug"], *chosen["report"]}
    without = Counter(kind for id, kind in types.items() if unanswerable(id))
    missing = round(size * without.total() / len(items)) - sum(map(unanswerable, chosen["report"]))
    empty, rng, extra = shares(without, missing), random.Random(f"{SEED}/extra"), []
    for kind, wanted in sorted(shares(Counter(types.values()), size).items()):
        unused = sorted(id for id in types if types[id] == kind and id not in used)
        count = empty.get(kind, 0)
        extra += rng.sample([id for id in unused if unanswerable(id)], count)
        extra += rng.sample([id for id in unused if not unanswerable(id)], wanted - have[kind] - count)
    return extra


def report200(items: list[dict[str, Any]]) -> list[str]:
    """原来的 100 道加上补的 100 道。补的题号也写进名单文件，之后一直用那一份。"""
    chosen = split(items)
    if "extra" not in chosen:
        chosen["extra"] = draw_extra(items, chosen)
        draft = SPLIT.with_suffix(".tmp")
        draft.write_text(json.dumps(chosen, indent=1), encoding="utf-8")
        draft.replace(SPLIT)
    return [*chosen["report"], *chosen["extra"]]


def parse_date(text: str) -> datetime:
    """数据里的时间，例如 2023/05/20 (Sat) 02:21，当作本机时区。"""
    return datetime(*map(int, re.findall(r"\d+", text)))


def by_date(item: dict[str, Any]) -> list[int]:
    """各会话从早到晚的下标，原数据不一定按日期排。"""
    return sorted(range(len(item["haystack_sessions"])), key=lambda index: parse_date(item["haystack_dates"][index]))


def import_id(item: dict[str, Any], index: int) -> str:
    """导入后的会话编号。原来的编号看得出哪些是证据，不能让模型看到；个别题里还有重复的。"""
    return hashlib.sha256(f"{item['question_id']}/{index}".encode()).hexdigest()[:32]


def rounds(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """一问一答算一轮；有的会话以助手开头，那一轮没有问题。"""
    result: list[list[dict[str, Any]]] = []
    for message in messages:
        if message["role"] == "user" or not result:
            result.append([])
        result[-1].append(message)
    return result


def import_session(sessions: Sessions, item: dict[str, Any], index: int) -> dict[int, tuple[str, bool]]:
    """按原来的时间导入一个会话，已经导入过的不重复。返回每一轮属于哪个会话（原来的编号）、是不是证据。"""
    id, at = import_id(item, index), parse_date(item["haystack_dates"][index])
    parts, saved = rounds(item["haystack_sessions"][index]), sessions.load(id)
    ids = [turn.id for turn in saved]
    for part in parts[len(ids) :]:
        text = {role: "\n".join(m["content"] for m in part if m["role"] == role) for role in ("user", "assistant")}
        ids.append(sessions.start(id, text["user"], SimpleNamespace(id=ids[-1]) if ids else None, at))
        sessions.finish(ids[-1], Run(text["assistant"]))
    source = item["haystack_session_ids"][index]
    return {turn: (source, any(m.get("has_answer") for m in part)) for turn, part in zip(ids, parts)}


def load_history(sessions: Sessions, item: dict[str, Any]) -> dict[int, tuple[str, bool]]:
    """从早到晚导入一题的全部历史对话。"""
    turns = {}
    for index in by_date(item):
        turns |= import_session(sessions, item, index)
    return turns


def measure(item: dict[str, Any]) -> dict[str, float]:
    sessions = Sessions(":memory:")
    turns = load_history(sessions, item)
    started = time.perf_counter()
    found = [turns[turn.id] for turn in sessions.search(item["question"], max(CUTS))]
    row = {"seconds": time.perf_counter() - started, "turns": len(turns)}
    evidence, marked = set(item["answer_session_ids"]), sum(right for _, right in turns.values())
    for cut in CUTS:
        reached = evidence & {session for session, _ in found[:cut]}
        row[f"Hit@{cut}"], row[f"Recall@{cut}"] = float(bool(reached)), len(reached) / len(evidence)
        row[f"证据轮 Recall@{cut}"] = sum(right for _, right in found[:cut]) / marked if marked else 0.0
    return row


def main() -> None:
    items = json.loads(DATA.read_text(encoding="utf-8"))
    debug = set(split(items)["debug"])
    rows = defaultdict(list)
    # 和官方一样，不算“无法回答”的题，它们没有证据。
    for item in items:
        if item["question_id"] in debug and not item["question_id"].endswith("_abs"):
            rows[item["question_type"]].append(measure(item))
    rows["合计"] = [row for group in rows.values() for row in group]
    names = [name for name in rows["合计"][0] if "@" in name]
    print("题型 | 题数 | " + " | ".join(names))
    for kind, group in rows.items():
        print(f"{kind} | {len(group)} | " + " | ".join(f"{sum(row[name] for row in group) / len(group):.1%}" for name in names))
    total = rows["合计"]
    print(f"平均每题 {sum(r['turns'] for r in total) / len(total):.0f} 轮，每次搜索 {sum(r['seconds'] for r in total) / len(total) * 1000:.0f} 毫秒")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
