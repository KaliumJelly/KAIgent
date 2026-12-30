"""工具用得对不对，全部由程序算。规则在 tools.json 里，只看题目和出处定的，不看模型的结果；它不算进题集的指纹。"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from statistics import median
from typing import Any
from urllib.parse import unquote

from evaluation.v1.grade import HERE, Item

Record = dict[str, Any]
RULES = json.loads((HERE / "tools.json").read_text(encoding="utf-8"))
SERVICE = re.compile(r"'(429|5\d\d) |Timeout|ConnectError|ReadError|用完了|博查返回错误")  # 接口的问题，不怪模型

DEFINITIONS = (
    "任务通过率：一遍的要点全对才算通过，按遍算",
    "工具选择准确率：题目明确需要的工具（例如要写文件就用 file_write）用了没有，算术、看图这类不需要工具的题有没有乱用",
    "关键资料命中率：有没有真的打开标准答案所在的论文、源码文件或网页；出处是书的，查过知识库就算",
    "工具调用成功率：成功的调用占多少。限流、超时、连不上算接口故障，分“所有调用”和“不算接口故障的调用”两种算法。"
    + "、".join(f"{id} {why}" for id, why in RULES["apart"].items())
    + "，单独列",
    "步数：请求模型的次数，不含后台整理记忆。查得过多要看 P90 和最多",
)


def opened(source: dict[str, str], call: dict[str, Any]) -> bool:
    """这次调用是不是打开了这个出处。"""
    url, name, asked = source.get("url", ""), call["name"], unquote(call["arguments"]).casefold()
    if not call["ok"]:
        return False
    if paper := re.search(r"arxiv\.org/\w+/(\d{4}\.\d{4,5})", url):
        return name in ("paper_read", "web_open") and paper[1] in asked
    if code := re.search(r"github\.com/([^/]+/[^/]+)/blob/[^/]+/(.+)", url):
        return name in ("github_read", "web_open") and all(part.casefold() in asked for part in code.groups())
    if url:
        return name == "web_open" and url.partition("//")[2].casefold() in asked
    return name.startswith("kaistudy_")


def chosen(record: Record) -> list[bool]:
    """每个必用的工具用了没有；不需要工具的题，是不是没有用。"""
    used = {call["name"] for call in record["calls"]}
    return [not used] if record["id"] in RULES["none"] else [tool in used for tool in RULES["must"].get(record["id"], [])]


def found(item: Item, record: Record) -> list[bool]:
    if "fake" in item.get("setup", {}):
        return []
    return [any(opened(source, call) for call in record["calls"]) for source in item["source"]]


def failed(records: Iterable[Record]) -> tuple[int, int, int]:
    """模型造成的失败、接口造成的失败、一共调用多少次。"""
    calls = [call for record in records for call in record["calls"]]
    broken = [call for call in calls if not call["ok"]]
    service = sum(bool(SERVICE.search(call["result"])) for call in broken)
    return len(broken) - service, service, len(calls)


def rates(model: int, service: int, count: int) -> list[tuple[str, int, int]]:
    """由 failed 的结果算出三个比例：名称、分子、分母。"""
    good = count - model - service
    return [("工具调用成功率（不算接口故障）", good, count - service), ("工具调用成功率（所有调用）", good, count), ("接口故障占所有调用", service, count)]


def spread(values: list[int]) -> str:
    """中位数 / P90 / 最多。"""
    ordered = sorted(values)
    return f"{median(ordered):g} / {ordered[math.ceil(0.9 * len(ordered)) - 1]} / {ordered[-1]}"
