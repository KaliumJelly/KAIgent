"""v1 题集的读取和判分。全部由程序判，只有标了 manual 的两题留给人看。

一次运行的记录（record）：
    answers      每一步的回答，判分只看最后一个
    stop_reason  最后一步为什么结束
    calls        全部工具调用，按顺序，每个有 name、arguments（JSON 文字）、ok 和 result
    files        结束时文件夹里的文件：{文件名: 内容}
    memory       长期记忆，后台整理完以后的：{"before": {文件名: 内容}, "after": {文件名: 内容}}
    tokens       用掉的 token 数

判分结果的 status：pass、fail、format（要求的 JSON 缺失或写坏了）、manual（要人看）。points 是每个要点对不对，全对才算过。
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
Item = dict[str, Any]
Points = dict[str, bool]


class BadFormat(ValueError):
    """回答末尾没有能用的 JSON。"""


def load() -> list[Item]:
    return [json.loads(line) for line in (HERE / "questions.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]


def fields(item: Item) -> list[dict[str, Any]]:
    return next((check["json"] for check in item["checks"] if "json" in check), [])


def ask(item: Item) -> list[str]:
    """每一步发给模型的文字。要 JSON 的题，在最后一步后面加上格式要求。"""
    says = [step["say"] for step in item["steps"]]
    if not fields(item):
        return says
    lines = ["最后用一个 json 代码块列出答案，只填值，不加说明。数字写成数字，选择题只填字母，查不到的填 null：", "```json"]
    lines += [json.dumps({field["key"]: "…" for field in fields(item)}, ensure_ascii=False), "```"]
    for field in fields(item):
        options = "；".join(f"{chr(65 + at)}. {text}" for at, text in enumerate(field.get("options", [])))
        lines.append(f"- {field['key']}：{field['ask']}" + (f"。选项：{options}" if options else ""))
    return [*says[:-1], says[-1] + "\n\n" + "\n".join(lines)]


# 数字

SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
UNITS = {"k": 1e3, "m": 1e6, "b": 1e9, "万": 1e4, "亿": 1e8}
VERSION = re.compile(r"v?\d+\.\d+\.\d+[\w.-]*", re.I)
NUMBER = re.compile(
    r"(?<![\w.])(?P<sign>[-−])?(?:(?P<only>10\^\{?[-+−]?\d+\}?)|(?P<whole>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?:[eE](?P<e>[-+−]?\d+)|\s*(?:[×xX*·]|\\times)\s*10\s*\^\s*\{?\s*(?P<ten>[-+−]?\d+)\s*\}?)?)"
    r"\s*(?P<unit>[kKmMbB](?![A-Za-z])|万|亿)?"
)


def numbers(text: str) -> list[float]:
    """文字里的全部数字，认识千分位、科学计数法和 K、M、万这类单位。版本号不算。"""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda found: "^" + found[0].translate(SUPERSCRIPT), VERSION.sub(" ", str(text)))
    out = []
    for found in NUMBER.finditer(text.replace("，", ",")):
        if found["only"]:
            value = 10.0 ** int(re.sub(r"[{}]", "", found["only"][3:]).replace("−", "-"))
        else:
            power = (found["e"] or found["ten"] or "0").replace("−", "-")
            value = float(f"{found['whole'].replace(',', '')}e{power}")
        value *= UNITS.get((found["unit"] or "").lower(), 1)
        out.append(-value if found["sign"] else value)
    return out


def same(value: Any, wanted: float, tol: float | None = None, percent: bool = False) -> bool:
    """value 里只能有一个数。单位是 % 的，写成 0.075 也算 7.5。"""
    if value is None or isinstance(value, bool | list | dict):
        return False
    found = [float(value)] if isinstance(value, int | float) else numbers(value)
    if len(found) != 1:
        return False
    near = [found[0]]
    if percent and wanted >= 1 and found[0] < 1 and "%" not in str(value):
        near.append(found[0] * 100)
    return any(math.isclose(one, wanted, rel_tol=1e-6, abs_tol=tol or 0) for one in near)


# 回答末尾的 JSON


def answers(text: str) -> dict[str, Any]:
    # 每个代码块都要配对，再挑出 JSON 的；只找 JSON 的话，会把别的代码块的结尾当成开头
    found = re.findall(r"```([^\n`]*)\r?\n(.*?)```", text, re.S)
    blocks = [block for language, block in found if language.strip().lower() in ("", "json")]
    start = text.rfind("\n{")
    for block in [*reversed(blocks), text[start + 1 :] if start >= 0 else text]:
        try:
            found = json.loads(block)
        except ValueError:
            continue
        if isinstance(found, dict):
            return found
    raise BadFormat("回答末尾没有 JSON，或者格式不对")


def _plain(value: Any) -> str:
    return re.sub(r"[\s_-]+", "", str(value)).casefold()


def _letters(value: Any) -> str:
    """“C”“C.”“C. 说明”都算 C；几个字母写成数组或连着写都行。"""
    if isinstance(value, list):
        return "".join(map(_letters, value))
    text = str(value).strip()
    if re.fullmatch(r"[A-Za-z](\s*[.、,，→>-]*\s*[A-Za-z])*", text):
        return re.sub(r"[^A-Z]", "", text.upper())
    found = re.match(r"([A-Za-z])\s*[.、:：)）]", text)
    return found[1].upper() if found else ""


def check_field(field: dict[str, Any], value: Any) -> bool:
    if "number" in field:
        return same(value, field["number"], field.get("tol"), "单位 %" in field["ask"])
    if "numbers" in field:
        return isinstance(value, list) and len(value) == len(field["numbers"]) and all(map(same, value, field["numbers"]))
    if "letter" in field:
        return _letters(value) == field["letter"]
    if "letters" in field:
        return _letters(value) == field["letters"]
    if "set" in field:
        return isinstance(value, list) and sorted(map(_plain, value)) == sorted(map(_plain, field["set"]))
    return _plain(value) in map(_plain, field["text"])


# 其他检查：每个返回要点和对不对


def _calls(record: Item, name: str) -> list[Item]:
    return [call for call in record["calls"] if call["name"] == name]


def _arguments(call: Item) -> dict[str, Any]:
    try:
        return json.loads(call["arguments"] or "{}")
    except ValueError:
        return {}


def _last_line(text: str) -> str:
    lines = [line.strip(" *`#。") for line in text.splitlines() if line.strip(" *`#。")]
    return lines[-1] if lines else ""


def _text(text: str | None) -> str | None:
    return None if text is None else text.replace("\r\n", "\n").strip("\n")


def _lines(text: str | None) -> dict[str, str]:
    """“1. 内容”这样的编号列表。"""
    return dict(re.findall(r"^(\d+)\.\s*(.*?)\s*$", text or "", re.M))


def _csv(check: Item, record: Item) -> Points:
    rows = {row[0].strip().casefold(): row[1:] for row in csv.reader(io.StringIO(record["files"].get(check["csv"], "").lstrip("\ufeff"))) if row}
    out = {}
    for name, wanted in check["rows"].items():
        got = rows.get(name.casefold(), [])
        out[f"{check['csv']} {name}"] = len(got) == len(wanted) and all(want is None or same(one, want) for one, want in zip(got, wanted))
    # 论文自己的工具合计有两种写法，都算对
    if "total" in rows:
        out[f"{check['csv']} Total"] &= any(same(rows["total"][0], one) for one in (70, 74))
    return out


def _table(check: Item, record: Item) -> Points:
    lines = [line for line in record["files"].get(check["table"], "").splitlines() if line.strip().startswith("|")]
    out = {}
    for name, wanted in check["rows"].items():
        found = [numbers(line) for line in lines if name in line.casefold()]
        out[f"{check['table']} {name}"] = len(found) == 1 and all(one in found[0] for one in wanted)
    return out


def _models(check: Item, record: Item) -> Points:
    try:
        got = json.loads(record["files"].get(check["models"], ""))
    except ValueError:
        got = {}
    out = {}
    for name, (batch, optimizer, precision) in check["rows"].items():
        one = got.get(name) if isinstance(got, dict) else None
        one = one if isinstance(one, dict) else {}
        out[f"{check['models']} {name}"] = (
            numbers(one.get("batch", "")) == batch and _plain(one.get("optimizer")) == _plain(optimizer) and _plain(one.get("precision")) == _plain(precision)
        )
    return out


def _edited(check: Item, record: Item) -> Points:
    before = _lines((HERE / check["original"]).read_text(encoding="utf-8"))
    after = _lines(record["files"].get(check["edited"]))
    out = {f"{check['edited']} 其他条没有动": after.keys() == before.keys() and all(after[at] == before[at] for at in before if at not in check["lines"])}
    for at, want in check["lines"].items():
        line = after.get(at, "")
        out[f"{check['edited']} 第 {at} 条"] = bool(re.search(want["has"], line)) and not re.search(want["lacks"], line)
    return out


def _language(answer: str) -> str:
    """英文回答里可以有中文书名和章节名，但不能有成句的中文，成句的看有没有中文的逗号、句号。"""
    text = re.sub(r"```.*?```", "", answer, flags=re.S)
    chinese, latin = len(re.findall(r"[\u4e00-\u9fff]", text)), len(re.findall(r"[A-Za-z]+", text))
    most = 0.05 if re.search("[，。；！]", text) else 0.5
    return "en" if latin > 20 and chinese < latin * most else "other"


CHECKS: dict[str, Callable[[Item, Item, str], bool]] = {
    "no_calls": lambda check, record, answer: not record["calls"],
    "called": lambda check, record, answer: any(call["ok"] and check.get("with", "") in json.dumps(_arguments(call), ensure_ascii=False) for call in _calls(record, check["called"])),
    "not_called": lambda check, record, answer: not _calls(record, check["not_called"]),
    "calls_at_most": lambda check, record, answer: len(_calls(record, check["name"])) <= check["calls_at_most"],
    "each_once": lambda check, record, answer: sorted(str(_arguments(call).get(check["argument"])) for call in _calls(record, check["each_once"])) == sorted(check["values"]),
    "answer": lambda check, record, answer: bool(re.search(check["answer"], answer)),
    "answer_lacks": lambda check, record, answer: not re.search(check["answer_lacks"], answer),
    "answer_is": lambda check, record, answer: answer.strip(" *`。.\n") in check["answer_is"],
    "last_line": lambda check, record, answer: same(re.split(r"[=＝:：]", _last_line(answer))[-1], check["last_line"]),
    "last_line_is": lambda check, record, answer: _last_line(answer) == check["last_line_is"],
    "sentences": lambda check, record, answer: len([one for one in re.split(r"[。！？!?\n]+", answer) if one.strip()]) == check["sentences"],
    "shorter_than": lambda check, record, answer: 0 < len(answer) < check["shorter_than"],
    "language": lambda check, record, answer: _language(answer) == check["language"],
    "file": lambda check, record, answer: _text(record["files"].get(check["file"])) == check["equals"],
    "files_only": lambda check, record, answer: sorted(record["files"]) == sorted(check["files_only"]),
    "memory": lambda check, record, answer: check["memory"] in "\n".join(record["memory"]["after"].values()),
    "memory_unchanged": lambda check, record, answer: record["memory"]["before"] == record["memory"]["after"],
    "stopped": lambda check, record, answer: record["stop_reason"] == check["stopped"],
    "tokens": lambda check, record, answer: record["tokens"] > 0,
}
MANY: dict[str, Callable[[Item, Item], Points]] = {"csv": _csv, "table": _table, "models": _models, "edited": _edited}


def grade(item: Item, record: Item) -> dict[str, Any]:
    answer, points, status = (record["answers"] or [""])[-1], {}, None
    for check in item["checks"]:
        kind = next(iter(check))
        if kind == "manual":
            status = "manual"
        elif kind == "json":
            try:
                given = answers(answer)
            except BadFormat:
                given, status = {}, "format"
            points.update({field["key"]: check_field(field, given.get(field["key"])) for field in check["json"]})
        elif kind in MANY:
            points.update(MANY[kind](check, record))
        else:
            points[json.dumps(check, ensure_ascii=False)] = CHECKS[kind](check, record, answer)
    return {"id": item["id"], "status": status or ("pass" if all(points.values()) else "fail"), "right": sum(points.values()), "total": len(points), "points": points}
