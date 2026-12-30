"""由 questions.jsonl 生成给人看的 README.md：uv run python -m evaluation.v1.make_readme"""
from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import Any

from evaluation.v1.grade import HERE, load
from evaluation.v1.tools import DEFINITIONS

Item = dict[str, Any]
GROUPS = {
    "smoke": ("冒烟", "最基本的功能能不能用：直接回答、知识库、网页、文件、图片"),
    "scene": ("小场景", "单个功能对不对：搜索、授权、记忆、插话、续跑、注入、外部工具、skill、看图"),
    "complex": ("复杂题", "真实任务的效果：论文、源码、知识库、写文件、长任务、跨会话"),
}
LONG = 90

INTRO = """\
# KAIgent 测评题集 v1

共 {total} 道题，用来检查 KAIgent 能不能用、效果好不好。题目和判分规则都在 [questions.jsonl](questions.jsonl) 里，这一页由它生成。

- **判分**：{program} 道由程序判，只有 {manual} 道（{manual_ids}）由人看。每题有几个要点，全对才算过，另外记下对了几个。
- **复杂题**：要求模型最后用 JSON 列出答案，程序只比对 JSON。JSON 缺失或写坏了，单独记成“格式错误”。
- **小场景**：用固定的假数据，软件、网页和记录都是虚构的，网址打不开。评测时由程序直接返回这些内容，点“查看素材”能看到。每题跑 3 遍，看稳不稳定。
- **指标**：都写成百分比，括号里是分数；步数和调用次数写中位数、P90 和最多。工具的规则在 [tools.json](tools.json) 里。
{tools}
- **答案**：论文写明版本，源码固定到版本号，逐题核对过原文。知识库里的书只写书名和章节。

题目有改动就升级题集版本。不同版本的分数不能直接比。

## 成绩

| 组别 | 任务通过率 | 步数（中位 / P90 / 最多） | 平均用时 | 平均费用 |
|---|---:|---:|---:|---:|
| 冒烟 | 100%（5/5） | 2 / 3 / 3 | 3 秒 | $0.0007 |
| 小场景 | 93.3%（42/45） | 3 / 5 / 8 | 8 秒 | $0.0006 |
| 复杂题 | 100%（30/30） | 6 / 12 / 32 | 31 秒 | $0.0061 |
| 合计 | 96.3%（77/80） | | 16 秒 | $0.0027 |

工具选择准确率 100%（58/58），关键资料命中率 96.6%（56/58），工具调用成功率 97.7%（383/392，没有遇到接口故障）。

- 2026-12-29 测，完整版，模型 deepseek-flash（DeepSeek V4.1 Flash），代码 `7359f3e`，题集 v1-8d0ff27d。按遍算，c29、c30 由人判。
- 这是修过几处问题以后重跑的成绩。问题就是用这套题发现的，所以它说明功能正常，不代表做新题的水平。难题的成绩见 [GAIA 评测](../gaia/README.md)。

## 概览

| 组别 | 题数 | 考什么 | 每题跑几遍 |
|---|---:|---|---:|
"""


def cell(text: str) -> str:
    text = re.sub(r"https?://[\w.-]+\.example\.(?:org|net)[\w./-]*", lambda url: f"`{url[0]}`", text)  # 假网址不做成链接
    return text.replace("|", "\\|").replace("\n", "<br>")


def block(title: str, text: str) -> str:
    """一段原样显示的内容。假网址去掉开头，免得变成打不开的链接。"""
    text = escape(re.sub(r"https?://", "", text.strip()), quote=False)
    return f"<br><b>{escape(title, quote=False)}</b><pre>{text}</pre>".replace("|", "&#124;").replace("\n", "<br>")


def shown(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def fake(name: str) -> str:
    """假网页、假工具和旧会话的内容。"""
    out = ""
    for tool, data in json.loads((HERE / name).read_text(encoding="utf-8")).items():
        if tool == "history":
            out += "".join(block(f"旧会话 {one['date']}", f"用户：{one['question']}\nKAIgent：{one['answer']}") for one in data)
        elif tool == "mcp":
            calls = [f"{one['tool']}({shown(one['arguments'])})\n→ {shown(one['result'])}" for one in data["results"]]
            out += block(f"外部工具 {data['name']}：{data['tools'][0]['description']}", "\n".join(calls))
        elif "error" in data:
            out += block(f"{tool} 每次都报错", data["error"])
        elif "results" in data:
            out += block(f"{tool} 返回", "\n\n".join("\n".join(str(text) for text in one.values()) for one in data["results"]))
        else:
            out += "".join(block(f"{tool} 打开 {re.sub('https?://', '', where)}", text) for where, text in data.items())
    return out


def material(item: Item) -> str:
    """题目用到的素材，折叠起来。"""
    setup, out = item.get("setup", {}), ""
    if "fake" in setup:
        out += fake(setup["fake"])
    for key in ("files", "skills"):
        if key in setup:
            root: Path = HERE / setup[key]
            out += "".join(block(one.relative_to(root).as_posix(), one.read_text(encoding="utf-8")) for one in sorted(root.rglob("*")) if one.is_file())
    return f"<details><summary>查看素材</summary>{out}</details>" if out else ""


def step(one: Item) -> str:
    text = cell(one["say"])
    text += "".join(f'<br><img src="{image}" alt="题目图片" width="240">' for image in one.get("images", []))
    if steer := one.get("steer"):
        text += f"<br>（工具调用 {steer['after_calls']} 次后插话）{cell(steer['say'])}"
    if stop := one.get("interrupt"):
        text += f"<br>（工具调用 {stop['after_calls']} 次后强行中断，再继续）"
    return text


def question(item: Item) -> str:
    steps = item["steps"]
    if len(steps) > 1:
        parts, session = [], 1
        for one in steps:
            session += bool(one.get("new_session"))
            parts.append(f"<b>会话 {session}</b>：{step(one)}")
        return f"<details><summary>{len(steps)} 个会话</summary>{'<br>'.join(parts)}</details>"
    say = steps[0]["say"]
    if len(say) <= LONG:
        return step(steps[0])
    head = say.split("\n")[0]
    head = head if len(head) <= 40 else head[:40] + "…"
    return f"<details><summary>{cell(head)}</summary>{step(steps[0])}</details>"


def source(item: Item) -> str:
    return "<br>".join(f"[{cell(one['title'])}]({one['url']})" if "url" in one else cell(one["title"]) for one in item["source"]) or "自拟"


def readme(items: list[Item]) -> str:
    manual = [item["id"] for item in items if any("manual" in check for check in item["checks"])]
    text = INTRO.format(total=len(items), program=len(items) - len(manual), manual=len(manual), manual_ids="、".join(manual), tools="\n".join(f"  - {one}" for one in DEFINITIONS))
    groups = {name: [item for item in items if item["group"] == name] for name in GROUPS}
    for name, (title, about) in GROUPS.items():
        text += f"| [{title}](#{title}) | {len(groups[name])} | {about} | {groups[name][0]['repeat']} |\n"
    for name, (title, _) in GROUPS.items():
        text += f"\n## {title}\n\n| 编号 | 题目 | 考点 | 参考答案 | 出处 |\n|---|---|---|---|---|\n"
        for item in groups[name]:
            text += f"| {item['id']} | {question(item)}{material(item)} | {cell(item['about'])} | {cell(item['answer'])} | {source(item)} |\n"
    return text


if __name__ == "__main__":
    (HERE / "README.md").write_text(readme(load()), encoding="utf-8", newline="\n")
