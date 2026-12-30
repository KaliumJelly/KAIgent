"""由 questions.jsonl 生成给人看的 questions.md：uv run python -m evaluation.v1.make_questions"""
from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import Any

from evaluation.v1.grade import HERE, load

Item = dict[str, Any]
GROUPS = {
    "smoke": ("冒烟", "基本功能是否可用：直接回答、知识库、网页、文件、图片"),
    "scene": ("小场景", "单项功能是否正确：搜索、授权、记忆、插话、续跑、注入、外部工具、skill、看图"),
    "complex": ("复杂题", "真实任务的效果：论文、源码、知识库、写文件、长任务、跨会话"),
}
LONG = 90

INTRO = """\
# 自建题集 v1

共 {total} 道题，由 [questions.jsonl](questions.jsonl) 生成。评估结果见 [report_v1.md](report_v1.md)。

| 组别 | 题数 | 考察内容 | 每题运行次数 |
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


def page(items: list[Item]) -> str:
    text = INTRO.format(total=len(items))
    groups = {name: [item for item in items if item["group"] == name] for name in GROUPS}
    for name, (title, about) in GROUPS.items():
        text += f"| [{title}](#{title}) | {len(groups[name])} | {about} | {groups[name][0]['repeat']} |\n"
    for name, (title, _) in GROUPS.items():
        text += f"\n## {title}\n\n| 编号 | 题目 | 考点 | 参考答案 | 出处 |\n|---|---|---|---|---|\n"
        for item in groups[name]:
            text += f"| {item['id']} | {question(item)}{material(item)} | {cell(item['about'])} | {cell(item['answer'])} | {source(item)} |\n"
    return text


if __name__ == "__main__":
    (HERE / "questions.md").write_text(page(load()), encoding="utf-8", newline="\n")
