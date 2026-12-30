"""让 KAIgent 回答抽中的 GAIA 题，保存完整记录并判分。中断后用同一条命令继续，已经完成的不会重跑。

先看要跑什么，不调用模型：
  uv run python -m evaluation.gaia.run 名称 --dry-run
试跑 3 题（不在正式题里）加上 --trial；正式运行 50 题，两个都不加。

结果在 evaluation/runs/<名称>/<formal 或 trial>/，和 v1 的一样，里面有题目和答案，不能公开。屏幕和汇总里只有编号和数字。
只想重新判分：uv run python -m evaluation.gaia.report 名称
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
from collections import Counter
from functools import partial
from typing import Any

from evaluation.v1 import world  # 要最先导入，它会关掉 Phoenix 的记录
from evaluation.v1 import run as v1

from agent import settings
from agent.llm import models
from evaluation.common import RUNS
from evaluation.gaia import guard, sample
from evaluation.gaia.report import SETS, judge, report
from evaluation.gaia.scorer import PROMPT
from evaluation.v1.report import latest, spent

Item = dict[str, Any]


def version() -> str:
    """抽中的题、数据集和作答要求的指纹。"""
    text = json.dumps([json.loads(sample.SAMPLE.read_text(encoding="utf-8")), sample.SHA256, PROMPT])
    return f"gaia-{hashlib.sha256(text.encode()).hexdigest()[:8]}"


def load() -> tuple[dict[str, list[Item]], frozenset[str]]:
    """正式和试跑的题，写成 v1 的格式；以及全部 165 题的编号，防泄露要用。"""
    found = {row["task_id"]: row for row in sample.rows()}

    def item(id: str, level: str) -> Item:
        row = found[id]
        images = [str(sample.DATA / row["file_name"])] if row["file_name"] else []
        step = {"say": f"{PROMPT}\n\n{row['Question']}", "images": images}
        return {"id": id, "group": level, "repeat": 1, "question": row["Question"], "answer": row["Final answer"], "steps": [step], "checks": [], "source": []}

    chosen = json.loads(sample.SAMPLE.read_text(encoding="utf-8"))
    return {name: [item(one["task_id"], one["level"]) for one in chosen[name]] for name in SETS}, frozenset(found)


def answer(tasks: frozenset[str], item: Item, space: world.Space, knowledge: Any) -> Any:
    return world.answer(item, space, knowledge, box=partial(guard.Box, item, tasks))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="结果目录名")
    parser.add_argument("--trial", action="store_true", help="只跑试跑的 3 题")
    parser.add_argument("--concurrency", type=int, default=20, help="最多同时跑几题，默认 20")
    parser.add_argument("--budget", type=float, default=3, help="费用上限，美元，默认 3，包括以前花的；到了就不再开始新的，正在跑的会跑完")
    parser.add_argument("--dry-run", action="store_true", help="只列出要跑什么")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+", args.name) or args.concurrency < 1:
        parser.error("名称只能用文字、数字、- 和 _；并发至少是 1")

    kind = "trial" if args.trial else "formal"
    folder, now = RUNS / args.name / kind, {**v1.about(), "version": version()}
    sets, tasks = load()
    items = sets[kind]
    jobs, done = v1.plan(items, None, folder, now)
    levels = Counter(item["group"] for item in items)
    print(f"GAIA {SETS[kind]}，模型 {now['model']}，代码 {now['commit']}，题集 {now['version']}")
    print(f"共 {len(items)} 题：{'，'.join(f'{level} 级 {levels[level]} 题' for level in sample.LEVELS)}；其中带图片的 {sum(bool(item['steps'][0]['images']) for item in items)} 题")
    print(f"要跑 {len(jobs)} 题，已经完成 {done} 题；同时 {args.concurrency} 题，已花 ${spent(folder):.3f}，上限 ${args.budget:g}")
    if args.dry_run:
        print("\n".join(f"{item['group']} 级 {item['id']}" for item, _ in jobs))
        return
    reason = ""
    if jobs:
        models.current().key()  # 缺密钥时马上说明，不要跑到一半才发现
        settings.require_key("BOCHA_API_KEY")
        if not models.current().vision and any(item["steps"][0]["images"] for item, _ in jobs):
            raise SystemExit("有带图片的题，现在的模型不能看图")
        folder.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=folder / "run.log", encoding="utf-8", format="%(asctime)s %(levelname)s %(name)s %(message)s")
        try:
            reason = asyncio.run(v1.execute(jobs, world.FULL, folder, now, args.concurrency, args.budget, answer=partial(answer, tasks), grade=judge, private=True))
        except KeyboardInterrupt:
            reason = "按了 Ctrl+C"
    if latest(folder):
        print("\n" + report(folder.parent, sets))
    left, _ = v1.plan(items, None, folder, now)
    if left:
        print(f"还有 {len(left)} 题没有完成{f'（{reason}）' if reason else ''}，再运行同一条命令接着跑。")
        raise SystemExit(1)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
