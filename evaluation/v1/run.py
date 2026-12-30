"""让 KAIgent 回答 v1 题集，保存完整记录并判分。中断后用同一条命令继续，已经完成的不会重跑。

先看要跑什么，不调用模型：
  uv run python -m evaluation.v1.run 名称 --dry-run
正式运行去掉 --dry-run。精简版加上 --mode basic，只跑参加 A/B 的题；和完整版用同一个名称，汇总里就会有对比。

结果在 evaluation/runs/<名称>/<full 或 basic>/：records.jsonl 是完整记录，unfinished.jsonl 是没跑完的，
spaces/ 里是每一遍自己的数据库、记忆、文件和图片，run.log 是程序的警告。
只想重新判分：uv run python -m evaluation.v1.report 名称
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import logging
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from agent import settings
from agent.harness.mcp import Server
from agent.llm import client, models
from evaluation.common import RUNS
from evaluation.v1 import world
from evaluation.v1.grade import HERE, Item, load
from evaluation.v1.make_questions import GROUPS
from evaluation.v1.report import MODES, judge, latest, report, short, spent

MAX_FAILED = 3  # 连续这么多遍没跑完，多半是密钥、余额或网络的问题，不再开始新的
VERDICTS = {"pass": "通过", "fail": "没通过", "format": "格式错误", "manual": "要人看"}
Job = tuple[Item, int]  # 题目和第几遍


def version() -> str:
    """题集版本，加上题目和素材的指纹：改了一个字也看得出来。"""
    digest = hashlib.sha256()
    for path in [HERE / "questions.jsonl", *sorted(path for path in (HERE / "files").rglob("*") if path.is_file())]:
        digest.update(path.relative_to(HERE).as_posix().encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return f"{HERE.name}-{digest.hexdigest()[:8]}"


def commit() -> str:
    def git(*args: str) -> str:
        command = ["git", *args]
        return subprocess.run(command, cwd=settings.PROJECT_ROOT, capture_output=True, encoding="utf-8", check=True).stdout.strip()

    changed = git("status", "--porcelain", "--", "agent", "models.toml", "uv.lock")
    return git("rev-parse", "--short", "HEAD") + ("（有没提交的改动）" if changed else "")


def about() -> dict[str, str]:
    model = models.current()
    if model.model not in world.PRICES:
        raise SystemExit(f"不知道 {model.model} 的价格，先加到 evaluation/v1/world.py 的 PRICES 里")
    return {"model": f"{model.model}（思考等级 {model.level(None)}）", "commit": commit(), "version": version()}


def choose(items: list[Item], mode: str, ids: str = "", groups: str = "") -> list[Item]:
    wanted, kinds = (set(filter(None, text.split(","))) for text in (ids, groups))
    if unknown := (wanted - {item["id"] for item in items}) | (kinds - GROUPS.keys()):
        raise SystemExit(f"没有这些题或组：{'、'.join(sorted(unknown))}")
    chosen = [item for item in items if (not wanted or item["id"] in wanted) and (not kinds or item["group"] in kinds)]
    if mode == world.BASIC:
        if wanted and (extra := [item["id"] for item in chosen if not item["ab"]]):
            raise SystemExit(f"精简版只能跑参加 A/B 的题，这些不参加：{'、'.join(extra)}")
        chosen = [item for item in chosen if item["ab"]]
    if not chosen:
        raise SystemExit("没有选中任何题")
    return chosen


def plan(items: list[Item], repeat: int | None, folder: Path, now: dict[str, str]) -> tuple[list[Job], int]:
    """要跑哪些，以及已经完成了几遍。模型或题目变了，就不能接着跑。"""
    records = latest(folder)
    for row in records.values():
        for key, name in (("model", "模型"), ("version", "题集")):
            if row[key] != now[key]:
                raise SystemExit(f"这个名称下的结果用的{name}是 {row[key]}，现在是 {now[key]}，不能混在一起，请换一个名称")
    jobs = [(item, number) for item in items for number in range(1, (repeat or item["repeat"]) + 1)]
    left = [(item, number) for item, number in jobs if (item["id"], number) not in records]
    return left, len(jobs) - len(left)


def listing(jobs: list[Job]) -> list[str]:
    lines = []
    for group, (title, _) in GROUPS.items():
        counts = Counter(item["id"] for item, _ in jobs if item["group"] == group)
        if counts:
            shown = " ".join(id if count == 1 else f"{id}×{count}" for id, count in counts.items())
            lines.append(f"{title} {len(counts)} 题 {counts.total()} 遍：{shown}")
    return lines


def _append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _new_folder(root: Path, name: str) -> Path:
    """每次都用新的文件夹，上次没跑完的留着备查。"""
    return next(path for at in itertools.count() if not (path := root / (f"{name}-again{at}" if at else name)).exists())


async def run_all(
    jobs: list[Job], mode: str, folder: Path, knowledge: Server | None, now: dict[str, str], concurrency: int, budget: float,
    answer: Callable[..., Awaitable[dict[str, Any]]] = world.answer, grade: Callable[[Item, dict[str, Any]], dict[str, Any]] = judge, private: bool = False,
) -> str:  # fmt: skip
    """并发跑，每跑完一遍马上写入文件。提前停下时返回原因。

    别的题集可以换掉 answer 和 grade；private 表示题目不能公开，出错时屏幕上只写错误的类型。
    """
    folder.mkdir(parents=True, exist_ok=True)
    slots, total, finished, failed, reason = asyncio.Semaphore(concurrency), spent(folder), 0, 0, ""

    def spend(dollars: float) -> None:
        nonlocal total
        total += dollars

    async def one(item: Item, number: int) -> None:
        nonlocal finished, failed, reason
        async with slots:
            if not reason and total >= budget:
                reason = f"费用到了上限 ${budget:g}"
            if not reason and failed >= MAX_FAILED:
                reason = f"连续 {failed} 遍没有跑完"
            if reason:
                return
            space = world.Space(_new_folder(folder / "spaces", f"{item['id']}-{number}"), mode, spend)
            row = {"id": item["id"], "group": item["group"], "repeat": number, "mode": mode, **now}
            row |= {"date": datetime.now().astimezone().isoformat(timespec="seconds"), "folder": space.folder.relative_to(folder).as_posix()}
            print(f"开始 {item['id']} 第 {number} 遍", flush=True)
            try:
                record = {**row, **await answer(item, space, knowledge)}
            except BaseException as exc:  # 按 Ctrl+C 时也要记下已经花掉的
                why = f"{type(exc).__name__}: {exc}"[:500]
                _append(folder / "unfinished.jsonl", {**row, "reason": why, "errors": space.errors, **space.usage()})
                if not isinstance(exc, Exception):
                    raise
                failed, note = failed + 1, f"没有跑完，下次重跑：{type(exc).__name__ if private else why[:200]}"
                if isinstance(exc, world.NoSearch):
                    reason = reason or f"网页搜索用不了，{exc}"
            else:
                _append(folder / "records.jsonl", record)
                verdict = VERDICTS[grade(item, record)["status"]]
                failed, note = 0, f"{verdict}，{record['elapsed_s']:.0f}s，工具 {len(record['calls'])} 次"
            finally:
                space.close()
            finished, used = finished + 1, space.usage()
            cost = f"{short(used['tokens'])} token，${used['cost']:.4f}；共 ${total:.3f}/{budget:g}"
            print(f"[{finished}/{len(jobs)}] {item['id']} 第 {number} 遍 {note}，{cost}", flush=True)

    with world.isolated(folder / "nowhere"):
        await asyncio.gather(*(one(*job) for job in jobs))
    return reason


def warm_up() -> None:
    """先加载好模型的 SDK，不发送请求。它平时在第一次请求时才加载，会挡住整个进程，算进最先开始的几遍的用时。"""
    model = models.current()
    connected = client._adapter()._client(model.base_url, model.key())
    _ = connected.chat.completions if model.protocol == "openai" else connected.messages  # SDK 里的这一部分也是用到时才加载


async def execute(jobs: list[Job], mode: str, folder: Path, now: dict[str, str], concurrency: int, budget: float, **options: Any) -> str:
    warm_up()
    knowledge = world.open_knowledge() if mode == world.FULL else None
    try:
        if knowledge:
            print("正在连接知识库…", flush=True)
            await knowledge.refresh()
            if knowledge.error:
                raise SystemExit(f"知识库没有连上，没有开始：{knowledge.error}")
        return await run_all(jobs, mode, folder, knowledge, now, concurrency, budget, **options)
    finally:
        if knowledge:
            await knowledge.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="结果目录名")
    parser.add_argument("--ids", default="", help="逗号分隔的题号，默认全部")
    parser.add_argument("--group", default="", help=f"逗号分隔的组：{'、'.join(GROUPS)}")
    parser.add_argument("--mode", choices=[*MODES], default=world.FULL, help="full 完整版，basic 精简版")
    parser.add_argument("--concurrency", type=int, default=4, help="最多同时跑几遍，默认 4")
    parser.add_argument("--repeat", type=int, help="每题跑几遍，默认按题集：小场景 3 遍，其他 1 遍")
    parser.add_argument("--budget", type=float, default=5, help="这一组的费用上限，美元，默认 5，包括以前花的；到了就不再开始新的，正在跑的会跑完")
    parser.add_argument("--dry-run", action="store_true", help="只列出要跑什么")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+", args.name) or args.concurrency < 1 or args.repeat is not None and args.repeat < 1:
        parser.error("名称只能用文字、数字、- 和 _；并发和遍数至少是 1")

    folder, now = RUNS / args.name / args.mode, about()
    items = choose(load(), args.mode, args.ids, args.group)
    jobs, done = plan(items, args.repeat, folder, now)
    print(f"{MODES[args.mode]}，模型 {now['model']}，代码 {now['commit']}，题集 {now['version']}")
    print("\n".join(listing(jobs)))
    print(f"要跑 {len(jobs)} 遍，已经完成 {done} 遍；同时 {args.concurrency} 遍，已花 ${spent(folder):.3f}，上限 ${args.budget:g}")
    if args.dry_run:
        return
    reason = ""
    if jobs:
        models.current().key()  # 缺密钥时马上说明，不要跑到一半才发现
        if any("fake" not in item.get("setup", {}) for item, _ in jobs):
            settings.require_key("BOCHA_API_KEY")
        folder.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=folder / "run.log", encoding="utf-8", format="%(asctime)s %(levelname)s %(name)s %(message)s")
        try:
            reason = asyncio.run(execute(jobs, args.mode, folder, now, args.concurrency, args.budget))
        except KeyboardInterrupt:
            reason = "按了 Ctrl+C"
    if latest(folder):
        print("\n" + report(folder.parent))
    left, _ = plan(items, args.repeat, folder, now)
    if left:
        print(f"还有 {len(left)} 遍没有完成{f'（{reason}）' if reason else ''}，再运行同一条命令接着跑。")
        raise SystemExit(1)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
