"""从 GAIA 的 validation 里抽题。规则和种子先写死，只抽一次，不看题目内容，也不因为抽到什么而换种子。

  uv run python -m evaluation.gaia.sample

规则：
1. 候选是没有附件、或附件是图片（png、jpg）的题。
2. 按 1、2、3 级在候选里的比例分配 50 题：先取整数部分，剩下的名额给小数部分最大的级别。
3. 每一级的候选按 task_id 排序，用同一个随机数生成器（种子 SEED）依次打乱；前面的是正式题，紧接着的 1 题用来试跑。

结果在 sample.json 里，只有 task_id 和级别，可以公开。题目和答案只在本机的 datasets/ 里，不能公开。
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from agent import settings

HERE = Path(__file__).parent
SAMPLE = HERE / "sample.json"
DATA = settings.PROJECT_ROOT / "datasets/gaia/2023/validation"
REVISION = "682dd723ee1e1697e00360edccf2366dc8418dd9"  # huggingface.co/datasets/gaia-benchmark/GAIA 的提交
SHA256 = "d9141bad0081af438d1ee36d188c5197035dc22a01f64e3f2ee17e45469518e9"  # 这个提交里 metadata.parquet 的指纹
SEED, SIZE = 20261230, 50
LEVELS = ("1", "2", "3")
IMAGES = (".png", ".jpg")
Row = dict[str, Any]


def rows() -> list[Row]:
    """本机的全部题目。"""
    path = DATA / "metadata.parquet"
    if not path.exists():
        raise SystemExit("没有找到 GAIA 数据集，要放在 datasets/gaia/2023/validation")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"GAIA 数据集的版本不对，应该是 {REVISION}")
    return parquet.read_table(path).to_pylist()


def candidates(found: list[Row]) -> dict[str, list[str]]:
    """每一级的候选编号，排好序。"""
    usable = [row for row in found if not row["file_name"] or Path(row["file_name"]).suffix.lower() in IMAGES]
    return {level: sorted(row["task_id"] for row in usable if row["Level"] == level) for level in LEVELS}


def share(sizes: dict[str, int], total: int) -> dict[str, int]:
    """按比例分配名额。"""
    exact = {level: total * size / sum(sizes.values()) for level, size in sizes.items()}
    out = {level: int(value) for level, value in exact.items()}
    for level in sorted(exact, key=lambda level: out[level] - exact[level])[: total - sum(out.values())]:
        out[level] += 1
    return out


def draw(found: list[Row]) -> dict[str, list[dict[str, str]]]:
    pools, chance = candidates(found), random.Random(SEED)
    counts = share({level: len(ids) for level, ids in pools.items()}, SIZE)
    out: dict[str, list[dict[str, str]]] = {"formal": [], "trial": []}
    for level, ids in pools.items():
        chance.shuffle(ids)
        out["formal"] += [{"task_id": id, "level": level} for id in ids[: counts[level]]]
        out["trial"] += [{"task_id": id, "level": level} for id in ids[counts[level] : counts[level] + 1]]
    return out


def main() -> None:
    if SAMPLE.exists():
        raise SystemExit("已经抽过了，不能重抽")
    SAMPLE.write_text(json.dumps(draw(rows()), indent=1) + "\n", encoding="utf-8", newline="\n")
    print("抽好了，编号在 evaluation/gaia/sample.json")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
