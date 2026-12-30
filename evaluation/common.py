"""几套评测共用的路径、并发上限和读取方法。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ["TRACE_ENABLED"] = "false"  # 评测自己保存完整记录，不需要 Phoenix

RUNS = Path(__file__).parent / "runs"
KNOWLEDGE_CONCURRENCY = 5  # 百炼的并发上限约 10，一次检索会用到两个接口


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    # 不能用 splitlines：网页内容里可能有 U+2028 这类字符，会把一行 JSON 拆开。
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
