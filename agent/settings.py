"""配置：从系统环境变量和项目根目录的 .env 读取，两处都有时以系统环境变量为准。"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

# DeepSeek 官方接口，deepseek-flash 对应 V4.1 Flash。
MODEL = "deepseek-flash"
MODEL_BASE_URL = "https://api.deepseek.com"
MODEL_KEY = "DS_API"
MODEL_TIMEOUT_S = 300
# 思考内容也算在内，设小了可能只有思考、没有正文。
MODEL_MAX_TOKENS = 32768
TOOL_TIMEOUT_S = 60

# 上下文压缩，三级压缩和各策略的做法见 compaction.py。
# 模型的窗口是 100 万 token，这里设小一些：上下文越长越贵，也越容易忽略中间的内容。
CONTEXT_WINDOW = 200_000
COMPACT_STRATEGY = "lazy"
COMPACT_TRIGGER = 0.7  # 一级：用到窗口的 70% 时，折叠工具结果
COMPACT_TARGET = 0.5  # 二级：折叠后仍超过 70%，从最早的问答开始写成摘要，降到 50% 为止
COMPACT_FULL_TRIGGER = 0.8  # 三级：仍超过 80%，把全部内容写成摘要
COMPACT_LONG_CHARS = 8_000  # 超过这么多字符的工具结果算长结果
COMPACT_KEEP_STEPS = 3  # 折叠工具结果时，保留最近几步
COMPACT_KEEP_ROUNDS = 3  # 把问答写成摘要时，至少保留最近几轮

# 本地数据：归档的工具结果原文。
DATA_DIR = PROJECT_ROOT / "data"

# KAIStudy 项目的位置，默认和 KAIgent 放在同一个目录下。
KAISTUDY_DIR = Path(os.getenv("KAISTUDY_DIR") or PROJECT_ROOT.parent / "KAIStudy")


def require_key(name: str) -> str:
    """读取必需的 API key，缺少时说明要填哪一项。"""
    key = os.getenv(name, "").strip()
    if not key:
        raise RuntimeError(f"没有配置 {name}，请设置系统环境变量，或写在 KAIgent/.env 里")
    return key
