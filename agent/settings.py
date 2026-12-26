"""配置：从系统环境变量和项目根目录的 .env 读取，两处都有时以系统环境变量为准。"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

MODEL = "deepseek/deepseek-v4.1-flash"
MODEL_BASE_URL = "https://api.commandcode.ai/provider/v1"
MODEL_KEY = "CMDC_API"
MODEL_TIMEOUT_S = 300
# 思考内容也算在内，设小了可能只有思考、没有正文。
MODEL_MAX_TOKENS = 32768
TOOL_TIMEOUT_S = 60

# 循环的保险丝，正常问题碰不到；碰到后让模型用已有资料作答。
MAX_STEPS = 20
MAX_SECONDS = 600

# KAIStudy 项目的位置，默认和 KAIgent 放在同一个目录下。
KAISTUDY_DIR = Path(os.getenv("KAISTUDY_DIR") or PROJECT_ROOT.parent / "KAIStudy")


def require_key(name: str) -> str:
    """读取必需的 API key，缺少时说明要填哪一项。"""
    key = os.getenv(name, "").strip()
    if not key:
        raise RuntimeError(f"没有配置 {name}，请设置系统环境变量，或写在 KAIgent/.env 里")
    return key
