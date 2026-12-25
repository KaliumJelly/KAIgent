"""加载项目根目录的 .env，并从环境变量读取 API key。"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")


def require_key(name: str) -> str:
    """读取必需的 API key，缺少时说明要填哪一项。"""
    key = os.getenv(name, "").strip()
    if not key:
        raise RuntimeError(f"没有配置 {name}，请在 KAIgent/.env 中填写")
    return key
