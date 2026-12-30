"""配置：从系统环境变量和项目根目录的 .env 读取，两处都有时以系统环境变量为准。"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

load_dotenv(PROJECT_ROOT / ".env")

# 用哪个模型、思考等级和上下文窗口在 models.toml 里。
MODEL_RETRY_DELAYS_S = (1, 2, 4)  # 断线、限流和服务端错误时重试，每次等这么久
MODEL_TIMEOUT_S = 300
MAX_STEPS = 100  # 一个问题最多成功请求模型这么多次，最后一次不能再用工具；续跑后接着累计
# 思考内容也算在内，设小了可能只有思考、没有正文。
MODEL_MAX_TOKENS = 32768
TOOL_TIMEOUT_S = 90  # 一次工具调用最多用这么久，包括重试
REQUEST_TIMEOUT_S = 30  # 工具里的一次网络请求

# 上下文压缩，三级压缩和各策略的做法见 compaction.py。
# 阈值与 BrowseComp-Plus 评测一致，见 benchmarks/browsecomp_plus/results。
COMPACT_STRATEGY = "aggressive"
COMPACT_TRIGGER = 0.5  # 一级：用到窗口的 50% 时，折叠工具结果
COMPACT_TARGET = 0.35  # 二级：折叠后仍超过 50%，从最早的问答开始写成摘要，降到 35% 为止
COMPACT_FULL_TRIGGER = 0.7  # 三级：仍超过 70%，把全部内容写成摘要
COMPACT_KEEP_STEPS = 3  # 折叠工具结果时，保留最近几步
COMPACT_KEEP_ROUNDS = 3  # 把问答写成摘要时，至少保留最近几轮

MEMORY_TIDY = True  # 每次回答后，在后台把漏记的内容补进长期记忆

# 本地数据：归档的工具结果原文。
DATA_DIR = PROJECT_ROOT / "data"

# file_read 和 file_write 只能用这个文件夹。
FILES_DIR = Path(os.getenv("KAIGENT_FILES_DIR") or DATA_DIR / "files")

# KAIStudy 项目的位置，默认和 KAIgent 放在同一个目录下。
KAISTUDY_DIR = Path(os.getenv("KAISTUDY_DIR") or PROJECT_ROOT.parent / "KAIStudy")
# 其他 MCP 服务器和关掉的工具，以及 skill 的文件夹，见 docs/extensions.md。
MCP_FILE = PROJECT_ROOT / "mcp.json"
SKILLS_DIR = PROJECT_ROOT / "skills"
MCP_CONNECT_S = 10  # 提问前最多等一个 MCP 服务器连接这么久，没好就先不用它
# 填了就连接这个地址上已经启动的 KAIStudy，不再自己启动，Docker 里用这种方式。
KAISTUDY_URL = os.getenv("KAISTUDY_URL", "").strip()


def require_key(name: str) -> str:
    """读取必需的 API key，缺少时说明要填哪一项。"""
    key = os.getenv(name, "").strip()
    if not key:
        from agent.i18n import t  # 它要用到这个模块

        raise RuntimeError(t("没有配置 {name}，请设置系统环境变量，或写在 KAIgent/.env 里", name=name))
    return key


def refresh(name: str) -> str:
    """这个环境变量现在的值。程序启动以后才设置的也能找到：Windows 的用户环境变量和 .env。没有时返回空字符串。"""
    if not os.getenv(name, "").strip() and (value := _registry(name) or dotenv_values(PROJECT_ROOT / ".env").get(name) or ""):
        os.environ[name] = value
    return os.getenv(name, "").strip()


def _registry(name: str) -> str:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return str(winreg.QueryValueEx(key, name)[0])
    except (ImportError, OSError):  # 不是 Windows，或者没有设置
        return ""
