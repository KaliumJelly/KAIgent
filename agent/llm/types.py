"""各家模型统一用的类型。适配器负责换成这里的格式，上层只认识这些。"""
from __future__ import annotations

from typing import Any, NamedTuple

# 对话里的一条消息，用 OpenAI Chat Completions 的写法，数据库里存的也是它。只有某一家能用的内容放在单独的键里，
# 其他适配器不发送：reasoning_content 是 DeepSeek 等的思考过程，thinking_blocks 见 anthropic_messages.py。
# 用户消息和工具结果可以有 images：每张是 {"mime": 格式, "data": base64}，由适配器换成各家的写法。数据库里只存编号。
Message = dict[str, Any]


class TextDelta(NamedTuple):
    """一段正文。"""

    text: str


class ThinkingDelta(NamedTuple):
    """一段思考过程。"""

    text: str


class ToolCallStart(NamedTuple):
    """开始写一个工具调用。参数写完才能执行，完整的调用在 Reply.message 里。"""

    name: str


class Reply(NamedTuple):
    """回复完整结束，是流里的最后一个。"""

    message: Message
    stop_reason: str  # stop：答完；tool_calls：要调用工具；length：到了长度上限；其他是各家自己的值，例如 refusal
    usage: dict[str, int]  # input、output，以及 input 里命中缓存的 cached
    ttft_s: float = 0.0


StreamEvent = TextDelta | ThinkingDelta | ToolCallStart | Reply


class Broken(RuntimeError):
    """流没有报错，但回复没有结束就停了。"""
