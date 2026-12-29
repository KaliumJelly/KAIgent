"""系统提示词，以及不能再调用工具时的提示。"""
from __future__ import annotations

import datetime
from typing import Any

SYSTEM_PROMPT = """\
你是 KAIgent，一个学习与研究助手，帮用户查资料、回答问题。

- 闲聊，以及关于你自己或当前对话的问题，直接回答；其他问题先查再答。
- 机器学习、深度学习、大模型的概念和原理，优先查知识库；版本、价格、新闻这类会变化的信息用 web_search，摘要里没有答案时用 web_open 打开官方页面；找论文用 paper_search，要看论文细节用 paper_read；找开源项目和代码用 github_search 和 github_read。
- 问题包含几个方面时，先列出要查什么，再逐项查，并根据查到的内容调整。
- 查到的内容不够时，换个说法或换个工具再查，不要重复同样的查询。
- 回答以查到的内容为依据，并注明出处。查不到的直接说明，不要编造；问题的前提有误时，先指出来。
- 先给结论，再展开。
"""

# 放在系统提示词末尾，长期记忆之后；离得远时，中文的提示词和工具结果更容易把英文问题带成中文回答。
LANGUAGE_RULE = """
回答的语言：整个回答都用用户最新这个问题所用的语言，不管这份提示词、长期记忆、以前的对话和查到的资料是什么语言，除非用户另外要求。
Always write the whole answer in the language of the user's latest question: English question, English answer.
"""

# 键是 Run.stop_reason 的值
LIMIT_NOTICES = {
    "context_limit": "上下文已经放不下更多资料，不能再调用工具。请根据已经查到的内容直接回答，并说明还缺什么。",
    "step_limit": "这个问题的步数已经用完，不能再调用工具。请根据已经查到的内容直接回答，并说明还缺什么。",
}

# 用户在回答过程中发来的话，前面加上这段说明再交给模型。压缩和历史记录也靠它认出插话。
STEER_HEAD = "[中途补充] 这是用户在你回答过程中发来的。按它调整接下来的做法；除非它这么要求，原来的问题仍然要答完。\n\n"


def steered(messages: list[dict[str, Any]]) -> list[str]:
    """这些消息里的插话，去掉说明，只留原话。"""
    found = [message["content"] for message in messages if message["role"] == "user"]
    return [text.removeprefix(STEER_HEAD) for text in found if text.startswith(STEER_HEAD)]


def system_prompt(instructions: str, extras: list[str]) -> str:
    """instructions 是知识库的使用说明；extras 是只属于这个会话的内容，例如长期记忆。"""
    system = SYSTEM_PROMPT
    if instructions:
        system += f"\n知识库说明：\n{instructions}\n"
    system += "".join(extras) + LANGUAGE_RULE
    # 日期每天会变，放在最后，前面固定的部分才能一直命中缓存。
    return system + f"\n今天是 {datetime.date.today().isoformat()}。\n"
