"""命令行入口。

uv run python -m agent               连续对话
uv run python -m agent "你的问题"    只问一次，不保存，也不带记忆
uv run python -m agent --version     看版本号
"""
from __future__ import annotations

import asyncio
import sys

from agent import cli, settings
from agent.harness import knowledge
from agent.harness.commands import Notice, expand, interpret
from agent.harness.runner import run_agent
from agent.harness.toolbox import open_toolbox
from agent.i18n import t
from agent.runtime.control import Control, Event


def show(event: Event) -> None:
    if event["type"] == "tool_start":
        print(f"\n[{event['name']}] {event['arguments']}", flush=True)
    elif event["type"] == "restart":
        print(f"\n[{t('连接断开，重新生成')}]", flush=True)
    elif event["type"] == "text":
        print(event["text"], end="", flush=True)


async def once(question: str) -> None:
    toolbox = open_toolbox()
    try:
        if question.startswith("/"):
            await toolbox.schemas()
            said = await interpret(question, toolbox)
            if isinstance(said, Notice) and said.action in ("new", "resume", "think", "exit"):
                print(t("只问一次时用不上这个命令。运行 uv run python -m agent 开始连续对话再用。"))
                return
            if isinstance(said, Notice):
                text, job = (said.text, None) if said.action != "kb" else await knowledge.command(said.value, toolbox)
                print(text, flush=True)
                if job:
                    await knowledge.follow(toolbox, job, lambda line: print(line, flush=True))
                return
            question = expand(question, toolbox)
        run = await run_agent(question, toolbox, control=Control(show))
    finally:
        await toolbox.close()
    failed = sum(not call["ok"] for step in run.steps for call in step["tool_calls"])
    numbers = {"steps": len(run.steps), "failed": failed, "first": run.first_text_s, "total": run.elapsed_s}
    print(f"\n\n[{run.stop_reason}] " + t("{steps} 轮，工具失败 {failed} 次，答案首字 {first}s，共 {total}s", **numbers))


if __name__ == "__main__":
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    question = " ".join(sys.argv[1:]).strip()
    if question == "--version":
        print(f"KAIgent v{settings.VERSION}")
        sys.exit()
    try:
        asyncio.run(once(question) if question else cli.main())
    except KeyboardInterrupt:
        pass
