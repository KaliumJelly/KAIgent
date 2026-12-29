"""命令行试用：uv run python -m agent "你的问题" """
from __future__ import annotations

import asyncio
import sys

from agent.harness.runner import run_agent
from agent.harness.toolbox import open_toolbox
from agent.runtime.control import Control, Event


def show(event: Event) -> None:
    if event["type"] == "tool_start":
        print(f"\n[{event['name']}] {event['arguments']}", flush=True)
    elif event["type"] == "restart":
        print("\n[连接断开，重新生成]", flush=True)
    elif event["type"] == "text":
        print(event["text"], end="", flush=True)


async def main(question: str) -> None:
    toolbox = open_toolbox()
    try:
        run = await run_agent(question, toolbox, control=Control(show))
    finally:
        await toolbox.close()
    failed = sum(not call["ok"] for step in run.steps for call in step["tool_calls"])
    print(f"\n\n[{run.stop_reason}] {len(run.steps)} 轮，工具失败 {failed} 次，答案首字 {run.first_text_s}s，共 {run.elapsed_s}s")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main(" ".join(sys.argv[1:]) or "解释一下 Transformer 的注意力机制"))
