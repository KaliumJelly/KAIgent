"""Streamlit 网页界面：uv run streamlit run app.py"""
from __future__ import annotations

import asyncio
import queue
import threading

import streamlit as st

from agent import settings
from agent.loop import Event, Run, run_agent
from agent.toolbox import Toolbox, open_toolbox

st.set_page_config(page_title="KAIgent", page_icon="🧠", layout="wide")


@st.cache_resource
def backend() -> tuple[asyncio.AbstractEventLoop, Toolbox]:
    """常驻的事件循环和工具箱，所有页面共用同一个知识库连接。"""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    toolbox = open_toolbox()
    asyncio.run_coroutine_threadsafe(toolbox.schemas(), loop)  # 打开页面时就在后台连接知识库
    return loop, toolbox


def ask(question: str, previous: Run) -> Run:
    """运行 Agent，同时显示正在调用的工具和逐步生成的答案。"""
    loop, toolbox = backend()
    events: queue.Queue[Event | None] = queue.Queue()
    future = asyncio.run_coroutine_threadsafe(
        run_agent(question, toolbox, previous.messages, events.put, token_scale=previous.token_scale), loop
    )
    future.add_done_callback(lambda _: events.put(None))

    live = st.empty()
    with live.container():
        status = st.status("正在查资料和思考", expanded=True)
        answer, text = st.empty(), ""
        try:
            while (event := events.get()) is not None:
                if event["type"] == "tool":
                    status.markdown(f"**{event['name']}** `{event['arguments']}`")
                    text = ""
                else:
                    text += event["text"]
                answer.markdown(text)
        finally:
            future.cancel()  # 用户中途停止时，后台也停下；已经结束的不受影响
    live.empty()
    return future.result()


def show(run: Run) -> None:
    st.markdown(run.answer)
    calls = [(number, call) for number, step in enumerate(run.steps, 1) for call in step["tool_calls"]]
    with st.expander(f"{run.elapsed_s}s，{len(run.steps)} 轮，{len(calls)} 次工具调用，结束原因：{run.stop_reason}"):
        for number, call in calls:
            st.markdown(f"**第 {number} 轮 · {call['name']}** · {call['elapsed_s']}s" + ("" if call["ok"] else " · 失败"))
            st.code(call["arguments"], language="json")
            st.text_area("结果", call["result"], height=160, key=f"{id(run)}-{id(call)}")


backend()

# 每个浏览器会话有自己的历史，互不影响。
turns: list[tuple[str, Run]] = st.session_state.setdefault("turns", [])

st.title("🧠 KAIgent")
st.caption(f"{settings.MODEL} · 知识库、网页和论文搜索")
if st.sidebar.button("清空当前对话", width="stretch"):
    turns.clear()

for question, run in turns:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        show(run)

if question := st.chat_input("输入学习或研究问题，例如：解释一下 Transformer 的注意力机制"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        try:
            run = ask(question, turns[-1][1] if turns else Run())
        except Exception as exc:
            st.error(f"运行失败：{type(exc).__name__}: {exc}")
        else:
            turns.append((question, run))
            show(run)
