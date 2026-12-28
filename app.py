"""Streamlit 网页界面：uv run streamlit run app.py"""
from __future__ import annotations

import asyncio
import queue
import threading
import uuid

import streamlit as st

from agent import settings
from agent.loop import Event, Run, run_agent
from agent.sessions import default_sessions, last_run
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


def show(turn_id: int, run: Run) -> None:
    st.markdown(run.answer)
    calls = [(number, call) for number, step in enumerate(run.steps, 1) for call in step["tool_calls"]]
    with st.expander(f"{run.elapsed_s}s，{len(run.steps)} 轮，{len(calls)} 次工具调用，结束原因：{run.stop_reason}"):
        for index, (number, call) in enumerate(calls):
            st.markdown(f"**第 {number} 轮 · {call['name']}** · {call['elapsed_s']}s" + ("" if call["ok"] else " · 失败"))
            st.code(call["arguments"], language="json")
            st.text_area("结果", call["result"], height=160, key=f"{turn_id}-{index}")


backend()

sessions = default_sessions()
# 当前会话写在网址里，刷新页面或重启程序后还能接着聊。
session_id = st.query_params.get("session")
turns = sessions.load(session_id) if session_id else []

st.title("🧠 KAIgent")
st.caption(f"{settings.MODEL} · 知识库、网页和论文搜索")

if st.sidebar.button("新对话", icon=":material/add:", width="stretch"):
    st.query_params.clear()
    st.rerun()
for id, title in sessions.recent():
    if st.sidebar.button(title, key=id, type="secondary" if id == session_id else "tertiary", width="stretch"):
        st.query_params["session"] = id
        st.rerun()

for turn in turns:
    st.chat_message("user").markdown(turn.question)
    with st.chat_message("assistant"):
        if turn.run:
            show(turn.id, turn.run)
        else:
            st.caption("这个问题没有答完，可以重新问一次。")

if question := st.chat_input("输入学习或研究问题，例如：解释一下 Transformer 的注意力机制"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        st.query_params["session"] = session_id = session_id or uuid.uuid4().hex
        try:
            turn_id = sessions.start(session_id, question, turns[-1] if turns else None)
            sessions.finish(turn_id, ask(question, last_run(turns)))
        except Exception as exc:
            st.error(f"运行失败：{type(exc).__name__}: {exc}")
        else:
            st.rerun()
