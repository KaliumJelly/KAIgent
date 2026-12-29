"""Streamlit 网页界面：uv run streamlit run app.py"""
from __future__ import annotations

import asyncio
import difflib
import json
import queue
import threading
import uuid

import streamlit as st

import manage
from agent import settings
from agent.harness import knowledge, permission, trash
from agent.harness.chat import chat, resume
from agent.harness.commands import Notice, interpret
from agent.harness.memory import default_memory
from agent.harness.sessions import Turn, default_sessions
from agent.harness.tidy import tidy_later, tidy_on_start
from agent.harness.toolbox import Toolbox, open_toolbox
from agent.harness.tools import files
from agent.llm import models
from agent.runtime.control import Control, Event, NeedsApproval
from agent.runtime.loop import Run

st.set_page_config(page_title="KAIgent", page_icon="🧠", layout="wide")


@st.cache_resource
def backend() -> tuple[asyncio.AbstractEventLoop, Toolbox]:
    """常驻的事件循环和工具箱，所有页面共用同一个知识库连接。"""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    toolbox = open_toolbox()
    asyncio.run_coroutine_threadsafe(toolbox.schemas(), loop)  # 打开页面时就在后台连接知识库
    trash.clean()
    loop.call_soon_threadsafe(tidy_on_start)
    return loop, toolbox


def answer(session_id: str, question: str | None = None) -> None:
    """回答问题，或者不填 question，接着答没答完的那个；然后刷新页面，出错的话在刷新后显示原因。"""
    st.session_state.pop("error", None)
    try:
        ask(session_id, question)
    except NeedsApproval:
        pass  # 不是出错，刷新后显示要确认的写入
    except Exception as exc:
        st.session_state["error"] = (session_id, f"运行失败：{type(exc).__name__}: {exc}")
    st.rerun()


def level(session_id: str) -> str | None:
    """这个会话用 /think 选的思考等级。"""
    return st.session_state.get(f"think-{session_id}")


def command(session_id: str, text: str) -> str | None:
    """处理“/”开头的命令，返回要问模型的问题；不用问模型时返回 None。"""
    loop, toolbox = backend()
    said = asyncio.run_coroutine_threadsafe(interpret(text, toolbox, level(session_id)), loop).result()
    if not isinstance(said, Notice):
        return said.question
    if said.action == "think":
        st.session_state[f"think-{session_id}"] = said.value
    elif said.action == "kb":
        with st.spinner("正在处理"):
            shown, _ = asyncio.run_coroutine_threadsafe(knowledge.command(said.value, toolbox), loop).result()
        st.info(shown.replace("\n", "\n\n"))
        return None
    elif said.action == "new":
        st.query_params.clear()
        st.rerun()
    elif said.action == "resume":
        turns = sessions.load(session_id)
        if turns and not turns[-1].run and not sessions.is_running(turns[-1].id):
            answer(session_id)
        st.info("没有可以继续的问题。")
        return None
    st.info(said.text.replace("\n", "\n\n"))
    return None


def ask(session_id: str, question: str | None) -> None:
    """运行 Agent，同时显示正在调用的工具和逐步生成的答案。"""
    loop, toolbox = backend()
    events: queue.Queue[Event | None] = queue.Queue()
    if question:
        running = chat(session_id, question, toolbox, Control(events.put), attended=True, thinking=level(session_id))
    else:
        running = resume(session_id, toolbox, Control(events.put), attended=True, thinking=level(session_id))
    future = asyncio.run_coroutine_threadsafe(running, loop)
    future.add_done_callback(lambda _: events.put(None))

    live = st.empty()
    with live.container():
        status = st.status("正在查资料和思考", expanded=True)
        body, text = st.empty(), ""
        refresh_after_stop([])
        try:
            while (event := next_event(events)) is not None:
                if event["type"] == "waiting":
                    pass
                elif event["type"] == "tool_start":
                    status.markdown(f"**{event['name']}** `{event['arguments']}`")
                    text = ""
                elif event["type"] == "restart":
                    text = ""
                elif event["type"] == "text":
                    text += event["text"]
                body.markdown(text)
        finally:
            future.cancel()  # 用户中途停止时，后台也停下；已经结束的不受影响
    live.empty()
    future.result()  # 运行失败时在这里报错
    loop.call_soon_threadsafe(tidy_later)


def next_event(events: queue.Queue[Event | None]) -> Event | None:
    """最多等一秒，没有新内容也返回一次：页面只有在更新时，才会发现用户点了停止。"""
    try:
        return events.get(timeout=1)
    except queue.Empty:
        return {"type": "waiting"}


@st.fragment(run_every=1)
def refresh_after_stop(shown: list[bool]) -> None:
    """用户点停止后页面不会自己刷新，由它来刷新，“继续”按钮才会出现。
    回答期间定时刷新轮不到它，所以第二次运行就说明已经停了。"""
    if shown:
        st.rerun()
    shown.append(True)


PERMISSIONS = {"auto": "Auto", "always": "Always Allow", "once": "Allow Once", "deny": "Deny", "unattended": "没有确认，未执行"}
MODES = {permission.MANUAL: "Manual", permission.AUTO: "Auto"}


def show(turn_id: int, run: Run) -> None:
    for text in [text for step in run.steps for text in step.get("steer", [])]:
        st.caption(f"中途补充：{text}")
    st.markdown(run.answer)
    calls = [(number, call) for number, step in enumerate(run.steps, 1) for call in step["tool_calls"]]
    with st.expander(f"{run.elapsed_s}s，{len(run.steps)} 轮，{len(calls)} 次工具调用，结束原因：{run.stop_reason}"):
        for index, (number, call) in enumerate(calls):
            st.markdown(
                f"**第 {number} 轮 · {call['name']}** · {call['elapsed_s']}s"
                + (f" · 重试 {call['retries']} 次" if call.get("retries") else "")
                + (f" · {PERMISSIONS[call['permission']]}" if call.get("permission") else "")
                + ("" if call["ok"] or call.get("permission") == permission.DENY else " · 失败")
            )
            st.code(call["arguments"], language="json")
            st.text_area("结果", call["result"], height=160, key=f"{turn_id}-{index}")


def show_tidied(turn_id: int) -> None:
    """回答后在后台补记了什么，可以撤销。"""
    memory = default_memory()
    for change in (sessions.tidy_result(turn_id) or {}).get("changes", []):
        file = change["file"]
        removed, added = memory.change(file, change["before"], change["after"])
        left, right = st.columns([5, 1], vertical_alignment="center")
        lines = [*(f"- 去掉：{line.lstrip('- ')}" for line in removed), *(f"- 记下：{line.lstrip('- ')}" for line in added)]
        left.caption(f"记忆 {file}\n\n" + "\n".join(lines))
        if change.get("undone"):
            right.caption("已撤销")
        elif right.button("撤销", key=f"undo-{turn_id}-{file}"):
            try:
                memory.undo(file, change["before"], change["after"])
                sessions.undone(turn_id, file)
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))


@st.fragment(run_every=2)
def wait_for_tidying(turn_id: int) -> None:
    if sessions.tidy_result(turn_id) is not None:
        st.rerun()
    st.caption("正在整理记忆，可以接着提问")


@st.fragment(run_every=2)
def wait_for_stop(turn_id: int) -> None:
    """正在别的页面里回答，或者刚停下、程序刚退出，还没确认停了。"""
    if not sessions.is_running(turn_id):
        st.rerun()
    st.caption("正在回答；如果刚刚中断，稍等一会儿就可以继续")


def choose_mode(session_id: str | None, turns: list[Turn]) -> str:
    """写文件的授权模式，每个会话各记各的。还没提问的新对话，提问时再存。"""
    key = f"mode-{session_id}"

    def changed() -> None:
        if session_id:
            waiting = bool(turns) and not turns[-1].run and permission.requests(sessions, session_id, turns[-1].id)
            sessions.set_mode(session_id, st.session_state[key])
            # 正在等确认时换成 Auto，就等于同意，直接接着跑
            st.session_state["go_on"] = bool(waiting) and st.session_state[key] == permission.AUTO

    current = sessions.permission(session_id)[0] if session_id else permission.MANUAL
    return st.sidebar.radio(
        "写文件",
        list(MODES),
        index=list(MODES).index(current),
        format_func=MODES.get,
        key=key,
        on_change=changed,
        horizontal=True,
        help=f"Manual：每次写之前问你。Auto：不问，直接写。两种模式都只能写在 {settings.FILES_DIR} 里。",
    )


def show_change(request: permission.Request) -> None:
    """要写哪个文件，改了什么；其他工具显示参数。"""
    if request.name != "file_write":
        st.markdown(f"使用 **{request.name}**")
        st.code(request.arguments, language="json")
        return
    name, before, after = files.preview(json.loads(request.arguments))
    if before is None:
        st.markdown(f"新建 **{name}**，{len(after)} 字符")
        st.code(after, language=None, height=240)
        return
    st.markdown(f"修改 **{name}**，{len(before)} → {len(after)} 字符")
    lines = difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)
    st.code("\n".join(list(lines)[2:]), language="diff", height=240)


def ask_permission(session_id: str, turn_id: int, requests: list[permission.Request]) -> None:
    """每个要确认的操作各选各的，都选完就接着跑。"""
    place = st.empty()
    choice = None
    with place.container():
        st.caption("有操作等你确认。也可以不管它，直接问新的问题。")
        for request in requests:
            with st.container(border=True):
                show_change(request)
                key = f"{turn_id}-{request.step}-{request.number}"
                for column, picked in zip(st.columns(3), (permission.DENY, permission.ONCE, permission.ALWAYS)):
                    if column.button(PERMISSIONS[picked], key=f"{picked}-{key}", width="stretch"):
                        choice = (request, picked)
    if choice:
        permission.choose(sessions, session_id, turn_id, *choice)
        if permission.requests(sessions, session_id, turn_id):
            st.rerun()
        place.empty()
        answer(session_id)


def offer_resume(session_id: str, turn_id: int) -> None:
    if sessions.is_running(turn_id):
        wait_for_stop(turn_id)
        return
    if st.session_state.pop("go_on", False):
        answer(session_id)
    if requests := permission.requests(sessions, session_id, turn_id):
        ask_permission(session_id, turn_id, requests)
        return
    place = st.empty()
    with place.container():
        st.caption("这个问题没有答完，已经查到的资料都还在。可以继续，也可以直接问新的问题。")
        clicked = st.button("继续", key=f"resume-{turn_id}", icon=":material/play_arrow:")
    if clicked:
        place.empty()
        answer(session_id)


backend()

sessions = default_sessions()
# 当前会话写在网址里，刷新页面或重启程序后还能接着聊。
session_id = st.query_params.get("session")
managing = "manage" in st.query_params

if st.sidebar.button("新对话", icon=":material/add:", width="stretch"):
    st.query_params.clear()
    st.rerun()
for id, title in sessions.recent():
    name, remove = st.sidebar.columns([5, 1], vertical_alignment="center")
    if name.button(title, key=id, type="secondary" if id == session_id else "tertiary", width="stretch"):
        st.query_params.from_dict({"session": id})
        st.rerun()
    if remove.button("", key=f"delete-{id}", icon=":material/delete:", type="tertiary", help="移到回收站，30 天内可以恢复"):
        sessions.delete(id)
        if id == session_id:
            st.query_params.clear()
        st.rerun()
if st.sidebar.button("记忆和回收站", icon=":material/settings:", type="secondary" if managing else "tertiary", width="stretch"):
    st.query_params.from_dict({"manage": "1"})
    st.rerun()

if managing:
    manage.show()
    st.stop()

st.title("🧠 KAIgent")
st.caption(f"{models.current().model} · 知识库、网页和论文搜索")

if session_id and sessions.is_deleted(session_id):
    st.info("这个会话在回收站里，恢复后才能接着聊。")
    st.stop()
turns = sessions.load(session_id) if session_id else []
mode = choose_mode(session_id, turns)

for turn in turns:
    st.chat_message("user").markdown(turn.question)
    with st.chat_message("assistant"):
        if turn.run:
            show(turn.id, turn.run)
            if settings.MEMORY_TIDY and turn.run.stop_reason != "compact":
                waiting = turn is turns[-1] and sessions.tidy_result(turn.id) is None
                (wait_for_tidying if waiting else show_tidied)(turn.id)
        elif turn is turns[-1]:
            offer_resume(session_id, turn.id)
        else:
            st.caption("这个问题没有答完。")

failed_session, error = st.session_state.get("error", (None, ""))
if failed_session == session_id and error:
    st.error(error)

if question := st.chat_input("输入学习或研究问题，例如：解释一下 Transformer 的注意力机制"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        if not session_id:
            st.query_params["session"] = session_id = uuid.uuid4().hex
            sessions.set_mode(session_id, mode)
        if question := command(session_id, question):
            answer(session_id, question)
