"""网页里的管理页面：查看和修改长期记忆，恢复旧版本，管理回收站。由 app.py 显示。"""
from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from agent.harness.memory import KINDS, default_memory
from agent.harness.sessions import default_sessions
from agent.harness.trash import KEEP_DAYS, days_left, purge_session


def show() -> None:
    st.title("记忆和回收站")
    memories, trash = st.tabs(["长期记忆", "回收站"])
    with memories:
        show_memories()
    with trash:
        show_trash()


def show_memories() -> None:
    memory = default_memory()
    # user.md 和 feedback.md 还没有时也列出来，可以直接写。
    files = list(dict.fromkeys([*(kind.example for kind in KINDS if kind.load == "full"), *memory.files()]))
    chosen, content = st.columns([1.4, 3])
    with chosen:
        file = st.radio("文件", files, label_visibility="collapsed")
    with content:
        text, version = memory.read(file)
        # 版本号放进 key：别处改过以后，输入框会换成新的内容。
        draft = st.text_area(file, text, height=300, key=f"text-{file}-{version}", placeholder="还没有内容")
        save, delete, _ = st.columns([1, 1, 3])
        # 不能按有没有改动来禁用按钮：点按钮时输入框的新内容才送到这里。
        if save.button("保存", type="primary", width="stretch") and draft.strip() != text:
            act(lambda: memory.edit(file, version, draft), "已保存")
        if delete.button("删除", disabled=not text, width="stretch"):
            act(lambda: memory.edit(file, version, ""), f"已移到回收站，{KEEP_DAYS} 天内可以恢复")
        versions = memory.history(file)
        if versions:
            st.subheader("版本记录")
        for old in versions:
            now = "，当前版本" if old.version == version else ""
            with st.expander(f"版本 {old.version} · {old.date} · {old.origin}{now}"):
                if old.quote:
                    st.caption(f"依据：“{old.quote}”")
                st.code(old.content or "（已删除）", language="markdown", wrap_lines=True)
                if not now and old.content and st.button("恢复成这个版本", key=f"restore-{file}-{old.version}"):
                    act(lambda number=old.version: memory.restore(file, number), "已恢复")


def show_trash() -> None:
    sessions, memory = default_sessions(), default_memory()
    st.caption(f"删除的内容保留 {KEEP_DAYS} 天，到期后在下次启动时彻底清除。删除会话不影响已经记下的长期记忆。")
    rows: list[tuple[str, str, str, Callable[[], None], Callable[[], None]]] = [
        (f"会话 · {title}", id, at, lambda id=id: sessions.restore(id), lambda id=id: purge_session(id))
        for id, title, at in sessions.deleted()
    ]
    rows += [
        (f"记忆 · {file}", file, at, lambda file=file, last=last: memory.restore(file, last), lambda file=file: memory.purge(file))
        for file, last, at in memory.deleted()
    ]
    if not rows:
        st.info("回收站是空的")
    for name, key, deleted_at, restore, purge in rows:
        title, back, gone = st.columns([4, 1, 1.4], vertical_alignment="center")
        title.markdown(name)
        title.caption(f"还剩 {days_left(deleted_at)} 天")
        if back.button("恢复", key=f"back-{key}", width="stretch"):
            act(restore, "已恢复")
        with gone.popover("彻底删除", key=f"ask-{key}", width="stretch"):  # 有 key，删掉一条后下一条的确认框才不会跟着打开
            st.write("删除后不能恢复。")
            if st.button("确认彻底删除", key=f"purge-{key}", type="primary"):
                act(purge, "已彻底删除")


def act(action: Callable[[], object], done: str) -> None:
    """执行一个操作，然后刷新页面；不能执行时说明原因。"""
    try:
        action()
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.toast(done)
        st.rerun()
