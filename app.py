# Streamlit 前端渲染层：负责会话状态、RAG/Memory 状态展示、Trace 展开和聊天消息展示。
# app.py —— KAIgent Streamlit 前端
from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

import os
os.environ.setdefault("PHOENIX_ENDPOINT", "http://localhost:6006/v1/traces")

import json
from typing import Any, Dict, List

import streamlit as st

from agent.core import get_rag_runtime_status, run_agent

try:
    from agent.memory import clear_memory, format_memory_for_prompt, get_memory_path, load_memory
except Exception:
    clear_memory = None
    format_memory_for_prompt = None
    get_memory_path = None
    load_memory = None


st.set_page_config(page_title="KAIgent", page_icon="🧠", layout="wide")


# 初始化 Streamlit 会话状态，保证聊天记录、输入框和 Trace 开关在首次加载时都有默认值。
def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_trace" not in st.session_state:
        st.session_state.last_trace = None


# 把耗时数值格式化成适合 UI 展示的秒数字符串。
def fmt_s(value: Any) -> str:
    try:
        return f"{float(value):.2f}s"
    except Exception:
        return "-"


# 展示 RAG 工具是否已加载、加载阶段和缓存状态，帮助用户判断首次检索慢在哪一步。
def render_rag_status(status: Dict[str, Any]) -> None:
    if not status:
        st.caption("RAG 尚未初始化。首次调用 rag_search 时会懒加载已有 Qdrant 索引和 chunk 缓存。")
        return

    loaded = status.get("loaded")
    load_state = status.get("load_state", "not_loaded")
    st.write(f"加载状态：`{load_state}`")
    if not loaded:
        st.caption("尚未调用 RAG；第一次需要 rag_search 时才会加载。")
        return

    cache_ok = status.get("loaded_existing_vector_cache")
    retrieval_hit = status.get("retrieval_cache_hit")
    retrieval_status = status.get("retrieval_cache_status", "-")
    st.write("向量缓存：" + ("✅ 已打开已有 Qdrant 索引" if cache_ok else "⚠️ 未检测到可用索引"))
    st.write("本地检索缓存：" + ("✅ corpus+BM25 磁盘缓存命中" if retrieval_hit else f"⚠️ {retrieval_status}"))
    st.write(f"Qdrant points：`{status.get('point_count', '-')}`")
    st.write(f"chunk corpus：`{status.get('corpus_size', '-')}`")
    st.write(f"corpus+BM25加载耗时：`{fmt_s(status.get('corpus_bm25_load_elapsed_s'))}`")
    st.write(f"总加载耗时：`{fmt_s(status.get('load_elapsed_s'))}`")
    with st.expander("查看 RAG 路径 / 缓存文件", expanded=False):
        st.write(f"Qdrant：`{status.get('persist_directory', '-')}`")
        st.write(f"chunk：`{status.get('jsonl_data_dir', '-')}`")
        st.write(f"app_cache：`{status.get('app_cache_dir', '-')}`")
        st.write(f"GLM API：`{status.get('api_key_path', '-')}`")
        meta = status.get("retrieval_cache_meta") or {}
        if meta:
            st.write(f"retrieval_cache：`{meta.get('cache_path', '-')}`")
            st.write(f"retrieval_meta：`{meta.get('meta_path', '-')}`")
            if meta.get("miss_reason"):
                st.write(f"未命中原因：`{meta.get('miss_reason')}`")


# 读取并展示本地 Memory 概览，让用户确认 Agent 是否记住了长期学习上下文。
def render_memory_status() -> None:
    if load_memory is None or format_memory_for_prompt is None:
        st.caption("Memory 工具未启用。")
        return
    try:
        mem = load_memory()
        meta = mem.get("metadata", {})
        st.write(f"Memory 文件：`{get_memory_path() if get_memory_path else '-'}`")
        st.write(f"更新时间：`{meta.get('updated_at', '-')}`")
        st.write(f"最近更新状态：`{meta.get('last_update_status', '-')}`")
        with st.expander("查看 Planner 注入的 Memory 摘要", expanded=False):
            st.text(format_memory_for_prompt(mem, max_chars=3000))
        if clear_memory is not None:
            if st.button("重置 Memory", width="stretch"):
                clear_memory()
                st.success("Memory 已重置。")
                st.rerun()
    except Exception as exc:
        st.warning(f"读取 Memory 失败：{type(exc).__name__}: {exc}")


# 把一次 Agent 调用的计划、工具调用、Observation、合成结果和 Memory 更新分层展示出来。
def render_trace(trace: Dict[str, Any]) -> None:
    if not trace:
        st.caption("暂无思考过程。")
        return

    st.markdown(f"**Agent**：{trace.get('agent', '-')}  ")
    st.markdown(f"**模型**：{trace.get('model', '-')}  ")
    st.markdown(f"**结束原因**：{trace.get('finish_reason', '-')}  ")
    st.markdown(f"**本轮总耗时**：{fmt_s(trace.get('elapsed_s'))}  ")

    plan = trace.get("plan") or []
    if plan:
        st.markdown("**Planner 任务计划**")
        st.table([
            {
                "task_id": t.get("task_id"),
                "description": t.get("description"),
                "suggested_tool": t.get("suggested_tool"),
                "depends_on": t.get("depends_on"),
            }
            for t in plan
        ])
        planner = trace.get("planner") or {}
        if planner.get("error"):
            st.warning(planner.get("error"))
        st.caption(f"Planner 耗时：{fmt_s(planner.get('elapsed_s'))}")
        if planner.get("memory_context"):
            with st.expander("查看 Planner 使用的 Memory 摘要", expanded=False):
                st.text(planner.get("memory_context", ""))

    memory_update = trace.get("memory_update") or {}
    if memory_update:
        st.markdown("**Memory 更新**")
        st.write(f"异步更新：`{memory_update.get('scheduled')}`")
        if memory_update.get("memory_file"):
            st.write(f"文件：`{memory_update.get('memory_file')}`")
        if memory_update.get("error") or memory_update.get("reason"):
            st.caption(str(memory_update.get("error") or memory_update.get("reason")))

    research = trace.get("research") or []
    if research:
        st.markdown("**Researcher 子任务执行**")
        for rt in research:
            task = rt.get("task") or {}
            task_id = task.get("task_id", "?")
            title = f"Researcher Task {task_id} · {task.get('suggested_tool', '-') } · {fmt_s(rt.get('elapsed_s'))}"
            with st.expander(title, expanded=False):
                st.write(f"任务：{task.get('description', '-')}")
                st.write(f"结束原因：`{rt.get('finish_reason', '-')}`")
                st.markdown("**Task Result**")
                st.write(rt.get("result", ""))
                sub_steps = rt.get("steps") or []
                if sub_steps:
                    st.markdown("**子任务 Thought / Action / Observation**")
                    for s in sub_steps:
                        sub_title = f"{s.get('kind', 'step')} · LLM {fmt_s(s.get('llm_elapsed_s'))}"
                        if s.get("tool_elapsed_s") is not None:
                            sub_title += f" · Tool {fmt_s(s.get('tool_elapsed_s'))}"
                        with st.expander(sub_title, expanded=False):
                            if s.get("thought"):
                                st.write(s.get("thought"))
                            if s.get("action"):
                                st.code(json.dumps(s.get("action"), ensure_ascii=False, indent=2), language="json")
                            if s.get("observation"):
                                st.text(s.get("observation"))
                            if s.get("task_result"):
                                st.write(s.get("task_result"))
                            if s.get("raw"):
                                with st.expander("原始 LLM 输出", expanded=False):
                                    st.text(s.get("raw", ""))

    synthesis = trace.get("synthesis") or {}
    if synthesis:
        st.markdown("**Synthesizer 整合**")
        st.caption(f"Synthesizer 耗时：{fmt_s(synthesis.get('elapsed_s'))}")
        if synthesis.get("error"):
            st.warning(synthesis.get("error"))
        with st.expander("查看 Synthesizer 输入摘要", expanded=False):
            st.text(synthesis.get("input_summary", ""))

    decision = trace.get("tool_decision") or {}
    if decision:
        st.markdown("**工具调用判断**")
        st.write(f"是否调用工具：`{decision.get('need_tool')}`")
        st.write(f"建议工具：`{decision.get('tool_name')}`")
        st.write(f"判断理由：{decision.get('reason', '-')}")
        if decision.get("query"):
            st.write(f"建议查询：`{decision.get('query')}`")
        st.write(f"判断耗时：`{fmt_s(decision.get('elapsed_s'))}`")

    tools = trace.get("tools") or []
    if tools:
        with st.expander("已注册工具", expanded=False):
            for tool in tools:
                st.write(f"- `{tool.get('name')}`：{tool.get('description', '')}")

    steps = trace.get("steps") or []
    if not steps:
        return

    st.markdown("---")
    for step in steps:
        kind = step.get("kind") or "step"
        iteration = step.get("iteration", "?")
        llm_time = fmt_s(step.get("llm_elapsed_s"))
        tool_time = fmt_s(step.get("tool_elapsed_s")) if step.get("tool_elapsed_s") is not None else "-"
        title = f"Step {iteration} · {kind} · LLM {llm_time}"
        if step.get("tool_elapsed_s") is not None:
            title += f" · Tool {tool_time}"

        with st.expander(title, expanded=False):
            if step.get("thought"):
                st.markdown("**Thought / 判断说明**")
                st.write(step.get("thought"))

            if step.get("action"):
                st.markdown("**Action**")
                st.code(json.dumps(step.get("action"), ensure_ascii=False, indent=2), language="json")

            if step.get("observation"):
                st.markdown("**Observation**")
                st.text(step.get("observation"))

            if step.get("final_answer"):
                st.markdown("**Final Answer**")
                st.write(step.get("final_answer"))

            if step.get("parse_error"):
                st.warning(step.get("parse_error"))

            with st.expander("查看原始 LLM 输出", expanded=False):
                st.text(step.get("raw", ""))


# 按聊天消息顺序渲染用户问题和助手答案，并在需要时展开对应 trace。
def render_chat(messages: List[Dict[str, Any]]) -> None:
    for msg in messages:
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        if role not in {"user", "assistant"}:
            continue
        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant" and msg.get("agent_trace"):
                trace = msg.get("agent_trace") or {}
                st.caption(f"⏱️ 本轮思考/检索/生成总耗时：{fmt_s(trace.get('elapsed_s'))}")
                with st.expander("查看本轮 Thought / Action / Observation", expanded=False):
                    render_trace(trace)


init_state()

st.title("🧠 KAIgent ：Planner + Researcher + Synthesizer + Memory")
st.caption("DeepSeek-v4-pro 分层 Agent：Planner 负责任务拆解，Researcher 调用 RAG / Bocha Web Search / Semantic Scholar Paper Search，Synthesizer 整合答案，并在本地 cache 中维护轻量长期 Memory。")

with st.sidebar:
    st.header("控制台")
    if st.button("清空当前对话", width="stretch"):
        st.session_state.messages = []
        st.session_state.last_trace = None
        st.rerun()

    st.markdown("### 思考过程")
    st.caption("默认收起；展示最近一轮完整 Thought / Action / Observation。")
    with st.expander("最近一轮过程", expanded=False):
        render_trace(st.session_state.last_trace or {})

    st.markdown("### RAG 状态")
    with st.expander("缓存 / 索引加载状态", expanded=False):
        render_rag_status(get_rag_runtime_status())

    st.markdown("### Memory 状态")
    with st.expander("长期记忆 / cache", expanded=False):
        render_memory_status()

render_chat(st.session_state.messages)

prompt = st.chat_input("输入学习目标或研究问题，例如：解释一下 Transformer 的注意力机制")
if prompt:
    # 先显示用户输入，避免长时间处理时页面只显示 spinner 而看不到问题。
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box = st.status(" 正在运行：Planner 读取 Memory 并规划 → Researcher 调用工具检索 → Synthesizer 整合答案并异步更新 Memory。", expanded=False)
        try:
            answer, updated_history = run_agent(prompt, st.session_state.messages)
            st.session_state.messages = updated_history
            last = updated_history[-1] if updated_history else {}
            st.session_state.last_trace = last.get("agent_trace")
            elapsed = (st.session_state.last_trace or {}).get("elapsed_s")
            status_box.update(label=f"完成：总耗时 {fmt_s(elapsed)}", state="complete")
            st.markdown(answer)
            st.caption(f"⏱️ 本轮思考/检索/生成总耗时：{fmt_s(elapsed)}")
        except Exception as exc:
            err_trace = {
                "finish_reason": "error",
                "elapsed_s": None,
                "steps": [{"iteration": 0, "kind": "error", "observation": str(exc)}],
            }
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"运行失败：{type(exc).__name__}: {exc}",
                "agent_trace": err_trace,
            })
            st.session_state.last_trace = err_trace
            status_box.update(label="运行失败", state="error")
            st.error(f"运行失败：{type(exc).__name__}: {exc}")
    st.rerun()
