# Agent 本地长期 Memory 管理：负责记忆结构、合并策略、LLM 更新提示和异步写入。
# KAIgent Memory 工具。

from __future__ import annotations

import json
import re
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


MEMORY_VERSION = 1
MAX_LIST_ITEMS = 40
MAX_SESSIONS = 20
_MEMORY_LOCK = threading.Lock()

# 获取 kaigent root，集中封装路径、状态或资源访问逻辑。
def get_kaigent_root() -> Path:
    """返回 KAIgent 根目录，兼容 GitHub 包结构与旧 Code 结构。"""
    p = Path(__file__).resolve()
    if p.parent.name.lower() in {"code", "agent"}:
        return p.parent.parent
    return p.parent


# 获取 memory path，集中封装路径、状态或资源访问逻辑。
def get_memory_path() -> Path:
    return get_kaigent_root() / "cache" / "agent_memory.json"



# 获取 memory log path，集中封装路径、状态或资源访问逻辑。
def get_memory_log_path() -> Path:
    """返回 Memory 更新诊断日志路径。"""
    return get_kaigent_root() / "logs" / "agent_memory_update.log"


# 向日志或 JSONL 文件追加 memory log，避免中断后丢失已完成进度。
def _append_memory_log(event: str, payload: Optional[Dict[str, Any]] = None) -> None:
    """追加 Memory 更新日志；日志失败不影响主流程。"""
    try:
        path = get_memory_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "event": event,
            **(payload or {}),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


# 完成 default memory 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def default_memory() -> Dict[str, Any]:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    return {
        "version": MEMORY_VERSION,
        "user_profile": {
            "preferences": [],
            "known_background": [],
        },
        "learning_profile": {
            "interests": [],
            "known_concepts": [],
            "unresolved_questions": [],
        },
        "project_context": {
            "active_projects": [],
        },
        "reading_progress": [],
        "sessions": [],
        "metadata": {
            "created_at": now,
            "updated_at": now,
            "last_update_status": "initialized",
        },
    }


# 完成 ensure shape 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _ensure_shape(memory: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base = default_memory()
    if not isinstance(memory, dict):
        return base

    # 完成 merge 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
    def merge(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
        for k, v in src.items():
            if isinstance(v, dict):
                child = dst.get(k)
                if not isinstance(child, dict):
                    child = {}
                dst[k] = merge(child, v)
            elif k not in dst:
                dst[k] = deepcopy(v)
        return dst

    memory = merge(memory, base)
    memory["version"] = MEMORY_VERSION
    return memory


# 读取 memory 所需的数据或配置，并处理缺失/空文件等边界情况。
def load_memory() -> Dict[str, Any]:
    """读取 Memory；不存在或损坏时返回默认结构，并保证 cache 目录存在。"""
    path = get_memory_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        mem = default_memory()
        save_memory(mem)
        return mem
    try:
        with path.open("r", encoding="utf-8") as f:
            return _ensure_shape(json.load(f))
    except Exception:
        # 损坏文件不直接覆盖，保留一个备份，避免丢失人工内容。
        try:
            broken = path.with_suffix(f".broken_{int(time.time())}.json")
            path.replace(broken)
        except Exception:
            pass
        mem = default_memory()
        mem["metadata"]["last_update_status"] = "memory file was corrupted; reset with backup if possible"
        save_memory(mem)
        return mem


# 持久化 memory，用于断点续跑、缓存复用或前端状态恢复。
def save_memory(memory: Dict[str, Any], update_timestamp: bool = True) -> None:
    """原子写入 Memory。"""
    path = get_memory_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    memory = _ensure_shape(memory)
    if update_timestamp:
        memory.setdefault("metadata", {})["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = path.with_suffix(".tmp")
    with _MEMORY_LOCK:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(memory, f, ensure_ascii=False, indent=2)
        tmp.replace(path)

# 完成 as list 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


# 对候选结果去重，避免重复样本或重复来源影响评估和上下文质量。
def _dedupe_keep_order(items: List[Any], limit: int = MAX_LIST_ITEMS) -> List[Any]:
    seen = set()
    out = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, str):
            item = item.strip()
            if not item:
                continue
            key = item.lower()
        else:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out[-limit:]


# 合并 list，同时处理去重、优先级和数量限制。
def _merge_list(memory: Dict[str, Any], path: List[str], values: List[Any], limit: int = MAX_LIST_ITEMS) -> None:
    cur: Dict[str, Any] = memory
    for key in path[:-1]:
        cur = cur.setdefault(key, {})
    leaf = path[-1]
    cur[leaf] = _dedupe_keep_order(_as_list(cur.get(leaf)) + _as_list(values), limit=limit)



# 完成 content snapshot 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _content_snapshot(memory: Dict[str, Any]) -> str:
    """生成忽略 metadata 的内容快照，用于判断是否真的新增长期记忆。"""
    mem = deepcopy(_ensure_shape(memory))
    mem.pop("metadata", None)
    return json.dumps(mem, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# 获取 path list，集中封装路径、状态或资源访问逻辑。
def _get_path_list(memory: Dict[str, Any], path: List[str]) -> List[Any]:
    cur: Any = memory
    for key in path:
        if not isinstance(cur, dict):
            return []
        cur = cur.get(key)
    return _as_list(cur)


# 完成 list added 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _list_added(before: List[Any], after: List[Any]) -> List[Any]:
    seen = set()
    for item in before:
        if isinstance(item, str):
            key = item.strip().lower()
        else:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
        seen.add(key)
    added = []
    for item in after:
        if isinstance(item, str):
            key = item.strip().lower()
        else:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if key not in seen:
            added.append(item)
    return added


# 完成 collect added items 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _collect_added_items(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, List[Any]]:
    paths = {
        "preferences": ["user_profile", "preferences"],
        "known_background": ["user_profile", "known_background"],
        "active_projects": ["project_context", "active_projects"],
        "interests": ["learning_profile", "interests"],
        "known_concepts": ["learning_profile", "known_concepts"],
        "unresolved_questions": ["learning_profile", "unresolved_questions"],
        "reading_progress": ["reading_progress"],
        "sessions": ["sessions"],
    }
    out: Dict[str, List[Any]] = {}
    for name, path in paths.items():
        added = _list_added(_get_path_list(before, path), _get_path_list(after, path))
        if added:
            out[name] = added
    return out


_LEARNING_QUERY_HINTS = [
    "解释", "讲一下", "介绍", "说明", "原理", "机制", "区别", "总结", "梳理", "学习", "知识库",
    "explain", "what is", "how does", "principle", "mechanism", "summarize",
]

_STOP_TERMS = {
    "the", "and", "for", "with", "this", "that", "from", "into", "api", "json", "http", "mcp",
    "RNN", "NLP", "AI",  # 过泛词；如果和具体主题一起出现，不单独作为 known_concepts 保存
}


# 判断输入是否符合 learning like question 条件，用于选择后续处理分支。
def _is_learning_like_question(question: str, answer: str) -> bool:
    q = str(question or "").lower()
    if any(x.lower() in q for x in _LEARNING_QUERY_HINTS):
        return True
    # 答案较长且包含技术解释结构时，也视为学习型问答。
    a = str(answer or "")
    return len(a) >= 300 and any(x in a for x in ["原理", "机制", "结构", "优势", "作用", "用于"])


# 从输入文本或结构中抽取 book titles，供检索、评分或 trace 使用。
def _extract_book_titles(text: str) -> List[str]:
    return _dedupe_keep_order([f"《{x.strip()}》" for x in re.findall(r"《([^》]{2,80})》", str(text or ""))], limit=12)


# 从输入文本或结构中抽取 memory terms，供检索、评分或 trace 使用。
def _extract_memory_terms(question: str, answer: str) -> Dict[str, List[str]]:
    """从学习型问答中抽取少量稳定技术词，作为 LLM 更新失败/空更新时的兜底。"""
    text = f"{question}\n{answer}"
    q = str(question or "")
    terms: List[str] = []

    # 英文/缩写术语，如 LSTM、Transformer、FlashAttention、BM25。
    for token in re.findall(r"\b[A-Za-z][A-Za-z0-9_+\-.]{1,}\b", text):
        token = token.strip()
        key = token.upper() if token.isupper() else token.lower()
        if key in {x.upper() for x in _STOP_TERMS} or token.lower() in _STOP_TERMS:
            continue
        # 保留全大写缩写或常见驼峰/带数字技术名，过滤普通英文单词。
        if token.isupper() or any(c.isdigit() for c in token) or re.search(r"[a-z][A-Z]", token) or len(token) >= 8:
            terms.append(token)

    # 用户问题中“解释一下XXX / 介绍XXX”后面的主题。
    m = re.search(r"(?:解释一下|讲一下|介绍一下|说明一下|解释|介绍|说明)\s*([^，。！？\n]{2,40})", q)
    if m:
        topic = m.group(1).strip()
        topic = re.sub(r"^(?:知识库中|结合知识库|一下)", "", topic).strip()
        if topic:
            terms.append(topic)

    # 中文技术短语：控制数量，避免把普通句子切得过碎。
    suffixes = "机制|网络|模型|架构|算法|函数|单元|记忆|注意力|门|路径|结构|原理|向量|矩阵|编码器|解码器"
    for phrase in re.findall(rf"[\u4e00-\u9fffA-Za-z0-9]{{2,18}}(?:{suffixes})", text):
        phrase = phrase.strip()
        if len(phrase) < 2:
            continue
        # 排除太泛或明显描述性词，避免把整段句子误当成概念。
        if phrase in {"核心原理", "关键机制", "简单结构", "相关内容", "主要资料"}:
            continue
        if any(bad in phrase for bad in ["是一", "包括", "通过", "和三个", "以及", "这种", "可以", "用于"]):
            continue
        if phrase.startswith(("它", "这", "该", "和")):
            continue
        terms.append(phrase)

    terms = _dedupe_keep_order(terms, limit=16)

    # LSTM 这类缩写题，补足答案里明确出现的核心概念。
    # _dedupe_keep_order 会保留最后 limit 项，所以把高优先级术语放到末尾。
    if "LSTM" in text or "长短期记忆" in text:
        terms = _dedupe_keep_order(
            terms + ["LSTM", "长短期记忆网络", "记忆单元", "门控机制", "遗忘门", "输入门", "输出门", "梯度消失", "梯度爆炸"],
            limit=16,
        )

    topic_terms = []
    if terms:
        # topic 只取最像主题的前几个词，known_concepts 可以更细。
        for t in terms:
            if t.upper() in {"LSTM", "TRANSFORMER"} or any(x in t for x in ["网络", "模型", "架构", "机制", "注意力"]):
                topic_terms.append(t)
        if not topic_terms:
            topic_terms = terms[:2]

    return {
        "topics": _dedupe_keep_order(topic_terms, limit=4),
        "concepts": _dedupe_keep_order(terms, limit=12),
        "readings": _extract_book_titles(text),
    }


# 当 LLM 更新结果过少或解析失败时，用规则从问题和答案中抽取可保存的学习主题。
def _build_fallback_update(question: str, answer: str, parsed_update: Dict[str, Any]) -> Dict[str, Any]:
    """当 LLM 返回空更新或漏掉 session_summary 时，基于本轮学习型问答做最小兜底。"""
    fallback = {
        "preferences": [],
        "known_background": [],
        "active_projects": [],
        "interests": [],
        "known_concepts": [],
        "unresolved_questions": [],
        "reading_progress": [],
        "session_summary": "",
    }
    if not _is_learning_like_question(question, answer):
        return fallback

    extracted = _extract_memory_terms(question, answer)
    topics = extracted.get("topics", [])
    concepts = extracted.get("concepts", [])
    readings = extracted.get("readings", [])

    # 只有在 LLM 没给相关字段时才兜底，避免覆盖 LLM 的更精准抽取。
    if not _as_list(parsed_update.get("interests")) and topics:
        fallback["interests"] = topics[:3]
    if not _as_list(parsed_update.get("known_concepts")) and concepts:
        fallback["known_concepts"] = concepts[:10]
    if not _as_list(parsed_update.get("reading_progress")) and readings:
        fallback["reading_progress"] = readings[:6]

    if not str(parsed_update.get("session_summary") or "").strip():
        topic_text = "、".join(topics[:2]) if topics else _compact(question, 60)
        concept_text = "、".join(concepts[:5]) if concepts else "核心概念"
        fallback["session_summary"] = f"学习了{topic_text}相关内容，重点覆盖{concept_text}。"

    return fallback


# 合并 LLM 记忆更新和规则兜底结果，避免只依赖模型导致记忆缺失。
def _merge_update_with_fallback(update: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(update or {})
    for key in [
        "preferences", "known_background", "active_projects", "interests", "known_concepts",
        "unresolved_questions", "reading_progress",
    ]:
        values = _as_list(merged.get(key))
        values += _as_list(fallback.get(key))
        merged[key] = _dedupe_keep_order(values, limit=MAX_LIST_ITEMS)
    if not str(merged.get("session_summary") or "").strip():
        merged["session_summary"] = str(fallback.get("session_summary") or "").strip()
    return merged


# 压缩或截断长文本，在尽量保留关键信息的同时控制 prompt、日志和缓存体积。
def _compact(text: Any, max_chars: int = 1500) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s if len(s) <= max_chars else s[:max_chars].rstrip() + "..."


# 把结构化 Memory 压缩成 Planner 可读文本，同时限制长度防止污染 prompt。
def format_memory_for_prompt(memory: Optional[Dict[str, Any]], max_chars: int = 2200) -> str:
    """把 JSON Memory 压缩成适合注入 Planner 的文本。"""
    memory = _ensure_shape(memory)
    lines: List[str] = []

    prefs = memory.get("user_profile", {}).get("preferences", [])
    bg = memory.get("user_profile", {}).get("known_background", [])
    projects = memory.get("project_context", {}).get("active_projects", [])
    interests = memory.get("learning_profile", {}).get("interests", [])
    concepts = memory.get("learning_profile", {}).get("known_concepts", [])
    unresolved = memory.get("learning_profile", {}).get("unresolved_questions", [])
    readings = memory.get("reading_progress", [])
    sessions = memory.get("sessions", [])

    if prefs:
        lines.append("用户偏好：" + "；".join(map(str, prefs[-8:])))
    if bg:
        lines.append("用户背景：" + "；".join(map(str, bg[-8:])))
    if projects:
        lines.append("当前/长期项目：" + "；".join(map(str, projects[-6:])))
    if interests:
        lines.append("长期兴趣/研究方向：" + "；".join(map(str, interests[-10:])))
    if concepts:
        lines.append("已学习/已覆盖概念：" + "；".join(map(str, concepts[-12:])))
    if unresolved:
        lines.append("待解决问题：" + "；".join(map(str, unresolved[-8:])))
    if readings:
        lines.append("阅读/论文线索：" + "；".join(map(lambda x: _compact(x, 160), readings[-8:])))
    if sessions:
        recent = []
        for s in sessions[-4:]:
            q = _compact(s.get("question", ""), 80) if isinstance(s, dict) else _compact(s, 80)
            learn = _compact(s.get("summary", ""), 160) if isinstance(s, dict) else ""
            recent.append(f"{q} -> {learn}" if learn else q)
        if recent:
            lines.append("最近学习记录：" + "；".join(recent))

    text = "\n".join(lines).strip()
    if not text:
        text = "（暂无长期记忆）"
    return text[:max_chars].rstrip()


# 从输入文本或结构中抽取 json object，供检索、评分或 trace 使用。
def _extract_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    # 去掉可能的 Markdown code fence
    text = re.sub(r"^```(?:json)?", "", text, flags=re.I).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


# 构造 update prompt，把上游零散信息整理成后续模块需要的结构。
def _build_update_prompt(memory: Dict[str, Any], question: str, answer: str) -> List[Dict[str, str]]:
    compact_memory = json.dumps(_ensure_shape(memory), ensure_ascii=False)[:5000]
    q = _compact(question, 800)
    a = _compact(answer, 2400)
    system = (
        "你是 KAIgent 的长期记忆更新器。请从本轮问答中提取对后续学习/研究规划有长期价值的信息，"
        "输出严格 JSON，不要 Markdown。不要保存短期闲聊、临时状态、隐私敏感属性或没有长期价值的细节。"
        "如果是技术学习/知识库解释类问题，应至少提取本轮主题、关键概念和 session_summary；"
        "只有闲聊或完全无长期价值时，各字段才返回空数组。"
    )
    user = f"""
当前 Memory JSON：
{compact_memory}

本轮用户问题：
{q}

本轮最终答案：
{a}

请只输出以下 JSON 对象：
{{
  "preferences": ["用户长期交互/输出偏好"],
  "known_background": ["用户长期背景或项目背景，不要写敏感身份属性"],
  "active_projects": ["长期项目或正在推进的系统/代码项目"],
  "interests": ["长期学习/研究方向"],
  "known_concepts": ["本轮已经学习或覆盖的概念/技术点"],
  "unresolved_questions": ["后续仍待解决的问题"],
  "reading_progress": ["论文、书籍、工具或资料线索，保留原始英文标题/工具名"],
  "session_summary": "一句话概括本轮对长期学习有价值的内容；无价值则为空字符串"
}}
""".strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# 根据一轮问答更新长期 Memory；先让 LLM 提炼结构化更新，再用规则兜底补充学习主题。
def update_memory_from_session(
    memory: Dict[str, Any],
    question: str,
    answer: str,
    llm_call: Optional[Callable[..., str]] = None,
) -> Dict[str, Any]:
    """根据本轮问答更新 Memory。llm_call 由 agent_core 注入，避免循环 import。"""
    before_memory = _ensure_shape(deepcopy(memory))
    memory = _ensure_shape(deepcopy(memory))
    before_snapshot = _content_snapshot(memory)
    update: Dict[str, Any] = {}
    raw = ""
    llm_status = "llm_not_used"

    if llm_call is not None:
        try:
            raw = llm_call(_build_update_prompt(memory, question, answer), temperature=0.0, max_tokens=900)
            update = _extract_json_object(raw)
            llm_status = "llm_update_ok" if update else "llm_update_empty_or_parse_failed"
        except Exception as exc:
            llm_status = f"llm_update_failed: {type(exc).__name__}: {exc}"
            update = {}
    else:
        llm_status = "no_llm_call; fallback_session_only"

    fallback = _build_fallback_update(question, answer, update)
    update = _merge_update_with_fallback(update, fallback)

    _merge_list(memory, ["user_profile", "preferences"], update.get("preferences", []))
    _merge_list(memory, ["user_profile", "known_background"], update.get("known_background", []))
    _merge_list(memory, ["project_context", "active_projects"], update.get("active_projects", []))
    _merge_list(memory, ["learning_profile", "interests"], update.get("interests", []))
    _merge_list(memory, ["learning_profile", "known_concepts"], update.get("known_concepts", []))
    _merge_list(memory, ["learning_profile", "unresolved_questions"], update.get("unresolved_questions", []))
    _merge_list(memory, ["reading_progress"], update.get("reading_progress", []), limit=MAX_LIST_ITEMS)

    session_summary = str(update.get("session_summary") or "").strip()
    if session_summary:
        session = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "question": _compact(question, 240),
            "summary": _compact(session_summary, 360),
        }
        sessions = _as_list(memory.get("sessions")) + [session]
        memory["sessions"] = sessions[-MAX_SESSIONS:]

    after_snapshot = _content_snapshot(memory)
    added_items = _collect_added_items(before_memory, memory)
    content_changed = before_snapshot != after_snapshot

    if content_changed:
        status = "updated_with_new_items"
    elif llm_status.startswith("llm_update_failed"):
        status = llm_status
    else:
        status = "no_new_memory_items"

    meta = memory.setdefault("metadata", {})
    meta["last_update_status"] = status
    meta["last_attempt_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["last_update_added_fields"] = sorted(added_items.keys())

    _append_memory_log(
        "update_memory_from_session",
        {
            "status": status,
            "llm_status": llm_status,
            "content_changed": content_changed,
            "question": _compact(question, 240),
            "answer_preview": _compact(answer, 800),
            "raw_llm_preview": _compact(raw, 1200),
            "parsed_update": update,
            "fallback_update": fallback,
            "added_items": added_items,
        },
    )
    return memory

# 完成 update memory from session async 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def update_memory_from_session_async(
    question: str,
    answer: str,
    llm_call: Optional[Callable[..., str]] = None,
) -> Dict[str, Any]:
    """后台异步更新 Memory；立即返回调度信息，不阻塞主回答。"""
    path = get_memory_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    # 完成 worker 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
    def _worker() -> None:
        try:
            mem = load_memory()
            before_snapshot = _content_snapshot(mem)
            mem = update_memory_from_session(mem, question=question, answer=answer, llm_call=llm_call)
            after_snapshot = _content_snapshot(mem)
            # 只有长期记忆内容真的变化时才刷新 updated_at；空更新只记录 last_attempt_at/status。
            save_memory(mem, update_timestamp=(before_snapshot != after_snapshot))
        except Exception as exc:
            try:
                mem = load_memory()
                mem.setdefault("metadata", {})["last_update_status"] = f"async_update_failed: {type(exc).__name__}: {exc}"
                mem["metadata"]["last_attempt_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                _append_memory_log("async_update_failed", {"error": f"{type(exc).__name__}: {exc}"})
                save_memory(mem, update_timestamp=False)
            except Exception:
                pass

    thread = threading.Thread(target=_worker, name="kaigent-memory-update", daemon=False)
    thread.start()
    return {"scheduled": True, "memory_file": str(path), "mode": "async"}


# 清空对应的本地状态文件，便于重新开始或排查污染问题。
def clear_memory() -> Dict[str, Any]:
    """重置 Memory，供本地调试或 UI 清理使用。"""
    mem = default_memory()
    mem["metadata"]["last_update_status"] = "cleared"
    save_memory(mem)
    return mem
