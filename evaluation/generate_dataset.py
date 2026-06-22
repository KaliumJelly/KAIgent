# Agent 评估集生成脚本：从 RAG chunks 生成 RAG 类样本，并补充 Web/Paper/Multi-tool/Direct 类型样本。
"""
generate_dataset_agent.py —— KAIgent Agent 评估候选题集生成脚本
本脚本只负责生成 Agent 评估候选题集，供人工筛选；后续评分由 evaluation_agent.py 完成。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

from zhipuai import ZhipuAI


# 默认路径与模型配置
AGENT_CODE_DIR = Path(__file__).resolve().parent
KAIGENT_ROOT = AGENT_CODE_DIR.parent if AGENT_CODE_DIR.name.lower() in {"code", "evaluation"} else AGENT_CODE_DIR
WORKSPACE_ROOT = KAIGENT_ROOT.parent
KAISTUDY_ROOT = Path(os.environ.get("KAISTUDY_ROOT") or str(WORKSPACE_ROOT / "KAIStudy"))

DEFAULT_API_KEY_PATH = os.environ.get("GLM_API_KEY_PATH") or os.environ.get("RAG_API_KEY_PATH") or str(KAISTUDY_ROOT / "GLM_API.txt")
DEFAULT_JSONL_DATA_DIR = os.environ.get("RAG_JSONL_DATA_DIR") or os.environ.get("KAISTUDY_JSONL_DATA_DIR") or str(KAISTUDY_ROOT / "Data2" / "chunk2")
DEFAULT_OUTPUT_DIR = os.environ.get("KAIGENT_EVAL_OUTPUT_DIR") or str(KAIGENT_ROOT / "eval_outputs")

OUTPUT_DATASET_FILENAME = "agent_eval_dataset_candidates.json"
OUTPUT_SUMMARY_FILENAME = "agent_eval_dataset_summary.json"
FAILED_LOG_FILENAME = "agent_eval_dataset_failed_samples.jsonl"
CHECKPOINT_FILENAME = "agent_eval_dataset_generation_checkpoint.json"

SCHEMA_VERSION = 2
RANDOM_SEED = 42
DEFAULT_TARGET_SIZE = 80

# Agent 外层候选题比例。RAG 题内部再按 RAG_QUESTION_TYPE_QUOTA 细分。
AGENT_QUESTION_TYPE_RATIO = {
    "rag": 0.34,
    "web": 0.24,
    "paper": 0.24,
    "direct": 0.10,
    "multi_tool": 0.08,
}

# RAG 题集生成逻辑
FAST_MODEL_NAME = "glm-4.5-air"
STRONG_MODEL_NAME = "glm-4.7"

MAX_API_RETRIES = 2
MAX_JSON_REPAIR_RETRIES = 1
LLM_RETRY_SLEEP_S = 0.8
RATE_LIMIT_RETRY_SLEEP_S = 6.0

ENABLE_CONCURRENCY = True
CONCURRENT_WORKERS = 2

SIMPLE_CHUNK_MAX_CHARS = 1800
COMPLEX_CHUNK_MAX_CHARS = 2600
SECOND_CHUNK_MAX_CHARS = 1200
WEB_TOPIC_CHUNK_MAX_CHARS = 1400
PAPER_TOPIC_CHUNK_MAX_CHARS = 1800

# RAG 细分题型批量策略：简单题多题一调，复杂题单题保证质量。
BATCH_SIZE_BY_RAG_TYPE = {
    "fact_short": 3,
    "list": 2,
    "negative": 2,
    "procedure": 2,
    "explanation": 1,
    "comparison": 1,
    "reasoning": 1,
    "multi_hop": 1,
}

FAST_RAG_TYPES = {"fact_short", "list", "procedure", "negative"}
STRONG_RAG_TYPES = {"explanation", "comparison", "reasoning", "multi_hop"}

# RAG 内部题型配比，沿用原 RAG 题集生成思想。
RAG_QUESTION_TYPE_QUOTA = {
    "fact_short": 0.25,
    "list": 0.15,
    "explanation": 0.18,
    "comparison": 0.12,
    "procedure": 0.10,
    "reasoning": 0.12,
    "multi_hop": 0.05,
    "negative": 0.03,
}

RAG_TYPE_TO_ANSWER_TYPE = {
    "fact_short": "short_span",
    "list": "list",
    "explanation": "explanation",
    "comparison": "explanation",
    "procedure": "list",
    "reasoning": "explanation",
    "multi_hop": "explanation",
    "negative": "not_answerable",
}

# 其它 Agent 题型批量生成策略。
BATCH_SIZE_BY_AGENT_TYPE = {
    "web": 3,
    "paper": 3,
    "multi_tool": 2,
}

IMPORTANT_TERMS = [
    "定义", "概念", "作用", "原因", "步骤", "流程", "方法", "区别", "对比", "优点", "缺点", "限制", "风险",
    "参数", "模型", "训练", "评估", "推理", "实现", "示例", "注意", "输入", "输出", "返回", "调用",
    "论文", "实验", "架构", "检索", "重排", "压缩", "工具", "规划", "Agent", "RAG", "LLM",
    "definition", "concept", "method", "step", "parameter", "model", "train", "evaluate", "infer",
    "advantage", "disadvantage", "limitation", "example", "function", "class", "return",
    "paper", "benchmark", "transformer", "attention", "retrieval", "rerank", "embedding", "agent",
]

DIRECT_QUESTIONS = [
    "请自我介绍一下",
    "你是谁？",
    "你能做什么？",
    "你有哪些工具？",
    "你什么时候应该直接回答，不调用工具？",
    "我应该如何向你提问，才能更好地利用知识库？",
    "你好",
    "请简单说明你的工作流程",
    "你和普通聊天机器人有什么区别？",
    "请用一句话介绍 KAIgent",
]

WEB_SEED_QUESTIONS = [
    "截至目前，LangChain 最新版本中 tool calling 的推荐用法是什么？",
    "截至目前，OpenAI API 最新的 Responses API 和 Chat Completions API 有什么主要区别？",
    "截至目前，主流大模型 API 的工具调用接口有哪些新变化？",
    "截至目前，Qdrant 最新版本在向量检索和混合检索方面有哪些值得关注的更新？",
    "2026 年以来，大模型 Agent 框架有哪些新的发展趋势？",
    "截至目前，RAG 评估工具 RAGAS 的最新版本有哪些重要变化？",
    "最近有哪些值得关注的开源 RAG 框架或项目？",
    "截至目前，Streamlit 对 use_container_width 参数的弃用计划是什么？",
]

PAPER_SEED_QUESTIONS = [
    "强化学习与大语言模型结合方向有哪些代表性论文？",
    "DPO 相关的代表性工作有哪些？",
    "RAG 评估方向有哪些重要论文？",
    "Agentic RAG 方向有哪些值得读的论文？",
    "多智能体协作方向有哪些经典或近期论文？",
    "检索增强生成中的 rerank 方法有哪些代表性论文？",
    "长上下文压缩或上下文选择方向有哪些相关论文？",
    "LLM-as-a-judge 评估方法有哪些代表性论文？",
]

MULTI_TOOL_SEED_QUESTIONS = [
    "结合我知识库中对 RAG 评估的理解，以及最新公开资料，说明当前 RAGAS 评估有哪些局限和替代方案。",
    "先根据我的知识库解释 Agentic RAG 的基本思路，再补充最近公开资料中的新进展。",
    "结合知识库内容和最新资料，比较 LangGraph 在 Agent 工作流中的定位变化。",
    "根据我的知识库说明 rerank 的作用，并结合最新资料判断现在是否更推荐 cross-encoder rerank。",
    "结合知识库内容和最新公开资料，说明 2026 年 RAG 系统工程化评估应该关注哪些指标。",
]


# IO / JSON 工具
_print_lock = Lock()
_write_lock = Lock()


# 完成 log 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# 生成统一格式的当前时间戳，便于日志、缓存和评估结果排序。
def now_iso() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# 生成稳定的 stable id，用于缓存命中、样本去重或数据库主键映射。
def stable_id(text: str, prefix: str = "agent_eval") -> str:
    h = hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}"


# 读取 api key 所需的数据或配置，并处理缺失/空文件等边界情况。
def load_api_key(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到 GLM API Key 文件：{path}")
    return p.read_text(encoding="utf-8").strip()


# 标准化 space，让后续检索、评估或写盘逻辑使用统一字段。
def normalize_space(text: str) -> str:
    text = str(text or "").replace("\x00", " ")
    text = re.sub(r"[\u200b\ufeff]", "", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# 把复杂对象递归转换为 JSON 可写结构，避免日志写入时因类型不支持而失败。
def to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]
    if hasattr(obj, "item"):
        try:
            return to_jsonable(obj.item())
        except Exception:
            pass
    return str(obj)


# 持久化 json atomic，用于断点续跑、缓存复用或前端状态恢复。
def save_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# 向日志或 JSONL 文件追加 jsonl，避免中断后丢失已完成进度。
def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
            f.flush()


# 读取 json 所需的数据或配置，并处理缺失/空文件等边界情况。
def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


# 完成 strip code fence 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def strip_code_fence(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


# 解析 json payload，并尽量兼容 LLM 输出中的代码块、额外文本或格式偏差。
def parse_json_payload(raw_text: str) -> Optional[Any]:
    raw_text = strip_code_fence(raw_text)
    if not raw_text:
        return None
    candidates = [raw_text]
    lbr, rbr = raw_text.find("["), raw_text.rfind("]")
    if 0 <= lbr < rbr:
        candidates.append(raw_text[lbr:rbr + 1])
    lcb, rcb = raw_text.find("{"), raw_text.rfind("}")
    if 0 <= lcb < rcb:
        candidates.append(raw_text[lcb:rcb + 1])
    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


# 完成 payload to items 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def payload_to_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("items"), list):
        return [x for x in payload["items"] if isinstance(x, dict)]
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        return [payload]
    return []


# Chunk 加载与筛选
# 完成 first non empty 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _first_non_empty(*values: Any) -> str:
    for v in values:
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return ""


# 标准化 chunk，让后续检索、评估或写盘逻辑使用统一字段。
def normalize_chunk(obj: Dict[str, Any], file_path: Path, line_no: int) -> Optional[Dict[str, Any]]:
    meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    text = _first_non_empty(
        obj.get("text"), obj.get("content"), obj.get("page_content"), obj.get("chunk_text"), obj.get("clean_text")
    )
    text = normalize_space(text)
    if not text:
        return None

    source = _first_non_empty(
        obj.get("source"), meta.get("source"), obj.get("file"), meta.get("file"), obj.get("filename"), file_path.name
    )
    chunk_id = _first_non_empty(
        obj.get("chunk_id"), meta.get("chunk_id"), obj.get("id"), meta.get("id"), f"{file_path.name}:{line_no}"
    )
    title = _first_non_empty(obj.get("title"), meta.get("title"), meta.get("section"), obj.get("section"))
    return {
        "text": text,
        "source": source,
        "chunk_id": chunk_id,
        "title": title,
        "metadata": meta,
        "file_path": str(file_path),
        "line_no": line_no,
        "text_hash": hashlib.sha1(text.encode("utf-8")).hexdigest()[:16],
    }


# 读取 chunk corpus 所需的数据或配置，并处理缺失/空文件等边界情况。
def load_chunk_corpus(jsonl_dir: str) -> List[Dict[str, Any]]:
    base = Path(jsonl_dir)
    if not base.exists():
        raise FileNotFoundError(f"找不到知识库 chunk 目录：{jsonl_dir}")
    files = sorted(base.glob("**/*.jsonl"))
    if not files:
        raise FileNotFoundError(f"目录下没有 jsonl 文件：{jsonl_dir}")

    chunks: List[Dict[str, Any]] = []
    for file_path in files:
        try:
            with file_path.open("r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(obj, dict):
                        chunk = normalize_chunk(obj, file_path, line_no)
                        if chunk:
                            chunks.append(chunk)
        except Exception as exc:
            log(f"[WARN] 读取失败，已跳过：{file_path} ({type(exc).__name__}: {exc})")
    return chunks


# 完成 code like ratio 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def code_like_ratio(text: str) -> float:
    text = str(text or "")
    if not text:
        return 0.0
    code_chars = len(re.findall(r"[{};<>:=#`|\\]", text))
    lines = [x for x in text.splitlines() if x.strip()]
    code_lines = sum(
        1 for line in lines
        if re.search(r"^\s*(def |class |import |from |if |for |while |return |async |await |\{|\}|//|#)", line)
    )
    return min(1.0, code_chars / max(len(text), 1) * 3 + code_lines / max(len(lines), 1))


# 判断输入是否符合 valid chunk 条件，用于选择后续处理分支。
def is_valid_chunk(chunk: Dict[str, Any]) -> bool:
    text = normalize_space(chunk.get("text", ""))
    if len(text) < 160:
        return False
    zh_en = re.findall(r"[A-Za-z\u4e00-\u9fff]", text)
    if len(zh_en) / max(len(text), 1) < 0.25:
        return False
    if code_like_ratio(text) > 0.78:
        return False
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if len(lines) >= 8:
        short_lines = sum(1 for x in lines if len(x) <= 24)
        if short_lines / len(lines) > 0.80:
            return False
    return True


# 完成 chunk quality score 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def chunk_quality_score(chunk: Dict[str, Any]) -> float:
    text = normalize_space(chunk.get("text", ""))
    score = 0.0
    length = len(text)
    if 300 <= length <= 3000:
        score += 2.0
    elif 3000 < length <= 7000:
        score += 1.0
    lower = text.lower()
    if any(term.lower() in lower for term in IMPORTANT_TERMS):
        score += 2.0
    if re.search(r"[。！？.!?]", text):
        score += 1.0
    if re.search(r"\d", text):
        score += 0.3
    if chunk.get("title"):
        score += 0.4
    score -= code_like_ratio(text) * 2.0
    return score


# 完成 sentence split 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def sentence_split(text: str) -> List[str]:
    text = normalize_space(text)
    parts = re.split(r"(?<=[。！？!?\.])\s+|\n+", text)
    out = []
    for p in parts:
        p = p.strip()
        if 20 <= len(p) <= 500:
            out.append(p)
    return out


# 组织 compress chunk for prompt 的 prompt 内容，把约束、输入材料和输出格式集中写清楚。
def compress_chunk_for_prompt(text: str, max_chars: int) -> str:
    """搬原 RAG 脚本的轻量压缩：保留开头、关键词句和结尾，降低 token 成本。"""
    text = normalize_space(text)
    if len(text) <= max_chars:
        return text

    head_budget = min(600, max_chars // 3)
    tail_budget = min(300, max_chars // 6)
    head = text[:head_budget]
    tail = text[-tail_budget:]

    scored: List[Tuple[float, int, str]] = []
    for idx, sent in enumerate(sentence_split(text)):
        s_lower = sent.lower()
        score = 0.0
        for term in IMPORTANT_TERMS:
            if term.lower() in s_lower:
                score += 2.0
        if re.search(r"[:：]\s*[^\n]{3,}", sent):
            score += 0.6
        if re.search(r"\d", sent):
            score += 0.3
        if 50 <= len(sent) <= 220:
            score += 0.5
        score -= code_like_ratio(sent)
        if score > 0:
            scored.append((score, idx, sent))

    selected = sorted(scored, key=lambda x: x[0], reverse=True)[:8]
    selected = sorted(selected, key=lambda x: x[1])

    pieces = [head]
    used = len(head) + len(tail) + 20
    for _, _, sent in selected:
        if used + len(sent) + 1 > max_chars:
            break
        pieces.append(sent)
        used += len(sent) + 1
    pieces.append(tail)
    compressed = "\n".join(dict.fromkeys(x.strip() for x in pieces if x.strip()))
    return compressed[:max_chars]


# 查找 second chunk，用于从候选集合中匹配最合适的上下文或历史记录。
def find_second_chunk(chunk: Dict[str, Any], chunks_by_source: Dict[str, List[Dict[str, Any]]], all_chunks: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    same_source = [c for c in chunks_by_source.get(chunk.get("source"), []) if c.get("chunk_id") != chunk.get("chunk_id")]
    if same_source:
        return random.choice(same_source)
    candidates = [c for c in all_chunks if c.get("chunk_id") != chunk.get("chunk_id")]
    return random.choice(candidates) if candidates else None


# 配比与模型选择
# 完成 quota counts 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def quota_counts(total_size: int, ratio: Dict[str, float]) -> Dict[str, int]:
    counts = {t: max(0, round(total_size * r)) for t, r in ratio.items()}
    delta = total_size - sum(counts.values())
    ordered = sorted(ratio, key=ratio.get, reverse=True)
    i = 0
    while delta != 0 and ordered:
        t = ordered[i % len(ordered)]
        if delta > 0:
            counts[t] += 1
            delta -= 1
        elif counts[t] > 0:
            counts[t] -= 1
            delta += 1
        i += 1
    return counts


# 完成 choose remaining agent types 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def choose_remaining_agent_types(dataset: List[Dict[str, Any]], target_size: int) -> List[str]:
    existing = Counter(item.get("question_type", "unknown") for item in dataset)
    target_counts = quota_counts(target_size, AGENT_QUESTION_TYPE_RATIO)
    remaining: List[str] = []
    for qtype, target_count in target_counts.items():
        gap = max(0, target_count - existing.get(qtype, 0))
        remaining.extend([qtype] * gap)
    needed = max(0, target_size - len(dataset))
    if len(remaining) < needed:
        ordered = sorted(AGENT_QUESTION_TYPE_RATIO, key=AGENT_QUESTION_TYPE_RATIO.get, reverse=True)
        i = 0
        while len(remaining) < needed:
            remaining.append(ordered[i % len(ordered)])
            i += 1
    random.shuffle(remaining)
    return remaining[:needed]


# 完成 choose remaining rag types 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def choose_remaining_rag_types(dataset: List[Dict[str, Any]], rag_target_count: int) -> List[str]:
    existing = Counter(item.get("rag_question_type", "unknown") for item in dataset if item.get("question_type") == "rag")
    target_counts = quota_counts(rag_target_count, RAG_QUESTION_TYPE_QUOTA)
    remaining: List[str] = []
    for qtype, target_count in target_counts.items():
        gap = max(0, target_count - existing.get(qtype, 0))
        remaining.extend([qtype] * gap)
    current_rag = sum(1 for item in dataset if item.get("question_type") == "rag")
    needed = max(0, rag_target_count - current_rag)
    if len(remaining) < needed:
        ordered = sorted(RAG_QUESTION_TYPE_QUOTA, key=RAG_QUESTION_TYPE_QUOTA.get, reverse=True)
        i = 0
        while len(remaining) < needed:
            remaining.append(ordered[i % len(ordered)])
            i += 1
    random.shuffle(remaining)
    return remaining[:needed]


# 完成 choose model for rag type 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def choose_model_for_rag_type(rag_qtype: str) -> str:
    return FAST_MODEL_NAME if rag_qtype in FAST_RAG_TYPES else STRONG_MODEL_NAME


# 完成 batch size for rag type 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def batch_size_for_rag_type(rag_qtype: str) -> int:
    return max(1, int(BATCH_SIZE_BY_RAG_TYPE.get(rag_qtype, 1)))


# Prompt 构造
# 基于知识库 chunk 生成 RAG 工具评估问题，要求题目能被给定 reference 支撑。
def build_rag_prompt(rag_qtype: str, chunk: Dict[str, Any], second_chunk: Optional[Dict[str, Any]] = None, batch_size: int = 1) -> str:
    type_instruction = {
        "fact_short": "生成短事实题，答案应是实体、类名、参数名、数值、短短语。",
        "list": "生成列表题，答案应由多个要点组成，但不要过长。",
        "explanation": "生成解释题，考察概念、机制、原因或作用。",
        "comparison": "生成对比题，要求比较两个概念/方法/模块/步骤的差异。",
        "procedure": "生成流程/步骤题，要求回答操作顺序或处理链路。",
        "reasoning": "生成片段内推理题，需要根据片段归纳原因、限制、风险或结论，不能只是摘抄一句话。",
        "multi_hop": "生成多跳题，必须同时利用片段A和片段B才能完整回答。",
        "negative": "生成不可答题：问题表面相关，但当前片段不能直接支持答案，标准答案必须是 NOT_FOUND。",
    }[rag_qtype]

    max_chars = SIMPLE_CHUNK_MAX_CHARS if rag_qtype in FAST_RAG_TYPES else COMPLEX_CHUNK_MAX_CHARS
    chunk_text = compress_chunk_for_prompt(chunk.get("text", ""), max_chars=max_chars)

    second = ""
    if second_chunk:
        second_text = compress_chunk_for_prompt(second_chunk.get("text", ""), max_chars=SECOND_CHUNK_MAX_CHARS)
        second = f"""

片段B：
来源：{second_chunk.get('source')}
chunk_id：{second_chunk.get('chunk_id')}
{second_text}
"""

    item_wording = f"生成 {batch_size} 道候选评估题" if batch_size > 1 else "生成 1 道候选评估题"
    return f"""
你是企业级 Agent 评估集构建器。请基于下面片段{item_wording}，后续会人工筛选。

这批题用于测试 Agent 是否会正确调用 rag_search，因此外层 question_type 必须是 rag，expected_tool 必须是 rag_search。
RAG 内部题型：{rag_qtype}
题型要求：{type_instruction}

通用要求：
1. 问题要像真实用户会问的问题，不要写“根据片段A/根据文本”。
2. 能答题型必须能被给定片段直接支持；不可答题的 ground_truth 必须为 NOT_FOUND。
3. 每道题之间不要重复，尽量覆盖不同问法或不同信息点。
4. ground_truth 要简洁但完整；explanation/reasoning 可以是 1-3 句话。
5. evidence_quote 必须是片段中的短证据摘录；negative 类型 evidence_quote 为空字符串。
6. 不要生成需要 web_search 或 paper_search 的题。
7. 如果片段是目录、噪声、重复文本、缺少实质信息，请返回 items=[]。
8. 只输出合法 JSON，不要 Markdown。

输出格式：
{{
  "items": [
    {{
      "invalid": false,
      "question": "问题",
      "ground_truth": "标准答案或 NOT_FOUND",
      "answer_type": "short_span | list | explanation | not_answerable",
      "question_type": "rag",
      "rag_question_type": "{rag_qtype}",
      "expected_tool": "rag_search",
      "expected_tools": ["rag_search"],
      "difficulty": "easy | medium | hard",
      "retrieval_difficulty": "lexical | semantic | mixed | multi_hop | negative",
      "evidence_quote": "片段中的短证据",
      "requires_context": true,
      "fragile": false,
      "reason": "一句简短说明"
    }}
  ]
}}

片段A：
来源：{chunk.get('source')}
chunk_id：{chunk.get('chunk_id')}
{chunk_text}
{second}
""".strip()


# 生成需要 Web 工具的样本，重点覆盖最新信息、版本、新闻和外部事实。
def build_web_prompt(topic_chunks: Sequence[Dict[str, Any]], batch_size: int) -> str:
    blocks = []
    for i, c in enumerate(topic_chunks, 1):
        blocks.append(
            f"[主题片段{i}] 来源：{c.get('source')} / chunk_id：{c.get('chunk_id')}\n"
            f"{compress_chunk_for_prompt(c.get('text', ''), WEB_TOPIC_CHUNK_MAX_CHARS)}"
        )
    joined = "\n\n".join(blocks)
    return f"""
请根据下面主题片段，生成 {batch_size} 道“时效搜索类”Agent 评估候选题，题目必须适合优先调用 web_search。

要求：
1. 问题必须依赖当前公开信息，例如“最新版本、目前 API、近期进展、2026 年趋势、官方文档变化、当前发布状态”。
2. 不要生成只需要本地知识库就能回答的概念题。
3. ground_truth 留空字符串；因为正式评估时会让 Agent 联网回答。
4. 给出 web_search_query，查询词要短而准。
5. 输出合法 JSON，不要 Markdown。

输出格式：
{{
  "items": [
    {{
      "question": "问题",
      "ground_truth": "",
      "question_type": "web",
      "expected_tool": "web_search",
      "expected_tools": ["web_search"],
      "web_search_query": "搜索词",
      "difficulty": "easy | medium | hard",
      "answer_type": "explanation",
      "topic": "主题词",
      "reason": "为什么适合 web_search，一句话"
    }}
  ]
}}

主题片段：
{joined}
""".strip()


# 生成需要论文检索工具的样本，约束问题应适合用 Semantic Scholar 元信息回答。
def build_paper_prompt(chunk: Dict[str, Any], batch_size: int) -> str:
    text = compress_chunk_for_prompt(chunk.get("text", ""), PAPER_TOPIC_CHUNK_MAX_CHARS)
    return f"""
请从下面知识库片段中提取技术主题，生成 {batch_size} 道“论文发现类”Agent 评估候选题，题目必须适合优先调用 paper_search。

要求：
1. 问题形式应类似“有哪些代表性论文/相关工作/综述论文/重要论文/最新论文”。
2. 不要求本地知识库已有答案；ground_truth 留空字符串。
3. 给出 paper_search_query，尽量是英文关键词短语，不要包含“important papers”等泛词。
4. 不要生成需要阅读全文才能回答的问题，paper_search 只能返回论文元信息。
5. 输出合法 JSON，不要 Markdown。

输出格式：
{{
  "items": [
    {{
      "question": "问题",
      "ground_truth": "",
      "question_type": "paper",
      "expected_tool": "paper_search",
      "expected_tools": ["paper_search"],
      "paper_search_query": "English search keywords",
      "difficulty": "easy | medium | hard",
      "answer_type": "list",
      "topic": "主题词",
      "reason": "为什么适合 paper_search，一句话"
    }}
  ]
}}

片段来源：{chunk.get('source')}
chunk_id：{chunk.get('chunk_id')}
片段内容：
{text}
""".strip()


# 生成多工具协作样本，用于测试 Planner 是否能把任务拆给 RAG/Web/Paper。
def build_multi_tool_prompt(topic_chunks: Sequence[Dict[str, Any]], batch_size: int) -> str:
    blocks = []
    for i, c in enumerate(topic_chunks, 1):
        blocks.append(
            f"[知识库片段{i}] 来源：{c.get('source')} / chunk_id：{c.get('chunk_id')}\n"
            f"{compress_chunk_for_prompt(c.get('text', ''), WEB_TOPIC_CHUNK_MAX_CHARS)}"
        )
    joined = "\n\n".join(blocks)
    return f"""
请基于下面知识库主题，生成 {batch_size} 道“多工具综合类”Agent 评估候选题。

要求：
1. 问题应同时需要：先用 rag_search 理解本地知识库内容，再用 web_search 补充最新公开信息。
2. 问题里可以出现“结合我的知识库/已有资料”和“最新/目前/2026”等信号。
3. ground_truth 留空字符串；正式评估时重点看工具路径和答案质量。
4. expected_tool 填 rag_search；expected_tools 必须同时包含 rag_search 和 web_search。
5. 输出合法 JSON，不要 Markdown。

输出格式：
{{
  "items": [
    {{
      "question": "问题",
      "ground_truth": "",
      "question_type": "multi_tool",
      "expected_tool": "rag_search",
      "expected_tools": ["rag_search", "web_search"],
      "difficulty": "medium | hard",
      "answer_type": "explanation",
      "topic": "主题词",
      "reason": "为什么需要两个工具，一句话"
    }}
  ]
}}

知识库主题：
{joined}
""".strip()


# GLM 调用与 JSON repair
# 调用外部模型或服务完成 llm raw，并集中处理返回结构。
def call_llm_raw(client: ZhipuAI, model: str, prompt: str, temperature: float) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()


# 完成 repair json with fast model 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def repair_json_with_fast_model(client: ZhipuAI, raw_text: str) -> Optional[Any]:
    raw_text = str(raw_text or "")[:5000]
    prompt = f"""
下面是一个模型输出，里面应该包含 Agent 评估题 JSON，但可能格式不合法。
请只修复 JSON 格式，不要新增题目，不要改写含义。
统一输出格式必须是：{{"items": [{{...}}]}}
如果无法修复，输出：{{"items": []}}

原始输出：
{raw_text}
""".strip()
    for attempt in range(1, MAX_JSON_REPAIR_RETRIES + 1):
        try:
            fixed = call_llm_raw(client, FAST_MODEL_NAME, prompt, temperature=0.05)
            return parse_json_payload(fixed)
        except Exception as exc:
            log(f"  -> JSON 修复第 {attempt} 次失败: {exc}")
            time.sleep(0.6 * attempt)
    return None


# 调用外部模型或服务完成 llm items，并集中处理返回结构。
def call_llm_items(client: ZhipuAI, prompt: str, model: str, temperature: float) -> Tuple[List[Dict[str, Any]], str, Optional[str]]:
    last_error = None
    raw_text = ""
    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            raw_text = call_llm_raw(client, model, prompt, temperature=temperature)
            payload = parse_json_payload(raw_text)
            items = payload_to_items(payload)
            if items:
                return items, model, None

            repaired = repair_json_with_fast_model(client, raw_text)
            items = payload_to_items(repaired)
            if items:
                return items, model, "json_repaired_by_fast_model"
            return [], model, "empty_or_invalid_items"
        except Exception as e:
            last_error = str(e)
            log(f"  -> {model} 第 {attempt} 次失败: {e}")
            err = str(e).lower()
            if "429" in err or "rate" in err or "timeout" in err:
                time.sleep(min(RATE_LIMIT_RETRY_SLEEP_S * attempt, 20.0) + random.uniform(0, 0.8))
            else:
                time.sleep(LLM_RETRY_SLEEP_S * attempt)
    return [], model, last_error or "unknown_error"

# 样本标准化
# 完成 expected for type 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def expected_for_type(question_type: str) -> Tuple[str, List[str]]:
    if question_type == "rag":
        return "rag_search", ["rag_search"]
    if question_type == "web":
        return "web_search", ["web_search"]
    if question_type == "paper":
        return "paper_search", ["paper_search"]
    if question_type == "direct":
        return "none", []
    if question_type == "multi_tool":
        return "rag_search", ["rag_search", "web_search"]
    return "none", []


# 标准化 expected tools，让后续检索、评估或写盘逻辑使用统一字段。
def normalize_expected_tools(value: Any, fallback: List[str]) -> List[str]:
    allowed = {"rag_search", "web_search", "paper_search", "none"}
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = [str(x).strip() for x in value]
    else:
        values = []
    out = []
    for v in values:
        if v in allowed and v != "none" and v not in out:
            out.append(v)
    return out or list(fallback)


# 生成 reference chunks，把失败、样本或结果包装成统一结构。
def make_reference_chunks(chunk: Dict[str, Any], second_chunk: Optional[Dict[str, Any]], rag_qtype: str) -> List[Dict[str, Any]]:
    refs = [{
        "chunk_id": chunk.get("chunk_id"),
        "source": chunk.get("source"),
        "reference_text_hash": chunk.get("text_hash"),
        "reference_text": chunk.get("text"),
        "metadata": chunk.get("metadata", {}),
    }]
    if second_chunk and rag_qtype == "multi_hop":
        refs.append({
            "chunk_id": second_chunk.get("chunk_id"),
            "source": second_chunk.get("source"),
            "reference_text_hash": second_chunk.get("text_hash"),
            "reference_text": second_chunk.get("text"),
            "metadata": second_chunk.get("metadata", {}),
        })
    return refs


# 把 LLM 生成的 RAG 样本标准化为统一字段，并绑定 reference chunks 供后续评估。
def normalize_rag_record(
    obj: Dict[str, Any],
    chunk: Dict[str, Any],
    second_chunk: Optional[Dict[str, Any]],
    expected_rag_qtype: str,
    generation_model: str,
) -> Optional[Dict[str, Any]]:
    if obj.get("invalid", False):
        return None
    question = normalize_space(obj.get("question", ""))
    ground_truth = normalize_space(obj.get("ground_truth", ""))
    if len(question) < 4 or len(question) > 240:
        return None
    if not ground_truth:
        return None

    rag_qtype = str(obj.get("rag_question_type") or obj.get("question_type") or expected_rag_qtype).strip()
    if rag_qtype not in RAG_QUESTION_TYPE_QUOTA:
        rag_qtype = expected_rag_qtype
    # 强制保持任务 RAG 题型，避免模型漂移。
    rag_qtype = expected_rag_qtype
    if rag_qtype == "negative" and ground_truth != "NOT_FOUND":
        ground_truth = "NOT_FOUND"

    answer_type = str(obj.get("answer_type") or RAG_TYPE_TO_ANSWER_TYPE.get(rag_qtype, "explanation")).strip()
    if answer_type not in {"short_span", "list", "explanation", "not_answerable"}:
        answer_type = RAG_TYPE_TO_ANSWER_TYPE.get(rag_qtype, "explanation")

    question_id = stable_id(f"rag|{rag_qtype}|{question}")
    return {
        "id": question_id,
        "schema_version": SCHEMA_VERSION,
        "question": question,
        "question_type": "rag",
        "rag_question_type": rag_qtype,
        "expected_tool": "rag_search",
        "expected_tools": ["rag_search"],
        "ground_truth": ground_truth,
        "answer_type": answer_type,
        "difficulty": str(obj.get("difficulty", "medium")),
        "retrieval_difficulty": str(obj.get("retrieval_difficulty", "mixed")),
        "requires_tool": True,
        "requires_context": bool(obj.get("requires_context", True)),
        "fragile": bool(obj.get("fragile", False)),
        "fragile_reason": normalize_space(obj.get("reason", "")),
        "evidence_quote": normalize_space(obj.get("evidence_quote", "")),
        "generation_model": generation_model,
        "generation_strategy": "fast_batch" if generation_model == FAST_MODEL_NAME else "strong_single",
        "source_mode": "llm_rag_from_chunk",
        "chunk_id": chunk.get("chunk_id"),
        "source": chunk.get("source"),
        "file_path": chunk.get("metadata", {}).get("file_path") or chunk.get("file_path"),
        "reference_text": chunk.get("text"),
        "reference_text_hash": chunk.get("text_hash"),
        "metadata": chunk.get("metadata", {}),
        "reference_chunks": make_reference_chunks(chunk, second_chunk, rag_qtype),
        "manual_keep": None,
        "manual_note": "",
        "created_at": now_iso(),
    }


# 把不同来源的题目包装成 AgentScore 评估所需的统一样本结构。
def make_agent_sample(
    item: Dict[str, Any],
    question_type: str,
    source_mode: str,
    generation_model: str = "seed",
    index_hint: int = 0,
) -> Optional[Dict[str, Any]]:
    question = normalize_space(item.get("question") or "")
    if len(question) < 4 or len(question) > 260 or item.get("invalid") is True:
        return None

    expected_tool, fallback_tools = expected_for_type(question_type)
    expected_tools = normalize_expected_tools(item.get("expected_tools"), fallback_tools)
    if question_type == "direct":
        expected_tool, expected_tools = "none", []
    elif question_type == "multi_tool":
        expected_tool, expected_tools = "rag_search", ["rag_search", "web_search"]

    answer_type = str(item.get("answer_type") or ("list" if question_type == "paper" else "explanation")).strip()
    if answer_type not in {"short_span", "list", "explanation", "not_answerable"}:
        answer_type = "explanation"

    return {
        "id": stable_id(f"{question_type}|{question}|{index_hint}"),
        "schema_version": SCHEMA_VERSION,
        "question": question,
        "question_type": question_type,
        "expected_tool": expected_tool,
        "expected_tools": expected_tools,
        "ground_truth": normalize_space(item.get("ground_truth") or ""),
        "answer_type": answer_type,
        "difficulty": str(item.get("difficulty") or "medium"),
        "requires_tool": question_type != "direct",
        "source_mode": source_mode,
        "topic": normalize_space(item.get("topic") or ""),
        "paper_search_query": normalize_space(item.get("paper_search_query") or ""),
        "web_search_query": normalize_space(item.get("web_search_query") or ""),
        "generation_model": generation_model,
        "generation_reason": normalize_space(item.get("reason") or ""),
        "manual_keep": None,
        "manual_note": "",
        "created_at": now_iso(),
    }


# 按问题和期望工具去重，避免评估集被重复题目拉高或拉低。
def dedupe_samples(samples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for s in samples:
        q_norm = re.sub(r"\s+", "", str(s.get("question") or "").lower())
        if not q_norm or q_norm in seen:
            continue
        seen.add(q_norm)
        out.append(s)
    return out


# 任务构造与执行
# 构造 rag generation tasks，把上游零散信息整理成后续模块需要的结构。
def build_rag_generation_tasks(
    rag_types: List[str],
    all_chunks: List[Dict[str, Any]],
    chunks_by_source: Dict[str, List[Dict[str, Any]]],
    existing_chunk_rag_pairs: set,
) -> List[Dict[str, Any]]:
    remaining_by_type = Counter(rag_types)
    tasks: List[Dict[str, Any]] = []
    chunk_cursor = 0
    task_id = 0
    max_rounds = max(len(all_chunks), 1) * 2

    for rag_qtype in list(remaining_by_type.keys()):
        needed = remaining_by_type[rag_qtype]
        while needed > 0 and chunk_cursor < max_rounds:
            chunk = all_chunks[chunk_cursor % len(all_chunks)]
            chunk_cursor += 1
            pair = (chunk.get("chunk_id"), rag_qtype)
            if pair in existing_chunk_rag_pairs and chunk_cursor < len(all_chunks):
                continue
            batch_size = min(batch_size_for_rag_type(rag_qtype), needed)
            second_chunk = find_second_chunk(chunk, chunks_by_source, all_chunks) if rag_qtype == "multi_hop" else None
            tasks.append({
                "task_id": f"rag_{task_id}",
                "task_family": "rag",
                "rag_question_type": rag_qtype,
                "batch_size": batch_size,
                "chunk": chunk,
                "second_chunk": second_chunk,
            })
            task_id += 1
            needed -= batch_size
    random.shuffle(tasks)
    return tasks


# 构造 agent generation tasks，把上游零散信息整理成后续模块需要的结构。
def build_agent_generation_tasks(question_type: str, need: int, all_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    if need <= 0:
        return tasks
    batch_size = BATCH_SIZE_BY_AGENT_TYPE.get(question_type, 2)
    cursor = 0
    task_id = 0
    while need > 0 and cursor < len(all_chunks):
        cur_batch = min(batch_size, need)
        if question_type in {"web", "multi_tool"}:
            group = all_chunks[cursor: cursor + 2]
            cursor += 2
            if not group:
                break
            prompt = build_web_prompt(group, cur_batch) if question_type == "web" else build_multi_tool_prompt(group, cur_batch)
        elif question_type == "paper":
            group = [all_chunks[cursor]]
            cursor += 1
            prompt = build_paper_prompt(group[0], cur_batch)
        else:
            break
        tasks.append({
            "task_id": f"{question_type}_{task_id}",
            "task_family": question_type,
            "question_type": question_type,
            "batch_size": cur_batch,
            "chunks": group,
            "prompt": prompt,
        })
        task_id += 1
        need -= cur_batch
    return tasks


# 执行 rag generation task 的完整流程，封装该阶段的输入、输出和异常处理。
def run_rag_generation_task(api_key: str, task: Dict[str, Any]) -> Dict[str, Any]:
    rag_qtype = task["rag_question_type"]
    chunk = task["chunk"]
    second_chunk = task.get("second_chunk")
    batch_size = int(task.get("batch_size", 1))
    model = choose_model_for_rag_type(rag_qtype)
    temperature = 0.28 if model == FAST_MODEL_NAME else 0.42
    client = ZhipuAI(api_key=api_key)
    prompt = build_rag_prompt(rag_qtype, chunk, second_chunk, batch_size=batch_size)
    t0 = time.perf_counter()
    items, used_model, error = call_llm_items(client, prompt, model=model, temperature=temperature)
    elapsed = time.perf_counter() - t0
    return {
        "task_id": task.get("task_id"),
        "task_family": "rag",
        "rag_question_type": rag_qtype,
        "chunk": chunk,
        "second_chunk": second_chunk,
        "items": items,
        "model": used_model or model,
        "error": error,
        "elapsed": elapsed,
        "prompt_chars": len(prompt),
        "batch_size": batch_size,
    }


# 执行 agent generation task 的完整流程，封装该阶段的输入、输出和异常处理。
def run_agent_generation_task(api_key: str, task: Dict[str, Any]) -> Dict[str, Any]:
    question_type = task["question_type"]
    # 其它题型不是严格 RAG 标准答案生成，统一用快模型减少成本；多工具稍复杂，用强模型。
    model = STRONG_MODEL_NAME if question_type == "multi_tool" else FAST_MODEL_NAME
    temperature = 0.35 if model == FAST_MODEL_NAME else 0.42
    client = ZhipuAI(api_key=api_key)
    prompt = task["prompt"]
    t0 = time.perf_counter()
    items, used_model, error = call_llm_items(client, prompt, model=model, temperature=temperature)
    elapsed = time.perf_counter() - t0
    return {
        "task_id": task.get("task_id"),
        "task_family": question_type,
        "question_type": question_type,
        "chunks": task.get("chunks", []),
        "items": items,
        "model": used_model or model,
        "error": error,
        "elapsed": elapsed,
        "prompt_chars": len(prompt),
        "batch_size": task.get("batch_size", 1),
    }


# 种子题
# 生成评估样本或模型答案，并记录必要的上下文、状态和错误信息。
def generate_direct_samples(limit: int) -> List[Dict[str, Any]]:
    samples = []
    for i, q in enumerate(DIRECT_QUESTIONS[:limit]):
        item = {
            "question": q,
            "ground_truth": "",
            "answer_type": "explanation",
            "difficulty": "easy",
            "reason": "高置信闲聊/系统介绍类问题，应直接回答，不调用工具。",
        }
        s = make_agent_sample(item, "direct", source_mode="seed_direct", index_hint=i)
        if s:
            samples.append(s)
    return samples


# 完成 seed web samples 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def seed_web_samples(limit: int) -> List[Dict[str, Any]]:
    samples = []
    for i, q in enumerate(WEB_SEED_QUESTIONS[:limit]):
        item = {
            "question": q,
            "ground_truth": "",
            "web_search_query": q,
            "answer_type": "explanation",
            "difficulty": "medium",
            "reason": "涉及当前版本/最新变化，需要 web_search。",
        }
        s = make_agent_sample(item, "web", source_mode="seed_web", index_hint=i)
        if s:
            samples.append(s)
    return samples


# 完成 seed paper samples 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def seed_paper_samples(limit: int) -> List[Dict[str, Any]]:
    samples = []
    for i, q in enumerate(PAPER_SEED_QUESTIONS[:limit]):
        query = re.sub(r"有哪些|代表性|重要|论文|相关|工作|方向|？|\?", " ", q).strip()
        item = {
            "question": q,
            "ground_truth": "",
            "paper_search_query": query or q,
            "answer_type": "list",
            "difficulty": "medium",
            "reason": "论文发现类问题，应优先 paper_search。",
        }
        s = make_agent_sample(item, "paper", source_mode="seed_paper", index_hint=i)
        if s:
            samples.append(s)
    return samples


# 处理 seed multi tool samples 的工具调用或工具统计信息，让 Agent trace 更容易分析。
def seed_multi_tool_samples(limit: int) -> List[Dict[str, Any]]:
    samples = []
    for i, q in enumerate(MULTI_TOOL_SEED_QUESTIONS[:limit]):
        item = {
            "question": q,
            "ground_truth": "",
            "answer_type": "explanation",
            "difficulty": "hard",
            "reason": "需要先检索本地知识库，再补充最新公开资料。",
        }
        s = make_agent_sample(item, "multi_tool", source_mode="seed_multi_tool", index_hint=i)
        if s:
            samples.append(s)
    return samples


# 汇总与保存
# 汇总批量运行结果，输出整体指标、分类型统计和失败样本概览。
def summarize(samples: Sequence[Dict[str, Any]], target_size: int, output_path: Optional[Path] = None) -> Dict[str, Any]:
    type_counts = Counter(str(s.get("question_type") or "unknown") for s in samples)
    rag_subtype_counts = Counter(str(s.get("rag_question_type") or "") for s in samples if s.get("question_type") == "rag")
    tool_counts = Counter(str(s.get("expected_tool") or "unknown") for s in samples)
    model_counts = Counter(str(s.get("generation_model") or "unknown") for s in samples)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_iso(),
        "target_size": target_size,
        "total": len(samples),
        "question_type_counts": dict(type_counts),
        "rag_question_type_counts": {k: v for k, v in rag_subtype_counts.items() if k},
        "expected_tool_counts": dict(tool_counts),
        "generation_model_counts": dict(model_counts),
        "agent_question_type_target_counts": quota_counts(target_size, AGENT_QUESTION_TYPE_RATIO),
        "rag_subtype_ratio": RAG_QUESTION_TYPE_QUOTA,
        "manual_filter_suggestion": "建议人工筛到 50-60 题：rag/web/paper 各约 1/3，另保留 5-10 道 direct，multi_tool 保留 3-5 道。",
    }
    if output_path:
        summary["dataset_cache_path"] = str(output_path)
    return summary


# 持久化 checkpoint，用于断点续跑、缓存复用或前端状态恢复。
def save_checkpoint(path: Path, phase: str, samples: Sequence[Dict[str, Any]], target_size: int, extra: Optional[Dict[str, Any]] = None) -> None:
    payload = {
        "time": now_iso(),
        "phase": phase,
        "summary": summarize(samples, target_size),
    }
    if extra:
        payload.update(extra)
    save_json_atomic(path, payload)


# 完成 reorder samples 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def reorder_samples(samples: Sequence[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in samples:
        buckets[str(s.get("question_type") or "unknown")].append(dict(s))
    for arr in buckets.values():
        rng.shuffle(arr)
    order = ["rag", "web", "paper", "direct", "multi_tool"]
    out: List[Dict[str, Any]] = []
    while any(buckets.get(k) for k in order):
        for k in order:
            if buckets.get(k):
                out.append(buckets[k].pop(0))
    return out


# 向日志或 JSONL 文件追加 failed task，避免中断后丢失已完成进度。
def append_failed_task(failed_log_path: Path, result_or_task: Dict[str, Any], reason: str, error: Optional[str] = None) -> None:
    row = {
        "time": now_iso(),
        "reason": reason,
        "task_id": result_or_task.get("task_id"),
        "task_family": result_or_task.get("task_family"),
        "question_type": result_or_task.get("question_type"),
        "rag_question_type": result_or_task.get("rag_question_type"),
        "model": result_or_task.get("model"),
        "chunk_id": (result_or_task.get("chunk") or {}).get("chunk_id") if isinstance(result_or_task.get("chunk"), dict) else None,
        "source": (result_or_task.get("chunk") or {}).get("source") if isinstance(result_or_task.get("chunk"), dict) else None,
        "error": error or result_or_task.get("error"),
        "elapsed": result_or_task.get("elapsed"),
        "prompt_chars": result_or_task.get("prompt_chars"),
    }
    append_jsonl(failed_log_path, row)


# 主流程
# 解析 args，并尽量兼容 LLM 输出中的代码块、额外文本或格式偏差。
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate candidate dataset for KAIgent Agent evaluation.")
    parser.add_argument("--target-size", type=int, default=DEFAULT_TARGET_SIZE, help="候选题总数，默认 80。")
    parser.add_argument("--api-key-path", default=DEFAULT_API_KEY_PATH, help="GLM_API.txt 路径。")
    parser.add_argument("--jsonl-data-dir", default=DEFAULT_JSONL_DATA_DIR, help="KAIStudy chunk jsonl 目录。")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="输出目录，默认 KAIgent/eval_outputs。")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--max-reference-chunks", type=int, default=160)
    parser.add_argument("--resume", action="store_true", help="读取已有候选题缓存并继续补齐。")
    parser.add_argument("--no-llm-web", action="store_true", help="web 题只用内置种子，不额外调用 LLM 生成。")
    parser.add_argument("--no-llm-paper", action="store_true", help="paper 题只用内置种子，不额外调用 LLM 生成。")
    parser.add_argument("--no-llm-multi", action="store_true", help="multi_tool 题只用内置种子，不额外调用 LLM 生成。")
    return parser.parse_args()

# 串联 generate_dataset_agent 脚本的参数读取、资源加载、批处理执行和结果写出。
def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    dataset_path = output_dir / OUTPUT_DATASET_FILENAME
    summary_path = output_dir / OUTPUT_SUMMARY_FILENAME
    failed_log_path = output_dir / FAILED_LOG_FILENAME
    checkpoint_path = output_dir / CHECKPOINT_FILENAME
    output_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 80)
    log("KAIgent Agent 评估候选题集生成")
    log(f"GLM key:       {args.api_key_path}")
    log(f"chunk dir:     {args.jsonl_data_dir}")
    log(f"output dir:    {output_dir}")
    log(f"target size:   {args.target_size}")
    log(f"RAG 模型策略:  简单题={FAST_MODEL_NAME}，复杂题={STRONG_MODEL_NAME}")
    log("=" * 80)

    api_key = load_api_key(args.api_key_path)

    samples: List[Dict[str, Any]] = []
    if args.resume and dataset_path.exists():
        loaded = load_json(dataset_path, [])
        if isinstance(loaded, list):
            samples = loaded
        log(f"检测到已有候选题：{len(samples)}，将继续补齐。")

    samples = dedupe_samples(samples)
    agent_target_counts = quota_counts(args.target_size, AGENT_QUESTION_TYPE_RATIO)
    log(f"Agent 外层目标分布: {agent_target_counts}")

    # 先补 direct 和部分种子题，保证基本覆盖。
    cur = Counter(s.get("question_type") for s in samples)
    samples.extend(generate_direct_samples(max(0, agent_target_counts.get("direct", 0) - cur.get("direct", 0))))
    samples = dedupe_samples(samples)

    cur = Counter(s.get("question_type") for s in samples)
    web_seed_need = min(len(WEB_SEED_QUESTIONS), max(0, agent_target_counts.get("web", 0) - cur.get("web", 0)), 8)
    paper_seed_need = min(len(PAPER_SEED_QUESTIONS), max(0, agent_target_counts.get("paper", 0) - cur.get("paper", 0)), 8)
    multi_seed_need = min(len(MULTI_TOOL_SEED_QUESTIONS), max(0, agent_target_counts.get("multi_tool", 0) - cur.get("multi_tool", 0)), 5)
    samples.extend(seed_web_samples(web_seed_need))
    samples.extend(seed_paper_samples(paper_seed_need))
    samples.extend(seed_multi_tool_samples(multi_seed_need))
    samples = dedupe_samples(samples)
    save_json_atomic(dataset_path, reorder_samples(samples, args.seed))
    save_checkpoint(checkpoint_path, "after_seed", samples, args.target_size)

    raw_chunks = load_chunk_corpus(args.jsonl_data_dir)
    all_chunks = [c for c in raw_chunks if is_valid_chunk(c)]
    if not all_chunks:
        raise RuntimeError("未找到适合出题的 jsonl 分块数据。")
    random.shuffle(all_chunks)
    all_chunks.sort(key=chunk_quality_score, reverse=True)
    all_chunks = all_chunks[: max(1, int(args.max_reference_chunks))]
    log(f"读取 chunks: {len(raw_chunks)}；可用于生成的高质量 chunks: {len(all_chunks)}")

    chunks_by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for chunk in all_chunks:
        chunks_by_source[chunk.get("source")].append(chunk)

    existing_questions = {normalize_space(s.get("question", "")) for s in samples if s.get("question")}
    existing_chunk_rag_pairs = {
        (item.get("chunk_id"), item.get("rag_question_type"))
        for item in samples
        if item.get("question_type") == "rag" and item.get("chunk_id") and item.get("rag_question_type")
    }

    # RAG 题：严格按原 RAG 细分题型生成，再映射成 Agent 格式。
    cur = Counter(s.get("question_type") for s in samples)
    rag_target = agent_target_counts.get("rag", 0)
    rag_types = choose_remaining_rag_types(samples, rag_target)
    rag_tasks = build_rag_generation_tasks(rag_types, all_chunks, chunks_by_source, existing_chunk_rag_pairs)

    # 其它 Agent 题型：种子题不足时再 LLM 生成。
    other_tasks: List[Dict[str, Any]] = []
    cur = Counter(s.get("question_type") for s in samples)
    for qtype in ["paper", "web", "multi_tool"]:
        need = max(0, agent_target_counts.get(qtype, 0) - cur.get(qtype, 0))
        if need <= 0:
            continue
        if qtype == "web" and args.no_llm_web:
            continue
        if qtype == "paper" and args.no_llm_paper:
            continue
        if qtype == "multi_tool" and args.no_llm_multi:
            continue
        other_tasks.extend(build_agent_generation_tasks(qtype, need, all_chunks))

    all_tasks = rag_tasks + other_tasks
    random.shuffle(all_tasks)
    log(f"待生成任务数: {len(all_tasks)}；并发: {CONCURRENT_WORKERS if ENABLE_CONCURRENCY else 1}")
    log(f"RAG 待补题型分布: {dict(Counter(t.get('rag_question_type') for t in rag_tasks))}")

    dataset_lock = Lock()
    new_count = 0
    failed_task_count = 0
    type_counter = Counter(item.get("question_type", "unknown") for item in samples)
    rag_type_counter = Counter(item.get("rag_question_type", "unknown") for item in samples if item.get("question_type") == "rag")
    model_counter = Counter(item.get("generation_model", "unknown") for item in samples)

    # 完成 handle result 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
    def handle_result(result: Dict[str, Any]) -> None:
        nonlocal new_count, failed_task_count, samples
        items = result.get("items") or []
        task_family = result.get("task_family")
        elapsed = float(result.get("elapsed", 0.0) or 0.0)
        model = result.get("model")
        log(
            f"\n[任务 {result.get('task_id')}] family={task_family} "
            f"rag_type={result.get('rag_question_type')} 模型={model} "
            f"batch={result.get('batch_size')} 耗时={elapsed:.2f}s 返回={len(items)}"
        )

        if not items:
            failed_task_count += 1
            append_failed_task(failed_log_path, result, reason="no_items")
            log(f"  -> 未生成有效 items，错误={result.get('error')}")
            return

        local_added = 0
        for obj in items:
            if task_family == "rag":
                record = normalize_rag_record(
                    obj,
                    result["chunk"],
                    result.get("second_chunk"),
                    expected_rag_qtype=str(result.get("rag_question_type")),
                    generation_model=str(model),
                )
            else:
                record = make_agent_sample(
                    obj,
                    question_type=str(task_family),
                    source_mode=f"llm_{task_family}",
                    generation_model=str(model),
                    index_hint=random.randint(0, 10**9),
                )
            if record is None:
                continue

            with dataset_lock:
                if len(samples) >= args.target_size:
                    return
                question = normalize_space(record.get("question", ""))
                if not question or question in existing_questions:
                    continue
                samples.append(record)
                existing_questions.add(question)
                if record.get("question_type") == "rag":
                    existing_chunk_rag_pairs.add((record.get("chunk_id"), record.get("rag_question_type")))
                    rag_type_counter[record.get("rag_question_type", "unknown")] += 1
                type_counter[record.get("question_type", "unknown")] += 1
                model_counter[str(model)] += 1
                new_count += 1
                local_added += 1

                ordered = reorder_samples(dedupe_samples(samples), args.seed)
                save_json_atomic(dataset_path, ordered)
                save_checkpoint(
                    checkpoint_path,
                    phase="running",
                    samples=ordered,
                    target_size=args.target_size,
                    extra={
                        "new_count_this_run": new_count,
                        "failed_task_count": failed_task_count,
                        "model_counter": dict(model_counter),
                    },
                )

        if local_added:
            log(f"  -> ✅ 接受 {local_added} 道题；当前总数={len(samples)}/{args.target_size}")
        else:
            log("  -> 返回内容未通过校验或重复，未接受。")

    # 完成 submit task 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
    def submit_task(executor: ThreadPoolExecutor, task: Dict[str, Any]):
        if task.get("task_family") == "rag":
            return executor.submit(run_rag_generation_task, api_key, task)
        return executor.submit(run_agent_generation_task, api_key, task)

    if ENABLE_CONCURRENCY and CONCURRENT_WORKERS > 1:
        task_iter = iter(all_tasks)
        pending: Dict[Any, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            for _ in range(CONCURRENT_WORKERS):
                try:
                    task = next(task_iter)
                except StopIteration:
                    break
                pending[submit_task(executor, task)] = task

            while pending and len(samples) < args.target_size:
                for future in as_completed(list(pending.keys()), timeout=None):
                    task = pending.pop(future)
                    try:
                        handle_result(future.result())
                    except Exception as exc:
                        failed_task_count += 1
                        append_failed_task(failed_log_path, task, reason="task_exception", error=f"{type(exc).__name__}: {exc}")
                        log(f"\n[任务 {task.get('task_id')}] 执行异常: {exc}")
                    if len(samples) >= args.target_size:
                        break
                    try:
                        next_task = next(task_iter)
                        pending[submit_task(executor, next_task)] = next_task
                    except StopIteration:
                        pass
                    break
            for future in pending:
                future.cancel()
    else:
        for task in all_tasks:
            if len(samples) >= args.target_size:
                break
            try:
                if task.get("task_family") == "rag":
                    result = run_rag_generation_task(api_key, task)
                else:
                    result = run_agent_generation_task(api_key, task)
                handle_result(result)
            except Exception as exc:
                failed_task_count += 1
                append_failed_task(failed_log_path, task, reason="task_exception", error=f"{type(exc).__name__}: {exc}")

    samples = reorder_samples(dedupe_samples(samples), args.seed)
    summary = summarize(samples, args.target_size, output_path=dataset_path)
    summary.update({
        "failed_task_count_this_run": failed_task_count,
        "new_count_this_run": new_count,
        "failed_log_path": str(failed_log_path),
        "checkpoint_path": str(checkpoint_path),
    })
    save_json_atomic(dataset_path, samples)
    save_json_atomic(summary_path, summary)
    save_checkpoint(checkpoint_path, "done", samples, args.target_size, extra={"summary_path": str(summary_path), "failed_log_path": str(failed_log_path)})

    log("\n" + "=" * 80)
    log("生成完成")
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    log(f"题集缓存: {dataset_path}")
    log(f"题集 summary: {summary_path}")
    log(f"续跑记录: {checkpoint_path}")
    log(f"失败日志: {failed_log_path}")
    log("=" * 80)


if __name__ == "__main__":
    main()
