"""KAIgent 核心"""
from __future__ import annotations

import ast
import asyncio
import atexit
import datetime
from contextlib import nullcontext
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import pickle
import random
import re
import sys
import threading
import traceback
import time
from dataclasses import dataclass
from functools import wraps
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse


# 项目根目录与包导入配置
AGENT_CODE_DIR = Path(__file__).resolve().parent
KAIGENT_ROOT = AGENT_CODE_DIR.parent if AGENT_CODE_DIR.name.lower() in {"code", "agent"} else AGENT_CODE_DIR
WORKSPACE_ROOT = KAIGENT_ROOT.parent
KAISTUDY_ROOT = Path(os.getenv("KAISTUDY_ROOT", str(WORKSPACE_ROOT / "KAIStudy")))
if str(KAIGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(KAIGENT_ROOT))
try:
    from agent.memory import format_memory_for_prompt, load_memory, update_memory_from_session_async
except Exception:  # Memory 工具缺失时不影响核心 Agent 运行
    format_memory_for_prompt = None
    load_memory = None
    update_memory_from_session_async = None

# 配置区
def _runtime_key_file_from_env(env_name: str, fallback_path: str) -> str:
    """Docker/部署模式下支持通过环境变量传入 API key；未设置时保持原 txt 路径逻辑。"""
    key_value = os.getenv(env_name, "").strip()
    if not key_value:
        return str(fallback_path)

    secret_dir = Path(os.getenv("KAIGENT_RUNTIME_SECRET_DIR", str(KAIGENT_ROOT / ".runtime_secrets")))
    secret_dir.mkdir(parents=True, exist_ok=True)
    secret_path = secret_dir / f"{env_name}.txt"
    secret_path.write_text(key_value, encoding="utf-8")
    try:
        secret_path.chmod(0o600)
    except Exception:
        pass
    return str(secret_path)

#  Phoenix Trace 配置
# 默认关闭；只有 TRACE_ENABLED=true 时才初始化并上报 Trace。
TRACE_ENABLED = os.getenv("TRACE_ENABLED", "false").lower() == "true"
PHOENIX_ENDPOINT = os.getenv("PHOENIX_ENDPOINT", "http://localhost:6006/v1/traces")

tracer = None
if TRACE_ENABLED:
    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        _provider = TracerProvider()
        _exporter = OTLPSpanExporter(endpoint=PHOENIX_ENDPOINT)
        _provider.add_span_processor(BatchSpanProcessor(_exporter))
        otel_trace.set_tracer_provider(_provider)
        tracer = otel_trace.get_tracer("kaigent")
        print(f"[Trace] Phoenix Trace 已启用，endpoint: {PHOENIX_ENDPOINT}")
    except Exception as exc:
        print(f"[Trace] 初始化失败，Trace 已禁用：{type(exc).__name__}: {exc}")
        tracer = None


def _trace_preview(value: Any, max_chars: int = 500) -> str:
    """将 Trace 属性压缩成安全短文本，避免上报超长输入/输出。"""
    try:
        if isinstance(value, str):
            text = value
        else:
            text = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        text = str(value)
    text = text.replace("\r", " ").replace("\n", " ")
    return text[:max_chars]


def _trace_set_attribute(span: Any, key: str, value: Any) -> None:
    if not span:
        return
    try:
        span.set_attribute(key, value)
    except Exception:
        pass


def _trace_function(span_name: str, kind: str):
    """用装饰器给关键同步函数加 Trace span，尽量不打散原函数主体。"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not tracer:
                return func(*args, **kwargs)

            span_ctx = tracer.start_as_current_span(span_name) if tracer else nullcontext()
            result = None
            t0 = time.perf_counter()
            with span_ctx as span:
                if kind == "agent_run":
                    question = args[0] if args else kwargs.get("user_question", "")
                    _trace_set_attribute(span, "input.question", _trace_preview(question, 200))
                elif kind == "planner":
                    question = args[0] if args else kwargs.get("user_question", "")
                    _trace_set_attribute(span, "input.question", _trace_preview(question, 200))
                elif kind == "tool_call":
                    tool_name = args[0] if args else kwargs.get("tool_name", "")
                    tool_args = args[1] if len(args) > 1 else kwargs.get("tool_args", {})
                    _trace_set_attribute(span, "tool.name", str(tool_name))
                    _trace_set_attribute(span, "tool.input", _trace_preview(tool_args, 500))
                elif kind == "synthesizer":
                    task_results = args[2] if len(args) > 2 else kwargs.get("task_results", [])
                    _trace_set_attribute(span, "input.task_count", len(task_results or []))

                try:
                    result = func(*args, **kwargs)
                    return result
                except Exception as exc:
                    _trace_set_attribute(span, "error.type", type(exc).__name__)
                    _trace_set_attribute(span, "error.message", _trace_preview(str(exc), 500))
                    raise
                finally:
                    elapsed_s = round(time.perf_counter() - t0, 4)
                    _trace_set_attribute(span, "elapsed_s", elapsed_s)
                    if result is not None:
                        if kind == "agent_run":
                            answer = result[0] if isinstance(result, tuple) and result else ""
                            _trace_set_attribute(span, "output.answer_length", len(str(answer or "")))
                        elif kind == "planner":
                            plan = result[0] if isinstance(result, tuple) and result else []
                            trace_info = result[1] if isinstance(result, tuple) and len(result) > 1 and isinstance(result[1], dict) else {}
                            _trace_set_attribute(span, "output.task_count", len(plan or []))
                            _trace_set_attribute(span, "planner.elapsed_s", float(trace_info.get("elapsed_s", elapsed_s) or elapsed_s))
                        elif kind == "tool_call":
                            _trace_set_attribute(span, "tool.output", _trace_preview(result, 500))
                            _trace_set_attribute(span, "tool.elapsed_s", elapsed_s)
                        elif kind == "synthesizer":
                            answer = result[0] if isinstance(result, tuple) and result else ""
                            trace_info = result[1] if isinstance(result, tuple) and len(result) > 1 and isinstance(result[1], dict) else {}
                            _trace_set_attribute(span, "output.answer_length", len(str(answer or "")))
                            _trace_set_attribute(span, "synthesizer.elapsed_s", float(trace_info.get("elapsed_s", elapsed_s) or elapsed_s))
        return wrapper
    return decorator


#  MCP Client 配置
# True：Agent 通过 MCP stdio 子进程调用工具
# False：回退到原来的直接函数调用，便于调试对比。
MCP_ENABLED = True
MCP_SERVER_SCRIPT = str(AGENT_CODE_DIR / "mcp_servers.py")
# RAG 首次调用可能需要懒加载 Qdrant / corpus / BM25 / query rewrite。
MCP_DEFAULT_TOOL_CALL_TIMEOUT_S = 600
MCP_RAG_TOOL_CALL_TIMEOUT_S = 600
MCP_WEB_TOOL_CALL_TIMEOUT_S = 120
MCP_PAPER_TOOL_CALL_TIMEOUT_S = 180
MCP_CLIENT_FUTURE_GRACE_S = 30
MCP_SHUTDOWN_TIMEOUT_S = 5
# 工具名 -> mcp_servers.py 命令行 server 名称。
MCP_TOOL_SERVER_MAP = {
    "rag_search": "rag",
    "web_search": "web",
    "paper_search": "paper",
}
# MCP Client 运行日志：只保留连接启动、工具调用、失败回退和清理等关键事件。
MCP_CLIENT_LOG_ENABLED = True
MCP_CLIENT_LOG_PATH = str(KAIGENT_ROOT / "logs" / "mcp_client.log")
MCP_CLIENT_LOG_MAX_BYTES = 10 * 1024 * 1024
MCP_CLIENT_LOG_BACKUP_COUNT = 3

#  Agent LLM 配置：单 Agent 使用 DeepSeek
AGENT_LLM_MODEL = "deepseek-v4-pro"
AGENT_LLM_BASE_URL = "https://api.deepseek.com"
AGENT_TEMPERATURE = 0.3
# 控制 ReAct 最大轮数，避免网络搜索问题长时间卡住。
AGENT_MAX_ITERATIONS = 5
AGENT_MAX_HISTORY_TURNS = 6
# 单次 DeepSeek 调用超时
AGENT_TIMEOUT_S = 60
AGENT_MAX_RETRIES = 0
# 单轮问题全局预算，超过后停止继续工具/思考，基于已有 Observation 输出答案。
AGENT_TOTAL_TIMEOUT_S = 150
# 进入最终回答/后续思考时压缩 scratchpad，避免把多轮完整 Observation 全量塞回 DeepSeek 导致 100s+ 延迟。
AGENT_COMPRESS_SCRATCHPAD_AFTER_TOOL_CALLS = 1
AGENT_FINAL_OBS_MAX_CHARS = 1800
AGENT_FINAL_PAPER_OBS_MAX_CHARS = 3600
# 先执行 tool_decision 给出的首选工具，减少一次额外 ReAct LLM 调用。
AGENT_EXECUTE_DECISION_FIRST = True
# 防止 Agent 在同一问题里反复联网/论文检索。
AGENT_MAX_WEB_SEARCH_CALLS = 3
AGENT_MAX_PAPER_SEARCH_CALLS = 2
AGENT_MAX_TOTAL_TOOL_CALLS = 5

# 分层 Agent 配置
PLANNER_MAX_TASKS = 4
PLANNER_MIN_TASKS = 1
RESEARCHER_MAX_ITERATIONS = 2
RESEARCHER_MAX_TOOL_CALLS_PER_TASK = 2
RESEARCHER_MAX_SCRATCHPAD_CHARS = 9000
# 延迟优化：Researcher/Synthesizer 之间只传任务证据摘要，不传完整 Observation。
RESEARCHER_RESULT_MAX_CHARS = 2600
SYNTHESIZER_TASK_RESULT_MAX_CHARS = 2600
SYNTHESIZER_TOTAL_CONTEXT_CHARS = 7000

# RAG / GLM 配置
RAG_API_KEY_PATH = _runtime_key_file_from_env("GLM_API_KEY", os.getenv("RAG_API_KEY_PATH", str(KAISTUDY_ROOT / "GLM_API.txt")))
RAG_LLM_MODEL = "glm-4.7"
RAG_EMBEDDING_MODEL = "embedding-3"
RAG_PERSIST_DIRECTORY = os.getenv("RAG_PERSIST_DIRECTORY", str(KAISTUDY_ROOT / "storage2" / "vector_index2"))
RAG_JSONL_DATA_DIR = os.getenv("RAG_JSONL_DATA_DIR", str(KAISTUDY_ROOT / "Data2" / "chunk2"))
RAG_APP_CACHE_DIR = os.getenv("RAG_APP_CACHE_DIR", str(KAISTUDY_ROOT / "app_cache"))
RAG_USE_RETRIEVAL_DISK_CACHE = True

# 检索参数
RAG_DENSE_TOP_K = 8
RAG_BM25_TOP_K = 16
RAG_FUSION_TOP_K = 8
RAG_TOP_K = 4
RAG_ENABLE_RERANK = True
RAG_ENABLE_LLM_REWRITE = True  # 让 RAG 侧继续使用 glm-4.7 做检索 query rewrite。
RAG_MAX_CONTEXT_CHARS_PER_CHUNK = 1600
RAG_TOTAL_CONTEXT_CHARS = 8000

#  Web Search 配置
# 使用博查 Bocha Web Search API
BOCHA_API_KEY = os.getenv("BOCHA_API_KEY", "")
BOCHA_API_KEY_PATH = os.getenv("BOCHA_API_KEY_PATH", str(KAIGENT_ROOT / "Bocha_API.txt"))
BOCHA_WEB_SEARCH_ENDPOINT = "https://api.bochaai.com/v1/web-search"
BOCHA_SEARCH_MAX_RESULTS = 5
BOCHA_SEARCH_TIMEOUT_S = 12
BOCHA_SEARCH_FRESHNESS = "noLimit"
BOCHA_SEARCH_SUMMARY = True
BOCHA_ENABLE_RESULT_RERANK = True
# 以下开关保留为 False：避免工具内部隐式触发多轮级联搜索，防止卡死。
BOCHA_ENABLE_QUERY_EXPANSION = False
BOCHA_ENABLE_CROSS_CHECK = False
BOCHA_ENABLE_OFFICIAL_RECALL = False
BOCHA_ENABLE_RECENCY_SWEEP = False
BOCHA_ENABLE_VERSION_PROBE = False
BOCHA_ENABLE_BILINGUAL_RECALL = False
BOCHA_SEARCH_HIGH_RECALL_RESULTS = BOCHA_SEARCH_MAX_RESULTS
BOCHA_MAX_SEARCH_QUERIES = 1
BOCHA_OFFICIAL_RECALL_MAX_QUERIES = 0
BOCHA_RECENCY_SWEEP_MAX_QUERIES = 0
BOCHA_VERSION_PROBE_MAX_QUERIES = 0
BOCHA_MIN_CREDIBLE_RESULTS_FOR_FACT = 2
BOCHA_MIN_OFFICIAL_RESULTS_FOR_FACT = 1
# 工具层仍保留来源评分、日期刺眼标签和版本共识分析，这些不会额外发请求。
BOCHA_ENABLE_VERSION_CONSENSUS = True
BOCHA_CONSENSUS_RECENT_DAYS = 45
BOCHA_CONSENSUS_MIN_DOMAINS = 2
BOCHA_STRONG_CONSENSUS_MIN_DOMAINS = 3
# 时效问题中，超过这个天数且非官方/权威来源的结果会被强烈标记为过期。
BOCHA_STALE_WARNING_DAYS = 90
BOCHA_EXTREME_STALE_WARNING_DAYS = 300

# Paper Search 配置
# 当前使用 Semantic Scholar API
S2_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", os.getenv("S2_API_KEY", ""))
S2_API_KEY_PATH = os.getenv("S2_API_KEY_PATH", str(KAIGENT_ROOT / "SemanticScholar_API.txt"))
S2_MAX_PAPERS = 5
S2_FIELDS = "title,abstract,year,citationCount,authors,venue,url,externalIds,publicationDate"
S2_TIMEOUT_S = 10

RAG_CODE_DIR = os.getenv("RAG_CODE_DIR", str(KAISTUDY_ROOT))

def sibling_file_path(path: str, filename: str) -> str:
    if "\\" in path or ":" in path:
        return str(PureWindowsPath(path).with_name(filename))
    return str(Path(path).with_name(filename))

AGENT_LLM_API_KEY_PATH = _runtime_key_file_from_env("DEEPSEEK_API_KEY", os.getenv("AGENT_LLM_API_KEY_PATH", str(KAIGENT_ROOT / "DeepSeek_API.txt")))

# 通用工具函数

def _is_windows_style_path(path: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:\\", str(path))) or "\\" in str(path)


def resolve_existing_path(path_value: str, fallback_names: Optional[List[str]] = None, must_exist: bool = False) -> str:
    """保留原路径配置，同时兼容把 API 文件放到当前项目根目录的情况。"""
    raw = str(path_value or "").strip()
    candidates: List[Path] = []

    if raw and not _is_windows_style_path(raw):
        candidates.append(Path(raw))

    if raw:
        # Windows 绝对路径在 Linux/macOS 下无法直接 Path.exists；只作为最终返回值保留。
        try:
            p = Path(raw)
            candidates.append(p)
        except Exception:
            pass

    names = list(fallback_names or [])
    if raw:
        if _is_windows_style_path(raw):
            names.append(PureWindowsPath(raw).name)
        else:
            names.append(Path(raw).name)

    for name in names:
        if not name:
            continue
        candidates.extend([
            KAISTUDY_ROOT / name,
            KAIGENT_ROOT / name,
            AGENT_CODE_DIR / name,
            Path.cwd() / name,
        ])

    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        try:
            if candidate.exists():
                return str(candidate)
        except OSError:
            continue

    if must_exist:
        raise FileNotFoundError(
            f"找不到路径：{path_value}；也没有在项目根目录找到备选文件/目录：{fallback_names or []}"
        )
    return raw


def load_api_key(path: str) -> str:
    resolved = resolve_existing_path(path, must_exist=True)
    with open(resolved, "r", encoding="utf-8") as f:
        key = f.read().strip()
    if not key:
        raise ValueError(f"API key 文件为空：{resolved}")
    return key


def load_optional_api_key(value: str, path: str, fallback_names: Optional[List[str]] = None) -> str:
    """优先使用代码顶部直接填写的 key；否则尝试从文件读取；均不存在则返回空字符串。"""
    direct = str(value or "").strip()
    if direct:
        return direct
    try:
        resolved = resolve_existing_path(path, fallback_names or [], must_exist=False)
        if resolved and Path(resolved).exists():
            return Path(resolved).read_text(encoding="utf-8").strip()
    except Exception:
        pass
    return ""


def compact_text(text: Any, max_chars: int = 12000) -> str:
    text = str(text or "")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text if len(text) <= max_chars else text[:max_chars] + "\n...（内容过长，已截断）"


def _jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(x) for x in obj]
    return str(obj)


def stable_json_hash(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def build_directory_snapshot(base_dir: str, suffixes: Optional[set] = None) -> List[Dict[str, Any]]:
    """与 KAIStudy_app.py 的缓存快照逻辑保持一致：记录相对路径、大小、mtime。"""
    base = Path(base_dir)
    snapshot: List[Dict[str, Any]] = []
    if not base.exists():
        return snapshot
    for file_path in sorted(x for x in base.glob("**/*") if x.is_file()):
        if suffixes and file_path.suffix.lower() not in suffixes:
            continue
        try:
            stat = file_path.stat()
            snapshot.append({
                "rel_path": str(file_path.relative_to(base)).replace("\\", "/"),
                "size": stat.st_size,
                "mtime_ns": getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000)),
            })
        except Exception:
            continue
    return snapshot


def build_jsonl_snapshot(jsonl_dir: str) -> List[Dict[str, Any]]:
    return build_directory_snapshot(jsonl_dir, suffixes={".jsonl"})


def get_cache_paths(app_cache_dir: str, prefix: str, source_dir: str) -> Tuple[Path, Path]:
    Path(app_cache_dir).mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(str(Path(source_dir).resolve()).encode("utf-8")).hexdigest()[:16]
    cache_path = Path(app_cache_dir) / f"{prefix}_{key}.pkl"
    meta_path = Path(app_cache_dir) / f"{prefix}_{key}.meta.json"
    return cache_path, meta_path


def get_retrieval_cache_paths(jsonl_dir: str, app_cache_dir: str) -> Tuple[Path, Path]:
    return get_cache_paths(app_cache_dir, "retrieval_cache", jsonl_dir)


def corpus_cache_exists(jsonl_dir: str, app_cache_dir: str) -> bool:
    cache_path, meta_path = get_retrieval_cache_paths(jsonl_dir, app_cache_dir)
    return cache_path.exists() and meta_path.exists()


def load_corpus_and_bm25_cached(core: Any, jsonl_dir: str, app_cache_dir: str) -> Tuple[List[Dict[str, Any]], Any, str, Dict[str, Any]]:
    """ corpus + BM25 磁盘缓存"""
    cache_meta: Dict[str, Any] = {
        "enabled": bool(RAG_USE_RETRIEVAL_DISK_CACHE),
        "app_cache_dir": str(Path(app_cache_dir).resolve()),
    }
    if not RAG_USE_RETRIEVAL_DISK_CACHE:
        corpus = core.load_chunk_corpus(jsonl_dir)
        for item in corpus:
            item["search_text"] = f"{item.get('text', '')}\n{core.metadata_blob(item)}".strip()
        bm25_index = core.build_bm25_index(corpus)
        return corpus, bm25_index, "retrieval_cache_disabled_rebuilt", cache_meta

    cache_path, meta_path = get_retrieval_cache_paths(jsonl_dir, app_cache_dir)
    current_snapshot = build_jsonl_snapshot(jsonl_dir)
    cache_meta.update({
        "cache_path": str(cache_path),
        "meta_path": str(meta_path),
        "cache_exists": cache_path.exists(),
        "meta_exists": meta_path.exists(),
        "snapshot_file_count": len(current_snapshot),
    })

    if cache_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("snapshot") == current_snapshot and meta.get("cache_version") == "retrieval_cache_v2":
                with open(cache_path, "rb") as f:
                    payload = pickle.load(f)
                corpus = payload["corpus"]
                bm25_index = payload["bm25_index"]
                return corpus, bm25_index, "retrieval_disk_cache_hit", cache_meta
            cache_meta["miss_reason"] = "meta_snapshot_or_version_mismatch"
        except Exception as exc:
            cache_meta["miss_reason"] = f"cache_read_failed: {type(exc).__name__}: {exc}"

    corpus = core.load_chunk_corpus(jsonl_dir)
    for item in corpus:
        item["search_text"] = f"{item.get('text', '')}\n{core.metadata_blob(item)}".strip()
    bm25_index = core.build_bm25_index(corpus)

    try:
        with open(cache_path, "wb") as f:
            pickle.dump({"corpus": corpus, "bm25_index": bm25_index}, f, protocol=pickle.HIGHEST_PROTOCOL)
        meta_path.write_text(
            json.dumps({"snapshot": current_snapshot, "cache_version": "retrieval_cache_v2"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        cache_meta["cache_write"] = "success"
    except Exception as exc:
        cache_meta["cache_write"] = f"failed: {type(exc).__name__}: {exc}"

    return corpus, bm25_index, "retrieval_cache_rebuilt", cache_meta


# DeepSeek Agent LLM 调用
def call_agent_llm(messages: List[Dict[str, str]], temperature: float = AGENT_TEMPERATURE, max_tokens: Optional[int] = None) -> str:
    """调用 DeepSeek OpenAI-compatible Chat Completions API。"""
    try:
        from openai import OpenAI
    except Exception as exc:
        raise ImportError("缺少 openai 依赖。请先执行：pip install -U openai") from exc

    api_key = load_api_key(AGENT_LLM_API_KEY_PATH)
    client = OpenAI(api_key=api_key, base_url=AGENT_LLM_BASE_URL, timeout=AGENT_TIMEOUT_S)

    last_error: Optional[BaseException] = None
    for attempt in range(1, AGENT_MAX_RETRIES + 2):
        try:
            kwargs = {
                "model": AGENT_LLM_MODEL,
                "messages": messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            resp = client.chat.completions.create(**kwargs)
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            last_error = exc
            err = str(exc).lower()
            if attempt <= AGENT_MAX_RETRIES and any(x in err for x in ["429", "rate", "timeout", "temporarily"]):
                time.sleep(min(2 ** attempt, 10) + random.uniform(0, 0.5))
                continue
            raise
    raise RuntimeError(f"Agent LLM 调用失败：{last_error}")

# RAG 工具区：MCP-style 封装 + 简单 dict 工具注册
def _ensure_rag_import_path() -> None:
    candidates: List[Path] = []
    if RAG_CODE_DIR:
        candidates.append(Path(RAG_CODE_DIR))
    candidates.extend([
        KAISTUDY_ROOT,
        KAISTUDY_ROOT / "RAG_code",
        KAISTUDY_ROOT / "Code",
        KAISTUDY_ROOT / "Code" / "build_RAG",
        AGENT_CODE_DIR,
        Path.cwd(),
    ])
    for p in candidates:
        try:
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))
        except Exception:
            continue


def _import_rag_modules() -> Tuple[Any, Any, Any]:
    _ensure_rag_import_path()
    try:
        from zhipuai import ZhipuAI as NativeZhipuAI
    except Exception as exc:
        raise ImportError("缺少 zhipuai 依赖。请先执行：pip install -U zhipuai") from exc

    try:
        from rag import core
        from rag import vector_store as qdrant_backend
        return core, qdrant_backend, NativeZhipuAI
    except Exception as new_exc:
        try:
            import rag_core as core
            import qdrant_backend
            return core, qdrant_backend, NativeZhipuAI
        except Exception as legacy_exc:
            raise ImportError(
                "无法导入 KAIStudy RAG 模块。请确认 KAISTUDY_ROOT/RAG_CODE_DIR 指向 KAIStudy 项目根目录，"
                "或指向包含 rag_core.py 与 qdrant_backend.py 的旧版目录。"
            ) from legacy_exc



def _path_debug_info(path_value: Any) -> Dict[str, Any]:
    """记录路径的可读调试信息；不抛异常，避免日志本身影响主流程。"""
    raw = str(path_value or "")
    info: Dict[str, Any] = {"path": raw}
    try:
        p = Path(raw)
        info["exists"] = p.exists()
        info["is_dir"] = p.is_dir() if p.exists() else False
        info["is_file"] = p.is_file() if p.exists() else False
    except Exception as exc:
        info["path_check_error"] = f"{type(exc).__name__}: {exc}"
    return info


class RagRuntime:
    """懒加载 RAG"""
    def __init__(self) -> None:
        self.loaded = False
        self.core = None
        self.qdrant_backend = None
        self.NativeZhipuAI = None
        self.client = None
        self.dense_retriever = None
        self.qdrant_client = None
        self.corpus: List[Dict[str, Any]] = []
        self.bm25_index = None
        self.status: Dict[str, Any] = {"loaded": False, "load_state": "not_loaded"}

    def _mark_load_stage(self, stage: str, load_t0: float, stage_t0: Optional[float] = None, **extra: Any) -> float:
        """更新 RAG runtime 加载阶段状态。返回本阶段开始时间。"""
        now = time.perf_counter()
        if stage_t0 is None:
            stage_t0 = now
        payload = {
            "loaded": self.loaded,
            "load_state": "loading",
            "load_stage": stage,
            "load_elapsed_s": round(now - load_t0, 4),
            "stage_elapsed_s": round(now - stage_t0, 4),
        }
        payload.update(extra)
        self.status.update(payload)
        return now

    def load(self) -> None:
        if self.loaded:
            return

        load_t0 = time.perf_counter()
        self.status = {
            "loaded": False,
            "load_state": "loading",
            "load_stage": "start",
            "load_started_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        try:
            stage_t0 = self._mark_load_stage("import_rag_modules_start", load_t0)
            core, qdrant_backend, NativeZhipuAI = _import_rag_modules()
            self.core = core
            self.qdrant_backend = qdrant_backend
            self.NativeZhipuAI = NativeZhipuAI
            stage_t0 = self._mark_load_stage(
                "import_rag_modules_done",
                load_t0,
                stage_t0,
                rag_core_file=getattr(core, "__file__", "-"),
                qdrant_backend_file=getattr(qdrant_backend, "__file__", "-"),
            )

            stage_t0 = self._mark_load_stage("resolve_paths_start", load_t0)
            api_key_path = resolve_existing_path(RAG_API_KEY_PATH, ["GLM_API.txt"], must_exist=True)
            jsonl_data_dir = resolve_existing_path(RAG_JSONL_DATA_DIR, ["Data2/chunk2", "chunk2"], must_exist=True)
            persist_directory = resolve_existing_path(
                RAG_PERSIST_DIRECTORY,
                ["storage2/vector_index2", "vector_index2"],
                must_exist=False,
            )
            app_cache_dir = resolve_existing_path(RAG_APP_CACHE_DIR, ["app_cache"], must_exist=False)
            jsonl_count = len(list(Path(jsonl_data_dir).glob("**/*.jsonl"))) if Path(jsonl_data_dir).exists() else 0
            stage_t0 = self._mark_load_stage(
                "resolve_paths_done",
                load_t0,
                stage_t0,
                api_key_path=api_key_path,
                jsonl_data_dir=jsonl_data_dir,
                persist_directory=persist_directory,
                app_cache_dir=app_cache_dir,
                api_key_path_info=_path_debug_info(api_key_path),
                jsonl_dir_info=_path_debug_info(jsonl_data_dir),
                persist_dir_info=_path_debug_info(persist_directory),
                app_cache_dir_info=_path_debug_info(app_cache_dir),
                jsonl_count=jsonl_count,
            )

            stage_t0 = self._mark_load_stage("load_api_key_start", load_t0)
            api_key = load_api_key(api_key_path)
            stage_t0 = self._mark_load_stage("load_api_key_done", load_t0, stage_t0, api_key_path=api_key_path, api_key_chars=len(api_key or ""))

            stage_t0 = self._mark_load_stage("init_zhipu_client_start", load_t0)
            self.client = NativeZhipuAI(api_key=api_key)
            stage_t0 = self._mark_load_stage("init_zhipu_client_done", load_t0, stage_t0)

            stage_t0 = self._mark_load_stage("load_corpus_bm25_start", load_t0, jsonl_data_dir=jsonl_data_dir, app_cache_dir=app_cache_dir)
            corpus_t0 = time.perf_counter()
            self.corpus, self.bm25_index, retrieval_cache_status, retrieval_cache_meta = load_corpus_and_bm25_cached(
                core=core,
                jsonl_dir=jsonl_data_dir,
                app_cache_dir=app_cache_dir,
            )
            corpus_load_elapsed_s = time.perf_counter() - corpus_t0
            stage_t0 = self._mark_load_stage(
                "load_corpus_bm25_done",
                load_t0,
                stage_t0,
                corpus_size=len(self.corpus),
                retrieval_cache_status=retrieval_cache_status,
                retrieval_cache_meta=retrieval_cache_meta,
                corpus_bm25_load_elapsed_s=round(corpus_load_elapsed_s, 4),
            )

            # 打开本地 Qdrant 向量索引。
            stage_t0 = self._mark_load_stage(
                "open_dense_retriever_start",
                load_t0,
                persist_directory=persist_directory,
                embedding_model=RAG_EMBEDDING_MODEL,
                persist_dir_info=_path_debug_info(persist_directory),
            )
            qdrant_t0 = time.perf_counter()
            _, qclient, dense_retriever, status = qdrant_backend.open_dense_retriever(
                api_key_path=api_key_path,
                persist_directory=persist_directory,
                embedding_model=RAG_EMBEDDING_MODEL,
            )
            qdrant_open_elapsed_s = time.perf_counter() - qdrant_t0
            self.qdrant_client = qclient
            self.dense_retriever = dense_retriever
            point_count = int((status or {}).get("point_count") or 0)
            collection_exists = bool((status or {}).get("collection_exists"))
            stage_t0 = self._mark_load_stage(
                "open_dense_retriever_done",
                load_t0,
                stage_t0,
                qdrant_open_elapsed_s=round(qdrant_open_elapsed_s, 4),
                qdrant_status=status or {},
                point_count=point_count,
                collection_exists=collection_exists,
            )

            self.status = {
                **(status or {}),
                "loaded": True,
                "load_state": "loaded",
                "load_stage": "loaded",
                "api_key_path": api_key_path,
                "jsonl_data_dir": jsonl_data_dir,
                "app_cache_dir": app_cache_dir,
                "corpus_size": len(self.corpus),
                "rag_llm_model": RAG_LLM_MODEL,
                "embedding_model": RAG_EMBEDDING_MODEL,
                "loaded_existing_vector_cache": bool(collection_exists and point_count > 0),
                "retrieval_cache_status": retrieval_cache_status,
                "retrieval_cache_hit": retrieval_cache_status == "retrieval_disk_cache_hit",
                "retrieval_cache_meta": retrieval_cache_meta,
                "corpus_bm25_load_elapsed_s": round(corpus_load_elapsed_s, 4),
                "qdrant_open_elapsed_s": round(qdrant_open_elapsed_s, 4),
                "cache_note": (
                    f"Qdrant={'已打开已有向量索引' if collection_exists and point_count > 0 else '未检测到可用向量索引'}；"
                    f"corpus+BM25={retrieval_cache_status}"
                ),
                "load_elapsed_s": round(time.perf_counter() - load_t0, 4),
            }
            self.loaded = True
        except Exception as exc:
            elapsed = time.perf_counter() - load_t0
            self.status.update({
                "loaded": False,
                "load_state": "failed",
                "load_stage": self.status.get("load_stage", "unknown"),
                "load_elapsed_s": round(elapsed, 4),
                "load_error": f"{type(exc).__name__}: {exc}",
            })
            raise

    def get_status(self) -> Dict[str, Any]:
        return dict(self.status or {"loaded": False, "load_state": "not_loaded"})

    def close(self) -> None:
        """主动关闭 Qdrant 本地客户端，避免 Python 退出时 __del__ 触发 sys.meta_path 警告。"""
        qclient = getattr(self, "qdrant_client", None)
        if qclient is not None:
            try:
                qclient.close()
            except Exception:
                pass
        self.qdrant_client = None
        self.dense_retriever = None

    def retrieve(self, query: str, top_k: int = RAG_TOP_K) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        total_t0 = time.perf_counter()
        load_t0 = time.perf_counter()
        self.load()
        load_elapsed_s = time.perf_counter() - load_t0
        core = self.core
        assert core is not None

        if not self.corpus:
            return [], {
                "error": "chunk corpus 为空，请先确认 Data2/chunk2 下存在 jsonl chunk 文件。",
                "runtime_status": self.status,
                "load_elapsed_s": round(load_elapsed_s, 4),
                "total_elapsed_s": round(time.perf_counter() - total_t0, 4),
            }

        rewrite_t0 = time.perf_counter()
        if RAG_ENABLE_LLM_REWRITE:
            try:
                rewrite_plan = core.rewrite_query_plan(
                    client=self.client,
                    model=RAG_LLM_MODEL,
                    question=query,
                    history_text="",
                    max_retries=1,
                )
                rewrite_plan["mode"] = rewrite_plan.get("mode") or "glm_rewrite"
            except Exception as exc:
                rewrite_plan = core.make_fallback_rewrite_plan(query)
                rewrite_plan["mode"] = "glm_rewrite_failed_fallback"
                rewrite_plan["rewrite_error"] = str(exc)
        else:
            rewrite_plan = core.make_fallback_rewrite_plan(query)
            rewrite_plan["mode"] = "fast_rule_no_llm"
        rewrite_elapsed_s = time.perf_counter() - rewrite_t0

        retrieval_query = rewrite_plan.get("rewritten_query") or query
        answer_type = core.infer_answer_type(query, rewrite_plan)

        retrieve_t0 = time.perf_counter()
        merged_pre, route_debug = core.multi_route_retrieve(
            index=self.dense_retriever,
            corpus=self.corpus,
            bm25_index=self.bm25_index,
            original_question=query,
            rewrite_plan=rewrite_plan,
            dense_top_k=RAG_DENSE_TOP_K,
            bm25_top_k=RAG_BM25_TOP_K,
            fusion_top_k=RAG_FUSION_TOP_K,
        )

        retrieve_elapsed_s = time.perf_counter() - retrieve_t0

        rerank_t0 = time.perf_counter()
        if RAG_ENABLE_RERANK:
            reranked_items = core.biencoder_rerank(
                client=self.client,
                embedding_model=RAG_EMBEDDING_MODEL,
                query=retrieval_query,
                candidates=merged_pre,
                top_k=max(top_k, RAG_TOP_K),
            )
        else:
            reranked_items = merged_pre[:max(top_k, RAG_TOP_K)]
        rerank_elapsed_s = time.perf_counter() - rerank_t0

        compress_t0 = time.perf_counter()
        if answer_type == "short_span" and getattr(core, "DEFAULT_SHORT_SPAN_SKIP_COMPRESSION", True):
            final_items = core.truncate_contexts(
                reranked_items,
                max_chars_per_chunk=RAG_MAX_CONTEXT_CHARS_PER_CHUNK,
                total_max_chars=RAG_TOTAL_CONTEXT_CHARS,
            )
        else:
            min_sentences = 5 if answer_type == "list" else getattr(core, "DEFAULT_CONTEXT_MIN_SENTENCES", 4)
            final_items = core.compress_contexts(
                retrieval_query,
                reranked_items,
                max_chars_per_chunk=RAG_MAX_CONTEXT_CHARS_PER_CHUNK,
                total_max_chars=RAG_TOTAL_CONTEXT_CHARS,
                min_sentences=min_sentences,
            )

        compress_elapsed_s = time.perf_counter() - compress_t0

        trace = {
            "runtime_status": self.status,
            "rewrite_plan": rewrite_plan,
            "retrieval_query": retrieval_query,
            "answer_type": answer_type,
            "pre_candidates": len(merged_pre),
            "final_candidates": len(final_items),
            "route_debug": route_debug,
            "load_elapsed_s": round(load_elapsed_s, 4),
            "rewrite_elapsed_s": round(rewrite_elapsed_s, 4),
            "retrieve_elapsed_s": round(retrieve_elapsed_s, 4),
            "rerank_elapsed_s": round(rerank_elapsed_s, 4),
            "compress_elapsed_s": round(compress_elapsed_s, 4),
            "total_elapsed_s": round(time.perf_counter() - total_t0, 4),
        }
        return final_items[:top_k], trace


_RAG_RUNTIME = RagRuntime()
atexit.register(_RAG_RUNTIME.close)


def get_rag_runtime_status() -> Dict[str, Any]:
    """供前端展示 RAG 缓存/索引加载状态。不会主动加载 RAG。"""
    return _RAG_RUNTIME.get_status()


@dataclass
class MCPToolSpec:
    """轻量 MCP-style 工具描述"""
    name: str
    description: str
    input_schema: Dict[str, Any]
    func: Callable[..., str]


def rag_search_tool(query: str) -> str:
    """调用已有 RAG 核心，返回格式化后的知识库检索结果。"""
    query = str(query or "").strip()
    if not query:
        return "错误：rag_search 的 query 不能为空。"

    try:
        results, trace = _RAG_RUNTIME.retrieve(query=query, top_k=RAG_TOP_K)
    except Exception as exc:
        return f"RAG 工具调用失败：{type(exc).__name__}: {exc}"

    runtime_status = trace.get("runtime_status") or {}
    cache_line = (
        f"RAG缓存状态：{runtime_status.get('cache_note', '未知')}；"
        f"collection_exists={runtime_status.get('collection_exists')}; "
        f"point_count={runtime_status.get('point_count')}; "
        f"corpus_size={runtime_status.get('corpus_size')}; "
        f"retrieval_cache={runtime_status.get('retrieval_cache_status', '-')}; "
        f"corpus+BM25加载耗时={runtime_status.get('corpus_bm25_load_elapsed_s', '-')}s；"
        f"首次加载耗时={runtime_status.get('load_elapsed_s', trace.get('load_elapsed_s'))}s；"
        f"本次RAG工具总耗时={trace.get('total_elapsed_s')}s"
    )

    if not results:
        extra = ""
        if trace.get("error"):
            extra = f"\n诊断：{trace.get('error')}"
        return f"知识库中未找到相关内容。\n{cache_line}{extra}"

    core = _RAG_RUNTIME.core
    snippet_func = getattr(core, "snippet", lambda text, limit=220: str(text or "")[:limit])

    lines = [
        "RAG工具检索结果：",
        f"- 原始查询：{query}",
        f"- 实际检索查询：{trace.get('retrieval_query', query)}",
        f"- 召回候选数：{trace.get('pre_candidates', 0)}；最终返回：{len(results)}",
        f"- {cache_line}",
        f"- 阶段耗时：load={trace.get('load_elapsed_s')}s，rewrite={trace.get('rewrite_elapsed_s')}s，retrieve={trace.get('retrieve_elapsed_s')}s，rerank={trace.get('rerank_elapsed_s')}s，compress={trace.get('compress_elapsed_s')}s",
        "",
    ]
    for i, item in enumerate(results, 1):
        content = item.get("compressed_text") or item.get("text") or ""
        source = item.get("source") or "未知来源"
        chunk_id = item.get("chunk_id") or "-"
        score = item.get("rerank_score", item.get("rrf_score", item.get("combined_score", "-")))
        lines.append(f"[来源{i}] source={source} | chunk_id={chunk_id} | score={score}")
        lines.append(compact_text(content, max_chars=1800))
        raw_snippet = snippet_func(item.get("text", ""), 260)
        if raw_snippet and raw_snippet not in content:
            lines.append(f"原文片段预览：{raw_snippet}")
        lines.append("")

    return "\n".join(lines).strip()



# Web Search 增强：时间戳、查询改写、多源交叉验证、来源质量排序
def get_current_datetime_info() -> Dict[str, str]:
    now = datetime.datetime.now()
    return {
        "iso": now.strftime("%Y-%m-%d"),
        "cn": now.strftime("%Y年%m月%d日"),
        "year": now.strftime("%Y"),
        "year_month_cn": now.strftime("%Y年%m月"),
        "year_month_iso": now.strftime("%Y-%m"),
    }


def current_date_text() -> str:
    info = get_current_datetime_info()
    return f"当前系统时间：{info['cn']}（{info['iso']}）"


def is_freshness_sensitive_query(query: str) -> bool:
    """识别需要特别关注时效性的查询；使用通用词，不针对具体厂商/模型枚举。"""
    q = str(query or "").lower()
    freshness_terms = [
        "最新", "目前", "当前", "现在", "近期", "最近", "今年", "今日", "今天", "实时", "现状",
        "版本", "发布", "上线", "更新", "正式", "公告", "通告", "迭代", "release", "released",
        "latest", "current", "newest", "today", "recent", "changelog", "roadmap", "announcement",
        "announced", "version", "launch", "launched", "preview", "release notes",
    ]
    return any(term in q for term in freshness_terms)


def is_fact_sensitive_query(query: str) -> bool:
    """识别需要多源核验的事实型问题：时间、版本、价格、政策、排名、数据等。"""
    q = str(query or "").lower()
    fact_terms = [
        "是什么", "多少", "哪", "谁", "何时", "什么时候", "是否", "有没有", "能不能", "价格", "费用",
        "参数", "日期", "时间", "版本", "政策", "规则", "排名", "数据", "指标", "官网", "官方",
        "证实", "确认", "发布", "模型", "api", "文档", "what", "when", "who", "which", "whether",
        "price", "cost", "date", "version", "policy", "rule", "official", "model", "docs", "api",
    ]
    return any(term in q for term in fact_terms) or is_freshness_sensitive_query(q)


def _simple_keywords(text: str) -> List[str]:
    text = str(text or "").lower()
    # 英文/数字 token + 常见中文连续片段；只用于粗略相关性排序，不做语义判断。
    english = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_\-\.]{1,}", text)
    chinese = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    stop = {
        "what", "when", "which", "latest", "current", "official", "version", "release", "model", "models",
        "the", "and", "or", "for", "with", "from", "最新", "目前", "当前", "是什么", "模型", "官方", "发布",
    }
    return [x for x in english + chinese if x not in stop]


def _normalize_entity_token(token: str) -> str:
    token = str(token or "").strip().lower()
    token = re.sub(r"^[\W_]+|[\W_]+$", "", token)
    return token


def _extract_query_entities(query: str) -> List[str]:
    """从查询中提取可能的主体/品牌/产品词，用于通用官方源补召回。"""
    q = str(query or "")
    generic = {
        "latest", "current", "newest", "official", "release", "released", "version", "model", "models",
        "api", "docs", "documentation", "changelog", "announcement", "source", "what", "which", "when",
        "最新", "目前", "当前", "现在", "模型", "版本", "官方", "发布", "公告", "是什么", "文档", "来源",
    }
    entities: List[str] = []

    # 英文/数字品牌词，例如 deepseek、gemini、gpt、glm、llama-3 等。
    for raw in re.findall(r"[A-Za-z][A-Za-z0-9_\-\.]{1,}", q):
        token = _normalize_entity_token(raw)
        if not token or token in generic:
            continue
        # 排除明显普通英文词，保留短但常见的产品缩写形态（如 GPT/GLM）。
        if len(token) < 3 and not token.isupper():
            continue
        if token not in entities:
            entities.append(token)

    # 中文主体词：粗略提取“X模型 / X官网 / X文档 / X平台”前面的 X，避免针对具体对象写死。
    for m in re.finditer(r"([\u4e00-\u9fffA-Za-z0-9_\-\.]{2,30}?)(?:的)?(?:最新|目前|当前|官方|官网|文档|模型|大模型|平台|工具|框架)", q):
        raw = m.group(1)
        raw = re.sub(r"^(最新|目前|当前|现在|请问|查询|搜索|了解|一下|什么是)", "", raw)
        token = _normalize_entity_token(raw)
        if token and token not in generic and token not in entities:
            entities.append(token)

    # 兜底：关键词中较像主体的词。
    for token in _simple_keywords(q):
        token = _normalize_entity_token(token)
        if token and token not in generic and token not in entities and len(token) >= 3:
            entities.append(token)

    return entities[:5]


def _dedupe_queries(queries: List[str], limit: int) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for q in queries:
        q = re.sub(r"\s+", " ", str(q or "")).strip()
        if not q:
            continue
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(q)
        if len(deduped) >= max(1, int(limit)):
            break
    return deduped


def build_web_search_queries(query: str) -> List[str]:
    """把原始查询扩展为更适合搜索引擎的多查询。避免按具体问题枚举，只做通用增强。"""
    query = str(query or "").strip()
    info = get_current_datetime_info()
    entities = _extract_query_entities(query)
    queries: List[str] = [query]

    if BOCHA_ENABLE_QUERY_EXPANSION and is_freshness_sensitive_query(query):
        queries.extend([
            f"{query} {info['year_month_cn']} 最新 官方 正式发布 公告 文档",
            f"{query} {info['year']} official latest release notes changelog documentation",
        ])
        if BOCHA_ENABLE_BILINGUAL_RECALL and entities:
            main = " ".join(entities[:2])
            queries.append(f"{main} latest official model release notes {info['year']}")
    elif BOCHA_ENABLE_QUERY_EXPANSION and is_fact_sensitive_query(query):
        queries.extend([
            f"{query} 官方 文档 来源 核验",
            f"{query} official documentation source verify",
        ])

    return _dedupe_queries(queries, BOCHA_MAX_SEARCH_QUERIES)


_LOW_QUALITY_DOMAIN_HINTS = [
    "csdn", "cnblogs", "zhihu", "jianshu", "toutiao", "baijiahao", "sina", "sohu", "163.com",
    "qq.com", "ifeng", "bilibili", "douyin", "kuaishou", "reddit.com", "medium.com", "quora.com",
]

_NEWS_DOMAIN_HINTS = [
    "news", "finance", "stock", "证券", "caijing", "36kr", "huxiu", "ithome", "techweb",
]

_THIRD_PARTY_PROVIDER_DOMAIN_HINTS = [
    "cloud.tencent.com", "tencentcloud", "aliyun", "alibabacloud", "huaweicloud", "volcengine",
    "cloud.baidu.com", "ucloud", "qingcloud", "aws.amazon", "amazonaws", "azure.microsoft",
    "oraclecloud", "ibm.com/cloud", "cloudflare", "replicate.com", "together.ai", "openrouter.ai",
]

_AUTHORITY_SOURCE_TYPES = {
    "源头开发者官网/官方文档",
    "代码/论文/模型仓库来源",
    "机构/教育/政府来源",
}


def _is_low_quality_domain(domain: str) -> bool:
    d = str(domain or "").lower()
    return any(x in d for x in _LOW_QUALITY_DOMAIN_HINTS)


def _has_doc_release_path(url: str) -> bool:
    u = str(url or "").lower()
    path_terms = [
        "/docs", "docs.", "documentation", "developer", "developers", "api-docs", "api_reference", "api-reference",
        "release", "releases", "release-notes", "changelog", "change-log", "updates", "announcements",
        "news", "blog", "models", "model", "version", "preview",
    ]
    return any(x in u for x in path_terms)


def _domain_matches_entity(domain: str, entities: List[str]) -> bool:
    d = re.sub(r"[^a-z0-9]", "", str(domain or "").lower())
    if not d:
        return False
    for e in entities:
        en = re.sub(r"[^a-z0-9]", "", str(e or "").lower())
        if len(en) >= 3 and en in d:
            return True
    return False


def _is_third_party_provider_domain(domain: str, entities: List[str]) -> bool:
    d = str(domain or "").lower()
    if not d:
        return False
    # 如果域名本身就匹配查询主体，优先视为源头域名，而不是第三方服务商。
    if _domain_matches_entity(d, entities):
        return False
    return any(x in d for x in _THIRD_PARTY_PROVIDER_DOMAIN_HINTS)


def _domain_identity(domain: str) -> str:
    """用于共识统计的独立域名标识，避免 www / 子域导致重复计数。"""
    d = str(domain or "").lower().strip().lstrip("www.")
    parts = [p for p in d.split(".") if p]
    if len(parts) >= 3 and parts[-2] in {"com", "net", "org", "gov", "edu", "co"}:
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return d


def _source_weight_for_consensus(item: Dict[str, Any], original_query: str) -> float:
    url = str(item.get("url") or item.get("displayUrl") or "")
    domain = _domain_of_url(url)
    entities = _extract_query_entities(original_query)
    if not domain or _is_low_quality_domain(domain):
        return 0.0
    if _is_creator_official_item(item, original_query):
        return 5.0
    if _is_model_repo_for_entity(url, entities):
        return 4.0
    if any(domain.endswith(x) for x in [".gov", ".edu"]):
        return 3.0
    hay = " ".join(str(item.get(k) or "") for k in ["name", "title", "siteName", "site_name", "snippet", "summary", "content", "url"]).lower()
    if any(x in hay for x in ["release notes", "changelog", "documentation", "docs", "developer", "developers", "api docs", "发布说明", "更新日志", "官方文档", "接口文档"]):
        return 2.5
    if any(x in hay for x in ["news", "report", "报道", "快讯", "新闻", "press", "article", "专栏"]):
        return 1.5
    if _is_third_party_provider_domain(domain, entities):
        return 1.2
    return 0.8


def _is_model_repo_for_entity(url: str, entities: List[str]) -> bool:
    """识别 GitHub / HuggingFace 等模型仓库中的主体官方项目倾向。"""
    u = str(url or "").lower()
    if not any(host in u for host in ["github.com", "huggingface.co", "modelscope.cn"]):
        return False
    compact_url = re.sub(r"[^a-z0-9]", "", u)
    for e in entities:
        en = re.sub(r"[^a-z0-9]", "", str(e or "").lower())
        if len(en) >= 3 and en in compact_url:
            return True
    return False


def _is_creator_official_item(item: Dict[str, Any], original_query: str = "") -> bool:
    title = str(item.get("name") or item.get("title") or "")
    url = str(item.get("url") or item.get("displayUrl") or "")
    site = str(item.get("siteName") or item.get("site_name") or "")
    hay = f"{title} {url} {site}".lower()
    domain = _domain_of_url(url)
    entities = _extract_query_entities(original_query)
    if _is_low_quality_domain(domain) or _is_third_party_provider_domain(domain, entities):
        return False
    if _domain_matches_entity(domain, entities):
        return True
    if _is_model_repo_for_entity(url, entities):
        return True
    return False


def _looks_like_official_item(item: Dict[str, Any], original_query: str = "") -> bool:
    return _is_creator_official_item(item, original_query)


def _discover_candidate_official_domains(items: List[Dict[str, Any]], original_query: str, max_domains: int = 3) -> List[str]:
    entities = _extract_query_entities(original_query)
    domain_scores: Dict[str, float] = {}
    for item in items:
        url = str(item.get("url") or item.get("displayUrl") or "")
        domain = _domain_of_url(url)
        if not domain or _is_low_quality_domain(domain) or _is_third_party_provider_domain(domain, entities):
            continue
        title = str(item.get("name") or item.get("title") or "")
        site = str(item.get("siteName") or item.get("site_name") or "")
        hay = f"{title} {url} {site}".lower()
        score = 0.0
        if _domain_matches_entity(domain, entities):
            score += 8
        if _has_doc_release_path(url):
            score += 5
        if any(x in hay for x in ["official", "官网", "官方", "documentation", "docs", "developer", "release notes", "changelog", "announcement", "发布说明", "公告"]):
            score += 6
        if any(x in domain for x in _NEWS_DOMAIN_HINTS):
            score -= 4
        if score <= 0:
            continue
        domain_scores[domain] = max(domain_scores.get(domain, 0.0), score)
    return [d for d, _ in sorted(domain_scores.items(), key=lambda kv: kv[1], reverse=True)[:max_domains]]


def build_official_recall_queries(query: str, existing_items: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """事实/时效问题缺少权威证据时，追加通用官方源补召回查询。"""
    info = get_current_datetime_info()
    entities = _extract_query_entities(query)
    discovered_domains = _discover_candidate_official_domains(existing_items, query)
    constructed_domains = _constructed_official_domains_from_entities(entities)

    domains: List[str] = []
    for d in discovered_domains + constructed_domains:
        if d and d not in domains:
            domains.append(d)

    queries: List[str] = []
    for d in domains[:4]:
        queries.extend([
            f"site:{d} {query} latest release notes changelog documentation {info['year']}",
            f"site:{d} {query} 官方 发布说明 文档 更新日志 {info['year_month_cn']}",
        ])

    if entities:
        main_entities = " ".join(entities[:2])
        queries.extend([
            f"{main_entities} official website latest model release notes changelog {info['year']}",
            f"{main_entities} official API docs latest model documentation {info['year']}",
            f"{main_entities} 官方 官网 最新 模型 正式发布 发布说明 文档 {info['year_month_cn']}",
            f"{main_entities} latest model release this month official announcement {info['year_month_iso']}",
        ])

    queries.extend([
        f"{query} 官方 网站 官方文档 发布说明 更新日志 {info['year_month_cn']}",
        f"{query} official site documentation release notes changelog source {info['year']}",
    ])
    return _dedupe_queries(queries, BOCHA_OFFICIAL_RECALL_MAX_QUERIES), domains


def build_recency_sweep_queries(query: str, existing_items: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """如果时效问题没有召回近期权威来源，额外做“本月/近30天”检索。"""
    info = get_current_datetime_info()
    entities = _extract_query_entities(query)
    discovered = _discover_candidate_official_domains(existing_items, query)
    constructed = _constructed_official_domains_from_entities(entities)
    domains: List[str] = []
    for d in discovered + constructed:
        if d and d not in domains:
            domains.append(d)

    entity_text = " ".join(entities[:2]) if entities else query
    queries: List[str] = [
        f"{query} {info['year_month_cn']} 本月 近30天 官方 正式发布 发布说明 更新日志",
        f"{entity_text} latest model release this month official announcement release notes {info['year_month_iso']}",
    ]
    for d in domains[:2]:
        queries.extend([
            f"site:{d} {query} {info['year_month_iso']} latest release notes announcement",
            f"site:{d} {query} {info['year_month_cn']} 官方 发布说明 更新日志",
        ])
    return _dedupe_queries(queries, BOCHA_RECENCY_SWEEP_MAX_QUERIES), domains


def _extract_versions_from_text(text: str) -> List[Tuple[str, int, Optional[int]]]:
    """从文本中抽取 V3.2 / version 4 / 版本5.1 等版本号。返回 (原始版本串, major, minor)。"""
    text = str(text or "")
    found: List[Tuple[str, int, Optional[int]]] = []
    seen = set()
    patterns = [
        r"(?i)\b[vV]\s*([0-9]{1,2})(?:\.([0-9]{1,2}))?",
        r"(?i)\bversion\s*([0-9]{1,2})(?:\.([0-9]{1,2}))?",
        r"版本\s*([0-9]{1,2})(?:\.([0-9]{1,2}))?",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text):
            try:
                major = int(m.group(1))
                minor = int(m.group(2)) if m.lastindex and m.group(2) is not None else None
            except Exception:
                continue
            if major <= 0 or major > 30:
                continue
            raw = f"V{major}" + (f".{minor}" if minor is not None else "")
            key = (major, minor)
            if key in seen:
                continue
            seen.add(key)
            found.append((raw, major, minor))
    return found


def _extract_versions_from_items(items: List[Dict[str, Any]]) -> List[Tuple[str, int, Optional[int]]]:
    versions: List[Tuple[str, int, Optional[int]]] = []
    seen = set()
    for item in items:
        text = "\n".join(str(item.get(k) or "") for k in ["name", "title", "snippet", "summary", "content", "url", "displayUrl"])
        for raw, major, minor in _extract_versions_from_text(text):
            key = (major, minor)
            if key in seen:
                continue
            seen.add(key)
            versions.append((raw, major, minor))
    versions.sort(key=lambda x: (x[1], x[2] if x[2] is not None else -1), reverse=True)
    return versions


def _item_text_for_versions(item: Dict[str, Any]) -> str:
    return "\n".join(str(item.get(k) or "") for k in ["name", "title", "snippet", "summary", "content", "url", "displayUrl"])


def _calculate_version_consensus(items: List[Dict[str, Any]], original_query: str) -> List[Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for item in items:
        versions = _extract_versions_from_text(_item_text_for_versions(item))
        if not versions:
            continue
        url = str(item.get("url") or item.get("displayUrl") or "")
        domain = _domain_of_url(url)
        identity = _domain_identity(domain)
        if not identity or _is_low_quality_domain(domain):
            continue
        weight = _source_weight_for_consensus(item, original_query)
        if weight <= 0:
            continue
        date_text, dt = _extract_result_date(item)
        age = _age_days(dt)
        recent = age is not None and -3 <= age <= BOCHA_CONSENSUS_RECENT_DAYS
        for raw, major, minor in versions:
            key = f"V{major}"
            b = buckets.setdefault(key, {
                "version": key, "major": major, "domains": set(), "recent_domains": set(),
                "official_domains": set(), "repo_domains": set(), "weight": 0.0,
                "latest_age": None, "raw_versions": set(), "examples": [],
            })
            b["domains"].add(identity)
            if recent:
                b["recent_domains"].add(identity)
            if _is_creator_official_item(item, original_query):
                b["official_domains"].add(identity)
            if _is_model_repo_for_entity(url, _extract_query_entities(original_query)):
                b["repo_domains"].add(identity)
            b["weight"] += weight
            b["raw_versions"].add(raw)
            if age is not None and (b["latest_age"] is None or age < b["latest_age"]):
                b["latest_age"] = age
            if len(b["examples"]) < 4:
                b["examples"].append({
                    "title": compact_text(item.get("name") or item.get("title") or "", 120),
                    "domain": identity,
                    "date": date_text,
                    "source_type": item.get("_source_type") or _classify_source(item, original_query),
                })
    results: List[Dict[str, Any]] = []
    for b in buckets.values():
        official_n = len(b["official_domains"]) + len(b["repo_domains"])
        domain_n = len(b["domains"])
        recent_n = len(b["recent_domains"])
        strength = "弱线索"
        if official_n >= 1:
            strength = "A-源头/仓库证据"
        elif recent_n >= BOCHA_STRONG_CONSENSUS_MIN_DOMAINS and float(b["weight"]) >= 5.0:
            strength = "B-多源近期共识"
        elif domain_n >= BOCHA_CONSENSUS_MIN_DOMAINS:
            strength = "C-多源线索"
        results.append({
            "version": b["version"],
            "major": b["major"],
            "domains": sorted(b["domains"]),
            "domain_count": domain_n,
            "recent_domains": sorted(b["recent_domains"]),
            "recent_domain_count": recent_n,
            "official_domains": sorted(b["official_domains"]),
            "repo_domains": sorted(b["repo_domains"]),
            "weight": round(float(b["weight"]), 2),
            "latest_age": b["latest_age"],
            "raw_versions": sorted(b["raw_versions"]),
            "strength": strength,
            "examples": b["examples"],
        })
    results.sort(key=lambda x: (int(x.get("major") or 0), float(x.get("weight") or 0.0), int(x.get("recent_domain_count") or 0)), reverse=True)
    return results


def _apply_version_consensus_boost(items: List[Dict[str, Any]], consensus: List[Dict[str, Any]]) -> None:
    strong_versions = {c["version"] for c in consensus if c.get("strength") in {"A-源头/仓库证据", "B-多源近期共识"}}
    if not strong_versions:
        return
    for item in items:
        item_versions = {f"V{major}" for _raw, major, _minor in _extract_versions_from_text(_item_text_for_versions(item))}
        hit = sorted(item_versions & strong_versions)
        if not hit:
            continue
        item["_score"] = round(float(item.get("_score") or 0.0) + 16.0, 3)
        reasons = list(item.get("_score_reasons") or [])
        reasons.insert(0, f"命中多源版本共识：{', '.join(hit)}")
        item["_score_reasons"] = reasons[:10]
        item["_consensus_versions"] = hit
        if not _is_low_quality_domain(str(item.get("_domain") or "")):
            item["_credible"] = True


def _format_version_consensus(consensus: List[Dict[str, Any]]) -> str:
    if not consensus:
        return "未形成版本共识"
    parts = []
    for c in consensus[:5]:
        parts.append(
            f"{c['version']}[{c['strength']}；独立域名={c['domain_count']}；近{BOCHA_CONSENSUS_RECENT_DAYS}天域名={c['recent_domain_count']}；"
            f"源头/仓库={len(c['official_domains']) + len(c['repo_domains'])}；权重={c['weight']}；最新距今={c['latest_age'] if c['latest_age'] is not None else '未知'}天]"
        )
    return "；".join(parts)


def _best_consensus(consensus: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for c in consensus:
        if c.get("strength") in {"A-源头/仓库证据", "B-多源近期共识", "C-多源线索"}:
            return c
    return consensus[0] if consensus else None


def build_version_probe_queries(query: str, existing_items: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """通用“版本递增探测”。"""
    info = get_current_datetime_info()
    entities = _extract_query_entities(query)
    versions = _extract_versions_from_items(existing_items)
    entity_text = " ".join(entities[:2]) if entities else query
    domains: List[str] = []
    for d in _discover_candidate_official_domains(existing_items, query) + _constructed_official_domains_from_entities(entities):
        if d and d not in domains:
            domains.append(d)

    candidates: List[str] = []
    if versions:
        raw, major, minor = versions[0]
        candidates.append(f"V{major + 1}")
        if minor is not None:
            candidates.append(f"V{major}.{minor + 1}")
    # 即便没有明确版本号，也搜索“下一代/next generation”，这是通用事实核验，不是某厂商枚举。
    candidates.extend(["next generation", "next major version"])

    queries: List[str] = []
    for cand in candidates[:4]:
        compact_cand = re.sub(r"\s+", "", cand)
        queries.extend([
            f"{entity_text} {cand} official release notes changelog preview released {info['year']}",
            f"{entity_text} {cand} 官方 正式发布 发布说明 更新日志 {info['year_month_cn']}",
            f"{entity_text}-{compact_cand} Preview Release API documentation",
            f"{entity_text} {compact_cand} API docs model card weights download",
            f"how to use {entity_text} {cand} API documentation",
        ])
        for d in domains[:3]:
            queries.append(f"site:{d} {entity_text} {cand} release notes changelog announcement preview {info['year']}")
    if entities:
        main_entities = " ".join(entities[:2])
        queries.extend([
            f"site:github.com {main_entities} releases latest model {info['year']}",
            f"site:huggingface.co {main_entities} latest model release {info['year']}",
            f"site:modelscope.cn {main_entities} 最新 模型 发布 {info['year_month_cn']}",
        ])
    return _dedupe_queries(queries, BOCHA_VERSION_PROBE_MAX_QUERIES), [v[0] for v in versions[:5]]


def _parse_date_from_text(text: str) -> Optional[datetime.datetime]:
    """从搜索结果字段中尽量提取日期；失败返回 None。"""
    text = str(text or "")
    patterns = [
        r"(20\d{2})[-/\.](\d{1,2})[-/\.](\d{1,2})",
        r"(20\d{2})年\s*(\d{1,2})月\s*(\d{1,2})日",
        r"(20\d{2})[-/\.](\d{1,2})",
        r"(20\d{2})年\s*(\d{1,2})月",
        r"(20\d{2})",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if not m:
            continue
        try:
            year = int(m.group(1))
            month = int(m.group(2)) if len(m.groups()) >= 2 and m.group(2) else 1
            day = int(m.group(3)) if len(m.groups()) >= 3 and m.group(3) else 1
            return datetime.datetime(year, month, day)
        except Exception:
            continue
    return None


def _extract_result_date(item: Dict[str, Any]) -> Tuple[str, Optional[datetime.datetime]]:
    fields = [
        item.get("datePublished"), item.get("dateLastCrawled"), item.get("publishedTime"),
        item.get("date"), item.get("publishDate"), item.get("updatedAt"),
        item.get("name"), item.get("title"), item.get("snippet"), item.get("summary"), item.get("content"),
    ]
    joined = "\n".join(str(x or "") for x in fields)
    dt = _parse_date_from_text(joined)
    return (dt.strftime("%Y-%m-%d") if dt else "未知"), dt


def _age_days(dt: Optional[datetime.datetime]) -> Optional[int]:
    if dt is None:
        return None
    try:
        return int((datetime.datetime.now() - dt).days)
    except Exception:
        return None


def _freshness_badge(date_text: str, dt: Optional[datetime.datetime], freshness_sensitive: bool) -> str:
    """给 LLM 看的强提示标签：让旧资料在 Observation 中非常显眼。"""
    if not freshness_sensitive:
        return ""
    if dt is None:
        return "[⚠️时间未知：无法判断是否过时，不能单独作为最新结论]"
    days = _age_days(dt)
    if days is None:
        return "[⚠️时间未知：无法判断是否过时，不能单独作为最新结论]"
    if days < -3:
        return f"[⚠️日期异常：来源日期 {date_text} 晚于当前系统时间，请谨慎核验]"
    if days <= 30:
        return f"[✅近30天信息：距今约 {days} 天]"
    if days <= 90:
        return f"[🟡较新信息：距今约 {days} 天，但仍需结合官方来源]"
    if days <= BOCHA_EXTREME_STALE_WARNING_DAYS:
        return f"[⚠️警告：该信息距今约 {days} 天，可能已过时，不能直接当作“最新”结论]"
    return f"[🚨极度警告：该信息距今约 {days} 天，属于旧新闻/旧资料，请勿当作当前最新结论]"


def _is_recent_dt(dt: Optional[datetime.datetime], max_days: int = 45) -> bool:
    days = _age_days(dt)
    return days is not None and -3 <= days <= max_days


def _constructed_official_domains_from_entities(entities: List[str], max_domains: int = 4) -> List[str]:
    """通用构造疑似官网域名，不按厂商枚举：entity.com / docs.entity.com / api-docs.entity.com。"""
    domains: List[str] = []
    for e in entities:
        token = re.sub(r"[^a-z0-9-]", "", str(e or "").lower())
        if len(token) < 3 or token in {"model", "models", "latest", "current", "official", "api", "docs"}:
            continue
        candidates = [
            f"{token}.com",
            f"docs.{token}.com",
            f"api-docs.{token}.com",
            f"developer.{token}.com",
            f"developers.{token}.com",
        ]
        for d in candidates:
            if d not in domains:
                domains.append(d)
            if len(domains) >= max_domains:
                return domains
    return domains


def _latest_authoritative_age(items: List[Dict[str, Any]]) -> Optional[int]:
    ages: List[int] = []
    for item in items:
        if not (item.get("_official_like") or item.get("_source_type") in _AUTHORITY_SOURCE_TYPES):
            continue
        days = item.get("_date_age_days")
        if isinstance(days, int) and days >= -3:
            ages.append(days)
    return min(ages) if ages else None


def _domain_of_url(url: str) -> str:
    try:
        return urlparse(str(url or "")).netloc.lower().lstrip("www.")
    except Exception:
        return ""


def _classify_source(item: Dict[str, Any], original_query: str = "") -> str:
    title = str(item.get("name") or item.get("title") or "")
    url = str(item.get("url") or item.get("displayUrl") or "")
    site = str(item.get("siteName") or item.get("site_name") or "")
    hay = f"{title} {url} {site}".lower()
    domain = _domain_of_url(url)
    entities = _extract_query_entities(original_query)

    if _is_low_quality_domain(domain):
        return "社区/博客/转载来源"
    if _is_creator_official_item(item, original_query):
        return "源头开发者官网/官方文档"
    if _is_third_party_provider_domain(domain, entities):
        return "第三方云服务商/集成商来源"
    if _is_model_repo_for_entity(url, entities):
        return "代码/论文/模型仓库来源"
    if any(domain.endswith(x) for x in [".gov", ".edu"]):
        return "机构/教育/政府来源"
    if any(x in domain for x in ["github.com", "arxiv.org", "doi.org", "semanticscholar.org", "huggingface.co", "modelscope.cn"]):
        return "代码/论文/模型仓库来源"
    if any(x in hay for x in ["official", "官网", "官方", "documentation", "docs", "developer", "developers", "changelog", "release notes", "announcement", "announcements", "发布说明", "更新日志", "公告"]):
        return "第三方官方渠道/平台公告"
    if any(x in hay for x in ["新闻", "news", "report", "报道", "press"]):
        return "新闻/报道来源"
    return "普通网页来源"


def _score_bocha_item(item: Dict[str, Any], original_query: str, freshness_sensitive: bool) -> Dict[str, Any]:
    title = str(item.get("name") or item.get("title") or "")
    url = str(item.get("url") or item.get("displayUrl") or "")
    site = str(item.get("siteName") or item.get("site_name") or "")
    snippet = str(item.get("snippet") or "")
    summary = str(item.get("summary") or item.get("content") or "")
    domain = _domain_of_url(url)
    hay = f"{title}\n{url}\n{site}\n{snippet}\n{summary}".lower()
    entities = _extract_query_entities(original_query)

    score = 0.0
    reasons: List[str] = []

    # 通用权威性：区分“源头开发者官方”和“第三方平台官方”。
    # 对“最新模型/版本”类问题，源头开发者官网/官方文档/发布说明必须压过云厂商、新闻和转载。
    domain_entity_match = _domain_matches_entity(domain, entities)
    doc_release_path = _has_doc_release_path(url)
    creator_official = _is_creator_official_item(item, original_query)
    third_party_provider = _is_third_party_provider_domain(domain, entities)

    if creator_official:
        score += 46; reasons.append("源头开发者官方/官方文档，最高优先级")
        if doc_release_path:
            score += 18; reasons.append("源头官方发布/文档/更新页面")
    elif domain_entity_match and not _is_low_quality_domain(domain):
        score += 20; reasons.append("域名与查询主体匹配，疑似源头产品域")
    elif third_party_provider:
        score += 4; reasons.append("第三方云服务商/集成商，仅代表平台支持情况，可能滞后")

    if (not third_party_provider) and any(x in hay for x in ["official", "官网", "官方"]):
        score += 8; reasons.append("页面出现官方字样，但仍需核验是否为源头官方")
    if any(x in hay for x in ["documentation", "docs", "developer", "developers", "api reference", "api docs", "文档"]):
        score += 12; reasons.append("文档来源")
    if any(x in hay for x in ["changelog", "release notes", "announcement", "announcements", "发布说明", "更新日志", "公告", "正式发布"]):
        score += 12; reasons.append("发布/更新来源")
    if any(domain.endswith(x) for x in [".gov", ".edu"]):
        score += 12; reasons.append("机构域名")
    if any(x in domain for x in ["github.com", "arxiv.org", "doi.org", "semanticscholar.org", "huggingface.co", "modelscope.cn"]):
        score += 10; reasons.append("代码/论文/模型仓库来源")
    if any(x in hay for x in ["press release", "新闻稿", "blog", "博客"]):
        score += 4; reasons.append("发布/博客信息")

    # 低可信或二手内容不完全丢弃，但降低排序。
    if _is_low_quality_domain(domain):
        score -= 12; reasons.append("社区/转载来源，需谨慎")
    if any(x in hay for x in ["转载", "搬运", "广告", "培训", "课程", "网盘"]):
        score -= 8; reasons.append("可能是转载/营销内容")

    # 相关性粗排。
    q_words = set(_simple_keywords(original_query))
    if q_words:
        hit = sum(1 for w in q_words if w.lower() in hay)
        score += min(12, hit * 3)
        if hit:
            reasons.append(f"关键词命中{hit}个")

    # 日期新鲜度。对于“最新/当前”问题，旧新闻要显著降权，防止标题很确信但日期很旧。
    date_text, dt = _extract_result_date(item)
    days = _age_days(dt)
    current_year = int(get_current_datetime_info()["year"])
    if dt is not None:
        if days is not None and days < -3:
            score -= 12; reasons.append("日期晚于当前系统时间，需核验")
        elif freshness_sensitive and days is not None:
            if days <= 30:
                score += 20; reasons.append("近30天来源")
            elif days <= 90:
                score += 12; reasons.append("近90天来源")
            elif days <= 180:
                score += 5; reasons.append("近半年来源")
            elif days <= BOCHA_EXTREME_STALE_WARNING_DAYS:
                score -= 10; reasons.append("超过90天，可能过时")
            else:
                score -= 24; reasons.append("超过300天，旧资料强降权")
            if dt.year < current_year:
                score -= 8; reasons.append("非当前年份资料")
        else:
            if days is not None and days <= 365:
                score += 3; reasons.append("一年内来源")
    elif freshness_sensitive:
        score -= 10; reasons.append("缺少可识别日期，时效问题需谨慎")

    source_type = _classify_source(item, original_query)
    official_like = _looks_like_official_item(item, original_query)

    # 时效问题里，“旧的三方资料”即使关键词命中很多，也不能算可信的最新依据；
    # 云厂商公告只能说明该平台支持/迁移状态，不能直接推出源头最新版本。
    if freshness_sensitive and not official_like and days is not None and days > BOCHA_STALE_WARNING_DAYS:
        score -= 10; reasons.append("旧的非官方资料，不能作为最新依据")
    if freshness_sensitive and source_type == "第三方云服务商/集成商来源":
        score -= 8; reasons.append("时效问题中第三方平台可能滞后，不能单独作为最新型号结论")

    credible = score >= 18 or source_type in _AUTHORITY_SOURCE_TYPES
    if freshness_sensitive and days is not None and days > BOCHA_EXTREME_STALE_WARNING_DAYS and not official_like:
        credible = False

    enriched = dict(item)
    enriched["_score"] = round(score, 3)
    enriched["_score_reasons"] = reasons[:10]
    enriched["_domain"] = domain
    enriched["_source_type"] = source_type
    enriched["_date_text"] = date_text
    enriched["_date_age_days"] = days
    enriched["_freshness_badge"] = _freshness_badge(date_text, dt, freshness_sensitive)
    enriched["_credible"] = bool(credible)
    enriched["_official_like"] = bool(official_like)
    enriched["_query_entities"] = entities
    return enriched


def _dedupe_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for item in items:
        url = str(item.get("url") or item.get("displayUrl") or "").strip().lower()
        title = str(item.get("name") or item.get("title") or "").strip().lower()
        key = url or title
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _bocha_search_once(api_key: str, query: str, count: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import requests
    t0 = time.perf_counter()
    resp = requests.post(
        BOCHA_WEB_SEARCH_ENDPOINT,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "query": query,
            "summary": BOCHA_SEARCH_SUMMARY,
            "freshness": BOCHA_SEARCH_FRESHNESS,
            "count": count,
        },
        timeout=BOCHA_SEARCH_TIMEOUT_S,
    )
    elapsed_s = round(time.perf_counter() - t0, 4)
    if resp.status_code != 200:
        return [], {"query": query, "ok": False, "elapsed_s": elapsed_s, "error": f"HTTP {resp.status_code}: {resp.text[:500]}"}
    payload = resp.json()
    return _extract_bocha_web_items(payload), {"query": query, "ok": True, "elapsed_s": elapsed_s, "raw_code": payload.get("code") if isinstance(payload, dict) else None}

def _extract_bocha_web_items(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """兼容博查 Web Search / Bing-like 响应结构，提取网页结果列表。"""
    if not isinstance(payload, dict):
        return []

    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    candidates: List[Any] = []

    web_pages = data.get("webPages") if isinstance(data, dict) else None
    if isinstance(web_pages, dict):
        candidates = web_pages.get("value") or web_pages.get("results") or []
    elif isinstance(web_pages, list):
        candidates = web_pages

    if not candidates and isinstance(data, dict):
        for key in ("results", "items", "value"):
            if isinstance(data.get(key), list):
                candidates = data.get(key) or []
                break

    return [x for x in candidates if isinstance(x, dict)]


def web_search_tool(query: str) -> str:
    """调用博查 Bocha Web Search。"""
    query = str(query or "").strip()
    if not query:
        return "错误：web_search 的 query 不能为空。"

    api_key = load_optional_api_key(BOCHA_API_KEY, BOCHA_API_KEY_PATH, ["Bocha_API.txt", "BOCHA_API.txt"])
    if not api_key:
        return (
            "Web Search 工具未配置：请在 KAIgent/Bocha_API.txt 写入博查 Bocha API key，"
            "或在 agent_core.py 顶部直接设置 BOCHA_API_KEY。"
        )

    freshness_sensitive = is_freshness_sensitive_query(query)
    fact_sensitive = is_fact_sensitive_query(query)
    entities = _extract_query_entities(query)
    count = max(1, int(BOCHA_SEARCH_MAX_RESULTS))
    total_t0 = time.perf_counter()
    search_log: Dict[str, Any] = {"query": query, "ok": False, "elapsed_s": None}

    try:
        items, search_log = _bocha_search_once(api_key, query, count=count)
        search_log["phase"] = "single_search"
    except Exception as exc:
        elapsed_s = round(time.perf_counter() - total_t0, 4)
        return (
            f"Bocha Web Search 单次搜索失败：{type(exc).__name__}: {exc}\n"
            f"- 原始查询：{query}\n"
            f"- 当前时间：{current_date_text()}\n"
            f"- 已设置单次超时：{BOCHA_SEARCH_TIMEOUT_S}s；实际耗时：{elapsed_s}s\n"
            "- 处理建议：请让 Agent 换更短、更直接的查询词重试；不要在同一次工具调用里做隐式级联搜索。"
        )

    elapsed_s = round(time.perf_counter() - total_t0, 4)
    if not items:
        err = search_log.get("error") or "无"
        info = get_current_datetime_info()
        entity_text = " ".join(entities[:2]) if entities else query
        suggestions = [
            f"{entity_text} {info['year_month_cn']} 官方 发布说明 更新日志",
            f"{entity_text} official release notes changelog {info['year_month_iso']}",
        ]
        return (
            "未找到相关网络内容。\n"
            f"- 原始查询：{query}\n"
            f"- 当前时间：{current_date_text()}\n"
            f"- 识别主体：{', '.join(entities) if entities else '未识别'}\n"
            f"- 实际查询：{search_log.get('query') or query}\n"
            f"- Bocha Web Search 耗时：{elapsed_s}s；错误信息：{err}\n"
            "- 下一步建议查询：\n  * " + "\n  * ".join(suggestions)
        )

    deduped_items = _dedupe_items(items)
    enriched = [_score_bocha_item(x, query, freshness_sensitive) for x in deduped_items]

    version_consensus = _calculate_version_consensus(enriched, query) if BOCHA_ENABLE_VERSION_CONSENSUS else []
    if BOCHA_ENABLE_VERSION_CONSENSUS:
        _apply_version_consensus_boost(enriched, version_consensus)

    if BOCHA_ENABLE_RESULT_RERANK:
        enriched.sort(key=lambda x: float(x.get("_score") or 0.0), reverse=True)

    top_items = enriched[:count]
    credible_count = sum(1 for x in top_items if x.get("_credible"))
    authoritative_count = sum(1 for x in top_items if x.get("_source_type") in _AUTHORITY_SOURCE_TYPES)
    official_like_count = sum(1 for x in top_items if x.get("_official_like"))
    official_like_total = sum(1 for x in enriched if x.get("_official_like"))
    latest_auth_age = _latest_authoritative_age(enriched)
    has_recent_authoritative = latest_auth_age is not None and latest_auth_age <= 45
    third_party_provider_top = sum(1 for x in top_items if x.get("_source_type") == "第三方云服务商/集成商来源")
    best_consensus = _best_consensus(version_consensus)
    has_strong_consensus = bool(best_consensus and best_consensus.get("strength") in {"A-源头/仓库证据", "B-多源近期共识"})

    quality_warnings: List[str] = []
    if freshness_sensitive:
        quality_warnings.append("这是时效敏感问题，必须按当前日期甄别旧结果。")
    if fact_sensitive and credible_count < BOCHA_MIN_CREDIBLE_RESULTS_FOR_FACT:
        quality_warnings.append("可信结果数量不足，最终答案应降低确定性。")
    if official_like_count == 0:
        if has_strong_consensus:
            quality_warnings.append("缺少源头官网直接证据，但存在多源/仓库共识；可以作为强参考，并标注证据级别。")
        else:
            quality_warnings.append("缺少源头官网/官方文档/发布说明直接证据，不宜给绝对结论。")
    if freshness_sensitive and not has_recent_authoritative:
        quality_warnings.append("未看到近45天源头官方/权威直接证据；如要回答“最新”，建议 Agent 再换查询词检索一次。")
    if freshness_sensitive and third_party_provider_top > 0:
        quality_warnings.append("前列结果包含第三方云服务商/集成商公告；只能说明该平台支持/迁移状态，不能直接等同于源头开发者最新发布。")

    info = get_current_datetime_info()
    followup_queries: List[str] = []
    entity_text = " ".join(entities[:2]) if entities else query
    versions = _extract_versions_from_items(enriched)
    if freshness_sensitive or fact_sensitive:
        followup_queries.extend([
            f"{entity_text} {info['year_month_cn']} 官方 正式发布 发布说明 更新日志",
            f"{entity_text} official release notes changelog documentation {info['year_month_iso']}",
        ])
    if versions:
        # 不自动发起“版本递增探测”，只把可选查询词交给 Agent 自主决定。
        _raw, major, _minor = versions[0]
        if 0 < major < 30:
            followup_queries.extend([
                f"{entity_text} V{major + 1} official release notes {info['year']}",
                f"{entity_text} V{major + 1} API documentation official docs {info['year']}",
                f"{entity_text} V{major} API documentation official docs {info['year']}",
            ])
    followup_queries = _dedupe_queries(followup_queries, 5)

    output = [
        "Bocha Web Search 单次搜索结果（工具只做 1 次请求；多轮策略由 Agent 决定）：",
        f"- 原始查询：{query}",
        f"- {current_date_text()}",
        f"- 识别主体/产品词：{', '.join(entities) if entities else '未识别'}",
        f"- 实际查询数：1；候选结果数：{len(deduped_items)}；展示结果数：{len(top_items)}；总耗时：{elapsed_s}s；单次超时={BOCHA_SEARCH_TIMEOUT_S}s",
        f"- 查询类型判断：时效敏感={freshness_sensitive}；事实敏感={fact_sensitive}",
        f"- 可信结果数：{credible_count}/{len(top_items)}；权威/文档/学术类结果数：{authoritative_count}/{len(top_items)}；源头官方直接证据：{official_like_count}/{len(top_items)}（全量{official_like_total}）",
        f"- 近期权威证据门禁：近45天权威/官方证据={'有' if has_recent_authoritative else '无'}；最新权威证据距今={latest_auth_age if latest_auth_age is not None else '未知'}天",
        f"- 多源版本共识：{_format_version_consensus(version_consensus)}",
    ]
    if quality_warnings:
        output.append("- 质量提示：" + "；".join(quality_warnings))
    if followup_queries:
        output.append("- 如果证据不足，Agent 下一轮可选择的更精确检索词（不会由工具自动执行）：")
        for q in followup_queries:
            output.append(f"  * {q}")
    output.append("")

    for i, r in enumerate(top_items, 1):
        title = r.get("name") or r.get("title") or f"结果{i}"
        url = r.get("url") or r.get("displayUrl") or ""
        snippet = r.get("snippet") or ""
        summary = r.get("summary") or r.get("content") or ""
        site_name = r.get("siteName") or r.get("site_name") or ""
        text = "\n".join(x for x in [snippet, summary] if x).strip()

        badge = r.get("_freshness_badge") or ""
        output.append(f"[网络来源{i}]{badge} {title}")
        if site_name:
            output.append(f"站点: {site_name}")
        output.append(
            f"来源类型: {r.get('_source_type')}; 可信={bool(r.get('_credible'))}; "
            f"源头官方直接证据={bool(r.get('_official_like'))}; 排序分={r.get('_score')}"
        )
        age_text = r.get("_date_age_days")
        output.append(f"识别日期: {r.get('_date_text')}；距今天数: {age_text if age_text is not None else '未知'}")
        if r.get("_consensus_versions"):
            output.append("命中版本共识: " + ", ".join(str(x) for x in r.get("_consensus_versions") or []))
        if r.get("_score_reasons"):
            output.append("排序依据: " + "；".join(str(x) for x in r.get("_score_reasons")[:6]))
        output.append(f"命中查询: {query}")
        if url:
            output.append(f"URL: {url}")
        output.append(compact_text(text, max_chars=1100) or "（无摘要）")
        output.append("")

    if freshness_sensitive:
        if has_recent_authoritative:
            output.append(
                f"【动态核验指令】：当前是 {info['cn']}。回答最新/当前问题时，优先采用上方近45天权威/官方证据；旧资料与新资料冲突时丢弃旧资料。"
            )
        elif has_strong_consensus and best_consensus:
            output.append(
                f"【动态核验指令】：当前是 {info['cn']}。本次没有召回近45天源头官网直证，但存在 {best_consensus.get('strength')}："
                f"{best_consensus.get('version')}，独立域名 {best_consensus.get('domain_count')} 个。"
                "Final Answer 可将其表述为“多源近期来源显示/非源头官网直证”，同时说明最终以源头官方公告为准。"
            )
        else:
            output.append(
                f"【动态核验指令】：当前是 {info['cn']}。本次缺少近期权威直证/强共识。"
                "如果还未进行二次搜索，Agent 应换更精确查询词继续检索；如果已经达到搜索次数上限，Final Answer 必须明确不确定性。"
            )
    output.append(
        "工具边界：本工具没有自动查询扩展、官方补召回或版本探测；不要假设它已经查遍网络。"
        "Agent 应根据上述来源类型、日期标签和共识摘要，自主决定是否再次调用 web_search。"
    )
    return "\n".join(output).strip()


# Paper Search 工具：Semantic Scholar API
def load_semantic_scholar_api_key() -> Tuple[str, str]:
    """读取 Semantic Scholar API key；没有 key 也允许调用公开限流版本。"""
    key = load_optional_api_key(
        S2_API_KEY,
        S2_API_KEY_PATH,
        ["SemanticScholar_API.txt", "Semantic_Scholar_API.txt", "S2_API.txt", "SemanticScholar_API_key.txt"],
    ).strip()
    return key, ("file_or_direct" if key else "no_key_public_rate_limit")


def _chinese_char_ratio(text: str) -> float:
    text = str(text or "")
    if not text:
        return 0.0
    return sum(1 for c in text if "\u4e00" <= c <= "\u9fff") / max(len(text), 1)


S2_QUERY_NOISE_TERMS = {
    # 英文主观/任务词：会干扰 S2 的关键词匹配，不应进入查询。
    "important", "representative", "recommended", "recommend", "key", "major", "notable",
    "related", "relevant", "papers", "paper", "literature", "works", "work", "studies", "study",
    "research", "articles", "article", "list", "overview", "introduction", "what", "which", "about",
    "find", "search", "give", "show", "please", "some", "any", "and", "or", "the", "a", "an",
    # 中文任务词：翻译失败/混合查询时兜底移除。
    "重要", "代表性", "代表", "推荐", "哪些", "有什么", "有哪些", "文献", "论文", "相关", "方向", "研究", "综述", "介绍", "请", "帮我", "列出",
}


def _strip_s2_query_noise(query: str, max_words: int = 8) -> str:
    """清理 Semantic Scholar 查询词：去掉主观修饰词/任务词，保留核心学术概念。"""
    raw = str(query or "").strip()
    if not raw:
        return raw

    # 先清掉常见中文噪声词，避免混合查询影响英文关键词。
    cleaned = raw
    for term in sorted([t for t in S2_QUERY_NOISE_TERMS if any("\u4e00" <= c <= "\u9fff" for c in t)], key=len, reverse=True):
        cleaned = cleaned.replace(term, " ")

    # 只要英文/数字/常见学术符号；过滤 important papers 等泛词。
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9+.#/-]*", cleaned)
    kept = []
    for tok in tokens:
        low = tok.lower().strip("-_/.")
        if not low or low in S2_QUERY_NOISE_TERMS:
            continue
        # 单字符普通词通常没有检索价值，但保留模型名里的 R、T 等极少数情况意义不大，直接过滤。
        if len(low) == 1 and not low.isdigit():
            continue
        kept.append(tok)
    if kept:
        return " ".join(kept[:max_words]).strip()

    # 如果没有英文 token，返回中文清理后的短查询，后续仍可让翻译兜底。
    return re.sub(r"\s+", " ", cleaned).strip() or raw


def _fallback_translate_query_to_english(query: str) -> str:
    """LLM 翻译失败时的保守兜底：只做通用学术术语替换，避免全中文直接打给 S2。"""
    q = str(query or "")
    english_terms = re.findall(r"[A-Za-z][A-Za-z0-9+.#/-]*", q)
    if len(english_terms) >= 2:
        return _strip_s2_query_noise(" ".join(english_terms))

    replacements = {
        "强化学习": "reinforcement learning",
        "大语言模型": "large language models",
        "大模型": "large language models",
        "语言模型": "language models",
        "人类反馈": "human feedback",
        "奖励模型": "reward model",
        "偏好优化": "preference optimization",
        "对齐": "alignment",
        "微调": "fine tuning",
        "智能体": "agent",
        "注意力机制": "attention mechanism",
        "注意力": "attention",
        "Transformer": "Transformer",
        "transformer": "Transformer",
    }
    out = q
    for zh, en in replacements.items():
        out = out.replace(zh, f" {en} ")
    return _strip_s2_query_noise(out) or query


def _translate_query_to_english(query: str) -> str:
    """把中文学术查询词转成适合 Semantic Scholar 的英文关键词短语。"""
    query = str(query or "").strip()
    if not query:
        return query

    # 即使是英文，也先去掉 important/papers/literature 这类会拖累 S2 的词。
    chinese_char_ratio = _chinese_char_ratio(query)
    if chinese_char_ratio < 0.2:
        return _strip_s2_query_noise(query) or query

    messages = [
        {"role": "system", "content": (
            "将用户的中文学术查询转换为适合 Semantic Scholar 等学术搜索引擎的英文关键词短语。"
            "要求：1. 绝对不要翻译‘重要/代表性/有哪些/推荐/相关/文献/论文/研究’等无检索价值的主观修饰词或任务词；"
            "2. 只提取最核心的学术概念、具体算法名、方法名或通用学术缩写；"
            "3. 对宽泛方向，优先使用学术界常用标准术语/缩写，而不是完整中文句子的直译；"
            "4. 不超过 5 个英文单词，只输出英文关键词，不要解释，不要引号。"
        )},
        {"role": "user", "content": query},
    ]
    try:
        result = call_agent_llm(messages, temperature=0.0, max_tokens=40)
        result = re.sub(r"^```(?:\w+)?|```$", "", result.strip())
        result = re.sub(r"^[`'\"“”‘’\s]+|[`'\"“”‘’\s]+$", "", result)
        result = re.sub(r"^(keywords?|query)\s*[:：]\s*", "", result, flags=re.I)
        result = re.sub(r"\s+", " ", result).strip()
        result = _strip_s2_query_noise(result, max_words=8)
        if result and _chinese_char_ratio(result) < 0.2:
            return result
    except Exception:
        pass
    return _fallback_translate_query_to_english(query)


def _format_s2_authors(authors: Any, max_authors: int = 4) -> str:
    if not isinstance(authors, list) or not authors:
        return "未知作者"
    names = []
    for a in authors[:max_authors]:
        if isinstance(a, dict):
            name = str(a.get("name") or "").strip()
            if name:
                names.append(name)
    if len(authors) > max_authors:
        names.append("等")
    return ", ".join(names) if names else "未知作者"


def _format_s2_paper(paper: Dict[str, Any], index: int) -> str:
    title = str(paper.get("title") or f"论文{index}").strip()
    year = paper.get("year") or "未知年份"
    pub_date = paper.get("publicationDate") or ""
    citations = paper.get("citationCount")
    citation_text = str(citations) if citations is not None else "未知"
    venue = str(paper.get("venue") or "未知 venue").strip()
    url = str(paper.get("url") or "").strip()
    ext = paper.get("externalIds") or {}
    doi = ext.get("DOI") if isinstance(ext, dict) else None
    arxiv = ext.get("ArXiv") if isinstance(ext, dict) else None
    authors = _format_s2_authors(paper.get("authors"))
    abstract = compact_text(paper.get("abstract") or "Semantic Scholar 未返回摘要。", 700)
    rows = [
        f"[论文来源{index}] {title}",
        f"作者: {authors}",
        f"年份/日期: {year}" + (f" / {pub_date}" if pub_date else ""),
        f"引用数: {citation_text}",
        f"Venue: {venue}",
    ]
    ids = []
    if doi:
        ids.append(f"DOI={doi}")
    if arxiv:
        ids.append(f"ArXiv={arxiv}")
    if ids:
        rows.append("标识: " + "; ".join(ids))
    if url:
        rows.append(f"链接: {url}")
    rows.append("摘要: " + abstract)
    return "\n".join(rows)


def paper_search_tool(query: str) -> str:
    """使用 Semantic Scholar API 检索论文元信息；中文查询会先轻量翻译为英文关键词。"""
    import requests

    original_query = str(query or "").strip()
    if not original_query:
        return "Paper Search 工具错误：query 不能为空。"
    search_query = _translate_query_to_english(original_query)
    api_key, key_source = load_semantic_scholar_api_key()

    headers = {"User-Agent": "KAIgent/1.0"}
    if api_key:
        headers["x-api-key"] = api_key

    params = {
        "query": search_query,
        "limit": max(1, min(int(S2_MAX_PAPERS), 20)),
        "fields": S2_FIELDS,
    }
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    t0 = time.perf_counter()
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=S2_TIMEOUT_S)
    except requests.Timeout:
        return f"Semantic Scholar Paper Search 超时：timeout={S2_TIMEOUT_S}s；查询={search_query}"
    except Exception as exc:
        return f"Semantic Scholar Paper Search 请求失败：{type(exc).__name__}: {exc}"
    elapsed_s = round(time.perf_counter() - t0, 4)

    if resp.status_code != 200:
        detail = compact_text(resp.text, 800)
        if resp.status_code in (401, 403):
            return f"Semantic Scholar Paper Search 认证失败：HTTP {resp.status_code}。请检查 SemanticScholar_API.txt。\n返回片段：{detail}"
        if resp.status_code == 429:
            return f"Semantic Scholar Paper Search 触发限流：HTTP 429。可稍后重试，或在 KAIgent/SemanticScholar_API.txt 添加 API key。\n返回片段：{detail}"
        return f"Semantic Scholar Paper Search 失败：HTTP {resp.status_code}；耗时={elapsed_s}s。\n返回片段：{detail}"

    try:
        payload = resp.json()
    except Exception:
        return f"Semantic Scholar Paper Search 返回非 JSON：{compact_text(resp.text, 800)}"

    papers = payload.get("data") or []
    if not papers:
        return (
            "Semantic Scholar Paper Search 未找到相关论文。\n"
            f"- 原始查询：{original_query}\n"
            f"- 实际英文查询：{search_query}\n"
            f"- HTTP 200，但 data 为空；耗时={elapsed_s}s；key={key_source}\n"
            "建议换成更短的英文核心术语/具体算法名，例如：RLHF language models、preference optimization、Transformer attention。"
        )

    output = [
        "Semantic Scholar Paper Search 论文检索结果：",
        f"- 原始查询：{original_query}",
        f"- 实际英文查询：{search_query}",
        f"- 展示论文数：{len(papers)}；耗时：{elapsed_s}s；key={key_source}",
        "- 工具边界：仅返回论文元信息和摘要，不代表已阅读全文。",
    ]
    for i, p in enumerate(papers, 1):
        output.append(_format_s2_paper(p, i))
    return "\n\n".join(output)

TOOLS: Dict[str, MCPToolSpec] = {
    "rag_search": MCPToolSpec(
        name="rag_search",
        description="在用户个人知识库中检索论文、书籍、技术文档等学习资料的相关片段。",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "面向知识库检索的具体查询。"},
            },
            "required": ["query"],
        },
        func=rag_search_tool,
    ),
    "web_search": MCPToolSpec(
        name="web_search",
        description="使用博查 Bocha Web Search 搜索网络内容，适合最新动态、具体 API/版本信息，或知识库未覆盖的问题。",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "面向网络搜索的具体查询。"},
            },
            "required": ["query"],
        },
        func=web_search_tool,
    ),
    "paper_search": MCPToolSpec(
        name="paper_search",
        description="使用 Semantic Scholar API 检索论文元信息，适合查找相关论文、代表性工作、方向文献和最新学术进展。",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "面向 Semantic Scholar 论文检索的英文关键词、主题、方法名或研究问题；中文会自动转英文。"},
            },
            "required": ["query"],
        },
        func=paper_search_tool,
    ),
}


def list_mcp_tools() -> List[Dict[str, Any]]:
    """返回可暴露给 MCP/Agent 的工具元信息。"""
    return [
        {"name": spec.name, "description": spec.description, "input_schema": spec.input_schema}
        for spec in TOOLS.values()
    ]

# MCP Client 运行日志：只记录 MCP 连接/调用状态，不改变 Agent 主流程。
_MCP_CLIENT_LOGGER: Optional[logging.Logger] = None


def _get_mcp_client_logger() -> logging.Logger:
    global _MCP_CLIENT_LOGGER
    if _MCP_CLIENT_LOGGER is not None:
        return _MCP_CLIENT_LOGGER

    log_path = Path(MCP_CLIENT_LOG_PATH)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("kaigent-mcp-client")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = RotatingFileHandler(
            str(log_path),
            maxBytes=MCP_CLIENT_LOG_MAX_BYTES,
            backupCount=MCP_CLIENT_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s [%(process)d:%(threadName)s] [%(name)s] %(levelname)s: %(message)s"))
        logger.addHandler(handler)
    _MCP_CLIENT_LOGGER = logger
    return logger


def _mcp_log(level: int, message: str, *args: Any, exc_info: bool = False) -> None:
    if not MCP_CLIENT_LOG_ENABLED:
        return
    try:
        _get_mcp_client_logger().log(level, message, *args, exc_info=exc_info)
    except Exception:
        pass


def _mcp_compact(value: Any, max_chars: int = 500) -> str:
    s = re.sub(r"\s+", " ", str(value or "")).strip()
    return s if len(s) <= max_chars else s[:max_chars].rstrip() + "..."


def _new_mcp_call_id(tool_name: str) -> str:
    return f"{tool_name}-{int(time.time() * 1000)}-{random.randint(1000, 9999)}"


# MCP Client

_MCP_SESSIONS: Dict[str, Dict[str, Any]] = {}
_MCP_LOOP: Optional[asyncio.AbstractEventLoop] = None
_MCP_LOOP_THREAD: Optional[threading.Thread] = None
_MCP_LOCK = threading.RLock()
_MCP_CALL_LOCK = threading.RLock()


def _mcp_timeout_for_tool(tool_name: str) -> int:
    if tool_name == "rag_search":
        return MCP_RAG_TOOL_CALL_TIMEOUT_S
    if tool_name == "web_search":
        return MCP_WEB_TOOL_CALL_TIMEOUT_S
    if tool_name == "paper_search":
        return MCP_PAPER_TOOL_CALL_TIMEOUT_S
    return MCP_DEFAULT_TOOL_CALL_TIMEOUT_S


def _mcp_future_timeout_for_tool(tool_name: str) -> int:
    return _mcp_timeout_for_tool(tool_name) + MCP_CLIENT_FUTURE_GRACE_S


def _run_mcp_loop(loop: asyncio.AbstractEventLoop) -> None:
    asyncio.set_event_loop(loop)
    _mcp_log(logging.INFO, "mcp_loop_started")
    loop.run_forever()
    _mcp_log(logging.INFO, "mcp_loop_stopped")


def _ensure_mcp_loop() -> asyncio.AbstractEventLoop:
    """启动并返回 MCP 专用后台事件循环。"""
    global _MCP_LOOP, _MCP_LOOP_THREAD
    with _MCP_LOCK:
        if _MCP_LOOP is not None and _MCP_LOOP.is_running():
            return _MCP_LOOP

        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=_run_mcp_loop, args=(loop,), name="kaigent-mcp-loop", daemon=True)
        thread.start()
        _MCP_LOOP = loop
        _MCP_LOOP_THREAD = thread
        _mcp_log(logging.INFO, "mcp_loop_created thread=%s", thread.name)
        return loop


def _run_coro_in_mcp_loop(coro: Any, timeout_s: Optional[float] = None, call_id: str = "-") -> Any:
    loop = _ensure_mcp_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    _mcp_log(logging.INFO, "call_id=%s future_submitted timeout_s=%s", call_id, timeout_s)
    t0 = time.perf_counter()
    try:
        result = future.result(timeout=timeout_s)
        _mcp_log(logging.INFO, "call_id=%s future_done elapsed_s=%.3f", call_id, time.perf_counter() - t0)
        return result
    except Exception as exc:
        _mcp_log(
            logging.ERROR,
            "call_id=%s future_failed elapsed_s=%.3f error=%s: %s\n%s",
            call_id,
            time.perf_counter() - t0,
            type(exc).__name__,
            exc,
            traceback.format_exc(),
        )
        # 超时后取消 future，避免后台仍在等待同一个已失效调用。server 进程由 cleanup/会话重建处理。
        try:
            future.cancel()
        except Exception:
            pass
        raise


async def _start_mcp_server(tool_name: str) -> Dict[str, Any]:
    """启动单个工具对应的 MCP Server 子进程，并完成 initialize 握手。"""
    from datetime import timedelta

    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    server_name = MCP_TOOL_SERVER_MAP.get(tool_name)
    if not server_name:
        raise ValueError(f"工具 {tool_name} 没有配置对应的 MCP server。")

    server_script = Path(MCP_SERVER_SCRIPT)
    if not server_script.exists():
        raise FileNotFoundError(f"找不到 MCP server 文件：{server_script}")

    timeout_s = _mcp_timeout_for_tool(tool_name)
    _mcp_log(
        logging.INFO,
        "start_mcp_server_begin tool=%s server=%s script=%s timeout_s=%s",
        tool_name,
        server_name,
        server_script,
        timeout_s,
    )
    t0 = time.perf_counter()

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script), server_name],
        env=os.environ.copy(),
    )

    stdio_cm = stdio_client(server_params)
    read, write = await stdio_cm.__aenter__()
    _mcp_log(logging.INFO, "start_mcp_server_stdio_ready tool=%s elapsed_s=%.3f", tool_name, time.perf_counter() - t0)

    session_cm = ClientSession(
        read,
        write,
        read_timeout_seconds=timedelta(seconds=timeout_s),
    )
    session = await session_cm.__aenter__()

    try:
        init_t0 = time.perf_counter()
        await session.initialize()
        _mcp_log(
            logging.INFO,
            "start_mcp_server_initialize_done tool=%s init_elapsed_s=%.3f total_elapsed_s=%.3f",
            tool_name,
            time.perf_counter() - init_t0,
            time.perf_counter() - t0,
        )
    except Exception:
        _mcp_log(logging.ERROR, "start_mcp_server_initialize_failed tool=%s\n%s", tool_name, traceback.format_exc())
        # initialize 失败时必须主动关闭上下文，避免残留子进程。
        try:
            await session_cm.__aexit__(None, None, None)
        finally:
            await stdio_cm.__aexit__(None, None, None)
        raise

    return {
        "tool_name": tool_name,
        "server_name": server_name,
        "stdio_cm": stdio_cm,
        "session_cm": session_cm,
        "session": session,
        "started_at": time.time(),
        "created_elapsed_s": round(time.perf_counter() - t0, 4),
        "call_count": 0,
    }


async def _get_or_create_mcp_session(tool_name: str) -> Dict[str, Any]:
    """懒加载：第一次调用某工具时启动 server，后续复用同一个 stdio 连接。"""
    session_info = _MCP_SESSIONS.get(tool_name)
    if session_info is not None:
        _mcp_log(
            logging.INFO,
            "reuse_mcp_session tool=%s server=%s age_s=%.1f call_count=%s",
            tool_name,
            session_info.get("server_name"),
            time.time() - float(session_info.get("started_at", time.time())),
            session_info.get("call_count", 0),
        )
        return session_info

    _mcp_log(logging.INFO, "create_mcp_session tool=%s", tool_name)
    session_info = await _start_mcp_server(tool_name)
    _MCP_SESSIONS[tool_name] = session_info
    return session_info


def _extract_mcp_result_text(result: Any) -> str:
    """兼容 MCP SDK 返回对象，把 content 中的 text 拼成普通字符串。"""
    content = getattr(result, "content", None)
    if content is None and isinstance(result, dict):
        content = result.get("content")
    if not content:
        return str(result or "")

    parts: List[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if text is None and isinstance(item, dict):
            text = item.get("text")
        if text is not None:
            parts.append(str(text))
        else:
            parts.append(str(item))
    return "\n".join(parts).strip()


async def _execute_tool_mcp_async(tool_name: str, tool_args: Dict[str, Any], call_id: str) -> str:
    from datetime import timedelta

    timeout_s = _mcp_timeout_for_tool(tool_name)
    _mcp_log(logging.INFO, "call_id=%s mcp_async_begin tool=%s timeout_s=%s args=%s", call_id, tool_name, timeout_s, _mcp_compact(tool_args, 800))
    t0 = time.perf_counter()
    session_info = await _get_or_create_mcp_session(tool_name)
    session_info["call_count"] = int(session_info.get("call_count", 0)) + 1
    session = session_info["session"]
    args = dict(tool_args or {})

    try:
        call_t0 = time.perf_counter()
        _mcp_log(logging.INFO, "call_id=%s session_call_tool_start tool=%s session_call_count=%s", call_id, tool_name, session_info.get("call_count"))
        try:
            result = await session.call_tool(
                tool_name,
                args,
                read_timeout_seconds=timedelta(seconds=timeout_s),
            )
        except TypeError:
            # 兼容少数旧版 MCP SDK：call_tool 不支持 read_timeout_seconds 参数。
            _mcp_log(logging.WARNING, "call_id=%s call_tool_no_per_call_timeout_support tool=%s", call_id, tool_name)
            result = await session.call_tool(tool_name, args)

        text = _extract_mcp_result_text(result)
        _mcp_log(
            logging.INFO,
            "call_id=%s session_call_tool_done tool=%s call_elapsed_s=%.3f total_elapsed_s=%.3f result_chars=%s",
            call_id,
            tool_name,
            time.perf_counter() - call_t0,
            time.perf_counter() - t0,
            len(text or ""),
        )
        return text
    except Exception as exc:
        _mcp_log(
            logging.ERROR,
            "call_id=%s session_call_tool_failed tool=%s elapsed_s=%.3f error=%s: %s\n%s",
            call_id,
            tool_name,
            time.perf_counter() - t0,
            type(exc).__name__,
            exc,
            traceback.format_exc(),
        )
        raise


def execute_tool_via_mcp(tool_name: str, tool_args: Dict[str, Any]) -> str:
    """同步包装 MCP 异步调用；Researcher 侧仍然像以前一样同步调用 execute_tool。"""
    call_id = _new_mcp_call_id(tool_name)
    timeout_s = _mcp_future_timeout_for_tool(tool_name)
    # 当前 Agent 工具调用是串行的。这里加锁可以避免同一 stdio session 被多线程同时读写。
    with _MCP_CALL_LOCK:
        _mcp_log(logging.INFO, "call_id=%s execute_tool_via_mcp_begin tool=%s future_timeout_s=%s", call_id, tool_name, timeout_s)
        t0 = time.perf_counter()
        result = str(_run_coro_in_mcp_loop(
            _execute_tool_mcp_async(tool_name, tool_args, call_id),
            timeout_s=timeout_s,
            call_id=call_id,
        ))
        _mcp_log(logging.INFO, "call_id=%s execute_tool_via_mcp_done tool=%s elapsed_s=%.3f result_chars=%s", call_id, tool_name, time.perf_counter() - t0, len(result or ""))
        return result


def _execute_tool_direct(tool_name: str, tool_args: Dict[str, Any]) -> str:
    """保留原来的直接函数调用路径，作为 MCP 调试/失败回退。"""
    try:
        return TOOLS[tool_name].func(**(tool_args or {}))
    except TypeError as exc:
        return f"错误：工具参数不匹配：{exc}"
    except Exception as exc:
        return f"错误：工具执行失败：{type(exc).__name__}: {exc}"


@_trace_function("tool_call", "tool_call")
def execute_tool(tool_name: str, tool_args: Dict[str, Any]) -> str:
    if tool_name not in TOOLS:
        return f"错误：未知工具 {tool_name}。可用工具：{', '.join(TOOLS)}"

    if not MCP_ENABLED:
        return _execute_tool_direct(tool_name, tool_args)

    try:
        return execute_tool_via_mcp(tool_name, tool_args or {})
    except Exception as exc:
        _mcp_log(
            logging.ERROR,
            "execute_tool_mcp_failed_then_fallback tool=%s error=%s: %s\n%s",
            tool_name,
            type(exc).__name__,
            exc,
            traceback.format_exc(),
        )
        sys.stderr.write(f"[MCP WARN] {tool_name} MCP调用失败，回退到直接调用: {type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
        return _execute_tool_direct(tool_name, tool_args)


async def _cleanup_mcp_servers_async() -> None:
    """关闭所有 MCP ClientSession / stdio 上下文，释放 MCP server 子进程。"""
    items = list(_MCP_SESSIONS.items())
    _MCP_SESSIONS.clear()
    _mcp_log(logging.INFO, "cleanup_mcp_servers_begin count=%s", len(items))
    for tool_name, session_info in items:
        session_cm = session_info.get("session_cm")
        stdio_cm = session_info.get("stdio_cm")
        try:
            if session_cm is not None:
                await session_cm.__aexit__(None, None, None)
                _mcp_log(logging.INFO, "cleanup_session_done tool=%s", tool_name)
        except Exception as exc:
            sys.stderr.write(f"[MCP WARN] 关闭 {tool_name} session 失败: {type(exc).__name__}: {exc}\n")
            sys.stderr.flush()
        try:
            if stdio_cm is not None:
                await stdio_cm.__aexit__(None, None, None)
                _mcp_log(logging.INFO, "cleanup_stdio_done tool=%s", tool_name)
        except Exception as exc:
            sys.stderr.write(f"[MCP WARN] 关闭 {tool_name} stdio 失败: {type(exc).__name__}: {exc}\n")
            sys.stderr.flush()


def _cleanup_mcp_servers() -> None:
    """Agent 进程退出时关闭 MCP server 子进程，避免残留 Python 进程。"""
    global _MCP_LOOP, _MCP_LOOP_THREAD
    loop = _MCP_LOOP
    thread = _MCP_LOOP_THREAD
    if loop is None or not loop.is_running():
        return

    try:
        future = asyncio.run_coroutine_threadsafe(_cleanup_mcp_servers_async(), loop)
        future.result(timeout=MCP_SHUTDOWN_TIMEOUT_S)
    except Exception as exc:
        sys.stderr.write(f"[MCP WARN] MCP cleanup 失败: {type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
    finally:
        try:
            loop.call_soon_threadsafe(loop.stop)
        except Exception:
            pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=MCP_SHUTDOWN_TIMEOUT_S)
        _MCP_LOOP = None
        _MCP_LOOP_THREAD = None


atexit.register(_cleanup_mcp_servers)


# ReAct Agent
def build_tool_decision_prompt() -> str:
    return f"""
你是学习研究 Agent 的工具调用决策器。你只需要判断当前用户问题是否需要调用工具，以及第一步更适合调用哪个工具。

【重要时间信息】{current_date_text()}。
当用户问题涉及“最新、目前、当前、版本、发布、价格、政策、API、安装报错”等时效/事实信息时，通常优先考虑 web_search；但如果用户明确是在找“论文/文献/代表性工作/综述”，优先 paper_search。

可用工具：
- rag_search：优先用于知识库内已有论文、书籍、技术文档的内容理解、概念解释、深度学习/研究问题。
- web_search：用于最新动态、当前版本、具体 API 文档、库安装/报错、政策/价格/发布日期等时效或事实敏感问题；也用于知识库明显不可能覆盖的问题。
- paper_search：用于发现论文元信息，例如“有哪些相关论文/推荐论文/代表性工作/重要论文/方向文献/最新论文/综述论文”。只返回标题、作者、年份、引用数和摘要，不返回全文；建议查询词应尽量是短英文核心术语/算法名，不要包含“important papers”等泛词。

请严格输出 JSON，不要输出其它文字：
{{
  "need_tool": true 或 false,
  "tool_name": "rag_search"、"web_search"、"paper_search" 或 "none",
  "reason": "一句话说明为什么需要或不需要工具，不要展开推理过程",
  "query": "如果需要工具，给出面向对应工具的查询；否则为空字符串"
}}

判断规则：
1. 学习目标、论文/书籍/技术文档理解、概念解释、研究问题，默认先用 rag_search。
2. 用户问“有哪些论文/推荐论文/代表性工作/重要论文/相关工作/方向文献/综述论文/最新论文”等论文发现类问题，第一步优先 paper_search。
3. 用户问“最新/目前/当前/版本/API/发布日期/价格/政策/报错”等动态或事实敏感问题，第一步优先 web_search，并在 query 中加入当前年份或月份。
4. 用户问研究/学习类“最新论文、架构进展、方向综述”时：如果重点是找论文列表，优先 paper_search；如果重点是当前业界动态/版本事实，优先 web_search；如果要理解知识库已有材料，优先 rag_search。
5. 普通寒暄、闲聊、自我介绍、询问你是谁/你能做什么、界面使用说明、与知识库和网络信息无关的简单问题，必须不调用工具，tool_name="none"。
6. 如果用户说“请自我介绍一下 / 介绍一下你自己 / 你是谁”，这是让当前 Agent 自我介绍，不是检索任务，必须 need_tool=false。
7. 不要为了显得智能而跳过工具；只要用户问题可能依赖资料，就调用工具。
""".strip()


def parse_tool_decision(raw: str, user_question: str) -> Dict[str, Any]:
    """解析工具调用判断；失败时保守选择调用 rag_search。"""
    text = str(raw or "").strip()
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
        else:
            obj = None

    if not isinstance(obj, dict):
        return {
            "need_tool": True,
            "tool_name": "rag_search",
            "reason": "工具判断输出解析失败，保守使用个人知识库检索。",
            "query": user_question,
            "raw": text,
        }

    need_tool = bool(obj.get("need_tool"))
    tool_name = str(obj.get("tool_name") or ("rag_search" if need_tool else "none")).strip()
    if tool_name not in {"rag_search", "web_search", "paper_search", "none"}:
        tool_name = "rag_search" if need_tool else "none"
    if not need_tool:
        tool_name = "none"
    query = str(obj.get("query") or "").strip() or (user_question if need_tool else "")
    return {
        "need_tool": need_tool,
        "tool_name": tool_name,
        "reason": compact_text(obj.get("reason") or "", 400),
        "query": query,
        "raw": text,
    }


def run_tool_decision(user_question: str, chat_history: List[Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    history_text = format_chat_history(chat_history, max_turns=1)
    messages = [
        {"role": "system", "content": build_tool_decision_prompt()},
        {"role": "user", "content": f"历史对话：\n{history_text or '（无）'}\n\n当前问题：\n{user_question}"},
    ]
    raw = call_agent_llm(messages, temperature=0.0)
    decision = parse_tool_decision(raw, user_question)
    decision["elapsed_s"] = round(time.perf_counter() - t0, 4)
    return decision


def build_direct_answer(user_question: str, chat_history: List[Dict[str, Any]], decision: Dict[str, Any]) -> str:
    """当工具决策认为不需要 RAG 时，直接生成简短答案。"""
    history_text = format_chat_history(chat_history, max_turns=2)
    memory_text, _memory_trace = get_memory_context_for_planner(max_chars=1500)
    messages = [
        {"role": "system", "content": f"你是 KAIgent，一个学习研究助手。{current_date_text()}。当前问题不需要调用外部工具，请直接、简洁、用中文回答；如果用户要求自我介绍，只介绍你的功能和工作方式，不要声称拥有真实个人经历。可以参考长期 Memory，但不要把 Memory 当作外部证据。"},
        {
            "role": "user",
            "content": (
                f"长期记忆/Memory：\n{memory_text}\n\n"
                f"历史对话：\n{history_text or '（无）'}\n\n"
                f"当前问题：\n{user_question}\n\n"
                f"不调用工具的理由：{decision.get('reason', '')}"
            ),
        },
    ]
    raw = call_agent_llm(messages, temperature=0.2)
    return parse_final_answer(raw) or raw.strip()



def quick_direct_answer(user_question: str) -> Optional[str]:
    """极轻量直答保护：明显闲聊/自我介绍不进入 tool_decision、Planner、Researcher。"""
    q = re.sub(r"\s+", "", str(user_question or "").lower())
    if not q:
        return None

    self_intro_patterns = [
        "请自我介绍", "自我介绍一下", "介绍一下你自己", "介绍一下自己",
        "你是谁", "你能做什么", "你有什么功能", "你的功能", "你可以做什么",
    ]
    greetings = {"你好", "您好", "hello", "hi", "嗨", "哈喽"}

    if any(p in q for p in self_intro_patterns):
        return (
            "你好，我是 KAIgent，一个面向学习和研究场景的 Agent 助手。\n\n"
            "我现在的主要能力是：\n"
            "1. 通过 RAG 检索你的本地 KAIStudy 知识库，回答已有资料中的概念、论文和技术文档问题；\n"
            "2. 通过 Bocha Web Search 查询最新动态、版本/API/报错等时效信息；\n"
            "3. 通过 Semantic Scholar Paper Search 检索论文元信息，辅助做论文推荐、代表性工作梳理和方向调研；\n"
            "4. 在 Step4 架构下，我会用 Planner 拆解任务、Researcher 执行检索、Synthesizer 整合答案。\n\n"
            "对于普通闲聊或系统介绍类问题，我会直接回答；只有确实需要资料支撑时，才会进入检索流程。"
        )

    if q in greetings:
        return "你好，我是 KAIgent。你可以直接问我知识库内容、论文推荐、技术概念解释、需要联网核验的最新信息，也可以让我基于长期 Memory 延续之前的学习上下文。"

    return None


def build_system_prompt() -> str:
    return f"""
你是一个学习研究助手，帮助用户理解复杂概念、阅读论文、整理知识。

【重要时间信息】{current_date_text()}。
回答“最新、目前、当前、版本、发布、API、价格、政策、最近进展”等时效或事实敏感问题时：
- 必须基于当前系统时间理解“最新/目前”的含义；
- 必须特别甄别检索结果的发布日期、更新时间、来源类型；
- 优先相信官方文档、官网公告、发布说明、学术/代码/机构来源；
- 对博客、转载、社区内容要降低权重；
- 如果多个来源冲突，以“源头官方优先、日期更新优先、独立来源更多优先”的顺序判断；
- 不要陷入“唯官方论”：如果多个近期、互不相关、非低质来源一致指向同一版本/事实，应承认这是强参考，但必须标注“非源头官网直证”；
- 如果没有足够权威或多源共识，不要给出绝对结论，要明确说明不确定性。

你有以下工具可以使用：
- rag_search(query: str)：在用户的个人知识库中检索相关内容，知识库包含用户精读过的论文、书籍和技术文档。
- web_search(query: str)：搜索网络内容，适用于最新动态、当前版本、具体 API 文档、工具安装/报错、知识库没有覆盖的问题。注意：web_search 只对你给出的 query 做一次 Bocha 请求；是否二次检索、换关键词、做版本证伪，必须由你在 Thought 层决定。
- paper_search(query: str)：使用 Semantic Scholar 检索论文元信息，适用于“有哪些相关论文/推荐论文/代表性工作/重要论文/方向文献/最新论文/综述论文”。只返回标题、作者、年份、引用数、venue 和摘要，不返回全文。

你必须按照以下格式输出，每次只输出一个动作。Thought 只写可展示的简短核验摘要，不要展开私密推理：
Thought:
1. 目标：我现在要核验/检索什么？
2. 证据检查：如果已有 Observation，我看到的关键证据是什么时间、什么来源类型、是否有官网/官方文档/发布说明？如果证据早于当前系统时间半年以上，默认视为可能过时。
3. 下一步：我接下来调用哪个工具，或者是否已经满足回答条件？
Action: rag_search("具体的检索查询")

或者：
Thought:
1. 目标：我现在要核验/检索什么？
2. 证据检查：如果已有 Observation，检查是否存在近45天内权威/官方直接证据；带有🚨/⚠️过期标签的结果不能作为最新结论。
3. 下一步：我接下来调用 web_search。查询词必须短而准；时效问题优先加入当前年份/月、官方、发布说明、文档、release notes、changelog 等限定词。
Action: web_search("具体的网络搜索查询")

或者：
Thought:
1. 目标：我需要发现哪些论文/代表性工作？
2. 证据检查：如果已有 Observation，判断 Semantic Scholar 返回的是论文元信息还是全文；不要把摘要当作全文证据。
3. 下一步：我接下来调用 paper_search，查询词应优先使用英文关键词、核心方法名或研究方向。
Action: paper_search("具体的论文检索查询")

或者当你有足够且最新/权威的信息时：
Final Answer: [结构化的最终答案]

工具使用策略：
1. rag_search 适用于需要深度理解的概念、已知论文内容、用户知识库里应该有的内容。
2. paper_search 适用于论文发现：相关论文、推荐论文、代表性工作、重要论文、方向文献、最新论文、综述论文。paper_search 只给元信息，不负责全文理解。
3. web_search 适用于最新动态、当前版本、具体 API 文档、安装/报错、发布日期、价格、政策、官方用法等时效或事实敏感问题。
4. 如果 paper_search 返回论文列表后，用户要“解释/精读/比较某篇论文内容”，优先 rag_search 检查个人知识库是否已有全文/笔记；没有再用 web_search 查网页或官方页面。
5. 如果 rag_search 返回“未找到相关内容”或明显证据不足，应该补充 web_search。
6. web_search 每次只查一次。若 Observation 提示“缺少官方/发布说明直接证据”或“未看到近45天权威证据”，你必须自己决定是否二次 web_search；不要误以为工具已经自动补召回。
7. 【防偷懒纪律】：如果用户询问“最新/目前/当前/最新模型/最新进展”，且第一次 web_search 返回的结果大多是几个月前、时间未知、带有🚨/⚠️过期标签，或缺少源头/多源证据，你不能直接给强结论；最多再做 1-2 次更精确 web_search，加入当前年份/月、近30天、官方、正式发布、release notes、changelog/API docs 等限定词。
8. 【防第三方误导纪律】：如果 Observation 中最强证据来自云服务商、模型平台、新闻转载或社区，而不是源头开发者官网/官方文档/发布说明，你必须把它视为“平台支持/迁移状态”。但如果多个独立近期来源形成版本共识，不能简单否认，只能按证据级别表述。
9. 【版本递增证伪纪律】：如果 Observation 中出现某个版本号并被称为最新，你应主动搜索是否存在更高版本或官方 API/Release Notes。注意：工具不会自动做版本探测，这一步必须由你用新的 web_search Action 完成。
10. 【证据分级纪律】：A 级是源头官网/官方文档/代码仓库；B 级是多个独立近期非低质来源的一致共识；C 级是单一第三方平台/云厂商公告。A 可以确定表述；B 可以强参考表述但要说明非官网直证；C 只能说明该平台状态。
11. 【防卡死纪律】：同一问题最多调用 3 次 web_search。达到上限仍证据不足时，停止搜索并给出带不确定性的答案，不要继续循环。
12. 不要一开始就同时调用两个工具；先用最合适的一个。必要时再第二轮调用另一个或改写查询.

规则：
1. 每次 Action 之后等待 Observation，不要自己编造 Observation。
2. 同一个工具+同一个查询不要重复调用超过 2 次。
3. 优先基于工具 Observation 回答；如果知识库和网络都没有相关内容，在 Final Answer 里说明。
4. 最终答案用中文，结构清晰，适合学习研究场景；可以包含“核心结论/关键要点/依据来源/不足”。
5. 对最新/事实型问题，必须说明依据来源类型和日期；没有权威来源时，必须降低语气确定性。
6. 对论文推荐/论文发现类问题，必须说明 paper_search 只基于 Semantic Scholar 元信息；推荐时优先列出标题、作者、年份、引用数、摘要要点和适合阅读的理由。
7. 如果 Observation 中出现【动态核验指令】或“质量提示”，它优先于普通搜索结果摘要；必须严格遵守。
8. 只输出 Thought+Action 或 Final Answer，不要输出其它格式。
""".strip()


def format_chat_history(chat_history: List[Dict[str, Any]], max_turns: int = AGENT_MAX_HISTORY_TURNS) -> str:
    rows: List[str] = []
    visible = [m for m in chat_history if m.get("role") in {"user", "assistant"}]
    for msg in visible[-max_turns * 2:]:
        role = "用户" if msg.get("role") == "user" else "助手"
        content = str(msg.get("content") or "")
        rows.append(f"{role}: {compact_text(content, 1000)}")
    return "\n".join(rows)


def get_memory_context_for_planner(max_chars: int = 2200) -> Tuple[str, Dict[str, Any]]:
    """读取长期 Memory 并格式化给 Planner 使用；失败时返回空记忆，不中断主流程。"""
    if load_memory is None or format_memory_for_prompt is None:
        return "（Memory 工具未启用）", {"enabled": False}
    try:
        mem = load_memory()
        return format_memory_for_prompt(mem, max_chars=max_chars), {
            "enabled": True,
            "path": str(getattr(__import__("agent.memory", fromlist=["get_memory_path"]), "get_memory_path")()),
            "updated_at": mem.get("metadata", {}).get("updated_at", ""),
            "last_update_status": mem.get("metadata", {}).get("last_update_status", ""),
        }
    except Exception as exc:
        return "（Memory 读取失败，本轮按无记忆处理）", {"enabled": False, "error": str(exc)}


def schedule_memory_update_after_answer(user_question: str, final_answer: str) -> Dict[str, Any]:
    """Synthesizer/直接回答完成后异步更新 Memory；不阻塞答案返回。"""
    if update_memory_from_session_async is None:
        return {"scheduled": False, "reason": "memory_tool_disabled"}
    try:
        return update_memory_from_session_async(
            question=user_question,
            answer=final_answer,
            llm_call=call_agent_llm,
        )
    except Exception as exc:
        return {"scheduled": False, "error": str(exc)}


def _compress_paper_observation_for_final(obs: str, max_chars: int = AGENT_FINAL_PAPER_OBS_MAX_CHARS) -> str:
    """针对 Semantic Scholar / paper_search 的 Observation 做结构化压缩，保留论文条目但截断长摘要和调用日志。"""
    lines = str(obs or "").splitlines()
    kept: List[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        # 保留总体信息
        if line.startswith((
            "Semantic Scholar Paper Search", "- 查询", "- 展示论文数", "- 使用接口", "- 工具边界",
            "未找到相关论文", "- 建议",
        )):
            kept.append(line)
            continue
        # 保留每篇论文的核心元信息
        if re.match(r"^\[论文\d+\]", line):
            kept.append(line)
            continue
        if line.startswith(("作者:", "年份:", "发表:", "关键词:", "链接:")):
            kept.append(compact_text(line, 260))
            continue
        if line.startswith("摘要:"):
            kept.append("摘要: " + compact_text(line.replace("摘要:", "", 1).strip(), 240))
            continue
        # 不保留调用日志细节，Final Answer 用不到。

    compressed = "\n".join(kept).strip()
    if not compressed:
        compressed = compact_text(obs, max_chars)
    return compact_text(compressed, max_chars)


def _compress_generic_observation_for_final(obs: str, max_chars: int = AGENT_FINAL_OBS_MAX_CHARS) -> str:
    """通用 Observation 压缩：保留开头核心证据，去掉超长正文。"""
    obs = str(obs or "").strip()
    if not obs:
        return "（空 Observation）"
    return compact_text(obs, max_chars)


def compress_observation_for_final(obs: str) -> str:
    """按工具类型压缩 Observation，减少最终生成阶段输入 token。"""
    obs = str(obs or "")
    lower = obs.lower()
    if "semantic scholar paper search" in lower or "aminer paper search" in lower or "[论文" in obs or "paper_search" in lower:
        return _compress_paper_observation_for_final(obs)
    return _compress_generic_observation_for_final(obs)


def compress_scratchpad_for_final(scratchpad: List[str]) -> str:
    """把完整 scratchpad 压缩成最终回答/后续判断所需的证据摘要。"""
    if not scratchpad:
        return "（暂无）"

    compressed_entries: List[str] = []
    for entry in scratchpad:
        entry = str(entry or "").strip()
        if not entry:
            continue
        if "Observation:" not in entry:
            compressed_entries.append(compact_text(entry, 1000))
            continue

        before, obs = entry.split("Observation:", 1)
        before = compact_text(before.strip(), 1200)
        obs_summary = compress_observation_for_final(obs.strip())
        compressed_entries.append(
            f"{before}\nObservation Summary: {obs_summary}\n...(完整 Observation 已压缩，仅用于降低最终生成延迟)"
        )
    return "\n\n".join(compressed_entries) if compressed_entries else "（暂无）"

def build_react_messages(
    user_question: str,
    chat_history: List[Dict[str, Any]],
    scratchpad: List[str],
    compress_for_final: bool = False,
) -> List[Dict[str, str]]:
    history_text = format_chat_history(chat_history)
    if compress_for_final:
        scratch_text = compress_scratchpad_for_final(scratchpad)
        process_title = "当前 ReAct 过程（已压缩为证据摘要，优先用于生成 Final Answer）："
        next_instruction = "请优先基于上面的 Observation Summary 输出 Final Answer。只有证据明显不足时，才继续输出 Action。"
    else:
        scratch_text = "\n\n".join(scratchpad) if scratchpad else "（暂无）"
        process_title = "当前 ReAct 过程："
        next_instruction = "请继续下一步。若已经有足够信息，请输出 Final Answer。"

    user_content = f"""
历史对话：
{history_text if history_text else '（无）'}

当前用户问题：
{user_question}

{process_title}
{scratch_text}

{next_instruction}
""".strip()
    return [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": user_content},
    ]


def parse_final_answer(raw: str) -> Optional[str]:
    m = re.search(r"Final\s*Answer\s*:\s*(.*)", raw, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    return m.group(1).strip() or raw.strip()


def _parse_action_args(arg_text: str) -> Dict[str, Any]:
    arg_text = str(arg_text or "").strip()
    if not arg_text:
        return {"query": ""}

    # rag_search("xxx") / rag_search('xxx')
    try:
        parsed = ast.literal_eval(arg_text)
        if isinstance(parsed, str):
            return {"query": parsed}
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # query="xxx" / query='xxx'
    m = re.search(r"query\s*=\s*([\"'])(.*?)\1", arg_text, flags=re.DOTALL)
    if m:
        return {"query": m.group(2)}

    # {"query": "xxx"}
    try:
        obj = json.loads(arg_text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    return {"query": arg_text.strip().strip("\"'")}


def parse_action(raw: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    # 标准格式：Action: rag_search("...")
    m = re.search(r"Action\s*:\s*([a-zA-Z_][\w]*)\s*\((.*)\)\s*$", raw, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip(), _parse_action_args(m.group(2))

    # 兼容格式：Action: rag_search\nAction Input: xxx
    m2 = re.search(r"Action\s*:\s*([a-zA-Z_][\w]*)", raw, flags=re.IGNORECASE)
    if m2:
        tool = m2.group(1).strip()
        im = re.search(r"Action\s*Input\s*:\s*(.*)", raw, flags=re.IGNORECASE | re.DOTALL)
        if im:
            return tool, _parse_action_args(im.group(1).strip())
    return None


def extract_thought(raw: str) -> str:
    m = re.search(r"Thought\s*:\s*(.*?)(?:\n\s*Action\s*:|\n\s*Final\s*Answer\s*:|$)", raw, flags=re.IGNORECASE | re.DOTALL)
    return compact_text(m.group(1).strip(), 800) if m else ""


def build_fallback_answer(user_question: str, scratchpad: List[str]) -> str:
    scratch_text = "\n\n".join(scratchpad)
    messages = [
        {"role": "system", "content": build_system_prompt()},
        {
            "role": "user",
            "content": (
                "ReAct 已达到最大循环次数。请严格基于下面已有 Observation 输出 Final Answer。\n\n"
                f"用户问题：{user_question}\n\n"
                f"已有过程：\n{scratch_text}"
            ),
        },
    ]
    try:
        raw = call_agent_llm(messages, temperature=0.2)
        return parse_final_answer(raw) or raw.strip()
    except Exception:
        return "已经达到最大思考轮次，但没有形成稳定答案。请检查知识库是否包含该问题的相关内容，或缩小问题范围后重试。"


# Planner Agent：只负责任务拆解，不调用工具
def _extract_json_array(text: str) -> Optional[List[Any]]:
    """从 LLM 输出中提取 JSON 数组；兼容 ```json ... ``` 包裹。"""
    raw = str(text or "").strip()
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE).strip()
    raw = re.sub(r"\s*```$", "", raw).strip()
    candidates = [raw]
    m = re.search(r"(\[.*\])", raw, flags=re.DOTALL)
    if m:
        candidates.insert(0, m.group(1))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, list):
                return obj
        except Exception:
            continue
    return None


def _normalize_task_plan(obj: Any, user_question: str) -> List[Dict[str, Any]]:
    """校验并规范 Planner 输出，失败时回退为一个安全子任务。"""
    tasks: List[Dict[str, Any]] = []
    allowed_tools = {"rag_search", "web_search", "paper_search", "none"}
    if isinstance(obj, list):
        for idx, item in enumerate(obj[:PLANNER_MAX_TASKS], 1):
            if not isinstance(item, dict):
                continue
            desc = compact_text(item.get("description") or item.get("task") or item.get("query") or "", 500).strip()
            if not desc:
                continue
            tool = str(item.get("suggested_tool") or item.get("tool") or "rag_search").strip()
            if tool not in allowed_tools:
                tool = "rag_search"
            depends = item.get("depends_on") or []
            if not isinstance(depends, list):
                depends = []
            cleaned_depends: List[int] = []
            for d in depends:
                try:
                    d_int = int(d)
                    if d_int >= 1 and d_int < idx:
                        cleaned_depends.append(d_int)
                except Exception:
                    continue
            tasks.append({
                "task_id": len(tasks) + 1,
                "description": desc,
                "suggested_tool": tool,
                "depends_on": cleaned_depends,
            })

    if not tasks:
        # 回退逻辑：沿用原来的工具判断，让分层架构仍能端到端跑通。
        try:
            decision = run_tool_decision(user_question, [])
            tool = str(decision.get("tool_name") or "rag_search").strip()
            if tool not in allowed_tools:
                tool = "rag_search"
            desc = compact_text(decision.get("query") or user_question, 500)
        except Exception:
            tool = "rag_search"
            desc = compact_text(user_question, 500)
        tasks = [{"task_id": 1, "description": desc, "suggested_tool": tool, "depends_on": []}]

    # 简单问题不要强行扩成 2-4 个。Planner 如果给出 1 个任务就保留。
    return tasks[:PLANNER_MAX_TASKS]


def build_planner_prompt() -> str:
    return f"""
你是 Planner Agent，只负责任务规划，不调用任何工具，不生成最终答案。

【当前时间】{current_date_text()}

你需要把用户的学习/研究问题拆成 1-4 个有序的信息检索子任务。
简单问题只拆 1 个任务；复杂比较、综述、论文推荐类问题可以拆 2-4 个任务。不要为了凑数量过度拆分。
如果用户问题是闲聊、自我介绍、询问你是谁/你能做什么、系统使用说明，或完全不需要检索，请输出 1 个 suggested_tool 为 "none" 的任务。
论文发现类任务要适配 Semantic Scholar 的关键词检索：description 应尽量使用具体英文术语、算法名、方法名或经典路径；避免把“重要论文/代表性文献/有哪些/推荐”这类宽泛修饰词写进检索描述。
复杂学术问题可以拆成 2 个左右具体技术路径的检索任务，例如分别围绕“RLHF language models”“preference optimization”“Transformer attention”“vision transformer”等核心术语检索；但不要凭空枚举无关方向。

【Memory 使用原则】
- 你会收到一段“长期记忆/Memory”。它只用于辅助规划，不是必须检索的证据。
- 如果 Memory 显示用户已有项目背景、偏好或已学概念，规划时要贴合这些背景，避免重复安排无必要的基础检索。
- 如果当前问题明显指向 Memory 中的待解决问题或研究方向，可以优先围绕该方向规划检索。
- 不要因为 Memory 存在就强行调用工具；闲聊、简单自我介绍和系统能力说明仍然输出 none。

可建议的工具：
- rag_search：用户个人知识库检索，适合概念理解、已有论文/书籍/技术文档内容。
- web_search：网络搜索，适合最新动态、API、版本、安装报错、当前事实。
- paper_search：Semantic Scholar 论文检索，适合相关论文、代表性工作、综述论文、重要论文推荐。
- none：不需要检索，适合闲聊、自我介绍、系统能力说明、简单直接回答。

输出要求：
1. 严格输出 JSON 数组，不要输出 Markdown，不要解释。
2. 每个对象必须包含 task_id、description、suggested_tool、depends_on。
3. suggested_tool 只能从 rag_search / web_search / paper_search / none 中选择。
4. description 要具体到 Researcher 可以直接拿去检索。
5. depends_on 只填写前面任务的 task_id；没有依赖就填 []。
6. 对不需要检索的问题，严格输出：[{{"task_id": 0, "description": "直接回答，无需检索", "suggested_tool": "none", "depends_on": []}}]。

示例：
[
  {{"task_id": 1, "description": "检索 Transformer 自注意力机制的计算原理", "suggested_tool": "rag_search", "depends_on": []}},
  {{"task_id": 2, "description": "检索 Mamba 架构的核心机制和适用场景", "suggested_tool": "rag_search", "depends_on": []}},
  {{"task_id": 3, "description": "比较 Transformer 与 Mamba 在长序列建模中的优缺点", "suggested_tool": "web_search", "depends_on": [1, 2]}}
]
""".strip()


@_trace_function("planner", "planner")
def run_planner(user_question: str, chat_history: Optional[List[Dict[str, Any]]] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Planner：一次 LLM 调用，输出规范化后的任务列表和 trace。"""
    t0 = time.perf_counter()
    history_text = format_chat_history(chat_history or [], max_turns=1)
    memory_text, memory_trace = get_memory_context_for_planner()
    messages = [
        {"role": "system", "content": build_planner_prompt()},
        {
            "role": "user",
            "content": (
                f"长期记忆/Memory：\n{memory_text}\n\n"
                f"历史对话：\n{history_text or '（无）'}\n\n"
                f"当前用户问题：\n{user_question}"
            ),
        },
    ]
    raw = ""
    try:
        raw = call_agent_llm(messages, temperature=0.0)
        plan_obj = _extract_json_array(raw)
        plan = _normalize_task_plan(plan_obj, user_question)
        error = ""
    except Exception as exc:
        plan = _normalize_task_plan(None, user_question)
        error = f"Planner 失败，已使用回退计划：{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - t0
    trace = {
        "raw": raw,
        "plan": plan,
        "error": error,
        "elapsed_s": round(elapsed, 4),
        "memory_context": memory_text,
        "memory": memory_trace,
    }
    return plan, trace

# Researcher Agent：对每个子任务运行轻量 ReAct，负责调用工具和产出任务结果
def build_researcher_prompt(task: Dict[str, Any]) -> str:
    return f"""
你是 Researcher Agent，只负责完成一个检索子任务。你可以调用工具，但不要写最终综合答案。

【当前时间】{current_date_text()}

当前子任务：
- task_id: {task.get('task_id')}
- description: {task.get('description')}
- Planner 建议工具: {task.get('suggested_tool')}

可用工具：
- rag_search(query: str)：个人知识库检索，适合深入概念、论文/书籍/技术文档内容。
- web_search(query: str)：单次 Bocha 联网搜索，适合最新动态、API、版本、官方文档、事实核验。
- paper_search(query: str)：Semantic Scholar 论文检索，只返回论文元信息，适合论文发现/推荐/代表性工作。

输出格式只能二选一：
1. 需要继续检索时：
Thought: [简短说明缺什么证据]
Action: tool_name("query")

2. 当前子任务证据已经足够时：
Task Result: [用中文总结本任务检索到的核心信息，必须说明来源类型/工具名；如果证据不足要明确写出不足]

规则：
- 每个子任务最多做少量检索，不要循环搜索。
- 如果已有 Observation 足够，直接输出 Task Result。
- 不要输出 Final Answer；最终整合由 Synthesizer 完成。
- 论文类任务优先 paper_search；最新/版本/API 类任务优先 web_search；知识库概念类任务优先 rag_search。
- 调用 paper_search 时，Action 查询词必须尽量是短英文关键词、具体算法名或方法名；不要把“重要/代表性/有哪些/论文/papers/literature/important”等任务词放进查询。
- 论文类 Task Result 必须保留 paper_search 返回的【原始英文论文标题】，用《》包裹；绝对不要把英文标题翻译、意译或改写成中文描述。
- 论文类 Task Result 尽量按“《原始英文标题》 (年份) - 发表期刊/会议；作者：...；核心贡献：...”的形式总结，缺失年份/会议时写“未知”。
""".strip()


def build_researcher_messages(
    user_question: str,
    task: Dict[str, Any],
    chat_history: List[Dict[str, Any]],
    scratchpad: List[str],
    previous_results: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, str]]:
    history_text = format_chat_history(chat_history, max_turns=1)
    prev_text = ""
    if previous_results:
        rows = []
        for r in previous_results[-4:]:
            rows.append(
                f"任务{r.get('task_id')}：{r.get('description')}\n结果摘要：{compact_text(r.get('result'), 1200)}"
            )
        prev_text = "\n\n".join(rows)
    scratch_text = compress_scratchpad_for_final(scratchpad) if scratchpad else "（暂无）"
    user_content = f"""
原始用户问题：
{user_question}

历史对话：
{history_text or '（无）'}

已完成子任务结果：
{prev_text or '（无）'}

当前子任务：
{json.dumps(_jsonable(task), ensure_ascii=False, indent=2)}

当前子任务 ReAct 过程（Observation 已压缩）：
{scratch_text}

请继续完成当前子任务。若证据足够，输出 Task Result；否则输出 Thought + Action。
""".strip()
    return [
        {"role": "system", "content": build_researcher_prompt(task)},
        {"role": "user", "content": user_content},
    ]


def parse_task_result(raw: str) -> Optional[str]:
    m = re.search(r"Task\s*Result\s*:\s*(.*)", str(raw or ""), flags=re.IGNORECASE | re.DOTALL)
    if not m:
        # 兼容模型误写 Final Answer。
        return parse_final_answer(raw)
    return m.group(1).strip() or str(raw or "").strip()


def _researcher_fallback_result(task: Dict[str, Any], scratchpad: List[str]) -> str:
    """不再追加长 LLM 调用，直接基于压缩 Observation 给出任务结果，降低卡死风险。"""
    compressed = compress_scratchpad_for_final(scratchpad)
    if not scratchpad:
        return f"任务未获得有效检索结果：{task.get('description')}"
    return (
        f"本任务未在限定轮次内形成标准 Task Result。以下为已获得的压缩证据，可供 Synthesizer 使用：\n"
        f"{compact_text(compressed, RESEARCHER_RESULT_MAX_CHARS)}"
    )


def _extract_paper_evidence_from_scratchpad(scratchpad: List[str], max_chars: int = 2200) -> str:
    """从 Researcher scratchpad 中提取 paper_search 原始论文元信息，保证标题/年份不被任务总结改写。"""
    blocks: List[str] = []
    for entry in scratchpad or []:
        text = str(entry or "")
        if "Observation:" not in text:
            continue
        _, obs = text.split("Observation:", 1)
        obs = obs.strip()
        lower = obs.lower()
        if "semantic scholar paper search" in lower or "[论文" in obs or "paper_search" in lower:
            blocks.append(_compress_paper_observation_for_final(obs, max_chars=max_chars))
    return compact_text("\n\n".join([b for b in blocks if b]).strip(), max_chars)


def run_researcher(
    task: Dict[str, Any],
    user_question: str,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    previous_results: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Researcher：对单个子任务执行工具检索，返回 task_result 和 trace。"""
    task_t0 = time.perf_counter()
    scratchpad: List[str] = []
    steps: List[Dict[str, Any]] = []
    tool_call_counts: Dict[Tuple[str, str], int] = {}
    executed_calls = 0
    result = ""
    finish_reason = ""

    suggested_tool = str(task.get("suggested_tool") or "rag_search").strip()
    if suggested_tool not in TOOLS:
        suggested_tool = "rag_search"
    suggested_query = str(task.get("description") or user_question).strip()

    # Researcher 不预先执行 Planner 建议工具；所有工具调用必须由本函数的 ReAct LLM 输出 Action 后触发。
    for iteration in range(1, RESEARCHER_MAX_ITERATIONS + 1):
        llm_t0 = time.perf_counter()
        try:
            messages = build_researcher_messages(
                user_question=user_question,
                task=task,
                chat_history=chat_history or [],
                scratchpad=scratchpad,
                previous_results=previous_results or [],
            )
            raw = call_agent_llm(messages, temperature=0.1)
            llm_elapsed = time.perf_counter() - llm_t0
        except Exception as exc:
            llm_elapsed = time.perf_counter() - llm_t0
            steps.append({
                "iteration": iteration,
                "kind": "research_llm_error",
                "thought": f"Researcher LLM 调用失败：{type(exc).__name__}: {exc}",
                "llm_elapsed_s": round(llm_elapsed, 4),
            })
            finish_reason = "research_llm_error_fallback"
            break

        maybe_result = parse_task_result(raw)
        if maybe_result is not None:
            result = compact_text(maybe_result, RESEARCHER_RESULT_MAX_CHARS)
            finish_reason = "task_result"
            steps.append({
                "iteration": iteration,
                "kind": "research_task_result",
                "raw": raw,
                "thought": extract_thought(raw),
                "task_result": result,
                "llm_elapsed_s": round(llm_elapsed, 4),
            })
            break

        action = parse_action(raw)
        if action is None:
            observation = "格式错误：Researcher 未输出 Action 或 Task Result。请基于已有 Observation 输出 Task Result。"
            scratchpad.append(f"{raw}\nObservation: {observation}")
            steps.append({
                "iteration": iteration,
                "kind": "research_parse_error",
                "raw": raw,
                "thought": extract_thought(raw),
                "observation": observation,
                "llm_elapsed_s": round(llm_elapsed, 4),
            })
            continue

        tool_name, tool_args = action
        query = str(tool_args.get("query") or suggested_query or user_question).strip()
        tool_args["query"] = query
        key = (tool_name, query)
        tool_call_counts[key] = tool_call_counts.get(key, 0) + 1
        tool_t0 = time.perf_counter()
        if executed_calls >= RESEARCHER_MAX_TOOL_CALLS_PER_TASK:
            observation = (
                f"当前子任务工具调用次数已达到上限 {RESEARCHER_MAX_TOOL_CALLS_PER_TASK}。"
                "请基于已有 Observation 输出 Task Result，并说明证据不足处。"
            )
        elif tool_call_counts[key] > 1:
            observation = f"同一子任务内重复调用相同查询已跳过：{tool_name}({query})"
        else:
            executed_calls += 1
            observation = execute_tool(tool_name, tool_args)
        tool_elapsed = time.perf_counter() - tool_t0
        scratchpad.append(f"{raw}\nObservation: {compact_text(observation, 12000)}")
        steps.append({
            "iteration": iteration,
            "kind": "research_action",
            "raw": raw,
            "thought": extract_thought(raw),
            "action": {"tool": tool_name, "args": _jsonable(tool_args)},
            "observation": compact_text(observation, 7000),
            "llm_elapsed_s": round(llm_elapsed, 4),
            "tool_elapsed_s": round(tool_elapsed, 4),
        })

    if not result:
        result = _researcher_fallback_result(task, scratchpad)
        if not finish_reason:
            finish_reason = "max_iterations_fallback"

    paper_evidence = _extract_paper_evidence_from_scratchpad(scratchpad)
    if paper_evidence:
        result = compact_text(
            f"【paper_search 原始论文元信息摘要：请优先保留以下英文标题/年份/作者】\n{paper_evidence}\n\n"
            f"【Researcher 任务总结】\n{result}",
            RESEARCHER_RESULT_MAX_CHARS,
        )

    task_result = {
        "task_id": task.get("task_id"),
        "description": task.get("description"),
        "suggested_tool": suggested_tool,
        "depends_on": task.get("depends_on") or [],
        "result": result,
    }
    trace = {
        "task": _jsonable(task),
        "steps": steps,
        "result": result,
        "finish_reason": finish_reason,
        "elapsed_s": round(time.perf_counter() - task_t0, 4),
    }
    return task_result, trace


# Synthesizer Agent：整合所有 Researcher 结果，不调用工具
def build_synthesizer_prompt() -> str:
    info = get_current_datetime_info()
    return f"""
你是 KAIgent 的 Synthesizer Agent，负责把 Planner 的任务和 Researcher 的检索结果整合为最终答案。
当前系统时间：{info['cn']}。

要求：
1. 直接回答用户原问题，不要说自己只是某个 Agent，除非用户问系统架构。
2. 只基于给定检索结果和必要常识组织答案；证据不足时明确说明不足，不要编造。
3. 【关于论文标题】：对于英文论文，必须在正文中完整保留其【原始英文标题】（使用双书名号《》包裹），绝对不能翻译、意译或改写为中文描述。
4. 【标准文献格式】：展示论文推荐类解答时，每个文献必须以结构化的标准列表形式呈现，清晰标出：
   - 《原始英文标题》 (年份) - 发表期刊/会议（如有）
   - 作者：第一作者及合作者
   - 核心贡献：1-2 句说明推荐理由。
5. 如果 Researcher 结果中包含“paper_search 原始论文元信息摘要”，论文标题、年份、作者、发表来源必须优先从该摘要中提取，不要只根据中文任务总结重写标题。
6. 说明 paper_search 只提供元信息和摘要，未阅读全文。对时效类问题注意来源日期。
7. 输出结构尽量简洁：核心答案、关键要点、信息来源/不足。
""".strip()

def _format_task_results_for_synthesis(task_results: List[Dict[str, Any]]) -> str:
    rows: List[str] = []
    total = 0
    for item in task_results:
        result = compact_text(item.get("result"), SYNTHESIZER_TASK_RESULT_MAX_CHARS)
        block = (
            f"[Task {item.get('task_id')}] {item.get('description')}\n"
            f"建议/主要工具：{item.get('suggested_tool')}\n"
            f"结果：\n{result}"
        )
        if total + len(block) > SYNTHESIZER_TOTAL_CONTEXT_CHARS:
            remain = max(800, SYNTHESIZER_TOTAL_CONTEXT_CHARS - total)
            rows.append(compact_text(block, remain))
            break
        rows.append(block)
        total += len(block)
    return "\n\n".join(rows) if rows else "（无有效子任务结果）"


@_trace_function("synthesizer", "synthesizer")
def run_synthesizer(
    user_question: str,
    plan: List[Dict[str, Any]],
    task_results: List[Dict[str, Any]],
    chat_history: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[str, Any]]:
    t0 = time.perf_counter()
    history_text = format_chat_history(chat_history or [], max_turns=1)
    results_text = _format_task_results_for_synthesis(task_results)
    messages = [
        {"role": "system", "content": build_synthesizer_prompt()},
        {
            "role": "user",
            "content": (
                f"历史对话：\n{history_text or '（无）'}\n\n"
                f"原始用户问题：\n{user_question}\n\n"
                f"Planner 任务计划：\n{json.dumps(_jsonable(plan), ensure_ascii=False, indent=2)}\n\n"
                f"Researcher 子任务结果：\n{results_text}\n\n"
                "请生成最终答案。"
            ),
        },
    ]
    raw = ""
    try:
        raw = call_agent_llm(messages, temperature=0.2)
        answer = parse_final_answer(raw) or raw.strip()
        error = ""
    except Exception as exc:
        error = f"Synthesizer 失败，已回退为子任务摘要：{type(exc).__name__}: {exc}"
        answer = (
            "## 核心答案\n"
            "最终整合模型调用失败，下面先给出各子任务的检索结果摘要，便于人工判断。\n\n"
            "## 子任务结果\n" + results_text + "\n\n"
            "## 不足\n" + error
        )
    elapsed = time.perf_counter() - t0
    trace = {
        "raw": raw,
        "input_summary": compact_text(results_text, 5000),
        "answer": answer,
        "error": error,
        "elapsed_s": round(elapsed, 4),
    }
    return answer, trace


# 主入口：串联 Planner -> Researcher -> Synthesizer
@_trace_function("agent_run", "agent_run")
def run_agent(user_question: str, chat_history: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """
    运行 Step 4 三层分离 Agent。

    新增前置轻量判断：闲聊/自我介绍/系统说明等不需要资料的问题，不进入
    Planner -> Researcher -> Synthesizer 三层流水线，避免误调用 RAG 和冷启动。
    """
    total_t0 = time.perf_counter()
    question = str(user_question or "").strip()
    if not question:
        return "请输入有效问题。", list(chat_history or [])

    updated_history = list(chat_history or [])
    if not (updated_history and updated_history[-1].get("role") == "user" and str(updated_history[-1].get("content") or "").strip() == question):
        updated_history.append({"role": "user", "content": question})

    trace: Dict[str, Any] = {
        "agent": "hierarchical_planner_researcher_synthesizer",
        "model": AGENT_LLM_MODEL,
        "tools": list_mcp_tools(),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tool_decision": {},
        "plan": [],
        "research": [],
        "synthesis": {},
        "memory_update": {},
        "steps": [],
        "finish_reason": "",
    }

    def _finish(final_answer: str, finish_reason: str) -> Tuple[str, List[Dict[str, Any]]]:
        trace["finish_reason"] = finish_reason
        trace["elapsed_s"] = round(time.perf_counter() - total_t0, 4)
        trace["rag_runtime_status"] = get_rag_runtime_status()
        # Step 5: Synthesizer/直接回答产出最终答案后，异步更新长期 Memory，不阻塞本轮返回。
        trace["memory_update"] = schedule_memory_update_after_answer(question, final_answer)
        assistant_msg = {
            "role": "assistant",
            "content": final_answer,
            "agent_trace": trace,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        updated_history.append(assistant_msg)
        return final_answer, updated_history

    # 0) 高置信直答保护：避免“请自我介绍一下/你好”等进入工具判断和 RAG 冷启动。
    quick_answer = quick_direct_answer(question)
    if quick_answer:
        trace["tool_decision"] = {
            "need_tool": False,
            "tool_name": "none",
            "reason": "命中高置信闲聊/自我介绍直答规则，不需要检索。",
            "query": "",
            "elapsed_s": 0,
        }
        trace["steps"].append({
            "iteration": 0,
            "kind": "quick_direct_answer",
            "thought": "该问题明显不需要调用 RAG/Web/Paper 工具，直接回答。",
            "final_answer": quick_answer,
            "llm_elapsed_s": 0,
        })
        return _finish(quick_answer, "quick_direct_answer")

    # 1) 工具调用前置判断：只有需要检索时才进入三层流水线。
    try:
        pre_decision = run_tool_decision(question, updated_history)
    except Exception as exc:
        pre_decision = {
            "need_tool": True,
            "tool_name": "rag_search",
            "reason": f"前置工具判断失败，保守进入 Planner：{type(exc).__name__}: {exc}",
            "query": question,
            "raw": "",
            "elapsed_s": 0,
        }
    trace["tool_decision"] = pre_decision
    trace["steps"].append({
        "iteration": 0,
        "kind": "tool_decision",
        "thought": pre_decision.get("reason", ""),
        "raw": pre_decision.get("raw", ""),
        "observation": json.dumps(_jsonable(pre_decision), ensure_ascii=False, indent=2),
        "llm_elapsed_s": pre_decision.get("elapsed_s"),
    })

    if not pre_decision.get("need_tool"):
        t_direct = time.perf_counter()
        try:
            final_answer = build_direct_answer(question, updated_history, pre_decision)
            llm_elapsed = round(time.perf_counter() - t_direct, 4)
        except Exception as exc:
            final_answer = "这个问题不需要检索，但直接回答模型调用失败。请稍后重试。"
            llm_elapsed = round(time.perf_counter() - t_direct, 4)
            trace["direct_answer_error"] = f"{type(exc).__name__}: {exc}"
        trace["steps"].append({
            "iteration": 1,
            "kind": "direct_answer_no_tool",
            "thought": "前置判断认为无需检索，跳过 Planner/Researcher/Synthesizer 三层流水线。",
            "final_answer": final_answer,
            "llm_elapsed_s": llm_elapsed,
        })
        return _finish(final_answer, "direct_answer_no_tool")

    # 2) Planner：只有真正需要检索时才规划任务。
    plan, planner_trace = run_planner(question, updated_history)
    trace["plan"] = plan
    trace["planner"] = planner_trace
    trace["steps"].append({
        "iteration": 1,
        "kind": "planner",
        "thought": "Planner 将用户问题拆成有序检索子任务，不调用工具。",
        "raw": planner_trace.get("raw", ""),
        "observation": json.dumps(_jsonable(plan), ensure_ascii=False, indent=2),
        "llm_elapsed_s": planner_trace.get("elapsed_s"),
    })

    # Planner 边界保护：如果 Planner 认为无需检索，则不进入 Researcher。
    if plan and all(str(t.get("suggested_tool") or "").strip() == "none" for t in plan):
        t_direct = time.perf_counter()
        direct_decision = {
            "need_tool": False,
            "tool_name": "none",
            "reason": "Planner 判定该问题无需检索。",
            "query": "",
        }
        try:
            final_answer = build_direct_answer(question, updated_history, direct_decision)
            llm_elapsed = round(time.perf_counter() - t_direct, 4)
        except Exception as exc:
            final_answer = "该问题无需检索，但直接回答模型调用失败。请稍后重试。"
            llm_elapsed = round(time.perf_counter() - t_direct, 4)
            trace["direct_answer_error"] = f"{type(exc).__name__}: {exc}"
        trace["steps"].append({
            "iteration": 2,
            "kind": "planner_none_direct_answer",
            "thought": "Planner 输出 suggested_tool=none，跳过 Researcher 和 Synthesizer。",
            "final_answer": final_answer,
            "llm_elapsed_s": llm_elapsed,
        })
        return _finish(final_answer, "planner_none_direct_answer")

    # 3) Researcher：按 plan 顺序串行执行。当前版本不并行，便于日志可读和避免 API 并发卡死。
    task_results: List[Dict[str, Any]] = []
    for idx, task in enumerate(plan, 1):
        if time.perf_counter() - total_t0 > AGENT_TOTAL_TIMEOUT_S:
            timeout_result = {
                "task_id": task.get("task_id"),
                "description": task.get("description"),
                "suggested_tool": task.get("suggested_tool"),
                "depends_on": task.get("depends_on") or [],
                "result": f"该子任务未执行：总耗时超过 {AGENT_TOTAL_TIMEOUT_S}s。",
            }
            task_results.append(timeout_result)
            trace["research"].append({
                "task": _jsonable(task),
                "steps": [],
                "result": timeout_result["result"],
                "finish_reason": "global_timeout_skip",
                "elapsed_s": 0,
            })
            continue

        task_result, research_trace = run_researcher(
            task=task,
            user_question=question,
            chat_history=updated_history,
            previous_results=task_results,
        )
        # 再压缩一次传给 Synthesizer，避免 RAG/Semantic Scholar 长结果导致最终整合过慢。
        task_result["result"] = compact_text(task_result.get("result"), RESEARCHER_RESULT_MAX_CHARS)
        task_results.append(task_result)
        trace["research"].append(research_trace)
        trace["steps"].append({
            "iteration": idx + 1,
            "kind": "researcher_task",
            "thought": f"Researcher 执行子任务 {task.get('task_id')}：{task.get('description')}",
            "action": {"task": _jsonable(task)},
            "observation": compact_text(task_result.get("result"), 1800),
            "llm_elapsed_s": None,
            "tool_elapsed_s": research_trace.get("elapsed_s"),
        })

    # 4) Synthesizer：只接收裁剪后的 task_results，不再读取完整 Observation。
    final_answer, synthesis_trace = run_synthesizer(question, plan, task_results, updated_history)
    trace["synthesis"] = synthesis_trace
    trace["steps"].append({
        "iteration": len(plan) + 2,
        "kind": "synthesizer",
        "thought": "Synthesizer 整合所有子任务结果，生成最终结构化答案，不调用工具。",
        "raw": synthesis_trace.get("raw", ""),
        "observation": synthesis_trace.get("input_summary", ""),
        "final_answer": final_answer,
        "llm_elapsed_s": synthesis_trace.get("elapsed_s"),
    })

    return _finish(final_answer, "final_answer")


if __name__ == "__main__":
    # 简单命令行调试：python -m agent.core "解释一下 Transformer 的注意力机制"
    q = " ".join(sys.argv[1:]).strip() or "解释一下 Transformer 的注意力机制"
    ans, hist = run_agent(q, [])
    print(ans)
    last_trace = hist[-1].get("agent_trace", {}) if hist else {}
    print("\n--- TRACE ---")
    print(json.dumps(_jsonable(last_trace), ensure_ascii=False, indent=2)[:6000])
