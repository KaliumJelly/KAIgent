# Agent 生成缓存脚本：批量运行样本并保存答案、工具 trace 和失败信息，供后续评分复用。
"""Agent 回答生成缓存脚本：读取 Agent 评估题集，逐题运行 KAIgent，并写入生成缓存。
默认输入：
- KAIgent/eval_outputs/agent_eval_dataset.json

默认输出：
- KAIgent/eval_outputs/agent_generation_cache.jsonl
- KAIgent/eval_outputs/agent_generation_cache_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
CACHE_VERSION = 1

# 默认配置
SCRIPT_DIR = Path(__file__).resolve().parent
KAIGENT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() in {"code", "evaluation"} else SCRIPT_DIR
DEFAULT_DATASET_PATH = KAIGENT_ROOT / "agent_eval_dataset.json"
DEFAULT_OUTPUT_DIR = KAIGENT_ROOT / "eval_outputs"

GENERATION_CACHE_FILENAME = "agent_generation_cache.jsonl"
GENERATION_SUMMARY_FILENAME = "agent_generation_cache_summary.json"

# failed 下次默认重试；success 永远跳过。
RETRY_FAILED_GENERATION = True
DISABLE_MEMORY_UPDATE_DURING_EVAL = True

# 生成统一格式的当前时间戳，便于日志、缓存和评估结果排序。
def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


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


# 读取 json 所需的数据或配置，并处理缺失/空文件等边界情况。
def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# 把 json 写入磁盘，统一输出格式和编码。
def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# 向日志或 JSONL 文件追加 jsonl，避免中断后丢失已完成进度。
def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
        f.flush()


# 读取 jsonl rows 所需的数据或配置，并处理缺失/空文件等边界情况。
def load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    bad_lines = 0
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                bad_lines += 1
                print(f"[WARN] 跳过损坏 JSONL 行: {path.name} line={line_no}")
    if bad_lines:
        print(f"[WARN] {path.name} 中共有 {bad_lines} 行损坏，已跳过。")
    return rows


# 完成 stable sample key 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def stable_sample_key(sample: Dict[str, Any]) -> str:
    material = {
        "id": sample.get("id", ""),
        "question": sample.get("question", ""),
        "question_type": sample.get("question_type", ""),
        "expected_tool": sample.get("expected_tool", ""),
        "expected_tools": sample.get("expected_tools", []),
        "ground_truth": sample.get("ground_truth", ""),
        "chunk_id": sample.get("chunk_id"),
        "source": sample.get("source"),
    }
    raw = json.dumps(material, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


# 构造 latest maps，把上游零散信息整理成后续模块需要的结构。
def build_latest_maps(rows: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    by_key: Dict[str, Dict[str, Any]] = {}
    by_question: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = row.get("eval_key")
        question = row.get("question")
        if key:
            by_key[str(key)] = row
        if question:
            by_question[str(question)] = row
    return by_key, by_question


# 查找 existing for sample，用于从候选集合中匹配最合适的上下文或历史记录。
def find_existing_for_sample(
    sample: Dict[str, Any],
    by_key: Dict[str, Dict[str, Any]],
    by_question: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    key = stable_sample_key(sample)
    if key in by_key:
        return by_key[key]
    q = sample.get("question")
    if q and str(q) in by_question:
        return by_question[str(q)]
    return None


# 判断是否应该执行 skip generation，用于跳过已完成样本或触发轻量分支。
def should_skip_generation(existing_row: Optional[Dict[str, Any]], retry_failed: bool = RETRY_FAILED_GENERATION) -> bool:
    if not existing_row:
        return False
    status = existing_row.get("status")
    if status == "success":
        answer = str(existing_row.get("answer") or "").strip()
        return bool(answer)
    return not retry_failed


# 压缩或截断长文本，在尽量保留关键信息的同时控制 prompt、日志和缓存体积。
def compact_text(text: Any, max_chars: int = 4000) -> str:
    s = str(text or "").strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 80] + f"\n...（已截断，原始长度 {len(s)} 字符）"


# 完成 ordered unique 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _ordered_unique(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for v in values:
        s = str(v or "").strip()
        if not s or s == "none" or s in seen:
            continue
        out.append(s)
        seen.add(s)
    return out


# 从输入文本或结构中抽取 trace tools，供检索、评分或 trace 使用。
def extract_trace_tools(trace: Dict[str, Any]) -> Dict[str, Any]:
    decision = trace.get("tool_decision") or {}
    decision_tool = str(decision.get("tool_name") or "none").strip() or "none"

    planned_tools: List[str] = []
    for task in trace.get("plan") or []:
        if isinstance(task, dict):
            planned_tools.append(str(task.get("suggested_tool") or "").strip())

    executed_tools: List[str] = []
    for research_item in trace.get("research") or []:
        if not isinstance(research_item, dict):
            continue
        for step in research_item.get("steps") or []:
            if not isinstance(step, dict):
                continue
            action = step.get("action") or {}
            if isinstance(action, dict):
                tool = action.get("tool") or action.get("tool_name")
                if tool:
                    executed_tools.append(str(tool).strip())

    all_tools = []
    if decision_tool != "none":
        all_tools.append(decision_tool)
    all_tools.extend(planned_tools)
    all_tools.extend(executed_tools)

    return {
        "tool_decision_tool": decision_tool,
        "tool_decision_need_tool": bool(decision.get("need_tool")),
        "tool_decision_reason": decision.get("reason", ""),
        "planned_tools": _ordered_unique(planned_tools),
        "executed_tools": _ordered_unique(executed_tools),
        "actual_tools_all": _ordered_unique(all_tools),
    }


# 处理 resolve dataset path 相关的路径或文件定位问题，减少不同运行目录带来的差异。
def resolve_dataset_path(raw: Optional[str]) -> Path:
    if raw:
        return Path(raw).expanduser().resolve()
    if DEFAULT_DATASET_PATH.exists():
        return DEFAULT_DATASET_PATH.resolve()
    local = SCRIPT_DIR / "agent_eval_dataset.json"
    if local.exists():
        return local.resolve()
    return DEFAULT_DATASET_PATH.resolve()


# 读取 dataset 所需的数据或配置，并处理缺失/空文件等边界情况。
def load_dataset(path: Path) -> List[Dict[str, Any]]:
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"评估题集必须是 list[dict]，当前文件：{path}")
    out = [x for x in data if isinstance(x, dict) and str(x.get("question") or "").strip()]
    if not out:
        raise ValueError(f"题集中没有有效 question：{path}")
    return out


# 完成 import agent core 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def import_agent_core() -> Any:
    # 优先从项目根目录导入 GitHub 包结构；保留旧 Code 目录 fallback。
    for p in [KAIGENT_ROOT, SCRIPT_DIR, KAIGENT_ROOT / "Code"]:
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        return importlib.import_module("agent.core")
    except Exception:
        return importlib.import_module("agent_core")


# 评估模式下关闭或替换不必要的副作用，避免批量生成时污染长期 Memory。
def maybe_patch_agent_for_eval(agent_core: Any, disable_memory_update: bool) -> None:
    if disable_memory_update and hasattr(agent_core, "schedule_memory_update_after_answer"):
        # 完成 disabled memory update 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
        def _disabled_memory_update(question: str, answer: str) -> Dict[str, Any]:
            return {"scheduled": False, "reason": "disabled_during_agent_eval"}
        agent_core.schedule_memory_update_after_answer = _disabled_memory_update


# 运行单条 Agent 评估样本并记录答案、trace、工具链和错误状态。
def run_one_sample(agent_core: Any, sample: Dict[str, Any], sample_index: int) -> Dict[str, Any]:
    question = str(sample.get("question") or "").strip()
    eval_key = stable_sample_key(sample)
    t0 = time.perf_counter()
    answer = ""
    history: List[Dict[str, Any]] = []
    trace: Dict[str, Any] = {}
    try:
        answer, history = agent_core.run_agent(question, [])
        if history and isinstance(history[-1], dict):
            trace = history[-1].get("agent_trace") or {}
        if not isinstance(trace, dict):
            trace = {}
        tool_trace = extract_trace_tools(trace)
        elapsed = time.perf_counter() - t0
        status = "success" if str(answer or "").strip() else "failed"
        error = "" if status == "success" else "empty_answer"
        return {
            "schema_version": SCHEMA_VERSION,
            "cache_version": CACHE_VERSION,
            "status": status,
            "eval_key": eval_key,
            "sample_index": sample_index,
            "created_at": now_iso(),
            "question": question,
            "question_type": sample.get("question_type"),
            "rag_question_type": sample.get("rag_question_type"),
            "expected_tool": sample.get("expected_tool"),
            "expected_tools": sample.get("expected_tools") or [],
            "ground_truth": sample.get("ground_truth", ""),
            "answer_type": sample.get("answer_type", ""),
            "difficulty": sample.get("difficulty", ""),
            "source_mode": sample.get("source_mode", ""),
            "sample": sample,
            "answer": str(answer or "").strip(),
            "agent_trace": trace,
            "tool_trace": tool_trace,
            "elapsed_s": round(elapsed, 4),
            "error": error,
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "schema_version": SCHEMA_VERSION,
            "cache_version": CACHE_VERSION,
            "status": "failed",
            "eval_key": eval_key,
            "sample_index": sample_index,
            "created_at": now_iso(),
            "question": question,
            "question_type": sample.get("question_type"),
            "rag_question_type": sample.get("rag_question_type"),
            "expected_tool": sample.get("expected_tool"),
            "expected_tools": sample.get("expected_tools") or [],
            "ground_truth": sample.get("ground_truth", ""),
            "answer_type": sample.get("answer_type", ""),
            "difficulty": sample.get("difficulty", ""),
            "source_mode": sample.get("source_mode", ""),
            "sample": sample,
            "answer": "",
            "agent_trace": trace,
            "tool_trace": {},
            "elapsed_s": round(elapsed, 4),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


# 汇总批量运行结果，输出整体指标、分类型统计和失败样本概览。
def summarize(samples: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]], pending_count: int, output_path: Path) -> Dict[str, Any]:
    latest_by_key, _ = build_latest_maps(rows)
    latest_rows = list(latest_by_key.values())
    success_rows = [r for r in latest_rows if r.get("status") == "success"]
    failed_rows = [r for r in latest_rows if r.get("status") != "success"]

    # 完成 count by 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
    def count_by(field: str, data: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in data:
            v = str(r.get(field) or "unknown")
            counts[v] = counts.get(v, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: kv[0]))

    elapsed_values = [float(r.get("elapsed_s") or 0) for r in success_rows if r.get("elapsed_s") is not None]
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_iso(),
        "dataset_size": len(samples),
        "latest_cache_rows": len(latest_rows),
        "success_count": len(success_rows),
        "failed_count": len(failed_rows),
        "pending_count_this_run_start": pending_count,
        "question_type_counts_success": count_by("question_type", success_rows),
        "expected_tool_counts_success": count_by("expected_tool", success_rows),
        "avg_elapsed_s_success": round(sum(elapsed_values) / len(elapsed_values), 4) if elapsed_values else None,
        "max_elapsed_s_success": round(max(elapsed_values), 4) if elapsed_values else None,
        "cache_path": str(output_path),
        "note": "success 样本会自动跳过；failed 样本默认下次重试。",
    }


# 串联 evaluation_generate_cache 脚本的参数读取、资源加载、批处理执行和结果写出。
def main() -> None:
    parser = argparse.ArgumentParser(description="Run KAIgent on agent_eval_dataset and cache answers/traces.")
    parser.add_argument("--dataset-path", type=str, default=None, help="默认 KAIgent/eval_outputs/agent_eval_dataset.json")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="默认 KAIgent/eval_outputs")
    parser.add_argument("--sample-limit", type=int, default=0, help="只跑前 N 条；0 表示全量")
    parser.add_argument("--retry-failed", action="store_true", default=RETRY_FAILED_GENERATION, help="重试历史 failed 样本")
    parser.add_argument("--no-retry-failed", action="store_false", dest="retry_failed", help="不重试历史 failed 样本")
    parser.add_argument("--disable-memory-update", action="store_true", default=DISABLE_MEMORY_UPDATE_DURING_EVAL)
    parser.add_argument("--enable-memory-update", action="store_false", dest="disable_memory_update")
    args = parser.parse_args()

    dataset_path = resolve_dataset_path(args.dataset_path)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / GENERATION_CACHE_FILENAME
    summary_path = output_dir / GENERATION_SUMMARY_FILENAME

    samples = load_dataset(dataset_path)
    if args.sample_limit and args.sample_limit > 0:
        samples = samples[: args.sample_limit]

    existing_rows = load_jsonl_rows(cache_path)
    by_key, by_question = build_latest_maps(existing_rows)
    pending: List[Tuple[int, Dict[str, Any]]] = []
    for idx, sample in enumerate(samples):
        existing = find_existing_for_sample(sample, by_key, by_question)
        if should_skip_generation(existing, retry_failed=args.retry_failed):
            continue
        pending.append((idx, sample))

    print(f"数据集: {dataset_path}")
    print(f"缓存: {cache_path}")
    print(f"样本数: {len(samples)}；已有日志行: {len(existing_rows)}；本次待生成: {len(pending)}")

    agent_core = import_agent_core()
    maybe_patch_agent_for_eval(agent_core, disable_memory_update=args.disable_memory_update)

    run_new_rows: List[Dict[str, Any]] = []
    for order, (sample_index, sample) in enumerate(pending, 1):
        print(f"\n[{order}/{len(pending)}] 运行 Agent: {sample.get('question')}")
        row = run_one_sample(agent_core, sample, sample_index)
        append_jsonl(cache_path, row)
        run_new_rows.append(row)
        print(f"  status={row.get('status')} elapsed={row.get('elapsed_s')}s tools={row.get('tool_trace', {}).get('actual_tools_all')}")
        if row.get("status") != "success":
            print(f"  error={row.get('error')}")

        # 每题后刷新 summary，保证中断后也能看到进度。
        latest_rows = existing_rows + run_new_rows
        summary = summarize(samples, latest_rows, len(pending), cache_path)
        write_json(summary_path, summary)

    final_rows = existing_rows + run_new_rows
    summary = summarize(samples, final_rows, len(pending), cache_path)
    write_json(summary_path, summary)
    print("\n生成阶段完成。")
    print(json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
