# AgentScore 评分脚本：从生成缓存读取 trace，评估工具路由、规划质量、答案相关性和忠实性。
"""Agent 评估评分脚本：读取 Agent 生成缓存，统计工具选择并用 Qwen3.5-Plus 做 LLM-as-judge。
默认输入：
- KAIgent/eval_outputs/agent_generation_cache.jsonl

默认输出：
- KAIgent/eval_outputs/agent_score_logs.jsonl
- KAIgent/eval_outputs/agent_score_summary.json

"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

from openai import OpenAI

SCHEMA_VERSION = 2
SCORING_BACKEND = "qwen35_plus_agent_judge_v2"

SCRIPT_DIR = Path(__file__).resolve().parent
KAIGENT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() in {"code", "evaluation"} else SCRIPT_DIR
WORKSPACE_ROOT = KAIGENT_ROOT.parent
KAISTUDY_ROOT = Path(os.getenv("KAISTUDY_ROOT", str(WORKSPACE_ROOT / "KAIStudy")))

DEFAULT_OUTPUT_DIR = KAIGENT_ROOT / "eval_outputs"
DEFAULT_AGENT_GENERATION_CACHE = DEFAULT_OUTPUT_DIR / "agent_generation_cache.jsonl"
DEFAULT_QWEN_API_KEY_PATH = KAIGENT_ROOT / "Qwen_API.txt"

SCORE_LOG_FILENAME = "agent_score_logs.jsonl"
SCORE_SUMMARY_FILENAME = "agent_score_summary.json"

JUDGE_MODEL = "qwen3.5-plus"
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_RETRIES = 3
JUDGE_RETRY_SLEEP_S = 3.0
JUDGE_REQUEST_TIMEOUT_S = 180
JUDGE_MAX_TOKENS = 4096
JUDGE_MAX_WORKERS = 2
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# 评分阶段不需要输出模型隐藏思考；关闭 thinking 可减少非 JSON 干扰。
QWEN_ENABLE_THINKING = False
# 优先使用 OpenAI-compatible JSON mode，降低 Qwen 输出半截 JSON、字符串引号未转义等问题。
# 如果当前模型/服务端不支持 response_format，代码会自动降级为普通调用。
QWEN_FORCE_JSON_OBJECT = True
# 如果模型输出不是严格 JSON，先用正则抽取分数字段作为兜底；仍缺字段时再重试。
ENABLE_REGEX_SCORE_FALLBACK = True

RETRY_FAILED_SCORE = True
RETRY_PARTIAL_SCORE = True

# LLM judge 输入长度控制，避免完整 trace 过长。
MAX_CONTEXT_CHARS = 9000
MAX_ANSWER_CHARS = 5000
MAX_PLAN_CHARS = 2500

# Agent Score 权重配置
AGENT_SCORE_FORMULA_VERSION = "v2_weighted_dynamic"
AGENT_SCORE_WEIGHTS = {
    "tool_route": 0.18,       # 规则工具路线分：strict/first/coverage 的加权结果
    "tool_usefulness": 0.12,  # LLM 判断实际工具路径是否真的有用，缓解 strict 过严
    "planning_score": 0.15,
    "answer_relevancy": 0.18,
    "faithfulness": 0.12,     # 只看是否忠于工具证据/context，不混入 ground_truth 正确性
    "correctness": 0.15,      # 优先对比 ground_truth；缺失时看答案是否合理且被证据支持
    "completeness": 0.10,
}

# 规则工具路线分内部权重。
TOOL_ROUTE_WEIGHTS = {
    "tool_correct_strict": 0.45,
    "first_tool_correct": 0.25,
    "tool_coverage": 0.30,
}

_write_lock = threading.Lock()
_thread_local = threading.local()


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


# 读取 api key 所需的数据或配置，并处理缺失/空文件等边界情况。
def load_api_key(path: str | Path) -> str:
    p = Path(path).expanduser()
    with open(p, "r", encoding="utf-8") as f:
        key = f.read().strip()
    if not key:
        raise ValueError(f"API key 文件为空: {p}")
    return key


# 向日志或 JSONL 文件追加 jsonl，避免中断后丢失已完成进度。
def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
        f.flush()


# 向日志或 JSONL 文件追加 jsonl safe，避免中断后丢失已完成进度。
def append_jsonl_safe(path: Path, row: Dict[str, Any]) -> None:
    with _write_lock:
        append_jsonl(path, row)


# 把 json 写入磁盘，统一输出格式和编码。
def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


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


# 完成 stable text key 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def stable_text_key(question: str, expected_tools: Sequence[str] | None = None) -> str:
    raw = json.dumps({"question": question, "expected_tools": list(expected_tools or [])}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


# 压缩或截断长文本，在尽量保留关键信息的同时控制 prompt、日志和缓存体积。
def compact_text(text: Any, max_chars: int) -> str:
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


# 标准化 generation rows，让后续检索、评估或写盘逻辑使用统一字段。
def normalize_generation_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    latest_by_key, _ = build_latest_maps(rows)
    usable: List[Dict[str, Any]] = []
    for row in latest_by_key.values():
        if row.get("status") != "success":
            continue
        q = str(row.get("question") or "").strip()
        ans = str(row.get("answer") or "").strip()
        if not q or not ans:
            continue
        if not row.get("eval_key"):
            row = dict(row)
            row["eval_key"] = stable_text_key(q, row.get("expected_tools") or [])
        usable.append(row)
    usable.sort(key=lambda x: (x.get("sample_index") is None, x.get("sample_index") or 10**12, x.get("eval_key") or ""))
    return usable


# 判断是否应该执行 skip score，用于跳过已完成样本或触发轻量分支。
def should_skip_score(row: Dict[str, Any], score_by_key: Dict[str, Dict[str, Any]], retry_failed: bool, retry_partial: bool) -> bool:
    eval_key = str(row.get("eval_key") or "")
    existing = score_by_key.get(eval_key)
    if not existing:
        return False
    if existing.get("scoring_backend") != SCORING_BACKEND:
        return False
    status = existing.get("status")
    if status == "success":
        return True
    if status == "partial_success":
        return not retry_partial
    return not retry_failed


# 从输入文本或结构中抽取 trace tools，供检索、评分或 trace 使用。
def extract_trace_tools(trace: Dict[str, Any], fallback_tool_trace: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    fallback_tool_trace = fallback_tool_trace or {}
    decision = trace.get("tool_decision") or {}
    decision_tool = str(decision.get("tool_name") or fallback_tool_trace.get("tool_decision_tool") or "none").strip() or "none"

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

    # 兼容 generation cache 已预提取字段。
    planned_tools.extend(fallback_tool_trace.get("planned_tools") or [])
    executed_tools.extend(fallback_tool_trace.get("executed_tools") or [])

    all_tools = []
    if decision_tool != "none":
        all_tools.append(decision_tool)
    all_tools.extend(planned_tools)
    all_tools.extend(executed_tools)
    all_tools.extend(fallback_tool_trace.get("actual_tools_all") or [])

    return {
        "tool_decision_tool": decision_tool,
        "tool_decision_need_tool": bool(decision.get("need_tool", decision_tool != "none")),
        "tool_decision_reason": decision.get("reason") or fallback_tool_trace.get("tool_decision_reason", ""),
        "planned_tools": _ordered_unique(planned_tools),
        "executed_tools": _ordered_unique(executed_tools),
        "actual_tools_all": _ordered_unique(all_tools),
    }


# 从 trace 中抽取实际工具调用，并计算严格工具正确、首工具正确和工具覆盖等路由指标。
def compute_tool_metrics(row: Dict[str, Any]) -> Dict[str, Any]:
    expected_tool = str(row.get("expected_tool") or "none").strip() or "none"
    expected_tools = [str(x).strip() for x in (row.get("expected_tools") or []) if str(x).strip()]
    if expected_tool != "none" and not expected_tools:
        expected_tools = [expected_tool]

    trace = row.get("agent_trace") or {}
    tool_trace = extract_trace_tools(trace if isinstance(trace, dict) else {}, row.get("tool_trace") or {})
    decision_tool = tool_trace["tool_decision_tool"]
    actual_all = set(tool_trace["actual_tools_all"])
    executed = set(tool_trace["executed_tools"])
    planned = set(tool_trace["planned_tools"])

    if not expected_tools:
        first_tool_correct = decision_tool == "none"
        strict_tool_correct = not actual_all and decision_tool == "none"
        lenient_tool_correct = decision_tool == "none"
        coverage = 1.0 if lenient_tool_correct else 0.0
    else:
        expected_set = set(expected_tools)
        first_tool_correct = decision_tool == expected_tool
        # strict：以真实 Researcher Action 为准；若没有 action，则退回第一步 tool_decision。
        strict_pool = executed if executed else ({decision_tool} if decision_tool != "none" else set())
        strict_tool_correct = expected_set.issubset(strict_pool)
        # lenient：允许 tool_decision / plan / action 任一层体现工具选择，用于诊断 Planner 修正能力。
        lenient_tool_correct = expected_set.issubset(actual_all | planned)
        coverage_pool = actual_all | planned | strict_pool
        coverage = len(expected_set & coverage_pool) / max(len(expected_set), 1)

    return {
        "expected_tool": expected_tool,
        "expected_tools": expected_tools,
        "tool_decision_tool": decision_tool,
        "planned_tools": tool_trace["planned_tools"],
        "executed_tools": tool_trace["executed_tools"],
        "actual_tools_all": tool_trace["actual_tools_all"],
        "first_tool_correct": bool(first_tool_correct),
        "tool_correct_strict": bool(strict_tool_correct),
        "tool_correct_lenient": bool(lenient_tool_correct),
        # 主指标：单工具/直答看第一步+实际工具，多工具要求覆盖全部期望工具。
        "tool_correct": bool(strict_tool_correct),
        "tool_coverage": round(float(coverage), 4),
    }


# 从输入文本或结构中抽取 contexts from trace，供检索、评分或 trace 使用。
def extract_contexts_from_trace(trace: Dict[str, Any]) -> List[str]:
    contexts: List[str] = []
    if not isinstance(trace, dict):
        return contexts

    # Researcher 的 result 和每步 observation 是最接近“证据”的内容。
    for research_item in trace.get("research") or []:
        if not isinstance(research_item, dict):
            continue
        result = research_item.get("result")
        if result:
            contexts.append(f"[Researcher Result]\n{compact_text(result, 1800)}")
        for step in research_item.get("steps") or []:
            if not isinstance(step, dict):
                continue
            action = step.get("action") or {}
            action_text = json.dumps(action, ensure_ascii=False) if action else ""
            obs = step.get("observation")
            if obs:
                contexts.append(f"[Observation] {action_text}\n{compact_text(obs, 2000)}")

    synthesis = trace.get("synthesis") or {}
    if isinstance(synthesis, dict) and synthesis.get("input_summary"):
        contexts.append(f"[Synthesizer Input Summary]\n{compact_text(synthesis.get('input_summary'), 2500)}")

    # 去重并控制总长度。
    deduped: List[str] = []
    seen = set()
    total = 0
    for ctx in contexts:
        s = str(ctx or "").strip()
        if not s:
            continue
        key = hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]
        if key in seen:
            continue
        seen.add(key)
        if total + len(s) > MAX_CONTEXT_CHARS:
            remain = max(500, MAX_CONTEXT_CHARS - total)
            deduped.append(compact_text(s, remain))
            break
        deduped.append(s)
        total += len(s)
    return deduped


# 构造 LLM judge 输入，把问题、答案、预期工具、实际工具和上下文证据放在同一评分口径下。
def build_judge_prompt(row: Dict[str, Any], tool_metrics: Dict[str, Any], contexts: List[str]) -> str:
    trace = row.get("agent_trace") or {}
    plan = trace.get("plan") if isinstance(trace, dict) else []
    planner_raw = ""
    if isinstance(trace, dict):
        planner_raw = (trace.get("planner") or {}).get("raw", "") if isinstance(trace.get("planner"), dict) else ""

    sample = row.get("sample") if isinstance(row.get("sample"), dict) else {}
    ground_truth = str(row.get("ground_truth") or sample.get("ground_truth") or "").strip()
    question_type = str(row.get("question_type") or sample.get("question_type") or "")
    rag_question_type = str(row.get("rag_question_type") or sample.get("rag_question_type") or "")
    answer = compact_text(row.get("answer"), MAX_ANSWER_CHARS)

    context_text = "\n\n".join(contexts) if contexts else "（无工具证据/无检索上下文；如果是 direct 类型，可不因此扣分）"

    return f"""
你是 Agent 系统评估裁判。请基于给定题目、期望工具、实际工具轨迹、Planner 计划、检索/工具证据和最终答案进行评分。

评分任务：
1. tool_usefulness：实际使用的工具路径是否有助于解决问题，1-5 分。
   - 5：即使不完全符合 expected_tools，实际工具也足以支持高质量答案。
   - 3：工具部分有用，但存在绕路、冗余、证据不足或工具选择次优。
   - 1：工具基本无关，或该直接回答时却明显乱调用工具并干扰答案。
2. planning_score：Planner 子任务拆分与工具安排是否合理，1-5 分。
   - 5：拆分准确、工具合适、没有明显冗余。
   - 3：大体可用，但存在轻微冗余、遗漏或工具次优。
   - 1：拆分混乱、明显错选工具或无法支撑回答。
3. answer_relevancy：最终答案是否切题，1-5 分。
4. faithfulness：忠实度，1-5 分。只判断答案中的事实性陈述是否能从“工具证据 / Researcher 结果 / 检索上下文”严格推出，是否有无依据扩展或幻觉。
   - 重要：不要把 correctness 混入 faithfulness。如果工具证据本身是错的，但答案忠实复述了工具证据，faithfulness 仍可较高。
   - direct 问题没有检索证据时，不要因为无 context 自动扣分；只看是否有明显自相矛盾或胡编。
5. correctness：正确性，1-5 分。
   - 如果 ground_truth 非空，优先对比 ground_truth 判断答案是否正确。
   - 如果 ground_truth 为 NOT_FOUND，正确答案应体现证据不足/无法从知识库回答；若强行编造则低分。
   - 如果 ground_truth 为空，则根据问题、工具证据和答案本身判断是否合理正确；不要要求必须与某个标准答案逐字一致。
6. completeness：完整性，1-5 分。判断答案是否覆盖问题核心要点。

注意：
- 程序已经计算 rule-based 工具选择指标；你可以参考，但不要机械重复 strict_tool_correct 的结论。
- 输出 JSON 中必须先写 reason，再写 score，便于先分析再评分；reason 保持简短，不要输出长篇推理。
- 必须输出严格合法 JSON 对象，不要 Markdown，不要解释 JSON 之外的内容。
- 所有评分字段必须出现，且必须是 1、2、3、4、5 中的整数。
- reason 字段每项尽量不超过 80 个中文字符；不要在 reason 字符串内部使用英文双引号。需要引用概念时用中文书名号或单引号，避免破坏 JSON。
- 不要输出换行过多的长 reason，不要输出尾随逗号，不要省略任何字段。

请输出格式：
{{
  "tool_usefulness_reason": "先简要分析实际工具是否有用",
  "tool_usefulness": 1-5,
  "planning_reason": "先简要分析规划合理性",
  "planning_score": 1-5,
  "answer_relevancy_reason": "先简要分析答案是否切题",
  "answer_relevancy": 1-5,
  "faithfulness_reason": "先简要分析答案是否忠于工具证据/context",
  "faithfulness": 1-5,
  "correctness_reason": "先简要分析答案是否符合 ground_truth 或事实正确",
  "correctness": 1-5,
  "completeness_reason": "先简要分析答案是否完整",
  "completeness": 1-5,
  "major_issues": ["问题1", "问题2"]
}}

【题目信息】
question_type: {question_type}
rag_question_type: {rag_question_type}
question: {row.get('question')}
expected_tool: {tool_metrics.get('expected_tool')}
expected_tools: {json.dumps(tool_metrics.get('expected_tools'), ensure_ascii=False)}
ground_truth: {ground_truth or '（无）'}

【实际工具轨迹】
{json.dumps(tool_metrics, ensure_ascii=False, indent=2)}

【Planner 计划】
{compact_text(json.dumps(plan, ensure_ascii=False, indent=2), MAX_PLAN_CHARS)}

【Planner 原始输出】
{compact_text(planner_raw, 1600)}

【工具证据 / Researcher 结果】
{context_text}

【最终答案】
{answer}
""".strip()

# 完成 strip code fence 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def strip_code_fence(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


# 从输入文本或结构中抽取 balanced json object，供检索、评分或 trace 使用。
def _extract_balanced_json_object(text: str) -> str:
    """尽量从模型输出中提取第一个完整 JSON 对象。"""
    text = strip_code_fence(text)
    start = text.find("{")
    if start < 0:
        return text
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    # 如果对象没闭合，返回从首个 { 到末尾，后续会进入正则兜底或重试。
    return text[start:]


SCORE_FIELD_NAMES = [
    "tool_usefulness",
    "planning_score",
    "answer_relevancy",
    "faithfulness",
    "correctness",
    "completeness",
]

REASON_FIELD_NAMES = [
    "tool_usefulness_reason",
    "planning_reason",
    "answer_relevancy_reason",
    "faithfulness_reason",
    "correctness_reason",
    "completeness_reason",
]


# 完成 regex score fallback 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _regex_score_fallback(raw_text: str) -> Optional[Dict[str, Any]]:
    """当 Qwen 输出了接近 JSON 但字符串中含未转义引号时，用正则抽取分数字段。"""
    if not ENABLE_REGEX_SCORE_FALLBACK:
        return None
    text = strip_code_fence(raw_text)
    obj: Dict[str, Any] = {}
    for field in SCORE_FIELD_NAMES:
        m = re.search(rf'"{re.escape(field)}"\s*:\s*([1-5](?:\.0)?)\b', text)
        if not m:
            return None
        obj[field] = int(float(m.group(1)))

    # reason 只作为可读诊断信息，不参与分数计算；尽量提取，提取失败则留空。
    for field in REASON_FIELD_NAMES:
        m = re.search(rf'"{re.escape(field)}"\s*:\s*"(.{{0,240}}?)"\s*,\s*"', text, flags=re.S)
        obj[field] = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
    obj["major_issues"] = []
    obj["_parsed_by_regex_fallback"] = True
    return obj


# 解析 json payload，并尽量兼容 LLM 输出中的代码块、额外文本或格式偏差。
def parse_json_payload(raw_text: str) -> Optional[Dict[str, Any]]:
    raw_text = strip_code_fence(raw_text)
    balanced = _extract_balanced_json_object(raw_text)
    candidates = [raw_text, balanced]
    lcb, rcb = raw_text.find("{"), raw_text.rfind("}")
    if 0 <= lcb < rcb:
        candidates.append(raw_text[lcb:rcb + 1])

    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            return obj if isinstance(obj, dict) else None
        except Exception:
            continue

    return _regex_score_fallback(raw_text)

# 完成 clamp score 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def clamp_score(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except Exception:
        return None
    if not math.isfinite(x):
        return None
    return max(1.0, min(5.0, x))


# 标准化 judge obj，让后续检索、评估或写盘逻辑使用统一字段。
def normalize_judge_obj(obj: Dict[str, Any]) -> Dict[str, Any]:
    metrics = {
        "tool_usefulness": clamp_score(obj.get("tool_usefulness")),
        "planning_score": clamp_score(obj.get("planning_score")),
        "answer_relevancy": clamp_score(obj.get("answer_relevancy")),
        "faithfulness": clamp_score(obj.get("faithfulness")),
        "correctness": clamp_score(obj.get("correctness")),
        "completeness": clamp_score(obj.get("completeness")),
    }
    missing = [k for k, v in metrics.items() if v is None]
    if missing:
        raise ValueError(f"judge JSON 缺少有效评分字段: {missing}; obj={obj}")
    return {
        "metrics": metrics,
        "reasons": {
            "tool_usefulness_reason": str(obj.get("tool_usefulness_reason") or "").strip(),
            "planning_reason": str(obj.get("planning_reason") or "").strip(),
            "answer_relevancy_reason": str(obj.get("answer_relevancy_reason") or "").strip(),
            "faithfulness_reason": str(obj.get("faithfulness_reason") or "").strip(),
            "correctness_reason": str(obj.get("correctness_reason") or "").strip(),
            "completeness_reason": str(obj.get("completeness_reason") or "").strip(),
        },
        # 兼容旧字段名，方便已有分析代码读取。
        "planning_reason": str(obj.get("planning_reason") or "").strip(),
        "answer_reason": str(
            obj.get("answer_reason")
            or obj.get("answer_relevancy_reason")
            or obj.get("correctness_reason")
            or ""
        ).strip(),
        "major_issues": obj.get("major_issues") if isinstance(obj.get("major_issues"), list) else [],
    }


# 计算相关性或质量分数，为排序、过滤或最终评估提供依据。
def _score_unit(v: Any) -> float:
    x = clamp_score(v)
    return 0.0 if x is None else x / 5.0


# 计算 tool route score，把原始日志转换成可比较的评估指标。
def compute_tool_route_score(tool_metrics: Dict[str, Any]) -> float:
    """规则工具路线分：保留 strict/first/coverage，但不让 strict 单独决定总分。"""
    strict = 1.0 if tool_metrics.get("tool_correct_strict") else 0.0
    first = 1.0 if tool_metrics.get("first_tool_correct") else 0.0
    try:
        coverage = float(tool_metrics.get("tool_coverage") or 0.0)
    except Exception:
        coverage = 0.0
    coverage = max(0.0, min(1.0, coverage))
    score = (
        TOOL_ROUTE_WEIGHTS["tool_correct_strict"] * strict
        + TOOL_ROUTE_WEIGHTS["first_tool_correct"] * first
        + TOOL_ROUTE_WEIGHTS["tool_coverage"] * coverage
    )
    return round(score, 6)


# 按任务感知权重汇总工具路由、工具有用性、规划质量、答案相关性和忠实性。
def compute_agent_score(metrics: Dict[str, Any], tool_metrics: Dict[str, Any]) -> Optional[float]:
    """综合 Agent Score 纯函数。summary 阶段会用它基于原始维度动态重算。"""
    required = [
        "tool_usefulness",
        "planning_score",
        "answer_relevancy",
        "faithfulness",
        "correctness",
        "completeness",
    ]
    if any(metrics.get(k) is None for k in required):
        return None
    tool_route = compute_tool_route_score(tool_metrics)
    score = (
        AGENT_SCORE_WEIGHTS["tool_route"] * tool_route
        + AGENT_SCORE_WEIGHTS["tool_usefulness"] * _score_unit(metrics.get("tool_usefulness"))
        + AGENT_SCORE_WEIGHTS["planning_score"] * _score_unit(metrics.get("planning_score"))
        + AGENT_SCORE_WEIGHTS["answer_relevancy"] * _score_unit(metrics.get("answer_relevancy"))
        + AGENT_SCORE_WEIGHTS["faithfulness"] * _score_unit(metrics.get("faithfulness"))
        + AGENT_SCORE_WEIGHTS["correctness"] * _score_unit(metrics.get("correctness"))
        + AGENT_SCORE_WEIGHTS["completeness"] * _score_unit(metrics.get("completeness"))
    )
    return round(float(score), 6)

# 获取 thread client，集中封装路径、状态或资源访问逻辑。
def get_thread_client(api_key_path: Path) -> OpenAI:
    client = getattr(_thread_local, "qwen_client", None)
    if client is None:
        client = OpenAI(
            api_key=load_api_key(api_key_path),
            base_url=QWEN_BASE_URL,
            timeout=JUDGE_REQUEST_TIMEOUT_S,
        )
        _thread_local.qwen_client = client
    return client


# 从输入文本或结构中抽取 llm content，供检索、评分或 trace 使用。
def _extract_llm_content(resp: Any) -> str:
    choices = getattr(resp, "choices", None)
    if choices is None and isinstance(resp, dict):
        choices = resp.get("choices")
    choices = list(choices or [])
    if not choices:
        return ""
    choice0 = choices[0]
    msg = getattr(choice0, "message", None)
    if msg is None and isinstance(choice0, dict):
        msg = choice0.get("message")
    content = getattr(msg, "content", None)
    if content is None and isinstance(msg, dict):
        content = msg.get("content")
    return str(content or "").strip()


# 调用外部模型或服务完成 judge once，并集中处理返回结构。
def call_judge_once(client: OpenAI, prompt: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "你是严格的 Agent 评估裁判。必须只输出一个合法 JSON 对象；"
                "不要 Markdown；不要在 JSON 字符串里使用未转义英文双引号；"
                "所有 score 字段必须完整出现。"
            ),
        },
        {"role": "user", "content": prompt},
    ]
    kwargs: Dict[str, Any] = {
        "model": JUDGE_MODEL,
        "messages": messages,
        "temperature": JUDGE_TEMPERATURE,
        "max_tokens": JUDGE_MAX_TOKENS,
        "extra_body": {"enable_thinking": QWEN_ENABLE_THINKING},
    }
    if QWEN_FORCE_JSON_OBJECT:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:
        # 部分兼容端/模型可能不支持 response_format；自动降级，但不影响主流程。
        if QWEN_FORCE_JSON_OBJECT and "response_format" in kwargs:
            kwargs.pop("response_format", None)
            resp = client.chat.completions.create(**kwargs)
        else:
            raise exc
    return _extract_llm_content(resp)

# 完成 judge with retry 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def judge_with_retry(api_key_path: Path, prompt: str) -> Tuple[Dict[str, Any], str]:
    last_error: Optional[BaseException] = None
    last_raw = ""
    client = get_thread_client(api_key_path)
    for attempt in range(1, JUDGE_MAX_RETRIES + 1):
        try:
            raw = call_judge_once(client, prompt)
            last_raw = raw
            obj = parse_json_payload(raw)
            if not obj:
                raise ValueError(f"无法解析 judge JSON: {raw[:500]}")
            return normalize_judge_obj(obj), raw
        except Exception as exc:
            last_error = exc
            if attempt >= JUDGE_MAX_RETRIES:
                break
            print(f"[WARN] judge 调用/解析失败，准备重试 {attempt}/{JUDGE_MAX_RETRIES}: {exc}")
            time.sleep(JUDGE_RETRY_SLEEP_S * attempt)
    raise RuntimeError(f"judge 失败: {last_error}; raw={last_raw[:800]}")


# 计算相关性或质量分数，为排序、过滤或最终评估提供依据。
def score_one(row: Dict[str, Any], api_key_path: Path) -> Dict[str, Any]:
    eval_key = str(row.get("eval_key") or stable_text_key(str(row.get("question") or ""), row.get("expected_tools") or []))
    t0 = time.perf_counter()
    tool_metrics = compute_tool_metrics(row)
    contexts = extract_contexts_from_trace(row.get("agent_trace") or {})
    prompt = build_judge_prompt(row, tool_metrics, contexts)

    try:
        judge_obj, raw = judge_with_retry(api_key_path, prompt)
        metrics = judge_obj["metrics"]
        agent_score = compute_agent_score(metrics, tool_metrics)
        return {
            "schema_version": SCHEMA_VERSION,
            "scoring_backend": SCORING_BACKEND,
            "status": "success",
            "eval_key": eval_key,
            "sample_index": row.get("sample_index"),
            "created_at": now_iso(),
            "question": row.get("question"),
            "question_type": row.get("question_type"),
            "rag_question_type": row.get("rag_question_type"),
            "expected_tool": row.get("expected_tool"),
            "expected_tools": row.get("expected_tools") or [],
            "tool_metrics": tool_metrics,
            "metrics": metrics,
            "agent_score": agent_score,
            "agent_score_formula_version": AGENT_SCORE_FORMULA_VERSION,
            "agent_score_weights": AGENT_SCORE_WEIGHTS,
            "tool_route_score": compute_tool_route_score(tool_metrics),
            "judge": {
                "model": JUDGE_MODEL,
                "reasons": judge_obj.get("reasons", {}),
                "planning_reason": judge_obj.get("planning_reason", ""),
                "answer_reason": judge_obj.get("answer_reason", ""),
                "major_issues": judge_obj.get("major_issues", []),
                "raw": raw,
            },
            "answer_preview": compact_text(row.get("answer"), 800),
            "context_count": len(contexts),
            "generation_elapsed_s": row.get("elapsed_s"),
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "error": "",
        }
    except Exception as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "scoring_backend": SCORING_BACKEND,
            "status": "failed",
            "eval_key": eval_key,
            "sample_index": row.get("sample_index"),
            "created_at": now_iso(),
            "question": row.get("question"),
            "question_type": row.get("question_type"),
            "rag_question_type": row.get("rag_question_type"),
            "expected_tool": row.get("expected_tool"),
            "expected_tools": row.get("expected_tools") or [],
            "tool_metrics": tool_metrics,
            "metrics": {},
            "agent_score": None,
            "agent_score_formula_version": AGENT_SCORE_FORMULA_VERSION,
            "agent_score_weights": AGENT_SCORE_WEIGHTS,
            "judge": {"model": JUDGE_MODEL},
            "answer_preview": compact_text(row.get("answer"), 800),
            "context_count": len(contexts),
            "generation_elapsed_s": row.get("elapsed_s"),
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


# 完成 safe mean 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def safe_mean(values: Sequence[float]) -> Optional[float]:
    nums = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not nums:
        return None
    return round(sum(nums) / len(nums), 6)


# 汇总 AgentScore 评分日志，输出总体均值、分类型指标和工具路由统计。
def summarize_scores(generation_rows: Sequence[Dict[str, Any]], score_rows: Sequence[Dict[str, Any]], pending_count: int, score_log_path: Path) -> Dict[str, Any]:
    latest_by_key, _ = build_latest_maps(score_rows)
    latest_rows = list(latest_by_key.values())
    success_rows = [r for r in latest_rows if r.get("status") == "success" and r.get("scoring_backend") == SCORING_BACKEND]
    failed_rows = [r for r in latest_rows if r.get("status") != "success" and r.get("scoring_backend") == SCORING_BACKEND]

    metric_names = ["tool_usefulness", "planning_score", "answer_relevancy", "faithfulness", "correctness", "completeness"]
    metric_means: Dict[str, Optional[float]] = {}
    metric_counts: Dict[str, int] = {}
    for name in metric_names:
        vals = []
        for r in success_rows:
            v = (r.get("metrics") or {}).get(name)
            if v is not None:
                vals.append(float(v))
        metric_means[name] = safe_mean(vals)
        metric_counts[name] = len(vals)

    # 完成 bool rate 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
    def bool_rate(field_path: Tuple[str, ...]) -> Optional[float]:
        vals: List[float] = []
        for r in success_rows:
            cur: Any = r
            for part in field_path:
                if not isinstance(cur, dict):
                    cur = None
                    break
                cur = cur.get(part)
            if cur is not None:
                vals.append(1.0 if bool(cur) else 0.0)
        return safe_mean(vals)

    # 完成 avg field 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
    def avg_field(field_path: Tuple[str, ...]) -> Optional[float]:
        vals: List[float] = []
        for r in success_rows:
            cur: Any = r
            for part in field_path:
                if not isinstance(cur, dict):
                    cur = None
                    break
                cur = cur.get(part)
            if cur is not None:
                try:
                    vals.append(float(cur))
                except Exception:
                    pass
        return safe_mean(vals)

    # 完成 count by 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
    def count_by(field: str, rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in rows:
            v = str(r.get(field) or "unknown")
            out[v] = out.get(v, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: kv[0]))

    # 按类型分组的主指标，方便定位是哪类工具拖分。
    by_type: Dict[str, Dict[str, Any]] = {}
    for qtype in sorted({str(r.get("question_type") or "unknown") for r in success_rows}):
        group = [r for r in success_rows if str(r.get("question_type") or "unknown") == qtype]
        by_type[qtype] = {
            "count": len(group),
            "tool_correct": safe_mean([1.0 if (r.get("tool_metrics") or {}).get("tool_correct") else 0.0 for r in group]),
            "first_tool_correct": safe_mean([1.0 if (r.get("tool_metrics") or {}).get("first_tool_correct") else 0.0 for r in group]),
            "agent_score": safe_mean([x for x in (compute_agent_score(r.get("metrics") or {}, r.get("tool_metrics") or {}) for r in group) if x is not None]),
            "tool_route_score": safe_mean([compute_tool_route_score(r.get("tool_metrics") or {}) for r in group]),
            "tool_usefulness": safe_mean([float((r.get("metrics") or {}).get("tool_usefulness")) for r in group if (r.get("metrics") or {}).get("tool_usefulness") is not None]),
            "planning_score": safe_mean([float((r.get("metrics") or {}).get("planning_score")) for r in group if (r.get("metrics") or {}).get("planning_score") is not None]),
            "answer_relevancy": safe_mean([float((r.get("metrics") or {}).get("answer_relevancy")) for r in group if (r.get("metrics") or {}).get("answer_relevancy") is not None]),
            "faithfulness": safe_mean([float((r.get("metrics") or {}).get("faithfulness")) for r in group if (r.get("metrics") or {}).get("faithfulness") is not None]),
            "correctness": safe_mean([float((r.get("metrics") or {}).get("correctness")) for r in group if (r.get("metrics") or {}).get("correctness") is not None]),
            "completeness": safe_mean([float((r.get("metrics") or {}).get("completeness")) for r in group if (r.get("metrics") or {}).get("completeness") is not None]),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "scoring_backend": SCORING_BACKEND,
        "generated_at": now_iso(),
        "generation_success_rows": len(generation_rows),
        "score_latest_rows": len(latest_rows),
        "score_success_count": len(success_rows),
        "score_failed_count": len(failed_rows),
        "pending_count_this_run_start": pending_count,
        "question_type_counts_success": count_by("question_type", success_rows),
        "metric_counts": metric_counts,
        "metric_means_1_to_5": metric_means,
        "tool_correct_accuracy": bool_rate(("tool_metrics", "tool_correct")),
        "tool_correct_strict_accuracy": bool_rate(("tool_metrics", "tool_correct_strict")),
        "tool_correct_lenient_accuracy": bool_rate(("tool_metrics", "tool_correct_lenient")),
        "first_tool_accuracy": bool_rate(("tool_metrics", "first_tool_correct")),
        "tool_coverage_avg": avg_field(("tool_metrics", "tool_coverage")),
        "agent_score_avg_0_to_1": safe_mean([x for x in (compute_agent_score(r.get("metrics") or {}, r.get("tool_metrics") or {}) for r in success_rows) if x is not None]),
        "agent_score_stored_avg_0_to_1": safe_mean([float(r.get("agent_score")) for r in success_rows if r.get("agent_score") is not None]),
        "tool_route_score_avg_0_to_1": safe_mean([compute_tool_route_score(r.get("tool_metrics") or {}) for r in success_rows]),
        "agent_score_formula_version": AGENT_SCORE_FORMULA_VERSION,
        "agent_score_weights": AGENT_SCORE_WEIGHTS,
        "tool_route_weights": TOOL_ROUTE_WEIGHTS,
        "by_question_type": by_type,
        "score_log_path": str(score_log_path),
        "failed_eval_keys": [r.get("eval_key") for r in failed_rows[:50]],
        "note": "summary 阶段会调用 compute_agent_score() 基于原始维度动态重算 agent_score。faithfulness 只评估是否忠于工具证据；correctness 单独评估是否符合 ground_truth/事实正确性。",
    }


# 串联 evaluation_agent 脚本的参数读取、资源加载、批处理执行和结果写出。
def main() -> None:
    parser = argparse.ArgumentParser(description="Score cached KAIgent answers with rule metrics + Qwen3.5-Plus judge.")
    parser.add_argument("--cache-path", type=str, default=str(DEFAULT_AGENT_GENERATION_CACHE), help="agent_generation_cache.jsonl 路径")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="默认 KAIgent/eval_outputs")
    parser.add_argument("--api-key-path", type=str, default=str(DEFAULT_QWEN_API_KEY_PATH), help="Qwen_API.txt 路径")
    parser.add_argument("--sample-limit", type=int, default=0, help="只评分前 N 条可用生成缓存；0 表示全量")
    parser.add_argument("--max-workers", type=int, default=JUDGE_MAX_WORKERS, help="judge 并发数")
    parser.add_argument("--retry-failed", action="store_true", default=RETRY_FAILED_SCORE)
    parser.add_argument("--no-retry-failed", action="store_false", dest="retry_failed")
    parser.add_argument("--retry-partial", action="store_true", default=RETRY_PARTIAL_SCORE)
    parser.add_argument("--no-retry-partial", action="store_false", dest="retry_partial")
    args = parser.parse_args()

    cache_path = Path(args.cache_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    api_key_path = Path(args.api_key_path).expanduser().resolve()
    score_log_path = output_dir / SCORE_LOG_FILENAME
    summary_path = output_dir / SCORE_SUMMARY_FILENAME

    generation_raw_rows = load_jsonl_rows(cache_path)
    generation_rows = normalize_generation_rows(generation_raw_rows)
    if args.sample_limit and args.sample_limit > 0:
        generation_rows = generation_rows[: args.sample_limit]

    score_existing_rows = load_jsonl_rows(score_log_path)
    score_by_key, _ = build_latest_maps(score_existing_rows)
    pending = [row for row in generation_rows if not should_skip_score(row, score_by_key, args.retry_failed, args.retry_partial)]

    print(f"生成缓存: {cache_path}；读取行数: {len(generation_raw_rows)}")
    print(f"可评分生成结果: {len(generation_rows)}")
    print(f"评分日志: {score_log_path}；已有行数: {len(score_existing_rows)}")
    print(f"本次待评分: {len(pending)}")
    print(f"Judge: {JUDGE_MODEL}; max_workers={args.max_workers}")

    # 提前检查 API key，避免跑到一半才发现路径错误。
    _ = load_api_key(api_key_path)

    new_rows: List[Dict[str, Any]] = []
    if pending:
        max_workers = max(1, int(args.max_workers or 1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_to_row = {ex.submit(score_one, row, api_key_path): row for row in pending}
            completed = 0
            for fut in concurrent.futures.as_completed(future_to_row):
                completed += 1
                source_row = future_to_row[fut]
                try:
                    scored = fut.result()
                except Exception as exc:
                    scored = {
                        "schema_version": SCHEMA_VERSION,
                        "scoring_backend": SCORING_BACKEND,
                        "status": "failed",
                        "eval_key": source_row.get("eval_key"),
                        "sample_index": source_row.get("sample_index"),
                        "created_at": now_iso(),
                        "question": source_row.get("question"),
                        "question_type": source_row.get("question_type"),
                        "expected_tool": source_row.get("expected_tool"),
                        "expected_tools": source_row.get("expected_tools") or [],
                        "tool_metrics": compute_tool_metrics(source_row),
                        "metrics": {},
                        "agent_score": None,
                        "agent_score_formula_version": AGENT_SCORE_FORMULA_VERSION,
                        "agent_score_weights": AGENT_SCORE_WEIGHTS,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                append_jsonl_safe(score_log_path, scored)
                new_rows.append(scored)
                print(
                    f"[{completed}/{len(pending)}] status={scored.get('status')} "
                    f"qtype={scored.get('question_type')} "
                    f"tool={((scored.get('tool_metrics') or {}).get('tool_correct'))} "
                    f"agent_score={scored.get('agent_score')} "
                    f"question={str(scored.get('question') or '')[:60]}"
                )

                latest_rows = score_existing_rows + new_rows
                summary = summarize_scores(generation_rows, latest_rows, len(pending), score_log_path)
                write_json(summary_path, summary)

    final_score_rows = score_existing_rows + new_rows
    summary = summarize_scores(generation_rows, final_score_rows, len(pending), score_log_path)
    write_json(summary_path, summary)
    print("\n评分阶段完成。")
    print(json.dumps(to_jsonable(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
