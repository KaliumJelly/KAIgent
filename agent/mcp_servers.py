# MCP Server 封装层：把 rag_search、web_search、paper_search 以标准工具协议暴露给 Agent。

"""
mcp_servers.py —— KAIgent MCP 工具服务端

每个工具是一个独立 MCP Server，通过 stdio 与 Agent 通信。
本文件只负责 MCP Server 与轻量测试客户端，不改动 Agent 的 Planner / Researcher / Synthesizer 架构。

运行方式（在 KAIgent 根目录下）：
    python -m agent.mcp_servers rag
    python -m agent.mcp_servers web
    python -m agent.mcp_servers paper

Python 测试客户端：
    python -m agent.mcp_servers test rag "Transformer注意力机制"
    python -m agent.mcp_servers test web "最新的GPT模型"
    python -m agent.mcp_servers test paper "reinforcement learning LLM"
    python -m agent.mcp_servers test-twice rag "Transformer注意力机制"

"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import threading
import time
import traceback
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# 配置区
MCP_SERVER_VERSION = "0.4.0-step4"
MCP_RAG_SERVER_NAME = "kaigent-rag"
MCP_WEB_SERVER_NAME = "kaigent-web"
MCP_PAPER_SERVER_NAME = "kaigent-paper"

# RAG 首次启动包含知识库懒加载；web/paper 不需要同样长的等待。
MCP_RAG_TOOL_CALL_TIMEOUT_S = 1800
MCP_WEB_TOOL_CALL_TIMEOUT_S = 180
MCP_PAPER_TOOL_CALL_TIMEOUT_S = 240
MCP_DEFAULT_TOOL_CALL_TIMEOUT_S = 600

MCP_RAG_PRELOAD_IMPORTS_ON_MAIN_THREAD = True
MCP_LOG_MAX_BYTES = 10 * 1024 * 1024
MCP_LOG_BACKUP_COUNT = 3

CODE_DIR = Path(__file__).resolve().parent
KAIGENT_ROOT = CODE_DIR.parent if CODE_DIR.name.lower() in {"code", "agent"} else CODE_DIR
LOG_DIR = KAIGENT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

MCP_SERVER_LOG_PATH = LOG_DIR / "mcp_server.log"
MCP_SERVER_STDERR_LOG_PATH = LOG_DIR / "mcp_server_stderr.log"

# 确保从 KAIgent 根目录导入 package 结构；保留直接脚本运行兼容。
for _p in (KAIGENT_ROOT, CODE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# 构造 logger，把上游零散信息整理成后续模块需要的结构。
def _build_logger(name: str, path: Path, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = RotatingFileHandler(
            str(path),
            maxBytes=MCP_LOG_MAX_BYTES,
            backupCount=MCP_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s [%(process)d:%(threadName)s] [%(name)s] %(levelname)s: %(message)s"))
        logger.addHandler(handler)
    return logger


logger = _build_logger("kaigent-mcp-server", MCP_SERVER_LOG_PATH, logging.INFO)

for noisy_logger in ("httpx", "httpcore", "zhipuai", "urllib3", "qdrant_client"):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

_SERVER_STDERR_HANDLE = None
_TOOL_STDOUT_LOCK = threading.RLock()
_TOOL_FUNCS_CACHE: Optional[Dict[str, Callable[[str], str]]] = None

SERVER_TO_TOOL: Dict[str, str] = {
    "rag": "rag_search",
    "web": "web_search",
    "paper": "paper_search",
}

# I/O 保护：保证 MCP stdout 不被普通日志/print 污染
# 处理 redirect server stderr to file 相关的路径或文件定位问题，减少不同运行目录带来的差异。
def _redirect_server_stderr_to_file() -> None:
    """server 模式启动后把 stderr 重定向到文件，避免 stderr pipe 阻塞。"""
    global _SERVER_STDERR_HANDLE
    if _SERVER_STDERR_HANDLE is not None:
        return
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        _SERVER_STDERR_HANDLE = open(MCP_SERVER_STDERR_LOG_PATH, "a", encoding="utf-8", buffering=1)
        sys.stderr = _SERVER_STDERR_HANDLE
        try:
            os.dup2(_SERVER_STDERR_HANDLE.fileno(), 2)
        except Exception:
            pass
        sys.stderr.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] stderr redirected to {MCP_SERVER_STDERR_LOG_PATH}\n")
        sys.stderr.flush()
    except Exception as exc:
        try:
            sys.stderr.write(f"[KAIgent MCP] stderr 重定向失败：{type(exc).__name__}: {exc}\n")
            sys.stderr.flush()
        except Exception:
            pass

# 处理 temporary redirect process stdout to devnull 相关的路径或文件定位问题，减少不同运行目录带来的差异。
@contextlib.contextmanager
def _temporary_redirect_process_stdout_to_devnull(label: str):
    """临时把进程 fd=1 重定向到 devnull。"""
    old_stdout = sys.stdout
    saved_fd = None
    devnull_handle = None
    try:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        saved_fd = os.dup(1)
        devnull_handle = open(os.devnull, "w", encoding="utf-8")
        os.dup2(devnull_handle.fileno(), 1)
        sys.stdout = devnull_handle
        yield
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        try:
            if saved_fd is not None:
                os.dup2(saved_fd, 1)
        except Exception:
            pass
        try:
            if saved_fd is not None:
                os.close(saved_fd)
        except Exception:
            pass
        sys.stdout = old_stdout
        try:
            if devnull_handle is not None:
                devnull_handle.close()
        except Exception:
            pass
        logger.info("stdout_restore_after_%s", label)


# 处理 temporary redirect python stdout to devnull 相关的路径或文件定位问题，减少不同运行目录带来的差异。
@contextlib.contextmanager
def _temporary_redirect_python_stdout_to_devnull():
    """工具函数执行期间拦截 Python 层 print，避免污染 MCP stdout。"""
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        with contextlib.redirect_stdout(devnull):
            yield


# RAG 主线程预导入
def _preload_rag_imports_on_main_thread() -> None:
    """在 rag MCP server 进入 stdio_server 前，于 MainThread 预导入 RAG 重依赖。"""
    if not MCP_RAG_PRELOAD_IMPORTS_ON_MAIN_THREAD:
        logger.info("rag_preload_skipped enabled=false")
        return
    t0 = time.perf_counter()
    logger.info("rag_preload_start pid=%s code_dir=%s", os.getpid(), CODE_DIR)
    try:
        with _temporary_redirect_process_stdout_to_devnull("rag_preload"):
            from agent import core as agent_core  # noqa: F401
            import numpy  # noqa: F401
            import qdrant_client  # noqa: F401
            if hasattr(agent_core, "_import_rag_modules"):
                agent_core._import_rag_modules()  # type: ignore[attr-defined]
        logger.info("rag_preload_done elapsed_s=%.3f", time.perf_counter() - t0)
    except Exception as exc:
        logger.error(
            "rag_preload_failed elapsed_s=%.3f error=%s: %s\n%s",
            time.perf_counter() - t0,
            type(exc).__name__,
            exc,
            traceback.format_exc(),
        )
        # 不退出：让 MCP server 继续启动，后续 call_tool 会把真实错误返回给客户端。


# 现有工具函数懒加载
# 读取 tool funcs 所需的数据或配置，并处理缺失/空文件等边界情况。
def _load_tool_funcs() -> Dict[str, Callable[[str], str]]:
    global _TOOL_FUNCS_CACHE
    if _TOOL_FUNCS_CACHE is not None:
        return _TOOL_FUNCS_CACHE

    t0 = time.perf_counter()
    logger.info("lazy_import_agent_core_start")
    try:
        from agent.core import paper_search_tool, rag_search_tool, web_search_tool
    except Exception:
        logger.exception("lazy_import_agent_core_failed")
        raise

    _TOOL_FUNCS_CACHE = {
        "rag_search": rag_search_tool,
        "web_search": web_search_tool,
        "paper_search": paper_search_tool,
    }
    logger.info("lazy_import_agent_core_done elapsed_s=%.3f", time.perf_counter() - t0)
    return _TOOL_FUNCS_CACHE


# 获取 tool func，集中封装路径、状态或资源访问逻辑。
def _get_tool_func(tool_name: str) -> Callable[[str], str]:
    funcs = _load_tool_funcs()
    func = funcs.get(tool_name)
    if func is None:
        raise ValueError(f"未知工具 {tool_name}")
    return func


# 通用工具函数
# 压缩或截断长文本，在尽量保留关键信息的同时控制 prompt、日志和缓存体积。
def _compact(text: Any, max_chars: int = 4000) -> str:
    s = str(text or "").strip()
    return s if len(s) <= max_chars else s[:max_chars].rstrip() + "\n...（内容过长，已截断）"

# 完成 safe get query 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _safe_get_query(arguments: Optional[Dict[str, Any]]) -> str:
    if not isinstance(arguments, dict):
        return ""
    return str(arguments.get("query") or "").strip()


# 处理 timeout for tool 的工具调用或工具统计信息，让 Agent trace 更容易分析。
def _timeout_for_tool(tool_name: str) -> int:
    if tool_name == "rag_search":
        return MCP_RAG_TOOL_CALL_TIMEOUT_S
    if tool_name == "web_search":
        return MCP_WEB_TOOL_CALL_TIMEOUT_S
    if tool_name == "paper_search":
        return MCP_PAPER_TOOL_CALL_TIMEOUT_S
    return MCP_DEFAULT_TOOL_CALL_TIMEOUT_S

# 生成稳定的 new call id，用于缓存命中、样本去重或数据库主键映射。
def _new_call_id(tool_name: str) -> str:
    return f"{tool_name}-{int(time.time() * 1000)}-{os.getpid()}"

# 调用外部模型或服务完成 sync tool safely，并集中处理返回结构。
def _call_sync_tool_safely(tool_name: str, query: str, call_id: str) -> str:
    """在线程中执行同步工具函数，并保护 MCP stdout。"""
    t0 = time.perf_counter()
    logger.info("call_id=%s tool_start tool=%s query=%s", call_id, tool_name, _compact(query, 300))
    try:
        func = _get_tool_func(tool_name)
        with _TOOL_STDOUT_LOCK:
            with _temporary_redirect_python_stdout_to_devnull():
                result = str(func(query))
        logger.info("call_id=%s tool_done tool=%s elapsed_s=%.3f result_chars=%s", call_id, tool_name, time.perf_counter() - t0, len(result or ""))
        return result
    except Exception as exc:
        logger.error(
            "call_id=%s tool_failed tool=%s elapsed_s=%.3f error=%s: %s\n%s",
            call_id,
            tool_name,
            time.perf_counter() - t0,
            type(exc).__name__,
            exc,
            traceback.format_exc(),
        )
        return f"{tool_name} 工具函数执行失败：{type(exc).__name__}: {exc}"

# 完成 query input schema 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _query_input_schema(description: str) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": description,
            }
        },
        "required": ["query"],
    }


# 处理 tool description 的工具调用或工具统计信息，让 Agent trace 更容易分析。
def _tool_description(tool_name: str) -> str:
    if tool_name == "rag_search":
        return "在 KAIStudy 个人知识库中检索论文、书籍、技术文档等学习资料的相关片段。"
    if tool_name == "web_search":
        return "调用 Bocha Web Search 检索最新动态、当前版本、API 文档、安装报错、政策价格等时效或事实敏感信息。"
    if tool_name == "paper_search":
        return "调用 Semantic Scholar 检索论文元信息，返回标题、作者、年份、引用数、venue、链接和摘要；适合论文发现类问题。"
    return "KAIgent MCP 工具。"


# 完成 query description 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _query_description(tool_name: str) -> str:
    if tool_name == "rag_search":
        return "面向个人知识库检索的具体查询。"
    if tool_name == "web_search":
        return "面向网络搜索的具体查询，时效问题建议包含年份/月、官方、release notes、文档等限定词。"
    if tool_name == "paper_search":
        return "面向论文搜索的关键词，优先使用英文核心术语、算法名或研究方向。"
    return "查询词。"


# 从输入文本或结构中抽取 result text，供检索、评分或 trace 使用。
def _extract_result_text(result: Any) -> str:
    content = getattr(result, "content", None)
    if content is None and isinstance(result, dict):
        content = result.get("content")
    if not content:
        return str(result)

    parts = []
    for item in content:
        text = getattr(item, "text", None)
        if text is None and isinstance(item, dict):
            text = item.get("text")
        if text is not None:
            parts.append(str(text))
        else:
            parts.append(str(item))
    return "\n".join(parts).strip()


# 通用 MCP Server 工厂
# 处理 create single tool server 的工具调用或工具统计信息，让 Agent trace 更容易分析。
def create_single_tool_server(server_name: str, tool_name: str) -> Server:
    """创建只暴露一个工具的 MCP Server。"""
    if tool_name not in {"rag_search", "web_search", "paper_search"}:
        raise ValueError(f"未知工具：{tool_name}")

    server = Server(server_name)

    # 处理 list tools 的工具调用或工具统计信息，让 Agent trace 更容易分析。
    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        logger.info("list_tools server=%s tool=%s", server_name, tool_name)
        return [
            types.Tool(
                name=tool_name,
                description=_tool_description(tool_name),
                inputSchema=_query_input_schema(_query_description(tool_name)),
            )
        ]

    # 调用外部模型或服务完成 tool，并集中处理返回结构。
    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
        if name != tool_name:
            raise ValueError(f"未知工具: {name}")

        query = _safe_get_query(arguments)
        if not query:
            return [types.TextContent(type="text", text=f"错误：{tool_name} 的 query 不能为空。")]

        call_id = _new_call_id(tool_name)
        t0 = time.perf_counter()
        logger.info("call_id=%s call_received server=%s tool=%s timeout_s=%s query=%s", call_id, server_name, tool_name, _timeout_for_tool(tool_name), _compact(query, 500))

        try:
            result = await asyncio.to_thread(_call_sync_tool_safely, tool_name, query, call_id)
            elapsed = time.perf_counter() - t0
            logger.info("call_id=%s call_returning tool=%s elapsed_s=%.3f result_chars=%s", call_id, tool_name, elapsed, len(result or ""))
            return [types.TextContent(type="text", text=result)]
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            logger.error("call_id=%s call_failed tool=%s elapsed_s=%.3f error=%s: %s\n%s", call_id, tool_name, elapsed, type(exc).__name__, exc, traceback.format_exc())
            err = f"{tool_name} MCP Server 调用失败：{type(exc).__name__}: {exc}"
            return [types.TextContent(type="text", text=err)]

    return server


# RAG / Web / Paper MCP Server
# 完成 create rag server 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def create_rag_server() -> Server:
    return create_single_tool_server(MCP_RAG_SERVER_NAME, "rag_search")


# 完成 create web server 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def create_web_server() -> Server:
    return create_single_tool_server(MCP_WEB_SERVER_NAME, "web_search")


# 完成 create paper server 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def create_paper_server() -> Server:
    return create_single_tool_server(MCP_PAPER_SERVER_NAME, "paper_search")


# 执行 stdio server 的完整流程，封装该阶段的输入、输出和异常处理。
async def _run_stdio_server(server: Server, server_name: str) -> None:
    logger.info("server_start name=%s version=%s pid=%s code_dir=%s", server_name, MCP_SERVER_VERSION, os.getpid(), CODE_DIR)
    async with stdio_server() as streams:
        logger.info("server_stdio_ready name=%s", server_name)
        await server.run(streams[0], streams[1], server.create_initialization_options())


# 执行 rag server 的完整流程，封装该阶段的输入、输出和异常处理。
async def run_rag_server() -> None:
    await _run_stdio_server(create_rag_server(), MCP_RAG_SERVER_NAME)


# 执行 web server 的完整流程，封装该阶段的输入、输出和异常处理。
async def run_web_server() -> None:
    await _run_stdio_server(create_web_server(), MCP_WEB_SERVER_NAME)


# 执行 paper server 的完整流程，封装该阶段的输入、输出和异常处理。
async def run_paper_server() -> None:
    await _run_stdio_server(create_paper_server(), MCP_PAPER_SERVER_NAME)


# 轻量测试客户端：不依赖 Node.js Inspector

# 调用外部模型或服务完成 once in session，并集中处理返回结构。
async def _call_once_in_session(session: Any, tool_name: str, query: str, timeout_s: int, label: str) -> str:
    t0 = time.perf_counter()
    print(f"[{label}] 调用工具: {tool_name}; timeout={timeout_s}s")
    try:
        try:
            result = await session.call_tool(
                tool_name,
                {"query": query},
                read_timeout_seconds=timedelta(seconds=timeout_s),
            )
        except TypeError:
            result = await session.call_tool(tool_name, {"query": query})
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(f"[{label}] 调用失败: {type(exc).__name__}: {exc}; elapsed={elapsed:.2f}s")
        print(f"请查看日志：{MCP_SERVER_LOG_PATH} / {MCP_SERVER_STDERR_LOG_PATH}")
        raise

    elapsed = time.perf_counter() - t0
    text = _extract_result_text(result)
    print(f"[{label}] 调用完成: elapsed={elapsed:.2f}s; result_chars={len(text or '')}")
    print("结果预览:")
    print(_compact(text, 1200))
    return text


# 完成 test server 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
async def test_server(server_name: str, query: str, repeat: int = 1) -> None:
    """启动指定 MCP Server 子进程，在同一连接里调用一次或多次。"""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    server_name = str(server_name or "").strip().lower()
    if server_name not in SERVER_TO_TOOL:
        raise ValueError(f"未知 server: {server_name}。可选：rag / web / paper")

    tool_name = SERVER_TO_TOOL[server_name]
    timeout_s = _timeout_for_tool(tool_name)
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).resolve()), server_name],
    )

    print(f"启动 MCP Server: {server_name}")
    print(f"server script: {Path(__file__).resolve()}")
    print(f"日志目录: {LOG_DIR}")
    print(f"server 日志: {MCP_SERVER_LOG_PATH}")
    print(f"stderr 日志: {MCP_SERVER_STDERR_LOG_PATH}")
    print(f"等待超时: {timeout_s}s")

    t0 = time.perf_counter()
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(
            read,
            write,
            read_timeout_seconds=timedelta(seconds=timeout_s),
        ) as session:
            await session.initialize()
            print(f"initialize 完成: elapsed={time.perf_counter() - t0:.2f}s")
            tools = await session.list_tools()
            available_tools = [t.name for t in tools.tools]
            print(f"可用工具: {available_tools}")

            for i in range(1, repeat + 1):
                label = f"call-{i}"
                await _call_once_in_session(session, tool_name, query, timeout_s, label)


# 完成 test all servers 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
async def test_all_servers(query: str) -> None:
    default_queries = {
        "rag": query or "Transformer注意力机制",
        "web": query or "最新的GPT模型 官方 release notes",
        "paper": query or "reinforcement learning LLM",
    }
    for name in ("rag", "web", "paper"):
        print("=" * 80)
        print(f"开始测试 MCP server: {name}")
        await test_server(name, default_queries[name], repeat=1)



# 命令行入口
# 判断输入是否符合 server mode 条件，用于选择后续处理分支。
def _is_server_mode(mode: str) -> bool:
    return mode in {"rag", "web", "paper"}

# 完成 usage 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
def _usage() -> str:
    return (
        "用法：\n"
        "  python -m agent.mcp_servers rag\n"
        "  python -m agent.mcp_servers web\n"
        "  python -m agent.mcp_servers paper\n"
        "  python -m agent.mcp_servers test rag \"Transformer注意力机制\"\n"
        "  python -m agent.mcp_servers test-twice rag \"Transformer注意力机制\"\n"
        "  python -m agent.mcp_servers test web \"最新的GPT模型\"\n"
        "  python -m agent.mcp_servers test paper \"reinforcement learning LLM\"\n"
        "  python -m agent.mcp_servers test all\n"
    )


# 完成 amain 这个独立处理步骤，主要用于衔接本模块上下游的数据结构。
async def _amain() -> None:
    mode = sys.argv[1].strip().lower() if len(sys.argv) > 1 else "rag"

    if _is_server_mode(mode):
        _redirect_server_stderr_to_file()
        logger.info("server_mode_enter mode=%s argv=%s", mode, sys.argv)
        if mode == "rag":
            _preload_rag_imports_on_main_thread()
            await run_rag_server()
            return
        if mode == "web":
            await run_web_server()
            return
        if mode == "paper":
            await run_paper_server()
            return

    if mode in {"test", "test-twice"}:
        target = sys.argv[2].strip().lower() if len(sys.argv) > 2 else "rag"
        query = " ".join(sys.argv[3:]).strip()
        repeat = 2 if mode == "test-twice" else 1
        if target == "all":
            await test_all_servers(query)
        else:
            if not query:
                query = {
                    "rag": "Transformer注意力机制",
                    "web": "最新的GPT模型 官方 release notes",
                    "paper": "reinforcement learning LLM",
                }.get(target, "Transformer注意力机制")
            await test_server(target, query, repeat=repeat)
        return

    sys.stderr.write(f"未知 server 或模式: {mode}\n{_usage()}")
    sys.stderr.flush()
    sys.exit(1)


def main() -> None:
    """命令行入口，供 python -m agent.mcp_servers 或导入后调用。"""
    asyncio.run(_amain())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("MCP server/test client 被用户中断")
    except Exception as exc:
        logger.error("MCP server/test client 异常退出：%s\n%s", exc, traceback.format_exc())
        try:
            sys.stderr.write(f"MCP server/test client 异常退出：{type(exc).__name__}: {exc}\n")
            sys.stderr.flush()
        except Exception:
            pass
        sys.exit(1)
