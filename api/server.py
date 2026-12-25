"""KAIgent FastAPI HTTP 接口封装"""
from __future__ import annotations

import sys
from pathlib import Path

API_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = API_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import asyncio
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from agent import settings  # noqa: F401  加载 .env
from agent.core import run_agent

# 配置区
API_HOST = "0.0.0.0"
API_PORT = 8000
API_KEY = os.getenv("KAIGENT_API_KEY", "")
RATE_LIMIT = "10/minute"
TASK_STORE: Dict[str, Dict[str, Any]] = {}

# run_agent 是同步阻塞函数：LLM 调用 / MCP 工具调用 / 网络 IO 都放到线程池执行，避免阻塞 event loop。
_executor = ThreadPoolExecutor(max_workers=4)

# 日志：写入 KAIgent/logs/api.log
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
API_LOG_PATH = LOG_DIR / "api.log"

logger = logging.getLogger("kaigent_api")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    file_handler = RotatingFileHandler(
        API_LOG_PATH,
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(file_handler)

# 限流
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="KAIgent API",
    description="HTTP API wrapper for KAIgent agent.core.run_agent().",
    version="1.0.0",
)
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    lambda request, exc: JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"error": "Rate limit exceeded", "detail": str(exc)},
    ),
)
app.add_middleware(SlowAPIMiddleware)


class QueryRequest(BaseModel):
    question: str = Field(..., description="用户问题")
    session_id: str = Field(default="default", description="调用方维护的会话 ID；API 层暂不保存历史")


class QueryResponse(BaseModel):
    answer: str
    elapsed_s: float


class AsyncQueryResponse(BaseModel):
    task_id: str


class TaskResultResponse(BaseModel):
    status: Literal["pending", "done", "error"]
    result: Optional[Dict[str, Any]] = None


async def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """校验 X-API-Key。API_KEY 为空时跳过校验，便于本地开发。"""
    if not API_KEY:
        return
    if x_api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key",
        )


def _validate_question(question: str) -> str:
    question = (question or "").strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="question 不能为空",
        )
    return question


async def run_agent_in_thread(question: str, chat_history: list) -> tuple:
    """在线程池中执行同步 run_agent，避免阻塞 FastAPI event loop。"""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, run_agent, question, chat_history)


async def _execute_query(question: str) -> Dict[str, Any]:
    """执行一次 Agent 查询。API 层不维护历史，每次传空 chat_history。"""
    started_at = time.perf_counter()
    final_answer, _updated_history = await run_agent_in_thread(question, [])
    elapsed_s = round(time.perf_counter() - started_at, 3)
    return {"answer": final_answer, "elapsed_s": elapsed_s}


async def _run_async_task(task_id: str, question: str) -> None:
    TASK_STORE[task_id] = {"status": "pending", "result": None}
    try:
        result = await _execute_query(question)
        TASK_STORE[task_id] = {"status": "done", "result": result}
    except Exception as exc:
        logger.exception("Async task failed: task_id=%s", task_id)
        TASK_STORE[task_id] = {
            "status": "error",
            "result": {"error": "Internal error", "detail": str(exc)},
        }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """全局异常处理：记录日志，并返回统一 JSON 格式。"""
    logger.exception("Unhandled exception: %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal error", "detail": str(exc)},
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    """健康检查端点，不需要鉴权。"""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
@limiter.limit(RATE_LIMIT)
async def query(
    request: Request,
    payload: QueryRequest,
    _: None = Depends(verify_api_key),
) -> Dict[str, Any]:
    """同步查询：等待 Agent 完整执行后返回结果，适合本地测试。"""
    question = _validate_question(payload.question)
    logger.info("Received sync query: session_id=%s", payload.session_id)
    return await _execute_query(question)


@app.post("/query/async", response_model=AsyncQueryResponse)
@limiter.limit(RATE_LIMIT)
async def query_async(
    request: Request,
    payload: QueryRequest,
    _: None = Depends(verify_api_key),
) -> Dict[str, str]:
    """异步查询：立即返回 task_id，后台执行 Agent。"""
    question = _validate_question(payload.question)
    task_id = str(uuid.uuid4())
    TASK_STORE[task_id] = {"status": "pending", "result": None}
    logger.info("Received async query: task_id=%s session_id=%s", task_id, payload.session_id)
    asyncio.create_task(_run_async_task(task_id, question))
    return {"task_id": task_id}


@app.get("/query/result/{task_id}", response_model=TaskResultResponse)
async def query_result(
    task_id: str,
    _: None = Depends(verify_api_key),
) -> Dict[str, Any]:
    """查询异步任务结果。"""
    task = TASK_STORE.get(task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="task_id 不存在")
    return task


@app.on_event("shutdown")
def shutdown_executor() -> None:
    """关闭线程池。"""
    _executor.shutdown(wait=False, cancel_futures=True)
