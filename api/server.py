"""HTTP 接口：同步查询、流式查询、异步查询和健康检查。"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import uuid
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal
from weakref import WeakValueDictionary

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, StringConstraints
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from agent.harness import trash
from agent.harness.chat import SessionDeleted, chat
from agent.harness.tidy import tidy_later, tidy_on_start
from agent.harness.toolbox import open_toolbox
from agent.llm import models
from agent.runtime.loop import Event

logger = logging.getLogger("kaigent.api")

RATE_LIMIT = "10/minute"
# 后台任务只保存在内存里，超过数量后丢弃最久没用的。
MAX_KEPT = 1000


# 每个会话一把锁，没有请求在用时自动清除。
LOCKS: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
TASKS: OrderedDict[str, asyncio.Task[dict[str, Any]]] = OrderedDict()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    models.current().key()  # 模型配置不对、缺 key 时启动就报错，不等到第一个请求
    app.state.toolbox = open_toolbox()
    await app.state.toolbox.schemas()  # 先连好知识库，第一个请求不用等；连不上时只记录警告
    trash.clean()
    tidy_on_start()
    yield
    await app.state.toolbox.close()


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="KAIgent API", version="2.0.0", lifespan=lifespan)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limited(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(status_code=429, content={"error": "请求太频繁", "detail": str(exc)})


@app.exception_handler(SessionDeleted)
async def session_deleted(request: Request, exc: SessionDeleted) -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": str(exc)})


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("请求失败：%s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"error": "内部错误", "detail": type(exc).__name__})


class QueryRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    # 不填就开始新会话；带上返回的 session_id 可以接着问。
    session_id: str | None = None
    # 思考等级，不填就用 models.toml 里的。模型不支持的会换成最接近的。
    thinking: Literal["default", "off", "low", "medium", "high", "max"] | None = None


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    stop_reason: str
    elapsed_s: float


def check_api_key(x_api_key: Annotated[str, Header()] = "") -> None:
    """KAIGENT_API_KEY 为空时不校验，方便本地使用。"""
    expected = os.getenv("KAIGENT_API_KEY", "")
    if expected and not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="X-API-Key 不正确")


def _keep(store: OrderedDict[str, Any], key: str, value: Any) -> None:
    store[key] = value
    store.move_to_end(key)
    if len(store) > MAX_KEPT:
        store.popitem(last=False)


async def _answer(
    payload: QueryRequest, on_event: Callable[[Event], None] = lambda event: None
) -> dict[str, Any]:
    session_id = payload.session_id or uuid.uuid4().hex
    # 同一会话的问题按顺序处理，不同会话互不等待。
    async with LOCKS.setdefault(session_id, asyncio.Lock()):
        run = await chat(session_id, payload.question, app.state.toolbox, on_event, thinking=payload.thinking)
    tidy_later()
    return {
        "answer": run.answer,
        "session_id": session_id,
        "stop_reason": run.stop_reason,
        "elapsed_s": run.elapsed_s,
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def query(request: Request, payload: QueryRequest) -> dict[str, Any]:
    """等 Agent 运行完再返回。"""
    return await _answer(payload)


async def _events(payload: QueryRequest) -> AsyncGenerator[str, None]:
    """依次发送 text、tool、restart 事件，最后是 done 或 error。客户端断开时停止运行。"""
    queue: asyncio.Queue[Event | None] = asyncio.Queue()
    task = asyncio.create_task(_answer(payload, queue.put_nowait))
    task.add_done_callback(lambda _: queue.put_nowait(None))

    def line(event: Event) -> str:
        return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    try:
        while (event := await queue.get()) is not None:
            yield line(event)
        if error := task.exception():
            logger.error("流式查询失败", exc_info=error)
            yield line({"type": "error", "detail": type(error).__name__})
        else:
            yield line({"type": "done", **task.result()})
    finally:
        task.cancel()


@app.post("/query/stream", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def query_stream(request: Request, payload: QueryRequest) -> StreamingResponse:
    """用 SSE 实时返回工具调用和正文。"""
    events = _events(payload)
    return StreamingResponse(events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/query/async", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def query_async(request: Request, payload: QueryRequest) -> dict[str, str]:
    """立即返回 task_id，在后台运行 Agent。"""
    task_id = uuid.uuid4().hex
    _keep(TASKS, task_id, asyncio.create_task(_answer(payload)))
    return {"task_id": task_id}


@app.get("/query/result/{task_id}", dependencies=[Depends(check_api_key)])
async def query_result(task_id: str) -> dict[str, Any]:
    task = TASKS.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="没有这个 task_id")
    if not task.done():
        return {"status": "pending"}
    if task.cancelled() or (error := task.exception()):
        logger.error("后台任务失败：%s", task_id, exc_info=None if task.cancelled() else error)
        return {"status": "error", "detail": "Cancelled" if task.cancelled() else type(error).__name__}
    return {"status": "done", "result": task.result()}
