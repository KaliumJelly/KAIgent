"""HTTP 接口。

/runs 是给网页和命令行用的：在后台运行，可以订阅、插话、排队、停止、继续和确认写入，断开重连不影响运行。
/query 给程序调用，一问一答，没有人确认，所以不能写文件。两者都由 harness/runs.py 运行。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import uuid
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing, asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, StringConstraints
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from agent import settings
from agent.harness import images, knowledge, trash
from agent.harness.chat import NothingToResume, SessionDeleted
from agent.harness.commands import Notice, interpret, listed
from agent.harness.runs import Conflict, Runs
from agent.harness.sessions import default_sessions
from agent.harness.tidy import tidy_on_start
from agent.harness.toolbox import open_toolbox
from agent.i18n import t
from agent.llm import models
from agent.runtime.control import Event

logger = logging.getLogger("kaigent.api")

RATE_LIMIT = "10/minute"
# 后台任务只保存在内存里，超过数量后丢弃最久没用的。
MAX_KEPT = 1000

TASKS: OrderedDict[str, asyncio.Task[dict[str, Any]]] = OrderedDict()
THINKING: OrderedDict[str, str] = OrderedDict()  # 每个会话用 /think 选的思考等级


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    models.current().key()  # 模型配置不对、缺 key 时启动就报错，不等到第一个请求
    app.state.toolbox = open_toolbox()
    await app.state.toolbox.schemas()  # 先连好知识库，第一个请求不用等；连不上时只记录警告
    trash.clean()
    tidy_on_start()
    app.state.runs = Runs(app.state.toolbox)
    yield
    await app.state.runs.close()
    await app.state.toolbox.close()


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="KAIgent API", version=settings.VERSION, lifespan=lifespan)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limited(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(status_code=429, content={"error": t("请求太频繁"), "detail": str(exc)})


@app.exception_handler(SessionDeleted)
async def session_deleted(request: Request, exc: SessionDeleted) -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": str(exc)})


@app.exception_handler(knowledge.KnowledgeError)
async def knowledge_refused(request: Request, exc: knowledge.KnowledgeError) -> JSONResponse:
    status = 503 if isinstance(exc, knowledge.Unavailable) else 409
    return JSONResponse(status_code=status, content={"error": str(exc)})


@app.exception_handler(images.ImageError)
async def image_refused(request: Request, exc: images.ImageError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": str(exc)})


@app.exception_handler(Conflict)
@app.exception_handler(NothingToResume)
async def conflict(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"error": str(exc)})


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("请求失败：%s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"error": t("内部错误"), "detail": type(exc).__name__})


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Level = Literal["default", "off", "low", "medium", "high", "max"]


class QueryRequest(BaseModel):
    question: Text
    # 不填就开始新会话；带上返回的 session_id 可以接着问。
    session_id: str | None = None
    # 思考等级，不填就用 models.toml 里的。模型不支持的会换成最接近的。
    thinking: Level | None = None
    images: list[str] = []  # 先用 POST /images 上传，这里填返回的 id


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    stop_reason: str
    elapsed_s: float


class SteerRequest(BaseModel):
    run_id: str
    text: Text


class QueueRequest(BaseModel):
    text: Text
    thinking: Level | None = None  # 只在马上开始时有用，排队的问题沿用正在回答的
    images: list[str] = []


class StopRequest(BaseModel):
    run_id: str | None = None  # 填了就只停这一次，不会误停后面排队的


class ResumeRequest(BaseModel):
    thinking: Level | None = None


class DecideRequest(BaseModel):
    step: int
    number: int
    choice: Literal["deny", "once", "always"]


def check_api_key(x_api_key: Annotated[str, Header()] = "") -> None:
    """KAIGENT_API_KEY 为空时不校验，方便本地使用。"""
    expected = os.getenv("KAIGENT_API_KEY", "")
    if expected and not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail=t("X-API-Key 不正确"))


def _keep(store: OrderedDict[str, Any], key: str, value: Any) -> None:
    store[key] = value
    store.move_to_end(key)
    if len(store) > MAX_KEPT:
        store.popitem(last=False)


async def _interpret(text: str, session_id: str, attached: list[str], attended: bool = True) -> Notice | str:
    """“/”开头的命令，返回要告诉用户的话；其他的返回要问的问题。attended：有人能确认写入，才能换授权模式。"""
    mode = app.state.runs.mode(session_id) if attended else None
    said = await interpret(text, app.state.toolbox, THINKING.get(session_id), mode)
    if isinstance(said, Notice):
        if said.action == "mode":
            app.state.runs.set_mode(session_id, said.value)
        if said.action == "think":
            _keep(THINKING, session_id, said.value)
        if said.action == "kb":
            return Notice((await knowledge.command(said.value, app.state.toolbox, local=False))[0])
        return said
    return images.ask(said.question, attached)


async def _answer(
    payload: QueryRequest, on_event: Callable[[Event], None] = lambda event: None
) -> dict[str, Any]:
    session_id = payload.session_id or uuid.uuid4().hex
    # 同一会话的问题按顺序处理，不同会话互不等待。
    question = await _interpret(payload.question, session_id, payload.images, attended=False)
    if isinstance(question, Notice):
        text = t("这个接口不能用 /new 和 /resume。") if question.action in ("new", "resume") else question.text
        return {"answer": text, "session_id": session_id, "stop_reason": "notice", "elapsed_s": 0.0}
    run = await app.state.runs.ask(session_id, question, on_event, payload.thinking or THINKING.get(session_id))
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


def _line(event: Event) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _sse(lines: AsyncGenerator[str, None]) -> StreamingResponse:
    return StreamingResponse(lines, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def _events(payload: QueryRequest) -> AsyncGenerator[str, None]:
    """依次发送运行中的事件（见 runtime/control.py），最后是 done 或 error。客户端断开时停止运行。"""
    queue: asyncio.Queue[Event | None] = asyncio.Queue()
    task = asyncio.create_task(_answer(payload, queue.put_nowait))
    task.add_done_callback(lambda _: queue.put_nowait(None))
    try:
        while (event := await queue.get()) is not None:
            yield _line(event)
        if error := task.exception():
            logger.error("流式查询失败", exc_info=error)
            yield _line({"type": "error", "detail": type(error).__name__})
        else:
            yield _line({"type": "done", **task.result()})
    finally:
        task.cancel()


@app.post("/query/stream", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def query_stream(request: Request, payload: QueryRequest) -> StreamingResponse:
    """用 SSE 实时返回工具调用和正文。"""
    return _sse(_events(payload))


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
        raise HTTPException(status_code=404, detail=t("没有这个 task_id"))
    if not task.done():
        return {"status": "pending"}
    if task.cancelled() or (error := task.exception()):
        logger.error("后台任务失败：%s", task_id, exc_info=None if task.cancelled() else error)
        return {"status": "error", "detail": "Cancelled" if task.cancelled() else type(error).__name__}
    return {"status": "done", "result": task.result()}


@app.post("/runs", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def start_run(request: Request, payload: QueryRequest) -> dict[str, str | None]:
    """在后台开始回答，马上返回。用 /runs/{session_id}/events 看进展。
    “/”开头的命令没有问模型时，notice 是要告诉用户的话，run_id 是空的。"""
    session_id = payload.session_id or uuid.uuid4().hex
    question = await _interpret(payload.question, session_id, payload.images)
    if not isinstance(question, Notice):
        run_id = await app.state.runs.start(session_id, question, payload.thinking or THINKING.get(session_id))
        return {"session_id": session_id, "run_id": run_id, "notice": None}
    run_id = None
    if question.action == "new":
        session_id = uuid.uuid4().hex
    elif question.action == "resume":
        run_id = await app.state.runs.resume(session_id, THINKING.get(session_id))
    return {"session_id": session_id, "run_id": run_id, "notice": question.text}


@app.get("/commands", dependencies=[Depends(check_api_key)])
async def commands() -> dict[str, str]:
    """全部“/”命令和说明。"""
    return listed()


@app.get("/runs/{session_id}/events", dependencies=[Depends(check_api_key)])
async def run_events(session_id: str) -> StreamingResponse:
    """先发送一个 snapshot，是现在的样子，再接着发送之后的事件，直到这个会话停下来。断开后重新连接就能接上。"""
    if not default_sessions().load(session_id):
        raise HTTPException(status_code=404, detail=t("没有这个会话"))

    async def lines() -> AsyncGenerator[str, None]:
        async with aclosing(app.state.runs.events(session_id)) as events:
            async for event in events:
                yield _line(event)

    return _sse(lines())


@app.post("/runs/{session_id}/steer", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def steer_run(request: Request, session_id: str, payload: SteerRequest) -> dict[str, str]:
    """插话：这批工具跑完就交给模型。运行已经结束时返回 409，可以改用排队。"""
    app.state.runs.steer(session_id, payload.run_id, payload.text)
    return {"run_id": payload.run_id}


@app.post("/runs/{session_id}/queue", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def queue_question(request: Request, session_id: str, payload: QueueRequest) -> dict[str, Any]:
    """排队：这个问题答完以后作为新问题处理。没有在回答时马上开始。"""
    question = await _interpret(payload.text, session_id, payload.images)
    if isinstance(question, Notice):
        return {"run_id": None, "queued": 0, "notice": question.text}
    return await app.state.runs.queue(session_id, question, payload.thinking or THINKING.get(session_id))


@app.post("/runs/{session_id}/stop", dependencies=[Depends(check_api_key)])
async def stop_run(session_id: str, payload: StopRequest) -> dict[str, list[str]]:
    """马上停下。返回还没处理的插话（steers）和排队消息（queued），它们不会自动执行。"""
    return await app.state.runs.stop(session_id, payload.run_id)


@app.post("/runs/{session_id}/resume", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def resume_run(request: Request, session_id: str, payload: ResumeRequest) -> dict[str, str]:
    """接着跑没答完的问题，已经完成的步骤不重跑。"""
    return {"run_id": await app.state.runs.resume(session_id, payload.thinking)}


@app.post("/runs/{session_id}/decide", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def decide_write(request: Request, session_id: str, payload: DecideRequest) -> dict[str, Any]:
    """决定一个等待确认的写入：deny、once 或 always。全部决定后自动接着跑。"""
    return await app.state.runs.decide(session_id, payload.step, payload.number, payload.choice)


@app.post("/images", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def image_upload(request: Request, file: UploadFile) -> dict[str, str]:
    """上传一张图片，返回 id，提问时放进 images。一天以后还没有用到的，下次启动时清掉。"""
    data, mime = await asyncio.to_thread(images.prepare, await file.read(images.MAX_BYTES + 1))
    id = images.default_images().add(file.filename or "", data, mime)
    return {"id": id, "name": images.default_images().name(id)}


@app.get("/images/{image_id}", dependencies=[Depends(check_api_key)])
async def image_file(image_id: str) -> FileResponse:
    """取回一张上传过的图片，大图已经缩小。"""
    if (found := images.default_images().file(image_id)) is None:
        raise HTTPException(status_code=404, detail=t("没有这张图片"))
    return FileResponse(found[0], media_type=found[1], headers={"X-Content-Type-Options": "nosniff"})


@app.get("/knowledge", dependencies=[Depends(check_api_key)])
async def knowledge_overview() -> dict[str, Any]:
    """自己上传的资料（uploads）、总数，以及最近的处理进度（jobs）。"""
    return await knowledge.overview(app.state.toolbox)


@app.post("/knowledge", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def knowledge_upload(request: Request, file: UploadFile) -> dict[str, Any]:
    """添加一份资料，传完就返回，在后台处理。用返回的 id 查进度。"""
    return await knowledge.upload(app.state.toolbox, file.filename or "", file.file)


@app.get("/knowledge/jobs/{job_id}", dependencies=[Depends(check_api_key)])
async def knowledge_job(job_id: str) -> dict[str, Any]:
    """一份资料处理到哪里：state 是 queued、converting、embedding、saving、done 或 failed。"""
    if (found := await knowledge.job(app.state.toolbox, job_id)) is None:
        raise HTTPException(status_code=404, detail=t("没有这个处理进度"))
    return found


@app.delete("/knowledge/{name}", dependencies=[Depends(check_api_key)])
@limiter.limit(RATE_LIMIT)
async def knowledge_remove(request: Request, name: str) -> dict[str, Any]:
    """删除一份自己上传的资料，原来的资料不能删。"""
    return await knowledge.remove(app.state.toolbox, name)
