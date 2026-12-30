"""管理后台的运行：每个会话同一时间只有一个，客户端来来去去都不影响它。

插话和排队的消息只在内存里，程序退出就没了；已经完成的步骤和送达的插话都在数据库里，之后可以继续。
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from typing import Any

from agent.harness import permission
from agent.harness.chat import NothingToResume, SessionDeleted, chat, resume
from agent.harness.prompts import steered
from agent.harness.sessions import default_sessions
from agent.harness.tidy import tidy_later
from agent.harness.toolbox import Toolbox
from agent.i18n import t
from agent.runtime.control import Control, Event, NeedsApproval
from agent.runtime.loop import Run

logger = logging.getLogger(__name__)

RUNNING, APPROVAL, IDLE = "running", "approval", "idle"
Listener = Callable[[Event | None], None]  # 收到 None 表示这个会话停下来了，后面没有事件


class Conflict(ValueError):
    """现在的状态做不了这件事，例如正在回答时又开始一个。"""


class _Active:
    """一个会话正在进行的运行。排队的问题会接着用它，control 换成新的。"""

    def __init__(self, session_id: str, control: Control, attended: bool, thinking: str | None):
        self.session_id, self.control, self.attended, self.thinking = session_id, control, attended, thinking
        self.state = RUNNING
        self.listeners: set[Listener] = set()
        self.task: asyncio.Task[None] | None = None
        self.paused = asyncio.Event()  # 停下来了：结束，或者等确认
        self.result: asyncio.Future[Run] = asyncio.get_running_loop().create_future()
        self.result.add_done_callback(lambda one: one.cancelled() or one.exception())  # 没有人等结果时，不算没处理的异常

    def tell(self, event: Event | None) -> None:
        for listener in [*self.listeners]:
            listener(event)


def _shown(done: dict[str, Any] | None, state: str) -> dict[str, Any] | None:
    """不能重复的工具执行时，先存着“不知道结果”；还在跑的时候，它就是没有结果。"""
    return None if done and done.get("unknown") and state == RUNNING else done


class Runs:
    def __init__(self, toolbox: Toolbox):
        self._toolbox = toolbox
        self._active: dict[str, _Active] = {}

    async def start(self, session_id: str, question: str, thinking: str | None = None) -> str:
        """在后台回答一个问题，返回运行的编号。写入会停下来等确认。正在等确认时问新的问题，等于不管那些写入了。"""
        if default_sessions().is_deleted(session_id):
            raise SessionDeleted(t("这个会话已经删除，恢复后才能接着聊"))
        active = self._launch(session_id, question, True, thinking)
        await asyncio.sleep(0)  # 让它先把问题存下来，马上停止也不会丢
        return active.control.id

    async def ask(
        self, session_id: str, question: str, on_event: Callable[[Event], None] = lambda event: None, thinking: str | None = None
    ) -> Run:
        """回答一个问题并等到答完，写入直接拒绝。会话正忙时排在后面；调用方放弃等待时，运行也停下。"""
        while busy := self._active.get(session_id):
            if busy.state == APPROVAL:
                raise Conflict(t("这个会话正在等用户确认写入"))
            await busy.paused.wait()
        active = self._launch(session_id, question, False, thinking)
        run_id, result = active.control.id, active.result

        def listen(event: Event | None) -> None:
            if event and event["run"] == run_id:
                on_event(event)

        active.listeners.add(listen)
        try:
            return await asyncio.shield(result)
        except asyncio.CancelledError:
            if result.cancelled():  # 不是调用方放弃，是别的客户端点了停止
                raise Conflict(t("这次运行被停止了")) from None
            if self._active.get(session_id) is active and active.control.id == run_id:
                await self.stop(session_id)
            raise
        finally:
            active.listeners.discard(listen)

    def steer(self, session_id: str, run_id: str, text: str) -> None:
        """插话。要带运行的编号，免得插到下一个问题里。"""
        active = self._active.get(session_id)
        if active is None or active.control.id != run_id or not active.control.steer(text):
            raise Conflict(t("这次运行已经结束，插话没有送到"))

    async def queue(self, session_id: str, text: str, thinking: str | None = None) -> dict[str, Any]:
        """排在这个问题后面；已经答完时马上开始。返回运行的编号和前面还有几个。"""
        if active := self._active.get(session_id):
            active.control.queued.append(text)
            active.thinking = thinking or active.thinking
            return {"run_id": active.control.id, "queued": len(active.control.queued)}
        return {"run_id": await self.start(session_id, text, thinking), "queued": 0}

    async def stop(self, session_id: str, run_id: str | None = None) -> dict[str, list[str]]:
        """马上停下，返回还没处理的插话和排队消息。已经完成的步骤都在，可以用 resume 继续。"""
        active = self._active.get(session_id)
        if active is None or run_id and active.control.id != run_id:
            raise Conflict(t("没有正在进行的运行"))
        if active.task and not active.task.done():
            active.task.cancel()
            await asyncio.wait({active.task})
        if self._active.get(session_id) is active:  # 正在等确认，或者还没来得及开始
            active.control.end("stopped")
            self._finish(active, asyncio.CancelledError())
        return active.control.returned

    async def resume(self, session_id: str, thinking: str | None = None) -> str:
        """接着跑没答完的问题，返回运行的编号。"""
        if (active := self._active.get(session_id)) and active.state == RUNNING:
            raise Conflict(t("正在回答"))
        sessions = default_sessions()
        if sessions.is_deleted(session_id):
            raise SessionDeleted(t("这个会话已经删除，恢复后才能接着聊"))
        turns = sessions.load(session_id)
        if not turns or turns[-1].run or sessions.is_running(turns[-1].id):
            raise NothingToResume(t("没有可以继续的问题，它可能已经答完，或者还在运行"))
        return self._go_on(session_id, thinking)

    async def decide(self, session_id: str, step: int, number: int, choice: str) -> dict[str, Any]:
        """决定一个等待确认的写入。全部决定后自动接着跑；程序重启过也可以。返回还有几个要决定。"""
        if (active := self._active.get(session_id)) and active.state == RUNNING:
            raise Conflict(t("现在没有等待确认的写入"))
        sessions = default_sessions()
        turn = next(iter(sessions.load(session_id)[-1:]), None)
        if turn and sessions.is_running(turn.id):  # 在别的进程里，例如命令行和 API 同时开着
            raise Conflict(t("正在回答"))
        waiting = self._waiting(session_id, turn)
        request = next((one for one in waiting if (one.step, one.number) == (step, number)), None)
        if request is None:
            raise Conflict(t("没有这个等待确认的写入"))
        permission.choose(sessions, session_id, turn.id, request, choice)
        if left := self._waiting(session_id, turn):
            return {"run_id": active.control.id if active else None, "waiting": len(left)}
        return {"run_id": self._go_on(session_id, None), "waiting": 0}

    def mode(self, session_id: str) -> str:
        return default_sessions().permission(session_id)[0]

    def set_mode(self, session_id: str, mode: str) -> bool:
        """换这个会话的授权模式。正在等确认时换成 Auto，就等于同意，直接接着跑，这时返回 True。"""
        sessions = default_sessions()
        sessions.set_mode(session_id, mode)
        active = self._active.get(session_id)
        if active is None or active.state != APPROVAL or self._waiting(session_id, sessions.load(session_id)[-1]):
            return False
        self._go_on(session_id, None)
        return True

    async def events(self, session_id: str) -> AsyncGenerator[Event, None]:
        """先给出现在的样子（snapshot），再接着给之后的事件，直到这个会话停下来。

        快照里的 seq 是已经包含的最后一个事件。登记和做快照之间没有 await，所以不会漏，也不会重复。
        """
        received: asyncio.Queue[Event | None] = asyncio.Queue()
        listener = received.put_nowait
        active = self._active.get(session_id)
        if active:
            active.listeners.add(listener)
        try:
            yield self._snapshot(session_id, active)
            while active and (event := await received.get()) is not None:
                yield event
        finally:
            if active:
                active.listeners.discard(listener)

    async def close(self) -> None:
        """程序退出前停下全部运行。"""
        for session_id in [*self._active]:
            if session_id in self._active:
                await self.stop(session_id)

    def _launch(self, session_id: str, question: str | None, attended: bool, thinking: str | None) -> _Active:
        """question 不填就是接着跑没答完的。"""
        active, queued = self._active.get(session_id), []
        if active:
            if active.state == RUNNING:
                raise Conflict(t("这个会话正在回答，可以插话或者排队"))
            active.control.end("abandoned")
            queued = [*active.control.steers, *active.control.queued]
            active.attended, active.thinking, active.state = attended, thinking, RUNNING
            active.paused = asyncio.Event()
            active.control = Control(active.tell, queued)
            active.result.cancel()
            active.result = asyncio.get_running_loop().create_future()
            active.result.add_done_callback(lambda one: one.cancelled() or one.exception())
        else:
            active = self._active[session_id] = _Active(session_id, Control(), attended, thinking)
            active.control = Control(active.tell)
        active.task = asyncio.create_task(self._work(active, question))
        return active

    def _go_on(self, session_id: str, thinking: str | None) -> str:
        active = self._active.get(session_id)
        if active is None:
            return self._launch(session_id, None, True, thinking).control.id
        active.thinking = thinking or active.thinking
        active.state, active.paused = RUNNING, asyncio.Event()
        active.task = asyncio.create_task(self._work(active, None))
        return active.control.id

    async def _work(self, active: _Active, question: str | None) -> None:
        """跑完一个问题，再依次跑排队的。"""
        while True:
            options = (self._toolbox, active.control, active.attended, active.thinking)
            try:
                if question is None:
                    run = await resume(active.session_id, *options)
                else:
                    run = await chat(active.session_id, question, *options)
            except NeedsApproval:
                active.state = APPROVAL
                active.paused.set()
                return
            except asyncio.CancelledError as exc:
                active.control.end("stopped")
                self._finish(active, exc)
                raise
            except Exception as exc:
                logger.error("运行失败：会话 %s", active.session_id, exc_info=exc)
                active.control.end("error", type(exc).__name__)
                self._finish(active, exc)
                return
            tidy_later()
            if not active.result.done():
                active.result.set_result(run)
            # 到了步数上限才来的插话没有机会交给模型，当作新问题
            waiting = [*active.control.steers, *active.control.queued]
            if not waiting:
                self._finish(active)
                return
            question = waiting.pop(0)
            active.control = Control(active.tell, waiting)

    def _finish(self, active: _Active, error: BaseException | None = None) -> None:
        del self._active[active.session_id]
        if not active.result.done():
            if isinstance(error, Exception):
                active.result.set_exception(error)
            else:
                active.result.cancel()
        active.tell(None)
        active.paused.set()

    def _waiting(self, session_id: str, turn: Any) -> list[permission.Request]:
        return permission.requests(default_sessions(), session_id, turn.id) if turn and not turn.run else []

    def _snapshot(self, session_id: str, active: _Active | None) -> Event:
        """最后一个问题现在的样子：存好的步骤，加上正在写的回复。"""
        sessions = default_sessions()
        turn = next(iter(sessions.load(session_id)[-1:]), None)
        progress = sessions.progress(turn.id) if turn and not turn.run else None
        state = active.state if active else IDLE
        control = active.control if active else None
        done = turn.run if turn else None
        saved = done or (progress.run if progress else None)
        messages = progress.run.messages if progress else []
        calls = (messages[-1].get("tool_calls") or []) if messages else []
        return {
            "type": "snapshot",
            "run": control.id if control else None,
            "seq": control.seq if control else 0,
            "session_id": session_id,
            "state": state,
            "question": turn.question if turn else None,
            "answer": done.answer if done else None,
            "stop_reason": done.stop_reason if done else None,
            "steps": saved.steps if saved else [],
            # 最后一步的工具调用，还没有结果的 result 是空的
            "calls": [
                {"step": len(progress.run.steps) - 1, "number": at, **call["function"], "result": _shown(progress.finished.get(at), state)}
                for at, call in enumerate(calls)
            ],
            "steered": steered(messages[progress.question + 1 :]) if progress else [],
            "text": control.text if control else "",
            "thinking": control.thinking if control else "",
            "approval": [vars(one) for one in self._waiting(session_id, turn)] if state != RUNNING else [],
            "steers": [*control.steers] if control else [],
            "queued": [*control.queued] if control else [],
        }
