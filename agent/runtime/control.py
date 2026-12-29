"""一次运行的控制：给事件编号，收下用户中途发来的消息，记着正在写的回复。

只能在运行所在的事件循环里使用，所以检查和修改之间不会有别的代码插进来，不用加锁。
"""
from __future__ import annotations

import asyncio
import secrets
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from typing import Any

# 运行中的事件。每个都有 run（这次运行的编号）、seq（从 1 开始，逐个加一）和 type：
#   run_start   开始：question
#   text        一段正文：text。后面又出现 tool_start，说明这段只是过程说明，不是最终答案
#   thinking    一段思考过程：text
#   restart     回复写到一半断了，要重新生成，这次回复已经显示的正文和思考作废
#   tool_start  开始一个工具调用：step 和 number（第几步的第几个）、name、arguments
#   tool_end    工具调用结束：step、number、name、ok、elapsed_s、result
#   approval    停下来等用户确认写入：calls，每个有 step、number、name、arguments。确认后同一次运行接着走
#   steer       插话已经交给模型：text
#   run_end     结束：reason（Run.stop_reason 的值，stopped、error，或者没确认写入就问了新问题的 abandoned）、error（异常的类型）；
#               停止或出错时，steers 和 queued 是还没处理的插话和排队消息，退还给用户
Event = dict[str, Any]


class NeedsApproval(Exception):
    """有写入要等用户同意，先停在这里。用户决定后用 resume 接着跑。"""


class Control:
    def __init__(self, on_event: Callable[[Event], None] = lambda event: None, queued: Iterable[str] = ()):
        self.id = secrets.token_hex(6)
        self.seq = 0
        self.steers: list[str] = []  # 插话：这批工具跑完就交给模型
        self.queued = [*queued]  # 排队：这个问题答完以后，作为新问题处理。由上层取用
        self.text = self.thinking = ""  # 模型正在写、还没存进度的回复
        self.reason = "answer"
        self.ended = False
        self.returned: dict[str, list[str]] = {"steers": [], "queued": []}
        self.on_steer: Callable[[str], None] = lambda text: None  # 插话交给模型之前调用
        self._on_event = on_event
        self._open = True
        self._inside = False

    def emit(self, type: str, **data: Any) -> None:
        self.seq += 1
        self._on_event({"run": self.id, "seq": self.seq, "type": type, **data})

    def steer(self, text: str) -> bool:
        """插话。已经在收尾、来不及交给模型时返回 False。"""
        if self._open:
            self.steers.append(text)
        return self._open

    def take(self) -> list[str]:
        taken, self.steers = self.steers, []
        return taken

    def close(self) -> None:
        """不再接受插话。决定结束和关闭之间不能有 await，这样插话要么送到，要么被拒绝，不会丢。"""
        self._open = False

    def writing(self, text: str = "", thinking: str = "") -> None:
        self.text += text
        self.thinking += thinking

    def written(self) -> None:
        """正在写的回复已经存好，或者作废。"""
        self.text = self.thinking = ""

    @contextmanager
    def running(self, question: str) -> Generator[None, None, None]:
        """包住整个运行，负责 run_start 和 run_end。里外几层都可以用，只有最外面的起作用。等待确认不算结束。"""
        if self._inside:
            yield
            return
        self._inside = True
        if not self.seq:
            self.emit("run_start", question=question)
        try:
            yield
        except NeedsApproval:
            raise
        except asyncio.CancelledError:
            self.end("stopped")
            raise
        except BaseException as exc:
            self.end("error", type(exc).__name__)
            raise
        else:
            self.end(self.reason)
        finally:
            self._inside = False

    def end(self, reason: str, error: str | None = None) -> None:
        if self.ended:
            return
        self.close()
        self.written()
        self.ended = True
        if reason in ("stopped", "error"):
            self.returned = {"steers": self.take(), "queued": self.queued}
            self.queued = []
            self.emit("run_end", reason=reason, error=error, **self.returned)
        else:
            self.emit("run_end", reason=reason, error=None)
