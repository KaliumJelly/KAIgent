import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from agent.harness import chat
from agent.harness.sessions import Sessions
from agent.harness.toolbox import Toolbox
from agent.runtime.loop import Run
from api import server


@pytest.fixture
def client(monkeypatch):
    async def run_agent(question, toolbox, history, on_event, **options):
        on_event({"type": "text", "text": question})
        await asyncio.sleep(0.05)
        if question == "出错":
            raise RuntimeError("内部细节")
        messages = [*history, {"role": "user", "content": question}]
        return Run(answer="|".join(m["content"] for m in messages), messages=messages)

    monkeypatch.setattr(chat, "run_agent", run_agent)
    monkeypatch.setattr(server, "open_toolbox", Toolbox)
    monkeypatch.setattr(server.limiter, "enabled", False)
    monkeypatch.delenv("KAIGENT_API_KEY", raising=False)
    with TestClient(server.app, raise_server_exceptions=False) as test_client:
        yield test_client


def ask(client, question, **extra):
    return client.post("/query", json={"question": question, **extra})


def test_session_continues_and_others_stay_separate(client):
    first = ask(client, "甲1").json()
    assert ask(client, "甲2", session_id=first["session_id"]).json()["answer"] == "甲1|甲2"
    assert ask(client, "乙1").json()["answer"] == "乙1"


def test_failed_question_does_not_break_the_session(client):
    session_id = ask(client, "第一问").json()["session_id"]
    failed = ask(client, "出错", session_id=session_id)
    assert failed.status_code == 500 and "内部细节" not in failed.text
    assert ask(client, "第二问", session_id=session_id).json()["answer"] == "第一问|第二问"


def test_session_survives_a_restart(client, monkeypatch, tmp_path):
    monkeypatch.setattr(chat, "default_sessions", lambda: Sessions(tmp_path / "kaigent.db"))  # 每次重新打开文件
    session_id = ask(client, "第一问").json()["session_id"]
    assert ask(client, "出错", session_id=session_id).status_code == 500
    assert ask(client, "第二问", session_id=session_id).json()["answer"] == "第一问|第二问"
    turns = Sessions(tmp_path / "kaigent.db").load(session_id)
    assert [(turn.question, turn.run is None) for turn in turns] == [("第一问", False), ("出错", True), ("第二问", False)]


def test_questions_in_one_session_wait_for_each_other(client):
    with ThreadPoolExecutor() as pool:
        answers = [reply.json()["answer"] for reply in pool.map(lambda q: ask(client, q, session_id="同一个"), "甲乙丙")]
    assert sorted(answer.count("|") for answer in answers) == [0, 1, 2]


def stream(client, question):
    with client.stream("POST", "/query/stream", json={"question": question}) as response:
        return [json.loads(line.removeprefix("data: ")) for line in response.iter_lines() if line]


def test_stream_ends_with_the_result_or_an_error(client):
    text, done = stream(client, "问题")
    assert text == {"type": "text", "text": "问题"}
    assert done["type"] == "done" and done["answer"] == "问题"
    assert ask(client, "再问", session_id=done["session_id"]).json()["answer"] == "问题|再问"
    assert stream(client, "出错")[-1] == {"type": "error", "detail": "RuntimeError"}


def test_leaving_the_stream_stops_the_run(monkeypatch):
    stopped = []

    async def run_agent(question, toolbox, history, on_event, **options):
        on_event({"type": "text", "text": "开始"})
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            stopped.append(question)
            raise

    monkeypatch.setattr(chat, "run_agent", run_agent)
    monkeypatch.setattr(server.app.state, "toolbox", None, raising=False)

    async def leave_early():
        events = server._events(server.QueryRequest(question="问题"))
        await anext(events)
        await events.aclose()
        await asyncio.sleep(0)

    asyncio.run(leave_early())
    assert stopped == ["问题"]


def test_thinking_level_is_passed_on(client, monkeypatch):
    levels = []

    async def run_agent(question, toolbox, history, on_event, thinking=None, **options):
        levels.append(thinking)
        return Run("好", messages=[])

    monkeypatch.setattr(chat, "run_agent", run_agent)
    for body in ({}, {"thinking": "high"}):
        assert client.post("/query", json={"question": "问题", **body}).status_code == 200
    assert levels == [None, "high"]
    assert client.post("/query", json={"question": "问题", "thinking": "ultra"}).status_code == 422


def test_async_query(client):
    task_id = client.post("/query/async", json={"question": "问题"}).json()["task_id"]
    assert client.get(f"/query/result/{task_id}").json() == {"status": "pending"}
    time.sleep(0.2)
    done = client.get(f"/query/result/{task_id}").json()
    assert done["status"] == "done" and done["result"]["answer"] == "问题"
    assert client.get("/query/result/没有").status_code == 404


def test_api_key_is_checked(client, monkeypatch):
    monkeypatch.setenv("KAIGENT_API_KEY", "right")
    assert ask(client, "问题").status_code == 401
    assert client.post("/query", json={"question": "问题"}, headers={"X-API-Key": "right"}).status_code == 200


def test_knowledge_base_is_connected_at_startup(monkeypatch):
    connected = []

    class Box(Toolbox):
        async def schemas(self):
            connected.append(1)
            return []

    monkeypatch.setenv("DS_API", "key")
    monkeypatch.setattr(server, "open_toolbox", Box)
    with TestClient(server.app):
        assert connected == [1]


def test_blank_question_is_rejected(client):
    assert ask(client, "  ").status_code == 422


def test_missing_model_key_stops_startup(monkeypatch):
    monkeypatch.setenv("DS_API", "")
    with pytest.raises(RuntimeError, match="DS_API"), TestClient(server.app):
        pass
