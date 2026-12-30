import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from agent.harness import chat
from agent.harness.runs import Runs
from agent.harness.sessions import Sessions
from agent.harness.toolbox import Toolbox
from agent.runtime.loop import Run
from api import server


@pytest.fixture
def client(monkeypatch):
    pace = {"慢": 0.5}  # 要在回答期间做别的事的测试，用这个开头的问题

    async def run_agent(question, toolbox, history, control, **options):
        control.emit("text", text=question)
        await asyncio.sleep(pace.get(question[0], 0.05))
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
    *events, done = stream(client, "问题")
    assert [(event["seq"], event["type"]) for event in events] == [(1, "run_start"), (2, "text"), (3, "run_end")]
    assert events[1]["text"] == "问题" and len({event["run"] for event in events}) == 1
    assert done["type"] == "done" and done["answer"] == "问题"
    assert ask(client, "再问", session_id=done["session_id"]).json()["answer"] == "问题|再问"
    assert stream(client, "出错")[-1] == {"type": "error", "detail": "RuntimeError"}


def test_leaving_the_stream_stops_the_run(monkeypatch):
    stopped = []

    async def run_agent(question, toolbox, history, control, **options):
        control.emit("text", text="开始")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            stopped.append(question)
            raise

    monkeypatch.setattr(chat, "run_agent", run_agent)
    monkeypatch.setattr(server.app.state, "toolbox", Toolbox(), raising=False)
    monkeypatch.setattr(server.app.state, "runs", Runs(Toolbox()), raising=False)

    async def leave_early():
        events = server._events(server.QueryRequest(question="问题"))
        assert '"run_start"' in await anext(events) and '"开始"' in await anext(events)
        await events.aclose()
        await asyncio.sleep(0.01)

    asyncio.run(leave_early())
    assert stopped == ["问题"]


def test_thinking_level_is_passed_on(client, monkeypatch):
    levels = []

    async def run_agent(question, toolbox, history, control, thinking=None, **options):
        levels.append(thinking)
        return Run("好", messages=[])

    monkeypatch.setattr(chat, "run_agent", run_agent)
    for body in ({}, {"thinking": "high"}):
        assert client.post("/query", json={"question": "问题", **body}).status_code == 200
    assert levels == [None, "high"]
    assert client.post("/query", json={"question": "问题", "thinking": "ultra"}).status_code == 422


def events(client, session_id):
    with client.stream("GET", f"/runs/{session_id}/events") as response:
        return [json.loads(line.removeprefix("data: ")) for line in response.iter_lines() if line]


def test_background_runs(client, monkeypatch):
    monkeypatch.setattr(server, "default_sessions", chat.default_sessions)
    started = client.post("/runs", json={"question": "慢"}).json()
    path = f"/runs/{started['session_id']}"
    assert client.post("/runs", json={"question": "又一个", "session_id": started["session_id"]}).status_code == 409
    assert client.post(f"{path}/queue", json={"text": "乙"}).json() == {"run_id": started["run_id"], "queued": 1}
    snapshot, *rest = events(client, started["session_id"])
    assert (snapshot["type"], snapshot["question"], snapshot["run"]) == ("snapshot", "慢", started["run_id"])
    assert [event["type"] for event in rest] == ["run_end", "run_start", "text", "run_end"]
    assert events(client, started["session_id"])[0]["answer"] == "慢|乙"
    late = client.post(f"{path}/steer", json={"run_id": started["run_id"], "text": "插话"})
    assert late.status_code == 409 and "没有送到" in late.json()["error"]
    for action, body in (("stop", {}), ("resume", {}), ("decide", {"step": 0, "number": 0, "choice": "once"})):
        assert client.post(f"{path}/{action}", json=body).status_code == 409
    assert client.post(f"{path}/decide", json={"step": 0, "number": 0, "choice": "auto"}).status_code == 422
    assert client.get("/runs/没有/events").status_code == 404


def test_background_runs_can_be_steered_stopped_and_resumed(client, monkeypatch):
    tries = []

    async def run_agent(question, toolbox, history, control, **options):
        tries.append(1)
        if len(tries) == 1:
            await asyncio.sleep(5)
        return Run("好", messages=[])

    monkeypatch.setattr(chat, "run_agent", run_agent)
    monkeypatch.setattr(server, "default_sessions", chat.default_sessions)
    started = client.post("/runs", json={"question": "问题"}).json()
    path = f"/runs/{started['session_id']}"
    assert client.post(f"{path}/steer", json={"run_id": started["run_id"], "text": "插话"}).status_code == 200
    assert client.post(f"{path}/stop", json={"run_id": started["run_id"]}).json() == {"steers": ["插话"], "queued": []}
    assert client.post(f"{path}/resume", json={}).status_code == 200
    events(client, started["session_id"])
    assert chat.default_sessions().load(started["session_id"])[-1].run.answer == "好" and len(tries) == 2


def test_background_runs_need_the_key(client, monkeypatch):
    monkeypatch.setenv("KAIGENT_API_KEY", "right")
    for action in ("steer", "queue", "stop", "resume", "decide"):
        assert client.post(f"/runs/x/{action}", json={}).status_code == 401
    assert client.post("/runs", json={"question": "问题"}).status_code == 401
    assert client.get("/runs/x/events").status_code == 401


def test_the_mode_can_be_changed_only_where_writes_can_be_confirmed(client):
    refused = ask(client, "/mode auto", session_id="会话").json()
    assert refused["stop_reason"] == "notice" and "这里不能用 /mode" in refused["answer"]
    assert chat.default_sessions().permission("会话")[0] == "manual"
    started = client.post("/runs", json={"question": "/mode auto"}).json()
    assert started["run_id"] is None and "换成 Auto" in started["notice"]
    assert chat.default_sessions().permission(started["session_id"])[0] == "auto"
    queued = client.post(f"/runs/{started['session_id']}/queue", json={"text": "/mode manual"}).json()
    assert "换成 Manual" in queued["notice"] and chat.default_sessions().permission(started["session_id"])[0] == "manual"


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
