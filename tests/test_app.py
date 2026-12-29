"""网页上的“继续”按钮。用 Streamlit 自带的测试工具打开真实的页面，模型和工具是假的。"""
import functools
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from agent import loop, memory, sessions, settings, toolbox, trash
from tests.test_loop import FakeToolbox
from tests.test_resume import QUOTE, World

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture
def world(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)
    monkeypatch.setattr(sessions, "default_sessions", lambda: world.sessions)
    monkeypatch.setattr(memory, "default_memory", lambda: world.memory)
    monkeypatch.setattr(toolbox, "open_toolbox", lambda: FakeToolbox(functools.partial(World.lookup, world)))
    monkeypatch.setattr(trash, "clean", lambda: None)
    monkeypatch.setattr("agent.tidy.tidy_on_start", lambda: None)
    monkeypatch.setattr("agent.tidy.tidy_later", lambda: None)
    monkeypatch.setattr(settings, "MEMORY_TIDY", False)
    monkeypatch.setattr(settings, "MODEL_RETRY_DELAYS_S", ())
    st.cache_resource.clear()
    yield world
    st.cache_resource.clear()


def open_page():
    page = AppTest.from_file(APP, default_timeout=20)
    page.query_params["session"] = "会话"
    return page.run()


def resume_buttons(page):
    return [button for button in page.button if button.label == "继续"]


def texts(page):
    return [item.value for item in page.markdown]


def test_a_failed_question_can_be_continued(world):
    respond, world.respond = world.respond, lambda messages: respond(messages) if len(world.asked) < 3 else fail()

    def fail():
        raise loop.Broken("断开了")

    page = open_page()
    page.chat_input[0].set_value(QUOTE).run()
    assert not page.exception and "断开了" in page.error[0].value
    assert world.looked == ["甲", "乙"]
    (button,) = resume_buttons(page)
    world.respond = respond
    button.click().run()
    assert not page.exception and not page.error and not resume_buttons(page)
    assert "答完" in texts(page) and world.looked == ["甲", "乙", "丙", "丁"]


def test_only_the_last_question_can_be_continued(world):
    first = world.sessions.start("会话", "第一问", None)
    assert len(resume_buttons(open_page())) == 1
    world.sessions.start("会话", "第二问", world.sessions.load("会话")[-1])
    page = open_page()
    assert [button.key for button in resume_buttons(page)] == [f"resume-{first + 1}"]


def test_no_button_while_it_is_still_running(world):
    turn = world.sessions.start("会话", QUOTE, None)
    world.sessions.take(turn)
    page = open_page()
    assert not resume_buttons(page) and any("正在回答" in item.value for item in page.caption)
    world.sessions.stopped(turn)
    assert len(resume_buttons(page.run())) == 1
