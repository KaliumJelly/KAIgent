"""用户上传的图片：检查、保存、发给两种接口、续跑、压缩、清理，以及命令行和 API。"""
import asyncio
import base64
import io
import json
from datetime import date

import pytest
from PIL import Image

from agent import cli
from agent.harness import chat, images, runner, tidy, trash
from agent.harness.compaction import HISTORY_READ, IMAGE_TOKENS, SUMMARY_HEAD, Compaction, Compactor, _message_tokens
from agent.harness.history import HistoryTools
from agent.harness.images import ImageError
from agent.harness.store import Store
from agent.llm import anthropic_messages, models, openai_chat
from tests.test_adapters import STREAMS, both, make, server  # noqa: F401
from tests.test_api import client  # noqa: F401
from tests.test_cli import Terminal, questions
from tests.test_cli import stage  # noqa: F401
from tests.test_loop import FakeToolbox, call, says
from tests.test_resume import Killed


def picture(format="PNG", size=(40, 30), color="red", mode="RGB", **options):
    out = io.BytesIO()
    Image.new(mode, size, color).save(out, format, **options)
    return out.getvalue()


def opened(data):
    return Image.open(io.BytesIO(data))


def add(name="图.png", **options):
    return images.default_images().add(name, *images.prepare(picture(**options)))


# 检查和保存


@pytest.mark.parametrize("format, mime", [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/png")])
def test_three_formats_are_told_apart_by_content(format, mime):
    data, found = images.prepare(picture(format))
    assert found == mime and opened(data).size == (40, 30)


@pytest.mark.parametrize(
    "data, reason",
    [(b"", "只支持"), (b"hello", "只支持"), (picture("GIF"), "只支持"), (picture()[:60], "损坏"), (picture("JPEG", (400, 300))[:700], "损坏")],
)
def test_bad_files_are_refused_with_a_reason(data, reason):
    with pytest.raises(ImageError, match=reason):
        images.prepare(data)


def test_too_big_is_refused(monkeypatch):
    monkeypatch.setattr(images, "MAX_PIXELS", 1000)
    with pytest.raises(ImageError, match="40×30"):
        images.prepare(picture())
    monkeypatch.setattr(images, "MAX_BYTES", 10)
    with pytest.raises(ImageError, match="太大"):
        images.prepare(picture())


def test_photos_are_shrunk_turned_upright_and_lose_metadata():
    exif = Image.Exif()
    exif[0x0112], exif[0x010F] = 6, "相机"  # 要转 90 度
    data, _ = images.prepare(picture("JPEG", (3000, 1500), exif=exif))
    assert opened(data).size == (1000, 2000) and not opened(data).getexif()


def test_transparency_is_kept_or_put_on_white(monkeypatch):
    clear = picture(mode="RGBA", color=(0, 0, 0, 0))
    assert opened(images.prepare(clear)[0]).getpixel((0, 0)) == (0, 0, 0, 0)
    monkeypatch.setattr(images, "MAX_PNG_BYTES", 1)
    data, mime = images.prepare(clear)
    assert mime == "image/jpeg" and opened(data).getpixel((0, 0)) == (255, 255, 255)


def test_names_cannot_break_the_mark():
    id = add("C:\\图片\\[a] #000000000000]\n.png")
    assert images.marked(images.mark(id)) == [id] and "\n" not in images.mark(id) and "图片\\" not in images.mark(id)
    assert images.marked("[图片 假的 #0123456789ab]") == []


# 发给模型


@both
def test_images_reach_both_interfaces(server, protocol):  # noqa: F811
    requests = server(protocol, STREAMS[protocol](text="红色"), vision=True)
    id = add()
    asyncio.run(runner.run_agent(images.ask("什么颜色？", [id]), FakeToolbox(None), pictures=[id]))
    data = base64.b64encode(images.default_images().file(id)[0].read_bytes()).decode()
    text, image = requests[0]["messages"][-1]["content"]
    assert text["text"].startswith("什么颜色？") and id in text["text"]
    if protocol == "openai":
        assert image == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}
    else:
        assert image["source"] == {"type": "base64", "media_type": "image/png", "data": data}


def test_images_in_tool_results():
    one = {"mime": "image/png", "data": "QQ=="}
    messages = [
        {"role": "user", "content": "问"},
        says("", call(HISTORY_READ, id="c1"), call("lookup", id="c2")),
        {"role": "tool", "tool_call_id": "c1", "content": "原文", "images": [one]},
        {"role": "tool", "tool_call_id": "c2", "content": "别的"},
    ]
    sent = openai_chat._outgoing(make("openai"), messages)
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool", "user"] and "images" not in sent[2]
    assert sent[4]["content"][1]["image_url"]["url"] == "data:image/png;base64,QQ=="
    assert openai_chat._outgoing(make("openai"), [*messages, says("答")])[4:] == [sent[4], says("答")]  # 位置不变，缓存才有效
    wire = anthropic_messages._request(make("anthropic"), messages, [])[0]["messages"]
    assert [block["type"] for block in wire[-1]["content"][0]["content"]] == ["text", "image"]


def test_a_model_that_cannot_see_is_never_silent():
    id = add()
    message = images.attached({"role": "user", "content": images.ask("看图", [id])}, [id])
    models.use(make("openai"))
    with pytest.raises(ImageError, match="不能看图"):
        images.ask("看图", [id])
    (sent,) = images.loaded([message], {})
    assert "不能看图" in sent["content"] and "images" not in sent and message["images"] == [id]


def test_a_removed_image_is_explained():
    id = add()
    images.default_images().remove(id)
    (sent,) = images.loaded([{"role": "user", "content": "看图", "images": [id]}], {})
    assert "已经删除" in sent["content"] and "images" not in sent


def test_messages_without_images_are_untouched():
    messages = [{"role": "user", "content": "问"}, says("答")]
    assert images.loaded(messages, {}) == messages and all(a is b for a, b in zip(images.loaded(messages, {}), messages))


# 会话、续跑和压缩


def sent_images(messages):
    return [len(message.get("images", [])) for message in messages if message["role"] == "user"]


def test_images_survive_a_restart_and_stay_for_the_next_question(stage):  # noqa: F811
    id = add()

    def dies(messages):
        raise Killed

    stage.respond = dies
    with pytest.raises(Killed):
        asyncio.run(chat.chat("会话", images.ask("看图", [id]), FakeToolbox(stage.lookup)))
    stage.restart()
    stage.respond = lambda messages: says("红色")
    asyncio.run(chat.resume("会话", FakeToolbox(stage.lookup)))
    asyncio.run(chat.chat("会话", "再看看", FakeToolbox(stage.lookup)))
    assert [sent_images(messages) for messages in stage.asked[-2:]] == [[1], [1, 0]]
    assert stage.asked[-1][1]["images"][0]["mime"] == "image/png"
    assert stage.sessions.recent()[0][1] == "看图"  # 标题里没有编号
    saved = json.dumps(stage.sessions.load("会话")[-1].run.messages)
    assert id in saved and "base64" not in saved and len(saved) < 2000


def test_summaries_drop_images_and_history_read_brings_them_back():
    id, summarized = add(), []

    async def summarize(messages):
        summarized.extend(messages)
        return "看过一张图", {"input": 1, "output": 1}

    question = images.attached({"role": "user", "content": images.ask("看图", [id])}, [id])
    assert _message_tokens(question) > IMAGE_TOKENS
    messages = [question, says("红色")]
    for n in range(4):
        messages += [{"role": "user", "content": f"第 {n} 问"}, says("答")]
    compactor = Compactor(Compaction(window=1_000_000), Store(":memory:"), messages, len(messages), "", summarize)
    asyncio.run(compactor.compact(force=True))
    assert summarized[0]["images"] == [id]
    assert messages[0]["content"].startswith(SUMMARY_HEAD) and not any("images" in one for one in messages)

    archive = messages[0]["content"].rsplit("：", 1)[1]
    text = compactor.read(archive)
    compactor.add(says("", call(HISTORY_READ, id="c1")), {"role": "tool", "tool_call_id": "c1", "content": text})
    assert messages[-1]["images"] == [id]
    assert compactor.read(id) == images.mark(id)  # 也可以直接用图片的编号
    compactor.add(says("", call(HISTORY_READ, id="c2")), {"role": "tool", "tool_call_id": "c2", "content": text})
    assert "images" not in messages[-1]  # 已经在上下文里


def test_marks_in_other_tool_results_are_only_text():
    compactor = Compactor(Compaction(window=1_000_000), Store(":memory:"), [], 0, "", None)
    compactor.add(says("", call("web_open")), {"role": "tool", "tool_call_id": "c1", "content": images.mark(add())})
    assert "images" not in compactor._messages[-1]


def test_history_and_memory_treat_images_as_text(stage, monkeypatch):  # noqa: F811
    monkeypatch.setattr(tidy, "default_sessions", lambda: stage.sessions)
    asyncio.run(chat.chat("会话", images.ask("这只猫叫什么", [add("猫.png")]), FakeToolbox(stage.lookup)))
    found = HistoryTools(stage.sessions, "别的").call("history_search", {"query": "猫"})
    assert "[图片 猫.png #" in found
    stage.respond = lambda messages: says("没有")
    asyncio.run(tidy._tidy(stage.sessions.claim()))
    assert "猫.png" in stage.asked[-1][-1]["content"] and "images" not in stage.asked[-1][-1]


# 清理


def test_purging_a_session_keeps_images_others_use():
    sessions, stored = chat.default_sessions(), images.default_images()
    own, shared, unused = add(), add(), add()
    sessions.start("甲", images.ask("问", [own, shared]), None)
    sessions.start("乙", images.ask("问", [shared]), None)
    sessions.delete("甲")
    path = stored.file(own)[0]
    trash.purge_session("甲")
    assert {*stored.ids()} == {shared, unused} and not path.exists()


def test_uploads_never_used_are_cleaned_after_a_day():
    sessions, stored = chat.default_sessions(), images.default_images()
    old, used, fresh = add(), add(), add()
    sessions.start("甲", images.ask("问", [used]), None)
    stored._db.execute("UPDATE images SET created_at = '2020-01-01' WHERE id != ?", (fresh,))
    trash.clean()
    assert {*stored.ids()} == {used, fresh} and date.today().year > 2020


# 命令行


def test_paths_and_question(tmp_path):
    (tmp_path / "a b.png").write_bytes(b"")
    (tmp_path / "c.jpg").write_bytes(b"")
    first, second = tmp_path / "a b.png", tmp_path / "c.jpg"
    assert images.parse(f'"{first}" 这是 什么') == ([first], "这是 什么")
    assert images.parse(f"'{first}' {second}  比一比 没有.png") == ([first, second], "比一比 没有.png")
    assert images.parse(f"{second}") == ([second], images.DEFAULT_QUESTION)
    with pytest.raises(ImageError, match="用法"):
        images.parse("")


def test_the_image_command(stage, tmp_path):  # noqa: F811
    path = tmp_path / "红 图.png"
    path.write_bytes(picture())
    (tmp_path / "假.png").write_bytes(b"text")

    async def play():
        terminal = Terminal(stage)
        await terminal.type(f'/image "{path}" 什么颜色')
        await terminal.done()
        stage.hold(f"模型{len(stage.asked) + 1}")
        await terminal.type("下一问")
        await stage.at(f"模型{len(stage.asked) + 1}")
        await terminal.type(f'/image "{path}"')  # 回答过程中只能排队
        stage.gates[f"模型{len(stage.asked) + 1}"].set()
        await terminal.done()
        for wrong in ("/image", "/image 没有.png 问", f"/image {tmp_path / '假.png'}"):
            await terminal.type(wrong)
        return terminal

    terminal = asyncio.run(play())
    assert [images.unmarked(text) for text in questions(stage, terminal.chat.session_id)] == ["什么颜色", "下一问", images.DEFAULT_QUESTION]
    assert sent_images(stage.asked[-1]) == [1, 0, 1]
    assert all(reason in terminal.text for reason in ("用法：/image", "没有这个文件", "只支持 JPG"))


def test_the_command_line_module_shares_the_same_images():
    assert cli.images is images


# API


def upload(client, data, name="图.png"):  # noqa: F811
    return client.post("/images", files={"file": (name, data)})


def test_upload_show_and_ask(client):  # noqa: F811
    found = upload(client, picture()).json()
    shown = client.get(f"/images/{found['id']}")
    assert shown.headers["content-type"] == "image/png" and opened(shown.content).size == (40, 30)
    answer = client.post("/query", json={"question": "看图", "images": [found["id"]]}).json()["answer"]
    assert images.marked(answer) == [found["id"]]
    started = client.post("/runs", json={"question": "看图", "images": [found["id"]]}).json()
    assert started["run_id"] and images.marked(chat.default_sessions().load(started["session_id"])[0].question) == [found["id"]]
    queued = client.post(f"/runs/{started['session_id']}/queue", json={"text": "再看", "images": [found["id"]]})
    assert queued.status_code == 200 and queued.json()["run_id"]


def test_bad_uploads_and_ids(client):  # noqa: F811
    refused = upload(client, b"MZ", "病毒.png")
    assert refused.status_code == 400 and "只支持" in refused.json()["error"]
    assert client.post("/query", json={"question": "看图", "images": ["../../.env"]}).status_code == 400
    for id in ("0123456789ab", "..%2F..%2F.env", "%2e%2e", "C:%5CWindows%5Cwin.ini"):
        assert client.get(f"/images/{id}").status_code == 404


def test_images_need_the_key_too(client, monkeypatch):  # noqa: F811
    id = upload(client, picture()).json()["id"]
    monkeypatch.setenv("KAIGENT_API_KEY", "钥匙")
    assert upload(client, picture()).status_code == 401 and client.get(f"/images/{id}").status_code == 401


def test_the_api_cannot_read_local_paths(client):  # noqa: F811
    assert "命令行" in client.post("/query", json={"question": "/image C:/a.png 问"}).json()["answer"]
