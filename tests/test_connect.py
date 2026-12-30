"""接入新模型：一步步填写、保存、测试连接，以及评测不受影响。"""
import asyncio
import json
import os
import subprocess
import sys
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from agent import cli, dialogs, prefs, settings
from agent.harness import commands, connect
from agent.harness.toolbox import Toolbox
from agent.llm import models
from agent.llm.models import ConfigError, Model
from tests.test_adapters import anthropic_stream, openai_stream

CALL = [("1", "get_time", {})]


@pytest.fixture
def service():
    """真的在本机开一个假接口。reply 收到请求内容，返回 (状态码, 内容)。"""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body, self.headers.get("Authorization") or self.headers.get("x-api-key")))
            status, text = Handler.reply(self.path, body)
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream" if status == 200 else "application/json")
            self.end_headers()
            self.wfile.write(text.encode())

        def log_message(self, *args):
            pass

    seen, Handler.reply = [], staticmethod(lambda path, body: (200, openai_stream(text="OK", calls=CALL if body.get("tools") else ())))
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Handler.seen, Handler.url = seen, f"http://127.0.0.1:{server.server_port}/v1"
    yield Handler
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-secret-123456")


def made(service, **values):
    return Model(**{"name": "mine", "protocol": "openai", "base_url": service.url, "key_env": "MY_KEY", "model": "m-1", "window": 128_000, **values})


def check(model):
    return asyncio.run(connect.check(model))


# ---- 测试连接


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_a_working_model_passes_with_two_requests(service, protocol):
    if protocol == "anthropic":
        service.reply = staticmethod(lambda path, body: (200, anthropic_stream(text="OK", calls=CALL if body.get("tools") else ())))
    model, results = check(made(service, protocol=protocol, max_output=8000))
    assert [one.ok for one in results] == [True, True] and len(service.seen) == 2
    assert all(body["max_tokens"] == 8000 and "sk-secret-123456" in given for _, body, given in service.seen)


def error(status, message):
    return staticmethod(lambda path, body: (status, json.dumps({"error": {"message": message, "type": "x"}})))


@pytest.mark.parametrize(
    "status, message, advice",
    [
        (401, "Incorrect API key provided: sk-secret-123456", "密钥不对"),
        (403, "forbidden", "密钥不对"),
        (402, "Insufficient Balance", "额度不够"),
        (429, "slow down", "额度不够"),
        (404, "The model `m-1` does not exist", "模型名不对：m-1"),
        (400, "Model Not Exist", "模型名不对：m-1"),
        (404, "page not found", "地址不对"),
        (400, "max_tokens is too large", "回复长度的上限太大"),
        (500, "oops", "返回了错误 500"),
    ],
)
def test_failures_say_what_to_change(service, status, message, advice):
    service.reply = error(status, message)
    _, (result,) = check(made(service))
    assert not result.ok and advice in result.text and "sk-secret" not in result.text and len(service.seen) == 1


def test_other_failures(service, monkeypatch):
    _, (result,) = check(made(service, base_url="http://127.0.0.1:9/v1"))
    assert "连不上 http://127.0.0.1:9/v1" in result.text
    service.reply = staticmethod(lambda path, body: (200, "<html>不是接口</html>"))
    assert "看不懂" in check(made(service))[1][0].text
    monkeypatch.setattr(connect, "CHECK_S", 0.05)
    release = threading.Event()
    service.reply = staticmethod(lambda path, body: (release.wait(5), (200, ""))[1])
    assert "没有回应" in check(made(service))[1][0].text
    release.set()
    monkeypatch.setenv("MY_KEY", "")
    assert "没有配置 MY_KEY" in check(made(service))[1][0].text


def test_models_without_tools_are_pointed_out(service):
    service.reply = staticmethod(lambda path, body: (400, '{"error": {"message": "tools not supported"}}') if body.get("tools") else (200, openai_stream(text="OK")))
    assert [(one.ok, "用不了工具" in one.text) for one in check(made(service))[1]] == [(True, False), (False, True)]
    service.reply = staticmethod(lambda path, body: (200, openai_stream(text="OK")))
    assert "没有按要求使用工具" in check(made(service))[1][1].text


def test_the_newer_limit_name_is_found(service):
    def reply(path, body):
        if "max_tokens" in body:
            return 400, '{"error": {"message": "Unsupported parameter: use max_completion_tokens instead"}}'
        return 200, openai_stream(text="OK", calls=CALL if body.get("tools") else ())

    service.reply = staticmethod(reply)
    model, results = check(made(service))
    assert model.max_tokens_field == "max_completion_tokens" and all(one.ok for one in results)


# ---- 保存


def test_saved_models_are_read_back(service):
    odd = made(service, name="my.model", model='a"b\\c 中\n文', vision=True, max_output=8000)
    connect.save(odd)
    connect.save(made(service))
    assert models.load(name="my.model") == odd and models.names() == ["deepseek", "claude", "my.model", "mine"]
    text = models.own_file().read_text("utf-8")
    assert "sk-secret" not in text and "key_env" in text and tomllib.loads(text)
    connect.remove("my.model")
    assert models.names() == ["deepseek", "claude", "mine"] and [path.name for path in models.own_file().parent.glob("*.tmp")] == []


def test_editing_keeps_what_was_added_by_hand(service):
    connect.save(made(service))
    path = models.own_file()
    path.write_text(path.read_text("utf-8") + 'thinking = { high = { reasoning_effort = "high", extra = [1, 2.5, true] } }\ndefault_thinking = "high"\n', encoding="utf-8")
    old = models.load(name="mine")
    connect.save(Model(**{**vars(old), "name": "renamed", "window": 1_000_000}), "mine")
    changed = models.load(name="renamed")
    assert changed.thinking == old.thinking == {"high": {"reasoning_effort": "high", "extra": [1, 2.5, True]}}
    assert (changed.window, changed.default_thinking) == (1_000_000, "high") and "mine" not in models.names()


def test_models_in_the_repository_cannot_be_replaced():
    models.own_file().write_text('[models.deepseek]\nmodel = "假的"\n', encoding="utf-8")
    assert models.load(name="deepseek").model == "deepseek-flash" and models.names() == ["deepseek", "claude"]
    assert not models.is_own("deepseek") and "已经有叫 deepseek" in connect.name_problem("deepseek")


def test_a_broken_file_does_not_stop_the_other_models():
    models.own_file().write_text("[models.x", encoding="utf-8")
    assert models.names() == ["deepseek", "claude"] and models.load().name == "deepseek"
    with pytest.raises(ConfigError, match="格式不对"):
        models.load(name="x")


@pytest.mark.parametrize("text", ["sk-abc", "sk-proj-ABCdef123", "AIzaSyD4f5g6h7j8k9l0QwErTyUi", "gsk_abcdef", "a1b2c3d4e5f6a1b2c3d4e5f6", "Bearer x", "有 空格", "1ABC", ""])
def test_a_key_is_never_taken_for_a_name(text):
    said = connect.key_problem(text)
    assert said and (not text or text not in said)


def test_values_are_tidied():
    assert all(not connect.key_problem(name) for name in ("DS_API", "Qwen_API", "OPENAI_API_KEY", "MY_COMPANY_OPENAI_API_KEY_2", "key1"))
    assert connect.tidy_url(" https://a.com/v1/chat/completions/ ", "openai") == "https://a.com/v1"
    assert connect.tidy_url("https://a.com/v1/messages", "anthropic") == "https://a.com"
    assert [connect.tokens(text) for text in ("128K", "1m", "1.5M", "131,072", "0", "很多", "")] == [128_000, 1_000_000, 1_500_000, 131_072, None, None, None]
    assert [connect.short(size) for size in (128_000, 1_500_000, 131_072, 500)] == ["128K", "1.5M", "131072", "500"]
    assert connect.is_exposed("http://1.2.3.4/v1") and not connect.is_exposed("http://localhost:11434/v1") and not connect.is_exposed("https://a.com")
    for bad in ("a.com", "ftp://a.com", "https://", "https://u:p@a.com", "https://a.com?key=1", "http://[bad"):
        assert connect.url_problem(bad), bad


# ---- 一步步填写


class Script:
    """按顺序给出每一步的选择和填的内容。填的是 ... 就用已经填好的。"""

    def __init__(self, *answers):
        self.answers, self.lines, self.titles = [*answers], [], []

    async def choose(self, title, options, chosen=""):
        self.titles.append(title)
        answer = self.answers.pop(0)
        assert answer is None or answer in options, (title, answer, options)
        return answer

    async def ask(self, title, text=""):
        self.titles.append(title)
        answer = self.answers.pop(0)
        return text if answer is ... else answer

    def write(self, text):
        self.lines.append(text)

    @property
    def text(self):
        return "\n".join(self.lines)


def add(*answers, before=""):
    ui = Script(*answers)
    chosen = asyncio.run(dialogs.add(ui, before))
    assert ui.answers == []
    return ui, chosen


def test_adding_a_model_step_by_step(service):
    ui, chosen = add("openai", service.url + "/chat/completions", "org/m-1", ..., "MY_KEY", ..., ..., "yes", "test", "yes")
    assert chosen == "m-1" and "✓ 能连上" in ui.text and "✓ 能使用工具" in ui.text
    saved = models.load(name="m-1")
    assert (saved.base_url, saved.model, saved.window, saved.max_output, saved.vision) == (service.url, "org/m-1", 128_000, 32_000, True)


def test_going_back_and_cancelling(service):
    ui, _ = add("openai", service.url, None, None, "anthropic", None, None)  # 回到第一步，换类型后默认地址也换
    assert "没有保存" in ui.text and not models.own_file().exists()
    ui, chosen = add("anthropic", ..., "claude-x", None, ..., "cx", "MY_KEY", "200K", "8K", "", "save", "")
    saved = models.load(name="cx")
    assert chosen is None and (saved.base_url, saved.window, saved.max_output) == ("https://api.anthropic.com", 200_000, 8000)


def test_wrong_values_are_asked_again(service, monkeypatch):
    settings_file = models.own_file()
    ui, _ = add("openai", "a.com", "http://1.2.3.4/v1", "", "m", "claude", "ok", "sk-secret-123456", "MISSING", "again", "skip", "很多", "64K", ..., "", "")
    assert "地址要以 http" in ui.text and "不加密" in ui.text and "这一项要填" in ui.text and "已经有叫 claude" in ui.text
    assert "这看起来是密钥本身" in ui.text and "sk-secret" not in ui.text and "sk-secret" not in settings_file.read_text("utf-8")
    assert ui.text.count('SetEnvironmentVariable("MISSING", "<your key>", "User")') == 2 and "MISSING=<your key>" in ui.text
    assert (models.load(name="ok").window, models.load(name="ok").max_output) == (64_000, 16_000)


def test_a_key_set_meanwhile_is_found(service, monkeypatch):
    found = {}
    monkeypatch.setattr(settings, "_registry", lambda name: found.get(name, ""))
    monkeypatch.delenv("LATER_KEY", raising=False)

    class Later(Script):
        async def choose(self, title, options, chosen=""):
            if "again" in options:
                found["LATER_KEY"] = "sk-later-123456"
            return await super().choose(title, options, chosen)

    ui = Later("openai", service.url, "m-1", ..., "LATER_KEY", "again", ..., ..., "", "test", "")
    asyncio.run(dialogs.add(ui))
    assert "✓ 能使用工具" in ui.text and "sk-later" not in ui.text
    monkeypatch.delenv("LATER_KEY")


def test_a_failed_test_can_be_fixed_or_saved(service):
    service.reply = error(404, "The model `m` does not exist")
    ui, _ = add("openai", service.url, "m", ..., "MY_KEY", ..., ..., "", "test", "back", None, None, None, None, None, "m2", ..., ..., ..., ..., "", "test", "save", "")
    assert ui.text.count("模型名不对") == 2 and models.load(name="m").model == "m2"


def test_deepseek_elsewhere_gets_its_thinking_back(service):
    add("openai", service.url, "deepseek-v4", ..., "MY_KEY", ..., ..., "", "save", "")
    assert models.load(name="deepseek-v4").replay_reasoning


def test_editing_and_removing(service, monkeypatch):
    connect.save(made(service))
    add("openai", ..., "m-9", ..., ..., ..., ..., "", "save", "", before="mine")
    assert models.load(name="mine").model == "m-9" and models.names().count("mine") == 1
    models.use(models.load(name="mine"))
    prefs.save("model", "mine")
    ui = Script("")
    asyncio.run(dialogs.remove(ui, "mine"))
    assert models.is_own("mine")
    ui = Script("yes")
    asyncio.run(dialogs.remove(ui, "mine"))
    assert models.current().name == "deepseek" and prefs.load()["model"] == "" and "mine" not in models.names()


def test_the_menus():
    async def pick(menu, *answers):
        ui = Script(*answers)
        return await menu(ui), ui

    assert asyncio.run(pick(dialogs.model, "use claude"))[0] == "/model use claude"
    assert asyncio.run(pick(dialogs.model, "add"))[0] == "/model add" and asyncio.run(pick(dialogs.model, None))[0] is None
    _, ui = asyncio.run(pick(dialogs.setting, "language", None, "language", "en"))
    assert prefs.load()["language"] == "en" and ui.lines == ["The language is now English."]


def test_commands_without_a_window():
    def said(text):
        return asyncio.run(commands.interpret(text, Toolbox()))

    assert "要在命令行的窗口里做" in said("/model add").text and "/model edit 名称" in said("/model edit").text
    assert "只能改自己接入的模型" in said("/model remove claude").text


# ---- 记住选的模型；评测不受影响


def test_the_last_model_is_used_next_time(service, monkeypatch):
    connect.save(made(service))
    prefs.save("model", "mine")
    assert cli._last_model() == "" and models.current().name == "mine"
    models.use(models.load())
    monkeypatch.setenv("KAIGENT_MODEL", "deepseek")
    assert cli._last_model() == "" and models.current().name == "deepseek"
    monkeypatch.setenv("KAIGENT_MODEL", "")
    prefs.save("model", "没有了")
    assert "没有了 用不了" in cli._last_model() and models.current().name == "deepseek"


def test_evaluations_ignore_the_choices_made_here(tmp_path):
    """评测和 API 从 models.current() 取模型：不管界面里选了什么，都是仓库里的默认。"""
    (tmp_path / "settings.json").write_text('{"language": "zh", "model": "mine"}', encoding="utf-8")
    (tmp_path / "models.toml").write_text('default = "mine"\n[models.deepseek]\nmodel = "假的"\n[models.mine]\nmodel = "x"\n', encoding="utf-8")
    code = (
        f"from agent import settings; from pathlib import Path; settings.DATA_DIR = Path({str(tmp_path)!r})\n"
        "from evaluation.v1 import run; from evaluation.gaia import run as gaia; from agent.llm import models; m = models.current(); print(m.name, m.model, m.max_output)"
    )
    env = {**os.environ, "KAIGENT_MODEL": "", "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", cwd=Path(__file__).parents[1], env=env, timeout=60)
    assert done.stdout.split() == ["deepseek", "deepseek-flash", "32768"], done.stderr


def test_only_the_socks_warning_is_hidden():
    code = "import warnings; import agent.cli, api.server; warnings.warn('别的警告')"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=Path(__file__).parents[1], timeout=60)
    assert done.returncode == 0 and "SOCKS" not in done.stderr and "UserWarning" in done.stderr
