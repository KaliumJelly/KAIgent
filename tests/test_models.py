"""模型配置：写错时说清楚错在哪，以及思考等级怎么换。"""
import logging

import pytest

from agent import settings
from agent.harness.compaction import Compaction
from agent.llm import models
from agent.llm.models import ConfigError, Model, load

GOOD = """
default = "a"
[models.a]
protocol = "openai"
base_url = "http://a.test"
key_env = "A_KEY"
model = "a-1"
window = 1000
[models.b]
protocol = "anthropic"
base_url = "http://b.test"
key_env = "B_KEY"
model = "b-1"
window = 2000
default_thinking = "low"
[models.b.thinking]
low = { output_config = { effort = "low" } }
high = { output_config = { effort = "high" } }
"""


@pytest.fixture
def config(tmp_path):
    def write(text):
        path = tmp_path / "models.toml"
        path.write_text(text, encoding="utf-8")
        return path

    return write


def test_chooses_the_default_or_the_named_model(config):
    path = config(GOOD)
    assert load(path).model == "a-1"
    chosen = load(path, "b")
    assert (chosen.protocol, chosen.window, chosen.thinking["high"]) == ("anthropic", 2000, {"output_config": {"effort": "high"}})


@pytest.mark.parametrize(
    "change, message",
    [
        (("[models.a]", "[models.a"), "格式不对"),
        (('default = "a"', 'default = "c"'), "没有模型 c，现有：a、b"),
        (("window = 1000\n", ""), "缺少：window"),
        (("window = 1000", 'window = "1000"'), "window 类型不对"),
        (("window = 1000", "window = 0"), "大于 0"),
        (("window = 1000", 'window = 1000\napi_key = "x"'), "不认识的项：api_key"),
        (('protocol = "openai"', 'protocol = "gemini"'), "protocol 只能是"),
        (("window = 1000", 'window = 1000\ndefault_thinking = "ultra"'), "default_thinking 只能是"),
        (("window = 1000", "window = 1000\nthinking = { ultra = {} }"), "thinking 只能写"),
        (("window = 1000", "window = 1000\nthinking = { low = { thinking = { budget_tokens = 99999 } } }"), "budget_tokens 要小于"),
    ],
)
def test_mistakes_are_explained(config, change, message):
    assert change[0] in GOOD
    with pytest.raises(ConfigError, match=message):
        load(config(GOOD.replace(*change, 1)))


def test_a_missing_file_or_key_is_explained(tmp_path, monkeypatch):
    with pytest.raises(ConfigError, match="没有找到模型配置"):
        load(tmp_path / "models.toml")
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NO_SUCH_KEY"):
        Model("a", "openai", "http://a.test", "NO_SUCH_KEY", "a-1", 1000).key()


def test_the_shipped_file_keeps_deepseek_as_before():
    model = load()
    assert (model.protocol, model.base_url, model.key_env, model.model) == ("openai", "https://api.deepseek.com", "DS_API", "deepseek-flash")
    assert model.window == 1_000_000 and model.level(None) == "default" and model.thinking_params("default") == {}
    assert load(name="claude").protocol == "anthropic"


def test_environment_chooses_the_model(monkeypatch):
    monkeypatch.setenv("KAIGENT_MODEL", "claude")
    assert models.current().name == "claude"


def test_compaction_uses_the_window_of_the_model():
    models.use(Model("a", "openai", "http://a.test", "A_KEY", "a-1", 1234))
    assert Compaction().window == 1234 and Compaction(window=5).window == 5


@pytest.mark.parametrize(
    "supported, wanted, used",
    [
        ("off low high max", "medium", "high"),  # 先往高找
        ("low high", "max", "high"),  # 没有更高的才往低找
        ("low high", "off", "low"),
        ("off high", "low", "high"),
        ("", "high", "default"),
        ("low high", "high", "high"),
        ("low high", "default", "default"),
    ],
)
def test_unsupported_levels_fall_back_to_the_closest(caplog, supported, wanted, used):
    model = Model("a", "openai", "http://a.test", "A_KEY", "a-1", 1000, thinking={level: {"x": level} for level in supported.split()})
    with caplog.at_level(logging.WARNING):
        assert model.level(wanted) == used
    assert bool(caplog.records) == (wanted != used)


def test_the_level_in_the_config_is_used_when_none_is_given(config):
    model = load(config(GOOD), "b")
    assert (model.level(None), model.level("default"), model.level("high")) == ("low", "default", "high")
    with pytest.raises(ValueError, match="没有这个思考等级：ultra"):
        model.level("ultra")


def test_budgets_leave_room_for_the_answer():
    for name in ("deepseek", "claude"):
        for params in load(name=name).thinking.values():
            assert params.get("thinking", {}).get("budget_tokens", 0) < settings.MODEL_MAX_TOKENS
