"""模型配置：从 models.toml 读取，决定请求哪个模型、用哪种接口，以及思考等级对应什么参数。"""
from __future__ import annotations

import logging
import os
import tomllib
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any

from agent import settings
from agent.i18n import listing, t

logger = logging.getLogger(__name__)

FILE = settings.PROJECT_ROOT / "models.toml"
PROTOCOLS = ("openai", "anthropic")
LEVELS = ("off", "low", "medium", "high", "max")  # 从低到高
DEFAULT = "default"  # 不发送任何思考参数，由模型自己决定


class ConfigError(RuntimeError):
    """models.toml 写得不对，或者选了没有的模型。"""


@dataclass(frozen=True)
class Model:
    name: str  # models.toml 里的名称
    protocol: str
    base_url: str
    key_env: str  # 密钥在哪个环境变量里
    model: str  # 发给接口的模型名
    window: int  # 上下文窗口，单位 token，压缩的阈值按它计算
    default_thinking: str = DEFAULT
    vision: bool = False  # 能不能看图
    # 每个思考等级要加进请求的参数，没写的等级就是不支持
    thinking: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # 以下只用于 openai 接口
    replay_reasoning: bool = False  # 以前的 reasoning_content 要不要传回去，DeepSeek 要
    max_tokens_field: str = "max_tokens"  # 有的模型只认 max_completion_tokens
    max_output: int = settings.MODEL_MAX_TOKENS  # 一次回复最多多少 token，包括思考

    def key(self) -> str:
        return settings.require_key(self.key_env)

    def level(self, wanted: str | None) -> str:
        """实际使用的思考等级，不填就用配置里的。不支持的换成最接近的：先往高找，没有再往低找。"""
        wanted = wanted or self.default_thinking
        if wanted == DEFAULT or wanted in self.thinking:
            return wanted
        if wanted not in LEVELS:
            raise ValueError(t("没有这个思考等级：{level}，可以用 {levels}", level=wanted, levels=listing((DEFAULT, *LEVELS))))
        at = LEVELS.index(wanted)
        used = next((level for level in (*LEVELS[at:], *reversed(LEVELS[:at])) if level in self.thinking), DEFAULT)
        logger.warning("模型 %s 不支持思考等级 %s，改用 %s", self.name, wanted, used)
        return used

    def thinking_params(self, level: str) -> dict[str, Any]:
        return dict(self.thinking.get(level, {}))


def load(path: Path = FILE, name: str | None = None) -> Model:
    """读取一个模型的配置，不填 name 就用文件里的 default。文件里没有的，再到用户自己接入的里面找。"""
    data = _read(path)
    models = data.get("models") or {}
    name = name or data.get("default")
    if name in models:
        return _model(name, models[name], f"{path.name} [models.{name}]")
    if path == FILE and name in (mine := own()):
        return _model(name, mine[name], f"{own_file().name} [models.{name}]")
    found = names() if path == FILE else [*models]
    raise ConfigError(t("{file} 里没有模型 {name}，现有：{names}", file=path.name, name=name, names=listing(found)))


def _read(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ConfigError(t("没有找到模型配置 {file}", file=path)) from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(t("{file} 的格式不对：{error}", file=path.name, error=exc)) from None


def own_file() -> Path:
    """用户自己接入的模型，不进 git。"""
    return settings.DATA_DIR / "models.toml"


def own() -> dict[str, dict[str, Any]]:
    """用户自己接入的模型，还没有检查内容。和仓库里的重名时，以仓库里的为准。"""
    if not own_file().exists():
        return {}
    found = _read(own_file()).get("models") or {}
    if not isinstance(found, dict) or not all(isinstance(one, dict) for one in found.values()):
        raise ConfigError(t("{file} 的格式不对：{error}", file=own_file().name, error="[models.*]"))
    return found


def is_own(name: str) -> bool:
    return name not in (_read(FILE).get("models") or {}) and name in names()


def _model(name: str, values: dict[str, Any], where: str) -> Model:
    known = {one.name: one for one in fields(Model) if one.name != "name"}
    if unknown := [key for key in values if key not in known]:
        raise ConfigError(t("{where} 里有不认识的项：{keys}", where=where, keys=listing(unknown)))
    required = [key for key, one in known.items() if one.default is MISSING and one.default_factory is MISSING]
    if missing := [key for key in required if key not in values]:
        raise ConfigError(t("{where} 缺少：{keys}", where=where, keys=listing(missing)))
    kinds = {"window": int, "max_output": int, "replay_reasoning": bool, "vision": bool, "thinking": dict}
    for key, value in values.items():
        if type(value) is not kinds.get(key, str):
            raise ConfigError(t("{where} 的 {key} 类型不对：{value}", where=where, key=key, value=repr(value)))
    if values["protocol"] not in PROTOCOLS:
        raise ConfigError(t("{where} 的 {key} 只能是 {allowed}：{value}", where=where, key="protocol", allowed=listing(PROTOCOLS), value=values["protocol"]))
    if small := next((key for key in ("window", "max_output") if values.get(key, 1) <= 0), None):
        raise ConfigError(t("{where} 的 {key} 要大于 0", where=where, key=small))
    if values.get("default_thinking", DEFAULT) not in (DEFAULT, *LEVELS):
        raise ConfigError(t("{where} 的 {key} 只能是 {allowed}：{value}", where=where, key="default_thinking", allowed=listing((DEFAULT, *LEVELS)), value=values["default_thinking"]))
    for level, params in values.get("thinking", {}).items():
        if level not in LEVELS or not isinstance(params, dict):
            raise ConfigError(t("{where} 的 thinking 只能写 {levels}，每个对应一组参数：{level}", where=where, levels=listing(LEVELS), level=level))
        budget = params["thinking"].get("budget_tokens", 0) if isinstance(params.get("thinking"), dict) else 0
        if budget >= (limit := values.get("max_output", settings.MODEL_MAX_TOKENS)):
            raise ConfigError(t("{where} 里 {level} 的 budget_tokens 要小于回复的上限 {limit}", where=where, level=level, limit=limit))
    return Model(name, **values)


def names(path: Path = FILE) -> list[str]:
    """配置里的全部模型，后面是用户自己接入的。自己的那份写坏了时先不管它。"""
    found = [*(_read(path).get("models") or {})]
    if path != FILE:
        return found
    try:
        return [*found, *(name for name in own() if name not in found)]
    except ConfigError as exc:
        logger.warning("自己接入的模型读不出来：%s", exc)
        return found


_current: Model | None = None
_pinned: ContextVar[Model | None] = ContextVar("pinned", default=None)


def current() -> Model:
    """正在使用的模型。环境变量 KAIGENT_MODEL 可以选别的，不设就是 models.toml 里的 default。"""
    global _current
    if model := _pinned.get():
        return model
    if _current is None:
        _current = load(name=os.getenv("KAIGENT_MODEL", "").strip() or None)
    return _current


@contextmanager
def pinned(model: Model) -> Generator[None, None, None]:
    """里面一直用这个模型，别处用 use 换了也不受影响。"""
    token = _pinned.set(model)
    try:
        yield
    finally:
        _pinned.reset(token)


def use(model: Model) -> None:
    """在这个进程里换成另一个模型。"""
    global _current
    _current = model
