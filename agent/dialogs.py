"""命令行里的菜单和一步步的填写：设置、换模型、接入模型。怎么显示和读按键在 terminal.py。"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from agent import prefs, settings
from agent.harness import commands, connect
from agent.i18n import t
from agent.llm import models
from agent.llm.models import Model

PROTOCOLS = {"openai": "OpenAI-compatible", "anthropic": "Anthropic"}
URLS = {"openai": "https://api.openai.com/v1", "anthropic": "https://api.anthropic.com"}
KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
WINDOW = "128K"
OUTPUT = 32_000


class Dialog(Protocol):
    """按 Esc 时都返回 None，按 Ctrl+C 时抛出 asyncio.CancelledError。"""

    async def choose(self, title: str, options: dict[str, str], chosen: str | None = None) -> str | None:
        """上下键选一项。options 是值和显示的文字，chosen 是一开始停在哪一项。"""

    async def ask(self, title: str, text: str = "") -> str | None:
        """填一行。text 是已经填好、可以改的内容。"""

    def write(self, text: str) -> None: ...


async def setting(ui: Dialog) -> None:
    while await ui.choose(t("设置"), {"language": f"language  {prefs.LANGUAGES[prefs.load()['language']]}"}):
        if chosen := await ui.choose("language", prefs.LANGUAGES, prefs.load()["language"]):
            prefs.save("language", chosen)
            ui.write(t("界面语言换成 {now}。", now=prefs.LANGUAGES[chosen]))
            return


async def model(ui: Dialog) -> str | None:
    """选一个模型，或者接入、修改、删除。返回要接着执行的命令。"""
    while True:
        options = {f"use {name}": commands.describe(name) for name in models.names()}
        mine = [name for name in models.names() if models.is_own(name)]
        options["add"] = "+ " + t("接入新模型")
        if mine:
            options |= {"edit": t("改自己接入的模型"), "remove": t("删掉自己接入的模型")}
        chosen = await ui.choose(t("模型"), options, f"use {models.current().name}")
        if chosen in ("edit", "remove"):
            name = await ui.choose(options[chosen], {name: commands.describe(name) for name in mine})
            if name is None:
                continue
            chosen = f"{chosen} {name}"
        return chosen and f"/model {chosen}"


async def remove(ui: Dialog, name: str) -> None:
    if await ui.choose(t("删掉 {name}？", name=name), {"": t("不删"), "yes": t("删掉")}):
        if models.current().name == name:
            models.use(models.load())
            prefs.save("model", "")
            ui.write(t("正在用的就是它，换回 {name}。", name=models.current().name))
        connect.remove(name)
        ui.write(t("已删掉 {name}。", name=name))


async def add(ui: Dialog, before: str = "") -> str | None:
    """一步步填写，Esc 回到上一步。before 是要改的模型。返回要马上换成的模型。"""
    old = models.load(name=before) if before else None
    values: dict[str, Any] = {key: value for key, value in vars(old).items() if key != "name"} if old else {}
    values["name"] = before
    ui.write(t("改 {name}。Esc 返回上一步，Ctrl+C 取消。", name=before) if old else t("接入新模型。Esc 返回上一步，Ctrl+C 取消。"))
    steps: list[Callable[[Dialog, dict[str, Any]], Awaitable[bool]]] = [_protocol, _url, _id, _name, _key, _window, _output, _vision, _finish]
    values["before"], at = before, 0
    while at < len(steps):
        if await steps[at](ui, values):
            at += 1
        elif at:
            at -= 1
        else:
            ui.write(t("已取消，没有保存。"))
            return None
    use = await ui.choose(t("现在就换成 {name}？", name=values["name"]), {"yes": t("换"), "": t("先不换")})
    return values["name"] if use else None


async def _fill(ui: Dialog, title: str, text: str, problem: Callable[[str], str]) -> str | None:
    """填到没有问题为止。"""
    while (given := await ui.ask(title, text)) is not None:
        given = given.strip()
        if not (wrong := problem(given)):
            ui.write(f"  {title}{t('：')}{given}")
            return given
        ui.write(f"  {wrong}")
        text = ""
    return None


def _missing(text: str) -> str:
    return "" if text else t("这一项要填。")


async def _protocol(ui: Dialog, values: dict[str, Any]) -> bool:
    chosen = await ui.choose(t("接口类型"), PROTOCOLS, values.get("protocol"))
    if chosen is None:
        return False
    if chosen != values.get("protocol"):  # 换了类型，后面的默认值也跟着换
        values |= {"base_url": URLS[chosen], "key_env": KEYS[chosen]}
    values["protocol"] = chosen
    ui.write(f"  {t('接口类型')}{t('：')}{PROTOCOLS[chosen]}")
    return True


async def _url(ui: Dialog, values: dict[str, Any]) -> bool:
    def problem(text: str) -> str:
        return connect.url_problem(connect.tidy_url(text, values["protocol"]))

    given = await _fill(ui, t("接口地址（Base URL）"), values["base_url"], problem)
    if given is None:
        return False
    values["base_url"] = connect.tidy_url(given, values["protocol"])
    if values["base_url"] != given:
        ui.write("  " + t("后面的路径会自动加上，记成 {url}", url=values["base_url"]))
    if connect.is_exposed(values["base_url"]):
        ui.write("  " + t("注意：这个地址是 http，密钥和对话会不加密地经过网络。"))
    return True


async def _id(ui: Dialog, values: dict[str, Any]) -> bool:
    given = await _fill(ui, t("模型名（照服务商的文档写）"), values.get("model", ""), _missing)
    values["model"] = given or values.get("model", "")
    return given is not None


async def _name(ui: Dialog, values: dict[str, Any]) -> bool:
    guess = values["name"] or values["model"].split("/")[-1].replace(":", "-")
    if not values["name"] and connect.name_problem(guess):
        guess = ""
    given = await _fill(ui, t("在这里叫什么名称"), guess, lambda text: connect.name_problem(text, values["before"]))
    values["name"] = given or values["name"]
    return given is not None


async def _key(ui: Dialog, values: dict[str, Any]) -> bool:
    given = await _fill(ui, t("密钥在哪个环境变量里（填名称，不要填密钥）"), values["key_env"], connect.key_problem)
    if given is None:
        return False
    values["key_env"] = given
    while not settings.refresh(given):
        ui.write("  " + t("还没有设置 {name}。在 PowerShell 里运行下面这句，把尖括号的部分换成密钥：", name=given))
        ui.write(f'    [Environment]::SetEnvironmentVariable("{given}", "<your key>", "User")')
        ui.write("  " + t("或者在 KAIgent 文件夹的 .env 里加一行：") + f"{given}=<your key>")
        chosen = await ui.choose(t("设好了吗？"), {"again": t("设好了，再检查一次"), "skip": t("以后再设，先接着填")})
        if chosen is None:
            return False
        if chosen == "skip":
            break
    return True


async def _window(ui: Dialog, values: dict[str, Any]) -> bool:
    return await _size(ui, values, "window", t("上下文窗口，例如 128K 或 1M"), WINDOW)


async def _output(ui: Dialog, values: dict[str, Any]) -> bool:
    guess = min(OUTPUT, values["window"] // 4)
    return await _size(ui, values, "max_output", t("一次回复最多多少 token"), connect.short(guess))


async def _size(ui: Dialog, values: dict[str, Any], key: str, title: str, default: str) -> bool:
    def problem(text: str) -> str:
        return "" if connect.tokens(text) else t("要填大于 0 的数，例如 128K。")

    given = await _fill(ui, title, connect.short(values[key]) if key in values else default, problem)
    values[key] = connect.tokens(given) if given else values.get(key, connect.tokens(default))
    return given is not None


async def _vision(ui: Dialog, values: dict[str, Any]) -> bool:
    chosen = await ui.choose(t("能不能看图"), {"": t("不能，或者不确定"), "yes": t("能")}, "yes" if values.get("vision") else "")
    if chosen is None:
        return False
    values["vision"] = bool(chosen)
    ui.write(f"  {t('能不能看图')}{t('：')}{t('能') if chosen else t('不能，或者不确定')}")
    return True


async def _finish(ui: Dialog, values: dict[str, Any]) -> bool:
    """测试并保存。"""
    built = Model(**{key: value for key, value in values.items() if key != "before"})
    if "deepseek" in f"{built.base_url} {built.model}".lower() and built.protocol == "openai":
        built = _changed(built, replay_reasoning=True)  # DeepSeek 要求把思考过程传回去，否则用工具时报错
    if settings.refresh(built.key_env):
        chosen = await ui.choose(t("测试连接？会发 2 次很短的请求"), {"test": t("测试"), "save": t("不测试，直接保存")})
        if chosen is None:
            return False
        if chosen == "test":
            ui.write("  " + t("正在测试…"))
            built, results = await connect.check(built)
            for one in results:
                ui.write(f"  {'✓' if one.ok else '×'} {one.text}")
            if not all(one.ok for one in results):
                chosen = await ui.choose(t("测试没有全部通过"), {"back": t("回去改"), "save": t("仍然保存")})
                if chosen != "save":
                    return False
    connect.save(built, values["before"])
    ui.write(t("已保存 {name}，在 {file}。", name=built.name, file=models.own_file()))
    if not built.thinking:
        ui.write(t("思考等级只有 default。各家的参数不同，要用别的等级，照 models.toml 里的写法补在这个文件里。"))
    return True


def _changed(model: Model, **values: Any) -> Model:
    return Model(**{**vars(model), **values})
