"""三层之间只能上层引用下层：harness → runtime → llm。"""
import ast
from pathlib import Path

import pytest

AGENT = Path(__file__).parents[1] / "agent"
LAYERS = ["llm", "runtime", "harness"]  # 从下到上


def imported(path):
    """一个文件引用的全部模块，函数里面的也算。from agent import x 记成 agent.x。"""
    package = path.relative_to(AGENT.parent).with_suffix("").parts[:-1]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else ()
            source = ".".join([*base, *([node.module] if node.module else [])])
            yield from (f"{source}.{name.name}" for name in node.names)


def upward(folder, above):
    """folder 里引用了 above 这几层的地方。"""
    files = folder.rglob("*.py") if folder.is_dir() else [folder]
    return [
        f"{path.relative_to(AGENT)} 引用了 {module}"
        for path in files
        for module in imported(path)
        if any(f"{module}.".startswith(f"agent.{layer}.") for layer in above)
    ]


@pytest.mark.parametrize("number", range(len(LAYERS)), ids=LAYERS)
def test_lower_layers_never_import_upper_ones(number):
    assert (AGENT / LAYERS[number]).is_dir()
    assert upward(AGENT / LAYERS[number], LAYERS[number + 1 :]) == []


@pytest.mark.parametrize("name", ["settings.py", "trace.py"])
def test_shared_modules_import_no_layer(name):
    assert upward(AGENT / name, LAYERS) == []


def test_an_upward_import_is_noticed():
    assert upward(AGENT / "harness", ["runtime"]) and upward(AGENT / "runtime", ["llm"])
