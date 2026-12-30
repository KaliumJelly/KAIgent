"""用户在界面里选的设置，存在 data/settings.json。

只影响给用户看的文字，以及命令行下次启动时用哪个模型；评测和 API 用哪个模型不看它。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from agent import settings

LANGUAGES = {"en": "English", "zh": "中文"}
DEFAULTS = {"language": "en", "model": ""}  # model 是上次选的模型，空的就用配置里的

_known: dict[str, str] | None = None
broken = False  # 文件坏了，正在用默认的


def file() -> Path:
    return settings.DATA_DIR / "settings.json"


def load() -> dict[str, str]:
    """只在第一次用到时读文件。"""
    global _known, broken
    if _known is None:
        _known = dict(DEFAULTS)
        try:
            saved = json.loads(file().read_text(encoding="utf-8-sig"))
            if not isinstance(saved, dict) or not all(isinstance(saved.get(key, ""), str) for key in DEFAULTS):
                raise ValueError
            _known.update({key: saved[key] for key in DEFAULTS if key in saved})
            if _known["language"] not in LANGUAGES:
                raise ValueError
        except FileNotFoundError:
            pass
        except (ValueError, OSError):
            _known, broken = dict(DEFAULTS), True
    return _known


def save(key: str, value: str) -> None:
    global broken
    path, wanted = file(), {**load(), key: value}
    path.parent.mkdir(parents=True, exist_ok=True)
    if broken:
        os.replace(path, path.with_suffix(".json.bad"))  # 用户可能手动改过，留着
        broken = False
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(wanted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(draft, path)
    load()[key] = value
