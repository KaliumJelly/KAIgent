"""读写文件夹：不能跑到外面，重复执行不会写两遍，中途断掉不会留下半份。"""
import asyncio
import os

import pytest

from agent import settings
from agent.harness.tools import files
from agent.harness.tools.files import file_read, file_write, target


@pytest.fixture
def folder():
    settings.FILES_DIR.mkdir(parents=True)
    return settings.FILES_DIR


def read(*args):
    return asyncio.run(file_read(*args))


def write(*args):
    return asyncio.run(file_write(*args))


def test_write_then_read():
    assert read() == "文件夹是空的。"
    assert "共 3 字符" in write("笔记/注意力.md", "第一段")
    assert read("笔记/注意力.md").startswith("第一段\n")
    assert read() == read("笔记") == "笔记/注意力.md（9 字节）"


def test_long_documents_are_written_in_parts(folder):
    write("a.md", "第一段")
    for _ in range(2):  # 续跑时会重复执行，不能写两遍
        write("a.md", "第二段", 3)
    write("a.md", "第三段", 6)
    assert (folder / "a.md").read_text("utf-8") == "第一段第二段第三段"
    with pytest.raises(ValueError, match="共 9 字符"):
        write("a.md", "插队", 4)


def test_overwriting_keeps_the_old_copy_out_of_sight(folder):
    write("a.md", "旧的")
    write("a.md", "新的")
    assert "没有改动" in write("a.md", "新的")
    (old,) = (folder / files.HISTORY).iterdir()
    assert old.read_text("utf-8") == "旧的" and old.name.startswith("a.md.")
    assert read() == "a.md（6 字节）"


@pytest.mark.parametrize(
    "path",
    ["../a.md", "笔记/../../a.md", "/etc/passwd", "\\\\server\\a.md", "C:/a.md", "C:a.md", "a.md:流", "..\\a.md", ".history/a", ".env",
     "CON", "笔记/nul.txt", "a.md.", "a\nb.md", "a?.md", "", "."],
)  # fmt: skip
def test_nothing_outside_the_folder_can_be_written(folder, path):
    with pytest.raises(ValueError):
        write(path, "坏的")
    assert not list(folder.rglob("*")) and [p.name for p in folder.parent.iterdir() if p.name == "a.md"] == []


def test_links_to_the_outside_are_refused(folder, tmp_path):
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "a.md").write_text("秘密", "utf-8")
    try:
        os.symlink(tmp_path / "secret", folder / "link", target_is_directory=True)
    except OSError:
        pytest.skip("Windows 上建链接需要管理员权限")
    with pytest.raises(ValueError, match="外面"):
        read("link/a.md")
    with pytest.raises(ValueError, match="外面"):
        write("link/a.md", "坏的")
    assert "秘密" not in read()


def test_a_broken_write_leaves_the_old_file(folder, monkeypatch):
    write("a.md", "旧的")

    def fail(*args):
        raise OSError("断电")

    monkeypatch.setattr(files.os, "fsync", fail)
    with pytest.raises(OSError):
        write("a.md", "新的")
    assert (folder / "a.md").read_text("utf-8") == "旧的"
    assert [p.name for p in folder.rglob("*.tmp")] == []


def test_windows_line_endings_are_kept(folder):
    (folder / "a.txt").write_bytes("一\r\n二\r\n".encode())
    write("a.txt", "三\n", 4)
    assert (folder / "a.txt").read_bytes().decode() == "一\r\n二\r\n三\r\n"


def test_other_encodings_are_reported(folder):
    (folder / "a.txt").write_bytes("中文".encode("gbk"))
    with pytest.raises(ValueError, match="UTF-8"):
        read("a.txt")


def test_same_file_under_different_spellings():
    assert target({"path": "笔记\\A.md"}) == target({"path": "./笔记/a.md"}) == ("file", "笔记", "a.md")
    assert target({}) == ("file",)
