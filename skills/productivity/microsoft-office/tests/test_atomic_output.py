"""Interrupted Office saves must not truncate the user's last good file."""
import errno
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from docx import Document
from openpyxl import Workbook, load_workbook
from pptx import Presentation

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _partial_write(_source, target):
    Path(target).write_bytes(b"partial")
    raise OSError(errno.ENOSPC, "disk full")


@pytest.mark.parametrize("script, args", [
    ("xlsx_edit", ["book.xlsx", "--insert-rows", "1"]),
    ("xlsx_restructure", ["book.xlsx", "--insert-rows", "1"]),
    ("docx_edit", ["replace", "book.docx", "--find", "old", "--replace", "new"]),
    ("docx_comments", ["add", "book.docx", "--target", "old", "--text", "note"]),
    ("docx_revisions", ["accept-all", "book.docx"]),
    ("pptx_edit", ["book.pptx", "--replace-text", "old", "new"]),
])
def test_interrupted_editor_keeps_input(tmp_path, monkeypatch, script, args):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module(script)
    kind = script.split("_")[0]
    path = tmp_path / f"book.{kind}"
    document = {"xlsx": Workbook, "docx": Document, "pptx": Presentation}[kind]()
    if kind == "docx":
        document.add_paragraph("old")
    document.save(str(path))
    before = path.read_bytes()
    monkeypatch.setattr(type(document), "save", _partial_write)
    monkeypatch.setattr(sys, "argv", [script, *args])

    with pytest.raises(OSError, match="disk full"):
        module.main()
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_interrupted_recalc_keeps_workbook(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    recalc = importlib.import_module("xlsx_recalc")
    path = tmp_path / "workbook.xlsx"
    book = Workbook()
    book.active.append(["=1+1"])
    book.save(path)
    before = path.read_bytes()

    def convert(cmd, **kwargs):
        result = Path(cmd[cmd.index("--outdir") + 1]) / path.name
        book.save(result)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(shutil, "which", lambda _: "soffice")
    monkeypatch.setattr(subprocess, "run", convert)
    monkeypatch.setattr(shutil, "copyfile", _partial_write)
    with pytest.raises(OSError, match="disk full"):
        recalc.main([str(path)])
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("operation", ["fsync", "replace"])
@pytest.mark.parametrize("existing", [False, True])
def test_failed_publish_leaves_output_untouched(tmp_path, monkeypatch, operation, existing):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    output = importlib.import_module("office_output")
    dest = tmp_path / "report.xlsx"
    if existing:
        dest.write_bytes(b"previous")

    def fail(*args):
        raise OSError("publish failed")

    monkeypatch.setattr(output.os, operation, fail)
    with pytest.raises(OSError, match="publish failed"):
        with output.atomic_output(dest) as staged:
            Path(staged).write_bytes(b"new")
    assert set(tmp_path.iterdir()) == ({dest} if existing else set())
    if existing:
        assert dest.read_bytes() == b"previous"


def test_save_as_preserves_existing_permissions_and_input(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    edit = importlib.import_module("xlsx_edit")
    source = tmp_path / "source.xlsx"
    target = tmp_path / "saved copy.xlsx"
    book = Workbook()
    book.active["A1"] = "old"
    book.save(source)
    before = source.read_bytes()
    target.write_bytes(b"previous")
    target.chmod(0o640)
    mode = target.stat().st_mode

    assert edit.main([str(source), "--out", str(target), "--insert-rows", "1"]) == 0
    assert source.read_bytes() == before
    assert target.stat().st_mode == mode
    assert load_workbook(target).active["A2"].value == "old"
    assert set(tmp_path.iterdir()) == {source, target}
