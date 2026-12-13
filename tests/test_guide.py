"""The guide that tells an agent how to use memory, and the copy an instruction file can name."""

import subprocess
import sys
from pathlib import Path

import pytest

from kanerva import doctor, guide, hooks
from kanerva.cli import main

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "kanerva"))
    return tmp_path / "kanerva"


def test_the_package_carries_the_guide_of_the_repository():
    assert guide.text() == (ROOT / "USAGE.md").read_text(encoding="utf-8")


def test_the_guide_names_every_tool_the_server_has():
    from kanerva.mcp_server import TOOLS

    assert all(f"`{name}`" in guide.text() for name in TOOLS)


def test_the_command_prints_the_guide(home, capsys):
    assert main(["usage"]) == 0
    assert capsys.readouterr().out == guide.text()
    assert not (home / "USAGE.md").exists()


def test_the_command_says_where_the_copy_is_kept(home, capsys):
    assert main(["usage", "--path"]) == 0
    assert capsys.readouterr().out.strip() == str(home / "USAGE.md")
    assert (home / "USAGE.md").read_text(encoding="utf-8") == guide.text()


def test_a_session_start_keeps_the_copy_current(home):
    home.mkdir()
    (home / "USAGE.md").write_text("the guide of an older version")
    hooks.handle("session_start", {"session_id": "s1", "cwd": "/tmp/project-x"})
    assert (home / "USAGE.md").read_text(encoding="utf-8") == guide.text()
    assert [path.name for path in home.glob("USAGE.md*")] == ["USAGE.md"]


def test_a_folder_that_cannot_be_written_costs_only_the_copy(home, monkeypatch):
    monkeypatch.setattr(guide, "kept_path", lambda: home / "a-file" / "USAGE.md")
    home.mkdir()
    (home / "a-file").write_text("in the way")
    assert guide.keep() is None
    assert hooks.handle("session_start", {"session_id": "s1", "cwd": "/tmp/project-x"}) == ""


def test_the_doctor_says_how_the_agent_is_told(home, monkeypatch):
    lines = "Guide     a few lines with the notes of a session's start"
    assert f"{lines}, and the whole of it at {home / 'USAGE.md'}, which `kanerva usage --path` writes" in doctor.report("/tmp/project-x")
    guide.keep()
    assert f"{lines}, and the whole of it at {home / 'USAGE.md'}\n" in doctor.report("/tmp/project-x") + "\n"
    monkeypatch.setattr(hooks, "GUIDE", False)
    assert "Guide     no lines with the notes, as KANERVA_GUIDE=0 asks" in doctor.report("/tmp/project-x")


def test_the_doctor_says_when_no_session_gets_notes(home, monkeypatch):
    monkeypatch.setattr(hooks, "INJECT", False)
    assert "Injection off, as KANERVA_INJECT=0 asks" in doctor.report("/tmp/project-x")


def test_the_installed_command_prints_the_guide(home):
    done = subprocess.run([sys.executable, "-m", "kanerva", "usage"], capture_output=True, text=True, cwd=ROOT / "src")
    assert done.returncode == 0 and done.stdout == guide.text()
