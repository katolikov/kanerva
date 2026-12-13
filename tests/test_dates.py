"""The dates a session sees: when each note was written, and what day it is."""

import json
import time

import pytest

from kanerva import hooks
from kanerva.mcp_server import Server
from kanerva.memory import Item, Memory
from kanerva.paths import db_path, project_scope

CWD = "/tmp/project-x"
OLD = time.mktime((2026, 11, 2, 12, 0, 0, 0, 0, -1))  # noon on the clock of this machine


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "kanerva"))
    memory = Memory(db_path())
    memory.write("Run the suite with make test-all from the repo root", scope=project_scope(CWD), kind="semantic", at=OLD)
    memory.write("Project convention: all architecture decisions live in docs/adr", scope=project_scope(CWD), kind="semantic", at=OLD)
    memory.close()
    return tmp_path


def test_a_note_shows_the_day_it_was_written_on_this_machines_clock():
    late = time.mktime((2026, 11, 2, 23, 30, 0, 0, 0, -1))  # a day that is already the next one in some other zone
    assert Item(7, "text", "semantic", "global", 1, late).render() == "[#7 2026-11-02] text"
    assert Item(7, "text", "semantic", "global", 1, late).written == "2026-11-02"


def test_notes_come_with_todays_date_beside_their_own(store):
    today = time.strftime("%Y-%m-%d")
    for context in (hooks.handle("session_start", {"session_id": "s1", "cwd": CWD}),
                    hooks.handle("prompt", {"session_id": "s1", "cwd": CWD, "prompt": "how do I run the test suite?"})):
        header, *notes = [line for line in context.splitlines() if line != hooks.HOW_TO]
        assert f"today is {today}" in header and "the day it was written" in header
        assert notes and all(note.split("] ")[0].endswith(" 2026-11-02") for note in notes)


def test_the_headers_count_against_the_budget(store, monkeypatch):
    memory = Memory(db_path())
    for index in range(40):
        memory.write(f"Note {index}: the test suite of service {index} runs with make test-{index} from its own folder", scope=project_scope(CWD), kind="semantic")
    memory.close()
    monkeypatch.setattr(hooks, "PROMPT_BUDGET", 120)
    context = hooks.handle("prompt", {"session_id": "s1", "cwd": CWD, "prompt": "how do I run the test suite of a service?"})
    memory = Memory(db_path())
    spent = memory.count_tokens(context.splitlines()[0]) + sum(
        memory.count_tokens(line.split("] ", 1)[1]) + memory.config.item_overhead for line in context.splitlines()[1:])
    memory.close()
    assert 0 < spent <= 120


def test_a_search_and_a_whole_note_say_when_each_text_was_written(store):
    server = Server(Memory(db_path()), scope=project_scope(CWD))

    def call(name, **args):
        reply = server.handle({"id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
        return json.loads(reply["result"]["content"][0]["text"])

    assert call("memory_search", query="run the test suite")["memories"][0]["written"] == "2026-11-02"
    call("memory_edit", id=1, text="Run the suite with make check from the repo root")
    now, before = call("memory_expand", id=1)
    assert (now["written"], before["written"], before["text"]) == ("2026-11-02", "2026-11-02", "Run the suite with make test-all from the repo root")
    server.mem.close()
