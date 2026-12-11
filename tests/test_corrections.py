"""What happens when a note turns out wrong: the agent is asked to fix it while it knows what is true."""

import json

import pytest

from kanerva import hooks
from kanerva.mcp_server import MISLED_HINT, Server
from kanerva.memory import Memory
from kanerva.paths import db_path, project_scope

CWD = "/tmp/project-x"
QUESTION = "which release date did we set for the parser?"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "kanerva"))
    memory = Memory(db_path())
    memory.write("The release date of the parser is 2026-10-01", scope=project_scope(CWD), kind="semantic")
    memory.close()
    return tmp_path


def event(name, session="s1", **extra):
    return hooks.handle(name, {"session_id": session, "cwd": CWD} | extra)


def call(server, name, **args):
    reply = server.handle({"id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
    return json.loads(reply["result"]["content"][0]["text"])


def test_a_correction_asks_for_the_note_to_be_fixed(store):
    assert "2026-10-01" in event("prompt", prompt=QUESTION)
    assert event("prompt", prompt="No, that's wrong: we moved it.") == hooks.CORRECTION_HINT
    assert event("prompt", prompt="that is out of date, it changed long ago") == hooks.CORRECTION_HINT


def test_a_correction_comes_after_the_notes_its_prompt_brings(store):
    context = event("prompt", prompt="No, that's wrong: the release date of the parser was moved.")
    assert "2026-10-01" in context and context.endswith(hooks.CORRECTION_HINT)


def test_a_correction_in_a_project_without_notes_asks_for_nothing(store):
    assert hooks.handle("prompt", {"session_id": "s1", "cwd": "/tmp/project-y", "prompt": "No, that's wrong: use tabs here."}) == ""


def test_a_prompt_that_corrects_nothing_gets_no_hint(store):
    event("prompt", prompt=QUESTION)
    assert "fix that note" not in event("prompt", prompt="thanks, now add a test for the parser")


def test_a_paused_session_gets_no_hint(store):
    event("prompt", prompt=QUESTION)
    event("prompt", prompt="kanerva off")
    assert event("prompt", prompt="No, that's wrong.") == ""


def test_a_misled_verdict_comes_back_with_the_notes_to_fix(store):
    server = Server(Memory(db_path()), scope=project_scope(CWD))
    other = server.mem.write("A note of another project", scope="project:other", kind="semantic")
    gone = server.mem.write("A note that was retired", scope=project_scope(CWD), kind="semantic")
    server.mem.archive([gone])
    reply = call(server, "memory_feedback", helped=[], misled=[1, other, gone, 1])
    assert reply["misled"] == [{"id": 1, "text": "The release date of the parser is 2026-10-01"}]
    assert reply["hint"] == MISLED_HINT
    assert "hint" not in call(server, "memory_feedback", helped=[1], misled=[])
    server.mem.close()
