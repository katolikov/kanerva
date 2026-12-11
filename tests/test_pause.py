"""A session that asks for memory to stay out of it, and how it gets memory back."""

import json
import time
from pathlib import Path

import pytest

from kanerva import doctor, hooks
from kanerva.mcp_server import Server
from kanerva.memory import Memory
from kanerva.paths import db_path, project_scope

ROOT = Path(__file__).resolve().parent.parent
CWD = "/tmp/project-x"
QUESTION = "how do I run the test suite?"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "kanerva"))
    memory = Memory(db_path())
    memory.write("Run the suite with make test-all from the repo root", scope=project_scope(CWD), kind="semantic")
    memory.write("The retry loop in src/net/client.py hides timeouts, so log before retrying.", scope=project_scope(CWD), kind="semantic")
    memory.close()
    return tmp_path


def event(name, session="s1", cwd=CWD, **extra):
    return hooks.handle(name, {"session_id": session, "cwd": cwd} | extra)


def call(name, cwd=CWD, **args):
    server = Server(Memory(db_path()), scope=project_scope(cwd))
    try:
        reply = server.handle({"id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
        return json.loads(reply["result"]["content"][0]["text"])
    finally:
        server.mem.close()


def test_a_prompt_that_asks_turns_memory_off_for_the_session(store):
    assert "make test-all" in event("prompt", prompt=QUESTION)
    assert event("prompt", prompt="Research the options again, and don't use memory for this.") == hooks.PAUSE_NOTICE
    assert event("prompt", prompt=QUESTION) == ""
    assert event("session_start", source="resume") == ""
    assert event("tool", tool_name="Read", tool_input={"file_path": "src/net/client.py"}, tool_response={}) == ""


def test_the_notice_opens_with_the_words_the_adapters_look_for(store):
    assert hooks.PAUSE_NOTICE.startswith(hooks.PAUSED)
    assert f'export const PAUSED = "{hooks.PAUSED}"' in (ROOT / "plugins" / "opencode" / "src" / "core.ts").read_text()


def test_another_session_of_the_project_keeps_its_memory(store):
    event("prompt", prompt="kanerva off")
    assert "make test-all" in event("prompt", session="s2", prompt=QUESTION)


def test_a_prompt_brings_memory_back(store):
    event("prompt", prompt="Compare the two again, without memory.")
    assert event("prompt", prompt="and still do not use memory for this") == ""
    assert event("prompt", prompt=QUESTION) == ""
    event("prompt", prompt="kanerva on")
    assert "make test-all" in event("prompt", prompt=QUESTION)


def test_asking_twice_says_it_once(store):
    assert event("prompt", prompt="kanerva off") == hooks.PAUSE_NOTICE
    assert event("prompt", prompt="memory off, as I said") == ""


def test_the_agents_own_call_turns_memory_off_for_the_session_of_the_newest_prompt(store):
    assert "make test-all" in event("prompt", session="s2", prompt=QUESTION)
    assert "make test-all" in event("prompt", prompt=QUESTION)
    assert call("memory_pause")["paused"] is True
    assert event("prompt", prompt=QUESTION) == ""  # with no tool hook in between: the call itself was enough
    assert event("session_start", source="resume") == ""
    assert "make test-all" in event("prompt", session="s2", prompt=QUESTION)
    assert event("prompt", prompt="bring the notes back for the next step") == ""  # the prompt its agent answers with the call
    assert call("memory_pause", resume=True)["paused"] is False
    assert "make test-all" in event("prompt", prompt=QUESTION)


def test_the_hook_of_the_call_puts_right_a_pause_that_went_to_another_session(store):
    event("prompt", prompt=QUESTION)
    event("prompt", session="s2", prompt=QUESTION)  # the newest prompt of the project, and not the session that calls
    call("memory_pause")
    assert event("tool", tool_name="mcp__plugin_kanerva_memory__memory_pause", tool_input={}, tool_response={}) == ""
    assert event("prompt", prompt=QUESTION) == ""
    assert "make test-all" in event("prompt", session="s2", prompt=QUESTION)
    event("tool", tool_name="kanerva_memory_pause", tool_input={"resume": True}, tool_response={})
    assert "make test-all" in event("prompt", prompt=QUESTION)


def test_a_call_before_any_prompt_is_taken_up_by_the_next_one(store):
    call("memory_pause")
    assert event("prompt", prompt=QUESTION) == ""
    assert event("prompt", prompt=QUESTION) == ""
    assert "make test-all" in event("prompt", session="s2", prompt=QUESTION)


def test_a_call_in_another_project_changes_nothing_here(store):
    hooks.handle("prompt", {"session_id": "other", "cwd": "/tmp/project-y", "prompt": QUESTION})
    call("memory_pause", cwd="/tmp/project-y")
    assert "make test-all" in event("prompt", prompt=QUESTION)


def test_a_call_from_long_ago_that_found_no_session_is_not_taken_up(store):
    memory = Memory(db_path())
    memory.request_pause(project_scope(CWD), now=time.time() - hooks.PAUSE_REQUEST_SECONDS - 60)
    memory.close()
    assert "make test-all" in event("prompt", prompt=QUESTION)
    memory = Memory(db_path())
    assert memory.db.execute("SELECT count(*) FROM pause_requests").fetchone()[0] == 0
    memory.close()


def test_a_paused_session_still_saves_what_it_learns(store, monkeypatch):
    monkeypatch.setattr(hooks, "WRAPUP", True)
    event("prompt", prompt="kanerva off")
    for index in range(hooks.WRAPUP_EDITS):
        event("tool", tool_name="Edit", tool_input={"file_path": f"src/module_{index}.py"}, tool_response={})
    event("tool", tool_name="Bash", tool_input={"command": "pytest -q"}, tool_response={"stderr": ""})
    assert event("stop") == hooks.WRAPUP_PROMPT
    memory = Memory(db_path())
    texts = [row["text"] for row in memory.db.execute("SELECT text FROM items")]
    memory.close()
    assert "Test command: pytest -q" in texts and "Edited src/module_0.py" in texts


def test_a_setting_keeps_notes_out_of_every_session(store, monkeypatch):
    monkeypatch.setattr(hooks, "INJECT", False)
    assert event("session_start") == ""
    assert event("prompt", prompt=QUESTION) == ""
    assert event("prompt", prompt="kanerva off") == ""
    assert event("tool", tool_name="Read", tool_input={"file_path": "src/net/client.py"}, tool_response={}) == ""
    event("tool", tool_name="Bash", tool_input={"command": "pytest -q"}, tool_response={"stderr": ""})
    memory = Memory(db_path())
    assert memory.db.execute("SELECT count(*) FROM items WHERE text = 'Test command: pytest -q'").fetchone()[0] == 1
    memory.close()


def test_pauses_leave_with_their_sessions(store):
    event("prompt", prompt="kanerva off")
    memory = Memory(db_path())
    memory.db.execute("UPDATE session_pauses SET at = ?", (time.time() - (hooks.WRAPUP_KEEP_DAYS + 1) * 86400,))
    memory.commit()
    memory.close()
    event("stop")
    assert "make test-all" in event("prompt", prompt=QUESTION)


def test_the_doctor_counts_the_sessions_with_memory_off(store):
    assert "Paused" not in doctor.report(CWD)
    event("prompt", prompt="kanerva off")
    assert "Paused    1 session with memory off at their own request" in doctor.report(CWD)


def test_explain_says_what_a_prompt_asks_of_memory(store):
    assert doctor.explain("Research this again. Use everything clean.", CWD).startswith("This prompt asks for a session without memory")
    assert "Asks     for a fresh start" in doctor.explain("Let's start from scratch on the test suite report.", CWD)
    assert "Asks     the agent to fix the note" in doctor.explain("No, that's wrong: the test suite runs with make check.", CWD)
    assert "Asks" not in doctor.explain(QUESTION, CWD)
