"""The notes of a session's start, on hosts that keep what a hook gave them: they come with the first prompt."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kanerva import hooks, hosts
from kanerva.memory import Memory
from kanerva.paths import db_path, project_scope

ROOT = Path(__file__).resolve().parent.parent
CWD = "/tmp/project-x"
CONVENTION = "Project convention: all architecture decisions live in docs/adr"
SUITE = "Run the suite with make test-all from the repo root"
QUESTION = "how do I run the test suite?"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "kanerva"))
    memory = Memory(db_path())
    for text in (CONVENTION, SUITE):
        memory.write(text, scope=project_scope(CWD), kind="semantic")
    memory.close()
    return tmp_path


def event(name, session="s1", **extra):
    return hooks.handle(name, {"session_id": session, "cwd": CWD, "start_with_prompt": True} | extra)


def test_the_opening_notes_come_with_the_first_prompt_and_only_with_it(store):
    assert event("session_start", source="startup") == ""
    first = event("prompt", prompt=QUESTION)
    assert first.startswith(hooks.HOW_TO + "\n" + hooks.START_HEADER + " (startup)") and CONVENTION in first and SUITE in first
    second = event("prompt", prompt=QUESTION)
    assert second.startswith(hooks.PROMPT_HEADER) and CONVENTION not in second and SUITE in second


def test_the_opening_notes_begin_with_a_few_lines_on_how_to_use_memory(store):
    event("session_start")
    first = event("prompt", prompt=QUESTION)
    assert first.startswith(hooks.HOW_TO + "\n") and first.count(hooks.HOW_TO) == 1
    assert hooks.HOW_TO not in event("prompt", prompt=QUESTION)
    assert hooks.handle("session_start", {"session_id": "s2", "cwd": CWD}).startswith(hooks.HOW_TO + "\n")


def test_a_project_with_no_notes_is_told_nothing(store):
    elsewhere = {"session_id": "s1", "cwd": "/tmp/project-y"}
    assert hooks.handle("session_start", elsewhere) == ""
    assert hooks.handle("prompt", elsewhere | {"start_with_prompt": True, "prompt": QUESTION}) == ""


def test_the_lines_can_be_left_out(store, monkeypatch):
    monkeypatch.setattr(hooks, "GUIDE", False)
    event("session_start")
    first = event("prompt", prompt=QUESTION)
    assert hooks.HOW_TO not in first and CONVENTION in first


def test_the_lines_come_out_of_the_budget_of_the_opening_notes(store):
    memory = Memory(db_path())
    for index in range(40):
        memory.write(f"Project convention {index}: the architecture decisions of module {index} live in docs/adr/{index}.md", scope=project_scope(CWD), kind="semantic")
    memory.commit()
    how, header, *notes = hooks.handle("session_start", {"session_id": "s2", "cwd": CWD}).splitlines()
    spent = memory.count_tokens(how) + memory.count_tokens(header) + sum(memory.count_tokens(note.split("] ", 1)[1]) + memory.config.item_overhead for note in notes)
    memory.close()
    assert how == hooks.HOW_TO and notes and spent <= hooks.SESSION_BUDGET


def test_a_budget_too_small_for_the_lines_gets_none(store, monkeypatch):
    monkeypatch.setattr(hooks, "SESSION_BUDGET", 40)
    assert hooks.HOW_TO not in hooks.handle("session_start", {"session_id": "s2", "cwd": CWD})


def test_a_note_the_prompt_brings_is_not_given_twice(store):
    memory = Memory(db_path())
    memory.write("Project conventions and decisions: run the test suite before every commit", scope=project_scope(CWD), kind="semantic")
    memory.close()
    event("session_start")
    first = event("prompt", prompt="which project conventions and decisions cover the test suite?")
    assert first.count("run the test suite before every commit") == 1


def test_a_first_prompt_that_asks_for_no_memory_gets_none(store):
    event("session_start")
    assert event("prompt", prompt="Research this again. Use everything clean.") == hooks.PAUSE_NOTICE
    assert event("prompt", prompt=QUESTION) == ""
    assert CONVENTION in event("prompt", prompt="kanerva on")  # the prompt that brings memory back is the first one memory sees
    assert SUITE in event("prompt", prompt=QUESTION)


def test_a_request_for_a_fresh_start_leaves_the_opening_notes_for_later(store):
    event("session_start")
    assert event("prompt", prompt="Let's start from scratch on the report.") == hooks.FRESH_NOTICE
    assert CONVENTION in event("prompt", prompt=QUESTION)


def test_a_short_first_prompt_still_gets_the_opening_notes(store):
    event("session_start")
    assert CONVENTION in event("prompt", prompt="go on")
    assert event("prompt", prompt="go on") == ""


def test_a_session_that_opens_with_a_slash_command_gets_the_opening_notes_and_no_more(store):
    event("session_start")
    first = event("prompt", prompt="/review how do I run the test suite?")
    assert CONVENTION in first and hooks.PROMPT_HEADER not in first
    assert CONVENTION not in event("prompt", prompt=QUESTION)


def test_a_slash_command_can_ask_for_no_memory(store):
    event("session_start")
    assert event("prompt", prompt="/research vector databases, use everything clean") == hooks.PAUSE_NOTICE
    assert event("prompt", prompt=QUESTION) == ""


def test_a_cleared_session_gets_the_opening_notes_again_at_once(store):
    event("session_start")
    event("prompt", prompt=QUESTION)
    assert event("session_start", source="clear") == ""
    assert CONVENTION in event("prompt", prompt=QUESTION)


def test_a_start_after_a_compaction_gets_its_notes_at_once(store):
    event("session_start")
    event("prompt", prompt=QUESTION)
    assert CONVENTION in event("session_start", source="compact")
    assert CONVENTION not in event("prompt", prompt=QUESTION)


def test_a_first_prompt_whose_hook_runs_before_the_hook_of_the_start_gets_them_once(store):
    assert CONVENTION in event("prompt", prompt=QUESTION)
    assert event("session_start") == ""
    assert CONVENTION not in event("prompt", prompt=QUESTION)


def test_a_session_that_starts_again_gets_them_again(store):
    event("session_start")
    event("prompt", prompt=QUESTION)
    memory = Memory(db_path())
    memory.db.execute("UPDATE session_starts SET opened = ?", (time.time() - 3600,))
    memory.close()
    assert event("session_start", source="resume") == ""
    assert event("prompt", prompt=QUESTION).startswith(hooks.HOW_TO + "\n" + hooks.START_HEADER + " (resume)")


def test_a_host_that_gives_notes_at_the_start_is_left_as_it_was(store):
    assert CONVENTION in hooks.handle("session_start", {"session_id": "s1", "cwd": CWD})
    assert CONVENTION not in hooks.handle("prompt", {"session_id": "s1", "cwd": CWD, "prompt": QUESTION})


def hook(name, **extra):
    payload = json.dumps({"session_id": "s1", "cwd": CWD, "hook_event_name": name} | extra)
    done = subprocess.run([sys.executable, "-m", "kanerva", "hook"], input=payload, capture_output=True, text=True, cwd=ROOT / "src")
    return json.loads(done.stdout)["hookSpecificOutput"]["additionalContext"] if done.stdout else ""


def test_the_claude_code_hooks_hold_the_opening_notes_for_the_prompt(store):
    assert hook("SessionStart", source="startup") == ""
    assert CONVENTION in hook("UserPromptSubmit", prompt=QUESTION)


@pytest.mark.parametrize(("host", "start", "prompt", "raw"), [
    ("copilot", "sessionStart", "userPromptTransformed", {"sessionId": "s", "cwd": CWD, "prompt": QUESTION, "transformedPrompt": QUESTION}),
    ("gemini", "SessionStart", "BeforeAgent", {"session_id": "s", "cwd": CWD, "prompt": QUESTION}),
    ("kiro", "SessionStart", "UserPromptSubmit", {"session_id": "s", "cwd": CWD, "prompt": QUESTION}),
])
def test_other_hosts_that_keep_their_notes_hold_them_too(store, host, start, prompt, raw):
    assert CONVENTION not in hosts.run(host, start, {key: value for key, value in raw.items() if "rompt" not in key})
    assert CONVENTION in hosts.run(host, prompt, raw)


def test_cursor_and_antigravity_give_them_at_the_start(store):
    assert CONVENTION in hosts.run("cursor", "sessionStart", {"conversation_id": "c", "workspace_roots": [CWD]})
    assert CONVENTION in hosts.run("antigravity", "SessionStart", {"conversationId": "c", "workspacePaths": [CWD]})
