"""The commands that show how memory is set up and what a prompt would bring."""

import json

import pytest

from kanerva import cli, hooks
from kanerva.doctor import explain, report
from kanerva.memory import Memory
from kanerva.paths import db_path, project_scope

CWD = "/tmp/project-x"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "kanerva"))
    monkeypatch.setenv("KANERVA_PROJECT_DIR", CWD)
    return tmp_path


def remember(*texts, scope=None, **kwargs):
    with Memory(db_path()) as memory:
        return [memory.write(text, scope=scope or project_scope(CWD), kind="semantic", **kwargs) for text in texts]


def run(capsys, *args):
    assert cli.main(list(args)) == 0
    return capsys.readouterr().out


def test_the_doctor_does_not_create_a_store(store):
    text = report()
    assert "not there yet" in text and "No problems found." in text
    assert not db_path().exists()


def test_the_doctor_counts_what_the_project_has(store):
    remember("Run the suite with make test-all", "Deploys go through the staging branch")
    remember("Prefer small commits", scope="global")
    text = report()
    assert "3 live in 2 scopes" in text
    assert "2 notes of this project" in text and "1 global note" in text
    assert "no prompt has been given notes yet" in text
    hooks.handle("prompt", {"session_id": "s", "cwd": CWD, "prompt": "how do I run the test suite?"})
    assert "a prompt was last given notes just now" in report()


def test_the_doctor_names_settings_it_cannot_read(store, monkeypatch):
    monkeypatch.setenv("KANERVA_PROMPT_BUDGET", "lots")
    monkeypatch.setenv("KANERVA_EMBEDDER", "bert")
    monkeypatch.setenv("KANERVA_LEARN", "yes")
    problems = report().split("Problems:")[1]
    assert "KANERVA_PROMPT_BUDGET=lots" in problems and "KANERVA_EMBEDDER=bert" in problems and "KANERVA_LEARN=yes" in problems


def test_the_doctor_says_when_the_model_is_missing(store, monkeypatch):
    monkeypatch.setenv("KANERVA_EMBEDDER", "minilm")
    assert "words only" in report()


def test_the_doctor_reports_a_store_it_cannot_read(store):
    db_path().parent.mkdir(parents=True)
    db_path().write_text("not a database")
    assert "the store could not be read" in report()


def test_explain_shows_what_a_prompt_brings_and_what_it_leaves(store):
    test, deploy = remember("Run the suite with make test-all from the repo root", "Deploys go through the staging branch and need a green CI run")
    text = explain("how do I run the test suite?")
    assert "Gate     open" in text
    assert f"#{test} shown: Run the suite" in text
    assert f"#{deploy} under the weight floor" in text


def test_explain_records_nothing(store):
    remember("Run the suite with make test-all from the repo root")
    explain("how do I run the test suite?")
    with Memory(db_path()) as memory:
        assert memory.db.execute("SELECT count(*) FROM retrievals").fetchone()[0] == 0
        assert memory.db.execute("SELECT count(*) FROM accesses").fetchone()[0] == 1


def test_explain_says_when_the_gate_holds_notes_back(store):
    remember(*(f"Service {name} listens on port {8000 + index}" for index, name in enumerate(["alpha", "beta", "gamma", "delta"])))
    text = explain("please tidy the listens helper in the port module")
    assert "Gate     closed" in text and "held back by the gate" in text
    assert hooks.handle("prompt", {"session_id": "s", "cwd": CWD, "prompt": "please tidy the listens helper in the port module"}) == ""


def test_explain_agrees_with_the_prompt_hook(store):
    remember("Run the suite with make test-all from the repo root", "Deploys go through the staging branch and need a green CI run")
    prompt = "how do I run the test suite?"
    context = hooks.handle("prompt", {"session_id": "s", "cwd": CWD, "prompt": prompt})
    shown = [line.split()[2] for line in explain(prompt).splitlines() if " shown: " in line]
    assert shown and all(f"[{mark} " in context for mark in shown)


def test_explain_skips_what_the_hook_skips(store):
    assert "gets no notes" in explain("ok") and "gets no notes" in explain("/compact now")
    assert "Nothing in this project" in explain("how do I run the test suite?")


def test_the_commands_are_on_the_command_line(store, capsys):
    remember("Run the suite with make test-all from the repo root")
    assert "No problems found." in run(capsys, "doctor")
    assert "shown: Run the suite" in run(capsys, "explain", "how do I run the test suite?")


def test_an_archived_note_comes_back(store, capsys):
    (item,) = remember("Run the suite with make test-all from the repo root")
    assert run(capsys, "forget", str(item)).strip() == "1"
    assert run(capsys, "list") == ""
    assert run(capsys, "restore", str(item)).strip() == "1"
    assert "make test-all" in run(capsys, "list")


def test_a_backup_keeps_dates_keys_and_scopes(store, tmp_path, capsys, monkeypatch):
    remember("The API timeout is 30 seconds", key="config:timeout", at=1_700_000_000.0)
    remember("The API timeout is 60 seconds", key="config:timeout", at=1_700_086_400.0)
    remember("Prefer small commits", scope="global", at=1_700_000_500.0, pinned=True)
    backup = tmp_path / "backup.json"
    run(capsys, "--all", "export", str(backup), "--json")
    assert [note["superseded"] for note in json.loads(backup.read_text())] == [True, False, False]
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "second"))
    monkeypatch.setenv("KANERVA_PROJECT_DIR", "/tmp/project-y")
    assert json.loads(run(capsys, "import", str(backup))) == {"imported": 2, "already_there": 0}
    assert json.loads(run(capsys, "import", str(backup))) == {"imported": 0, "already_there": 2}
    with Memory(db_path()) as memory:
        rows = [tuple(r) for r in memory.db.execute("SELECT text, scope, key, created_at, pinned FROM items ORDER BY id")]
    assert rows == [
        ("Prefer small commits", "global", None, 1_700_000_500.0, 1),
        ("The API timeout is 60 seconds", project_scope("/tmp/project-y"), "config:timeout", 1_700_086_400.0, 0),
    ]


def test_a_markdown_list_becomes_notes(store, tmp_path, capsys):
    notes = tmp_path / "notes.md"
    notes.write_text("# Conventions\n\n- Tests run with pytest -q\n- The API timeout is 30 seconds,\n  and retries back off twice\n\nProse stays out.\n* Never push to main\n")
    assert json.loads(run(capsys, "import", str(notes))) == {"imported": 3, "already_there": 0}
    with Memory(db_path()) as memory:
        assert [item.text for item in memory.list_items(project_scope(CWD))][::-1] == [
            "Tests run with pytest -q", "The API timeout is 30 seconds, and retries back off twice", "Never push to main",
        ]


def test_a_markdown_export_reads_back_in_the_same_order(store, tmp_path, capsys, monkeypatch):
    remember("The API timeout is 30 seconds", key="config:timeout")
    remember("The API timeout is 60 seconds", key="config:timeout")
    remember("Deploys go through the staging branch")
    exported = run(capsys, "export")
    (tmp_path / "memory.md").write_text(exported)
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "second"))
    assert json.loads(run(capsys, "import", str(tmp_path / "memory.md"))) == {"imported": 2, "already_there": 0}
    again = run(capsys, "export")
    assert [line.split("] ", 1)[1] for line in again.splitlines() if line.startswith("- ")] == [
        "Deploys go through the staging branch", "The API timeout is 60 seconds",
    ]
    assert "key=config:timeout" in again
