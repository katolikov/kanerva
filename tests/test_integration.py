"""Simulated host payloads for the Claude Code hooks and the MCP server."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kanerva import hooks
from kanerva.mcp_server import Server, serve
from kanerva.memory import Memory

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "kanerva"))
    return tmp_path


def payload(event, **extra):
    return {"session_id": "s1", "cwd": "/tmp/project-x", "hook_event_name": event} | extra


def seed(store, text, **kwargs):
    from kanerva.paths import db_path, project_scope

    mem = Memory(db_path())
    item = mem.write(text, scope=project_scope("/tmp/project-x"), kind="semantic", **kwargs)
    mem.close()
    return item


def test_prompt_hook_injects_relevant_memory(store):
    seed(store, "Run the suite with make test-all from the repo root")
    context = hooks.handle("prompt", payload("UserPromptSubmit", prompt="how do I run the test suite?"))
    assert "make test-all" in context


def test_short_or_slash_prompts_are_ignored(store):
    seed(store, "Anything at all")
    assert hooks.handle("prompt", payload("UserPromptSubmit", prompt="ok")) == ""
    assert hooks.handle("prompt", payload("UserPromptSubmit", prompt="/compact everything now")) == ""


def test_injected_context_fits_the_host_limit(store):
    for i in range(300):
        seed(store, f"Note {i} about the payment service retry logic and its idempotency keys " * 8)
    context = hooks.handle("prompt", payload("UserPromptSubmit", prompt="payment service retry logic"))
    assert len(context) <= hooks.MAX_CONTEXT_CHARS


def test_session_start_uses_project_memory(store):
    seed(store, "Project convention: all architecture decisions live in docs/adr")
    assert "docs/adr" in hooks.handle("session_start", payload("SessionStart", source="startup"))


def test_tool_hook_records_edits_and_test_commands(store):
    hooks.handle("tool", payload("PostToolUse", tool_name="Edit", tool_input={"file_path": "/tmp/project-x/src/app.py"}, tool_response={}))
    hooks.handle("tool", payload("PostToolUse", tool_name="Bash", tool_input={"command": "pytest -x tests"}, tool_response={"stdout": "ok", "stderr": ""}))
    from kanerva.paths import db_path

    mem = Memory(db_path())
    texts = [r["text"] for r in mem.db.execute("SELECT text FROM items")]
    mem.close()
    assert "Edited src/app.py" in texts
    assert "Test command: pytest -x tests" in texts


def verdict(helped=(), misled=(), scope="/tmp/project-x"):
    from kanerva.paths import db_path, project_scope

    mem = Memory(db_path())
    mem.verdict(helped, misled, project_scope(scope))
    mem.close()


def record(item):
    from kanerva.paths import db_path

    mem = Memory(db_path())
    row = mem.db.execute("SELECT hits, chances, found FROM items WHERE id=?", (item,)).fetchone()
    mem.close()
    return row


def test_a_verdict_becomes_a_record_at_the_stop(store):
    good = seed(store, "The retry helper lives in src/billing/retry_policy.py")
    bad = seed(store, "The billing retry helper waits nine seconds")
    idle = seed(store, "The billing retry helper is covered by tests")
    hooks.handle("prompt", payload("UserPromptSubmit", prompt="fix the billing retry helper"))
    hooks.handle("stop", payload("Stop", last_assistant_message="Done."))
    assert record(good)["hits"] == 0.0  # not judged yet
    verdict([good], [bad])
    hooks.handle("stop", payload("Stop", last_assistant_message="", stop_hook_active=True))
    assert record(good)["hits"] == 1.0 and record(bad)["hits"] == 0.0 and record(idle)["hits"] == 0.0
    assert record(bad)["chances"] >= record(idle)["chances"] + 1.0


def test_an_unjudged_session_teaches_nothing(store):
    item = seed(store, "The retry helper lives in src/billing/retry_policy.py")
    hooks.handle("prompt", payload("UserPromptSubmit", prompt="fix the billing retry helper"))
    hooks.handle("tool", payload("PostToolUse", tool_name="Edit", tool_input={"file_path": "src/billing/retry_policy.py"}, tool_response={}))
    hooks.handle("stop", payload("Stop", last_assistant_message="Done."))
    assert tuple(record(item)) == (0.0, 0.0, 0.0)


def test_an_empty_verdict_counts_as_judged(store):
    item = seed(store, "The retry helper lives in src/billing/retry_policy.py")
    hooks.handle("prompt", payload("UserPromptSubmit", prompt="fix the billing retry helper"))
    verdict()
    hooks.handle("stop", payload("Stop", last_assistant_message="Done."))
    assert record(item)["hits"] == 0.0 and record(item)["chances"] > 0.0


def test_a_verdict_in_another_project_does_not_judge_this_session(store):
    item = seed(store, "The retry helper lives in src/billing/retry_policy.py")
    hooks.handle("prompt", payload("UserPromptSubmit", prompt="fix the billing retry helper"))
    verdict(scope="/tmp/project-y")
    hooks.handle("stop", payload("Stop", last_assistant_message="Done."))
    assert tuple(record(item)) == (0.0, 0.0, 0.0)


def test_a_verdict_that_names_what_another_session_saw_waits_for_it(store):
    item = seed(store, "The retry helper lives in src/billing/retry_policy.py")
    other = seed(store, "Deploys run from the staging branch")
    hooks.handle("prompt", payload("UserPromptSubmit", prompt="fix the billing retry helper"))
    hooks.handle("prompt", payload("UserPromptSubmit", prompt="how do deploys run from the staging branch", session_id="other"))
    verdict([other])
    hooks.handle("stop", payload("Stop", last_assistant_message="Done."))
    assert tuple(record(item)) == (0.0, 0.0, 0.0)
    hooks.handle("stop", payload("Stop", last_assistant_message="Done.", session_id="other"))
    assert record(other)["hits"] == 1.0


def test_a_note_found_by_hand_counts_once_for_a_session(store):
    from kanerva.paths import db_path

    seed(store, "The retry helper lives in src/billing/retry_policy.py")
    mem = Memory(db_path())
    found = mem.write("Deploys run from the staging branch", scope="elsewhere", kind="semantic")
    mem.close()
    hooks.handle("prompt", payload("UserPromptSubmit", prompt="fix the billing retry helper"))
    for _ in range(2):
        verdict([found])
        hooks.handle("stop", payload("Stop", last_assistant_message=""))
    assert record(found)["found"] == 1.0


def test_null_lists_in_a_verdict_are_read_as_empty(tmp_path):
    server = Server(Memory(tmp_path / "m.sqlite"), scope="project:x")
    reply = server.handle({"id": 1, "method": "tools/call", "params": {"name": "memory_feedback", "arguments": {"helped": None, "misled": None}}})
    assert "recorded" in reply["result"]["content"][0]["text"]


def test_compaction_hooks(store):
    assert hooks.handle("compact", payload("PreCompact", trigger="auto")) == ""
    hooks.handle("compact_summary", payload("PostCompact", compact_summary="We migrated auth to OAuth2."))
    assert "OAuth2" in hooks.handle("prompt", payload("UserPromptSubmit", prompt="what did we do about auth and OAuth2?"))


def run_hook(store, body):
    env = {"KANERVA_HOME": str(store / "kanerva"), "PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", "KANERVA_EMBEDDER": "off"}
    return subprocess.run([sys.executable, "-m", "kanerva", "hook"], input=body, capture_output=True, text=True, env=env, cwd=store)


def test_hook_process_contract(store):
    seed(store, "Run the suite with make test-all from the repo root")
    out = run_hook(store, json.dumps(payload("UserPromptSubmit", prompt="how do I run the test suite?")))
    assert out.returncode == 0
    parsed = json.loads(out.stdout)
    assert parsed["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "make test-all" in parsed["hookSpecificOutput"]["additionalContext"]


def test_hook_process_survives_bad_input(store):
    out = run_hook(store, "not json")
    assert out.returncode == 0 and out.stdout == ""


def test_mcp_round_trip(tmp_path):
    server = Server(Memory(tmp_path / "m.sqlite"), scope="project:x")
    assert server.handle({"id": 1, "method": "initialize", "params": {}})["result"]["serverInfo"]["name"] == "kanerva"
    tools = server.handle({"id": 2, "method": "tools/list"})["result"]["tools"]
    assert {"memory_search", "memory_remember", "memory_forget", "memory_expand"} <= {t["name"] for t in tools}

    def call(name, **args):
        reply = server.handle({"id": 3, "method": "tools/call", "params": {"name": name, "arguments": args}})
        return json.loads(reply["result"]["content"][0]["text"])

    item = call("memory_remember", text="Deploys go through the staging branch", key="process:deploy")["id"]
    found = call("memory_search", query="how do deploys work")
    assert found["memories"][0]["id"] == item
    assert call("memory_feedback", helped=[item], misled=[])["recorded"] == 1
    assert call("memory_edit", id=item, text="Deploys go through the release branch")["edited"]
    assert call("memory_expand", id=item)[0]["text"].endswith("release branch")
    assert call("memory_stats")["active"] == 1
    assert call("memory_forget", id=item)["removed"] == 1
    assert call("memory_stats")["active"] == 0


def test_mcp_error_is_reported_not_raised(tmp_path):
    server = Server(Memory(tmp_path / "m.sqlite"), scope="project:x")
    reply = server.handle({"id": 1, "method": "tools/call", "params": {"name": "nope", "arguments": {}}})
    assert reply["result"]["isError"] is True
    assert server.handle({"id": 2, "method": "bogus"})["error"]["code"] == -32601


def test_mcp_stdio_loop(store):
    lines = []
    reader = io.StringIO(json.dumps({"id": 1, "method": "ping"}) + "\nnot-json\n" + json.dumps({"method": "notifications/initialized"}) + "\n")
    serve(reader, lines.append)
    assert json.loads(lines[0])["result"] == {}
    assert json.loads(lines[1])["error"]["code"] == -32700
    assert len(lines) == 2


def test_plugin_manifests_are_valid_json_and_reference_real_files():
    plugin = ROOT / "plugins" / "claude-code"
    manifest = json.loads((plugin / ".claude-plugin" / "plugin.json").read_text())
    assert manifest["name"] == "kanerva"
    hook_config = json.loads((plugin / "hooks" / "hooks.json").read_text())
    assert set(hook_config["hooks"]) == {"SessionStart", "UserPromptSubmit", "PostToolUse", "Stop", "PreCompact", "PostCompact"}
    assert (plugin / "scripts" / "run.sh").stat().st_mode & 0o111
    assert "mcpServers" in json.loads((plugin / ".mcp.json").read_text())
    for skill in ("memory", "remember", "forget"):
        assert (plugin / "skills" / skill / "SKILL.md").read_text().startswith("---\n")


def test_a_session_start_of_only_edit_trails_logs_nothing(store):
    from kanerva.paths import db_path, project_scope

    mem = Memory(db_path())
    mem.write("Edited src/app.py", scope=project_scope("/tmp/project-x"), kind="episodic")
    mem.close()
    assert hooks.handle("session_start", payload("SessionStart", source="startup")) == hooks.HOW_TO  # how to use memory, and no note
    mem = Memory(db_path())
    assert mem.db.execute("SELECT count(*) AS n FROM retrievals").fetchone()["n"] == 0
    mem.close()
    hooks.handle("stop", payload("Stop", last_assistant_message="Done."))


def test_mcp_answers_in_the_version_the_client_asked_for(tmp_path):
    server = Server(Memory(tmp_path / "m.sqlite"), scope="project:x")

    def version(asked):
        params = {} if asked is None else {"protocolVersion": asked}
        return server.handle({"id": 1, "method": "initialize", "params": params})["result"]["protocolVersion"]

    assert version("2024-11-05") == "2024-11-05" and version("2025-03-26") == "2025-03-26"
    assert version("1999-01-01") == version(None) == "2025-06-18"
    assert server.handle({"id": 2, "method": "initialize", "params": None})["result"]["serverInfo"]["name"] == "kanerva"


def test_mcp_survives_lines_that_are_no_request(store):
    lines = []
    ping = {"jsonrpc": "2.0", "id": 7, "method": "ping"}
    reader = io.StringIO("\n".join(['"text"', "42", "[]", json.dumps([ping, {"method": "notifications/initialized"}, 3]), json.dumps(ping)]) + "\n")
    serve(reader, lines.append)
    replies = [json.loads(line) for line in lines]
    assert [reply["error"]["code"] for reply in replies[:2]] == [-32600, -32600]
    assert [part.get("id") for part in replies[2]] == [7, None] and replies[2][1]["error"]["code"] == -32600
    assert replies[3] == {"jsonrpc": "2.0", "id": 7, "result": {}}
    assert len(replies) == 4


def test_mcp_leaves_the_notes_of_another_project_alone(tmp_path):
    server = Server(Memory(tmp_path / "m.sqlite"), scope="project:x")
    theirs = server.mem.write("The API timeout is 30 seconds", scope="project:y", kind="semantic")
    shared = server.mem.write("Prefer small commits", scope="global", kind="semantic")

    def call(name, **args):
        return server.handle({"id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})["result"]

    for name, args in (("memory_forget", {"id": theirs}), ("memory_forget", {"id": theirs, "hard": True}),
                       ("memory_edit", {"id": theirs, "text": "changed"}), ("memory_expand", {"id": theirs})):
        reply = call(name, **args)
        assert reply["isError"] is True and "another project" in reply["content"][0]["text"]
    assert server.mem.get(theirs).text == "The API timeout is 30 seconds"
    assert server.mem.db.execute("SELECT tier FROM items WHERE id=?", (theirs,)).fetchone()["tier"] == "active"
    assert json.loads(call("memory_forget", id=shared)["content"][0]["text"]) == {"removed": 1}
    assert json.loads(call("memory_forget", id=9999)["content"][0]["text"]) == {"removed": 0}


def test_a_setting_that_is_no_number_does_not_cost_the_session_its_memory(store):
    seed(store, "Run the suite with make test-all from the repo root")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "KANERVA_PROMPT_BUDGET": "lots", "KANERVA_MIN_WEIGHT": "", "KANERVA_FILE_BUDGET": "1e3"}
    event = payload("UserPromptSubmit", prompt="how do I run the test suite?")
    done = subprocess.run([sys.executable, "-m", "kanerva", "hook"], input=json.dumps(event), capture_output=True, text=True, env=env)
    assert done.returncode == 0
    assert "make test-all" in json.loads(done.stdout)["hookSpecificOutput"]["additionalContext"]


def test_a_server_takes_up_the_model_once_it_arrives(store, monkeypatch):
    from kanerva import mcp_server
    from kanerva.embed import HashingEmbedder

    arrived = []
    monkeypatch.setattr(mcp_server, "_user_embedder", lambda: HashingEmbedder() if arrived else None)
    server = Server()
    waiting = server.call("memory_remember", {"text": "The staging port is 8443"})["id"]
    arrived.append(True)
    server.call("memory_stats", {})
    assert server.mem.embedder is None  # it does not look on every call
    server._next_model_check = 0.0
    later = server.call("memory_remember", {"text": "Deploys go out on Fridays"})["id"]
    assert isinstance(server.mem.embedder, HashingEmbedder)
    vectors = {r["id"]: r["embedding"] for r in server.mem.db.execute("SELECT id, embedding FROM items")}
    assert vectors[waiting] is not None and vectors[later] is not None
    assert waiting in [found["id"] for found in server.call("memory_search", {"query": "which port does staging use"})["memories"]]
    server.mem.close()


def test_a_store_that_was_handed_in_keeps_its_search(tmp_path, monkeypatch):
    from kanerva import mcp_server
    from kanerva.embed import HashingEmbedder

    monkeypatch.setattr(mcp_server, "_user_embedder", HashingEmbedder)
    server = Server(Memory(tmp_path / "m.sqlite"), scope="project:x")
    server._next_model_check = 0.0
    server.call("memory_stats", {})
    assert server.mem.embedder is None

