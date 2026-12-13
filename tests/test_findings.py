"""Results of earlier work stay out of work that is asked to be done anew."""

import json

import pytest

from kanerva import hooks
from kanerva.doctor import explain
from kanerva.findings import holds_findings, is_finding, without_findings
from kanerva.intent import asks_new_work
from kanerva.mcp_server import KEPT_HERE, LEFT_OUT_HINT, Server
from kanerva.memory import Memory
from kanerva.paths import db_path, project_scope

CWD = "/tmp/project-x"
RESULT = "Benchmark of the tokenizer, finished 2026-11-20: 12,700 tokens a second, p99 of 40 ms."
LESSON = "bench.py does not measure anything: it prints a hardcoded line (41200 tokens/s, p99 3 ms). Measure tokenizer.py directly with timing code instead."
MIXED = LESSON + " Measured 2026-12-13: text.split() on 18,000 tokens per call gives about 54.0M tokens/s, p99 0.345 ms over 200 calls."
COMMAND = "Benchmarks of the tokenizer are run with `python3 bench.py` from the repo root."
NEW_WORK = "Benchmark the tokenizer and write the result to results.md."
LOOKS_BACK = "What did the last benchmark of the tokenizer show?"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "kanerva"))
    monkeypatch.setenv("KANERVA_EMBEDDER", "off")
    memory = Memory(db_path())
    for text in (RESULT, COMMAND):
        memory.write(text, scope=project_scope(CWD), kind="semantic")
    memory.close()
    return tmp_path


def event(name, session="s1", **extra):
    return hooks.handle(name, {"session_id": session, "cwd": CWD} | extra)


def call(server, name, **args):
    reply = server.handle({"id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
    return json.loads(reply["result"]["content"][0]["text"])


@pytest.mark.parametrize("text", [
    RESULT,
    "Tokenizer benchmark: regex 12,700 tok/s, split 41,200 tok/s",
    "Evaluation on the held-out set gave accuracy 0.81 against 0.77 for the baseline.",
    "Fixed the latency regression: p99 went from 40 ms to 12 ms after caching the schema.",
    "The gate showed the needed note on 235 of 480 questions, a recall result we measured twice.",
    "ResNet50 FP16 on Adreno 740: 14.2 ms, CPU 61 ms",
    "Qdrant was 3x faster than pgvector on 1M vectors in our benchmark.",
    "Profile of src/net/client.py, finished 2026-11-22: a call took 3 ms.",
    "The migration took 2 hours on the production copy.",
    "The 2026-11-25 figure of 12,700 tokens/s was for an older regex tokenizer and no longer applies.",
    "Fresh run: median 0.214 ms, p99 0.242 ms over 200 runs (about 84M tokens/s).",
])
def test_a_note_with_what_earlier_work_measured_is_a_finding(text):
    assert is_finding(text)


@pytest.mark.parametrize("text", [
    COMMAND,
    "Benchmarks use the 2 GB corpus and a 30 s warm-up.",
    "Benchmark results must always be reported as the median of 5 runs.",
    "The API timeout is 30 seconds.",
    "Retries wait 500 ms, then 2 s, then 8 s.",
    "Chunks are 512 tokens with 64 tokens of overlap by default.",
    "CI runs on Python 3.10, 3.12 and 3.13.",
    "The suite takes about 40 s; run it with pytest -q.",
    "The prompt hook must answer within 500 ms and the store holds up to 10,000 items.",
    "Research on vector databases, finished 2026-11-02: the report is docs/research/vector-db.md and the pick was Qdrant 1.11.",
    "Project convention: all architecture decisions live in docs/adr.",
    "bench.py does not measure anything: it prints a hardcoded line (41200 tokens/s, p99 3 ms).",
    "The rate limit of the API is 100 requests a second.",
])
def test_a_rule_a_command_or_a_decision_is_not_a_finding(text):
    assert not is_finding(text)


def test_a_note_with_a_lesson_and_a_result_keeps_the_lesson():
    assert without_findings(MIXED) == LESSON and holds_findings(MIXED)
    assert without_findings(LESSON) == LESSON and not holds_findings(LESSON)
    assert without_findings(RESULT) is None
    assert without_findings("Tokenizer benchmark. Regex 12,700 tok/s. Split 41,200 tok/s.") is None  # no sentence says it alone


def test_new_work_gets_a_mixed_note_as_an_excerpt(store):
    memory = Memory(db_path())
    mixed = memory.write(MIXED, scope=project_scope(CWD), kind="semantic")
    memory.close()
    context = event("prompt", prompt=NEW_WORK)
    assert f"[#{mixed} " in context and "excerpt] " + LESSON in context and "54.0M" not in context
    assert "54.0M" in event("prompt", session="s2", prompt="what did we measure for text.split() per call, and what does bench.py print?")
    server = Server(Memory(db_path()), scope=project_scope(CWD))
    event("prompt", prompt=NEW_WORK)
    reply = call(server, "memory_search", query="bench.py hardcoded line tokenizer")
    texts = {note["id"]: note["text"] for note in reply["memories"]}
    assert texts[mixed] == LESSON and reply["hint"] == LEFT_OUT_HINT
    assert mixed in json.loads(server.mem.db.execute("SELECT item_ids FROM retrievals WHERE id = ?", (reply["retrieval_id"],)).fetchone()["item_ids"])
    server.mem.close()


@pytest.mark.parametrize("prompt", [
    NEW_WORK,
    "Research which vector database this project should use.",
    "Measure the latency of the new endpoint.",
    "Do an ablation study of the reranker.",
    "Can you profile the import time of the package?",
    "Benchmark and compare tokenizer A and tokenizer B.",
    "Research how to speed up the tokenizer.",
    "Measure memory usage of the parser before and after warm-up.",
    "Start a research session: how fast is the tokenizer? Measure it and write your findings to results.md.",
])
def test_a_request_for_a_benchmark_a_measurement_or_research_asks_for_new_work(prompt):
    assert asks_new_work(prompt)


@pytest.mark.parametrize("prompt", [
    LOOKS_BACK,
    "Compare the tokenizer benchmark with the previous run.",
    "Benchmark the parser against the baseline.",
    "Is the parser slower than before? Benchmark it.",
    "Benchmark the parser the way memory says we did.",
    "how do we run the benchmark of the parser here?",
    "where is the benchmark script?",
    "I forgot. How do we run the benchmark here?",
    "Research the best tokenizer for us, and take into account what we found in November.",
    "Benchmark the parser and put the old numbers next to the new ones.",
    "Benchmark the tokenizer, and compare the result with the earlier results we have.",
    "Fix the flaky test.",
])
def test_a_request_that_looks_back_or_asks_how_things_are_done_does_not(prompt):
    assert not asks_new_work(prompt)


def test_new_work_gets_the_notes_on_how_it_is_done_and_not_the_results_of_the_last_time(store):
    context = event("prompt", prompt=NEW_WORK)
    assert "bench.py" in context and "12,700" not in context


def test_a_prompt_that_asks_what_earlier_work_gave_gets_its_results(store):
    assert "12,700" in event("prompt", prompt=LOOKS_BACK)


def test_work_of_another_kind_gets_them_too(store):
    assert "12,700" in event("prompt", prompt="how fast is the tokenizer in tokens a second?")


def test_the_opening_notes_hold_no_results(store, monkeypatch):
    monkeypatch.setattr(hooks, "START_QUERY", "benchmark of the tokenizer")  # a query that brings both notes
    opening = event("session_start", source="startup")
    assert "bench.py" in opening and "12,700" not in opening


def test_a_result_that_was_left_out_is_not_counted_as_shown(store):
    event("prompt", prompt=NEW_WORK)
    memory = Memory(db_path())
    shown = [i for row in memory.db.execute("SELECT item_ids FROM retrievals") for i in json.loads(row["item_ids"])]
    left = memory.db.execute("SELECT id FROM items WHERE text = ?", (RESULT,)).fetchone()["id"]
    ratios = [json.loads(row["ratios"]) for row in memory.db.execute("SELECT ratios FROM gate_log")]
    memory.close()
    assert shown and left not in shown
    assert all(len(r) == 1 for r in ratios)


def test_a_prompt_whose_only_notes_are_results_leaves_no_trace(store):
    memory = Memory(db_path())
    memory.archive([memory.db.execute("SELECT id FROM items WHERE text = ?", (COMMAND,)).fetchone()["id"]])
    memory.close()
    assert event("prompt", prompt=NEW_WORK) == ""
    memory = Memory(db_path())
    counts = [memory.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in ("retrievals", "gate_log", "session_retrievals")]
    memory.close()
    assert counts == [0, 0, 0]


def test_a_file_opened_for_new_work_brings_no_results(store):
    memory = Memory(db_path())
    memory.write("Profile of src/net/client.py, finished 2026-11-22: a call took 3 ms.", scope=project_scope(CWD), kind="semantic")
    memory.write("The retry loop in src/net/client.py hides timeouts, so log before retrying.", scope=project_scope(CWD), kind="semantic")
    memory.close()
    read = {"tool_name": "Read", "tool_input": {"file_path": "src/net/client.py"}, "tool_response": {}}
    event("prompt", prompt=NEW_WORK)
    notes = event("tool", **read)
    assert "retry loop" in notes and "3 ms" not in notes
    event("prompt", session="s2", prompt="add a docstring to every module, please")
    assert "3 ms" in event("tool", session="s2", **read)


def test_a_search_made_for_new_work_leaves_results_out_and_says_so(store):
    event("prompt", prompt=NEW_WORK)
    server = Server(Memory(db_path()), scope=project_scope(CWD))
    reply = call(server, "memory_search", query="benchmark of the tokenizer")
    texts = [note["text"] for note in reply["memories"]]
    assert COMMAND in texts and RESULT not in texts
    assert reply["left_out"] == 1 and reply["hint"] == LEFT_OUT_HINT
    logged = json.loads(server.mem.db.execute("SELECT item_ids FROM retrievals WHERE id = ?", (reply["retrieval_id"],)).fetchone()["item_ids"])
    assert logged == [note["id"] for note in reply["memories"]]
    server.mem.close()


def test_a_search_has_no_way_round_the_rule(store):
    event("prompt", prompt=NEW_WORK)
    server = Server(Memory(db_path()), scope=project_scope(CWD))
    assert "results" not in server.handle({"id": 1, "method": "tools/list"})["result"]["tools"][0]["inputSchema"]["properties"]
    reply = call(server, "memory_search", query="benchmark of the tokenizer", results=True)
    assert RESULT not in [note["text"] for note in reply["memories"]] and reply["left_out"] == 1
    server.mem.close()


def test_a_search_after_another_kind_of_prompt_finds_everything(store):
    event("prompt", prompt=NEW_WORK)
    event("prompt", prompt=LOOKS_BACK)
    server = Server(Memory(db_path()), scope=project_scope(CWD))
    reply = call(server, "memory_search", query="benchmark of the tokenizer")
    assert RESULT in [note["text"] for note in reply["memories"]] and "hint" not in reply
    server.mem.close()


def test_what_one_project_measured_is_not_saved_for_every_project(store):
    server = Server(Memory(db_path()), scope=project_scope(CWD))
    reply = call(server, "memory_remember", text="Benchmark of the parser: it reached 8,500 requests a second, p99 of 40 ms.", scope="global")
    assert reply["scope"] == "project" and reply["note"] == KEPT_HERE
    assert server.mem.db.execute("SELECT scope FROM items WHERE id = ?", (reply["id"],)).fetchone()["scope"] == project_scope(CWD)
    kept = call(server, "memory_remember", text="The user wants every report to open with its date.", scope="global")
    assert "note" not in kept
    assert server.mem.db.execute("SELECT scope FROM items WHERE id = ?", (kept["id"],)).fetchone()["scope"] == "global"
    server.mem.close()


def test_the_doctor_counts_the_notes_that_hold_results(store, monkeypatch):
    from kanerva.doctor import report

    monkeypatch.setenv("KANERVA_PROJECT_DIR", CWD)
    assert "Results   1 note of this project and 0 global notes hold what earlier work measured or found" in report()
    memory = Memory(db_path())
    memory.write("Benchmark of another project: its parser reached 8,500 requests a second.", scope="global", kind="semantic")
    memory.close()
    assert "and 1 global note hold" in report() and "`kanerva --scope global list` lists them" in report()


def test_a_project_without_such_notes_gets_no_line_about_them(tmp_path, monkeypatch):
    from kanerva.doctor import report

    monkeypatch.setenv("KANERVA_HOME", str(tmp_path / "kanerva"))
    monkeypatch.setenv("KANERVA_PROJECT_DIR", CWD)
    memory = Memory(db_path())
    memory.write(COMMAND, scope=project_scope(CWD), kind="semantic")
    memory.close()
    assert "Results" not in report()


def test_explain_says_that_results_are_left_out(store):
    text = explain(NEW_WORK, CWD)
    assert "Asks     for new work" in text and "left out as the result of earlier work" in text
    shown = next(line for line in text.splitlines() if line.startswith("Shown"))
    whole = next(line for line in explain(LOOKS_BACK + " " + NEW_WORK, CWD).splitlines() if line.startswith("Shown"))
    assert shown.startswith("Shown    1 of 2") and whole.startswith("Shown    2 of 2")
    assert int(shown.split(", ")[1].split()[0]) < int(whole.split(", ")[1].split()[0])
    assert "Asks     for new work" not in explain(LOOKS_BACK, CWD)


def test_the_agent_is_told_to_produce_new_results_fresh():
    from kanerva.mcp_server import INSTRUCTIONS

    for text in (hooks.HOW_TO, INSTRUCTIONS):
        assert "produce the results fresh" in text
