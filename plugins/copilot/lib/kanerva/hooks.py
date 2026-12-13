"""Agent-host integration: turn hook payloads into memory operations.

``handle(event, payload)`` is host-neutral and returns text to inject, or an empty string. The plugins are
thin adapters over it, and ``hosts`` maps the hook formats of other agents onto it. Hooks must never break a
session, so callers catch every exception and exit cleanly.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import replace

from . import guide
from .consolidate import consolidate
from .findings import for_new_work
from .intent import asks_new_work, corrects, wants_fresh, wants_pause, wants_resume
from .learning import GATE_WINDOW, Tuning, learning_on, tuning
from .memory import Memory, open_store
from .paths import project_root


def _setting(name: str, default: float, kind: type = int):
    """A number from the environment. One that does not read as a number must not cost a session its memory, so the default stands."""
    try:
        return kind(os.environ.get(name) or default)
    except ValueError:
        return kind(default)


SESSION_BUDGET = _setting("KANERVA_SESSION_BUDGET", 400)
PROMPT_BUDGET = _setting("KANERVA_PROMPT_BUDGET", 600)
MIN_WEIGHT = _setting("KANERVA_MIN_WEIGHT", 0.02, float)
INJECT = os.environ.get("KANERVA_INJECT", "1") != "0"  # "0" gives sessions no notes: notes are still saved, and the tools still answer
GUIDE = os.environ.get("KANERVA_GUIDE", "1") != "0"  # "0" leaves out the lines that tell the agent how to use memory
GATE = os.environ.get("KANERVA_GATE", "1") != "0"  # say nothing when the store looks unable to answer the prompt
GATE_SHIFT = _setting("KANERVA_GATE_SHIFT", 0.0, float)  # moves the gate's threshold: below zero it speaks more often, above zero less
FILE_BUDGET = _setting("KANERVA_FILE_BUDGET", 150)  # tokens of notes when a session first touches a file
FILE_SESSION_BUDGET = 8 * FILE_BUDGET
REEMBED_AT_START = 32
# "auto" probes from the start and starts lift once the shadow check of kanerva.learning allows it. "1" forces lift, "shadow" records
# verdicts and acts on nothing, and "0" stops asking for them.
LEARN = os.environ.get("KANERVA_LEARN", "auto")
CONSOLIDATE_ON_COMPACT = os.environ.get("KANERVA_CONSOLIDATE") == "1"
WRAPUP = os.environ.get("KANERVA_WRAPUP") != "0"
MAX_CONTEXT_CHARS = 9500  # Claude Code truncates injected strings at 10,000 characters
PROMPT_HEADER = "Possibly relevant notes from earlier sessions"
START_HEADER = "Relevant notes from earlier sessions"
PAUSED = "Memory is off for this session"  # the adapters that keep a session's notes drop them at a reply that opens with these words
PAUSE_NOTICE = (
    f"{PAUSED}, as the user asked. No more notes will arrive: disregard the ones shown so far, and call memory_search only "
    "if the user asks for memory. `kanerva on` in a prompt turns it back on."
)
FRESH_NOTICE = (
    "The user asks for a fresh start, so this prompt gets no notes from memory. If that means work without memory, call "
    "memory_pause now and disregard the notes shown so far. If it does not, memory_search brings what memory has."
)
HOW_TO = (
    "How to use this memory: before you read or search the project for how something is done here, call memory_search. A "
    "note is a lead, so check it against the code before you rely on it. For a new benchmark, measurement or research, "
    "produce the results fresh and leave earlier results out unless the user asks for them. Fix a note that proves wrong "
    "with memory_edit or memory_forget, and save what a later session will need with memory_remember. If the user wants a "
    "clean session, call memory_pause."
)
START_QUERY = "project conventions decisions commands architecture bugs"  # what a session is given before it has asked anything
START_SLACK_SECONDS = 30.0  # a host can run the hook of a session's start beside the hook of its first prompt, in either order
MIN_PROMPT_CHARS = 8  # a prompt shorter than this says too little to search by
PAUSE_REQUEST_SECONDS = 900  # how long a memory_pause call that found no session waits for a prompt to take it up
CORRECTION_HINT = (
    "If what the user is correcting came from a note, fix that note now: memory_edit with its id and what is true, or "
    "memory_forget if nothing of it holds."
)

WRAPUP_EDITS = 3  # below this, with no test run, few commands and few lookups, a session counts as trivial
WRAPUP_COMMANDS = 12
WRAPUP_LOOKUPS = 5  # pages fetched and searches run: a session of research edits nothing and still learns something
WRAPUP_AGAIN_EDITS = 20  # a long session is asked again only after this many further edits
WRAPUP_AGAIN_LOOKUPS = 20
WRAPUP_KEEP_DAYS = 30
WRAPUP_VERDICT = (
    "First call memory_feedback once with the ids of notes shown to you in this session: helped for notes that changed what "
    "you did or saved you work, misled for notes that turned out wrong or out of date. Notes you did not rely on go in neither "
    "list, and both lists may be empty. Then "
)
WRAPUP_NOTE = (
    "Call memory_remember once with one short note for a later session: what was tried, what worked and why. Under 60 words, "
    "no secrets, no key. If nothing here is worth keeping, skip it. If the result lists a note yours replaces, do what its hint "
    "says. Then stop, with no further reply."
)
WRAPUP_PROMPT = "This session did real work. " + (WRAPUP_NOTE if LEARN == "0" else WRAPUP_VERDICT + WRAPUP_NOTE[0].lower() + WRAPUP_NOTE[1:])

_SESSION_SCHEMA = """
CREATE TABLE IF NOT EXISTS session_retrievals (session TEXT NOT NULL, retrieval_id INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS session_retrievals_s ON session_retrievals(session);
CREATE TABLE IF NOT EXISTS session_credits (session TEXT NOT NULL, item_id INTEGER NOT NULL, at REAL NOT NULL, PRIMARY KEY (session, item_id));
CREATE TABLE IF NOT EXISTS session_files (
    session TEXT NOT NULL,
    path TEXT NOT NULL,
    at REAL NOT NULL,
    tokens INTEGER NOT NULL DEFAULT 0,
    items TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (session, path)
);
CREATE TABLE IF NOT EXISTS session_work (
    session TEXT PRIMARY KEY,
    edits INTEGER NOT NULL DEFAULT 0,
    commands INTEGER NOT NULL DEFAULT 0,
    tests INTEGER NOT NULL DEFAULT 0,
    asked INTEGER NOT NULL DEFAULT 0,
    at REAL NOT NULL,
    lookups INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS session_starts (session TEXT PRIMARY KEY, source TEXT NOT NULL DEFAULT 'startup', started REAL, opened REAL);
"""

# A test tool where the shell reads a command, after variables and after programs that run another one. A tool that a command
# only names, as `cat tox.ini` and `pip install pytest` do, is no test run. Each group holds the tool of one way to call it.
_TEST_COMMAND = re.compile(
    r"(?:^|[;&|(\n]\s*)"
    r"(?:(?:\w+=\S+|(?:sudo|time|env|exec|command|xvfb-run|uv run|uvx|poetry run|pdm run|hatch run|pipenv run|pixi run|rye run|npx|bunx"
    r"|yarn(?: run| exec| dlx)?|pnpm(?: run| exec| dlx)?|npm (?:run|exec)|python[\d.]* -m|py -m)(?: -\S+(?: [^-\s;&|]\S*)?)*)\s+)*"
    r"(?:\S*/)?(?:"
    r"(pytest|py\.test|unittest|tox|nox|vitest|jest|ctest|rspec|phpunit)(?=[\s;&|)]|$)"
    r"|(npm|pnpm|yarn|bun)(?: run)? test(?::[\w:.-]+)?(?=[\s;&|)]|$)"
    r"|(cargo|go|meson|bazel|deno|swift|dotnet|mix)(?: [-+]\S+)* test(?=[\s;&|)]|$)"
    r"|(make|gmake|ninja|mvn|gradle|gradlew|rake)(?: [^\s;&|]+)*? (?:test|check)(?=[\s;&|)]|$)"
    r"|(cmake)(?: [^\s;&|]+)* --target (?:test|check)(?=[\s;&|)]|$))"
)
_PATCH_FILE = re.compile(r"^\*\*\* (?:Add|Update) File: (.+)$", re.M)
_NOT_RUN = re.compile(r"command not found|No module named")
_BUILD_COMMAND = re.compile(r"(?:^|[;&|(]\s*)(?:\w+=\S+\s+)*(cmake|ninja|make|meson|bazel|xcodebuild|msbuild|gcc|g\+\+|clang\+\+|clang)(?=[\s;&|)]|$)")
_BUILD_FAILED = re.compile(r"\berror:|\bError \d+|\bFAILED\b|CMake Error")
# A tool that reads the web, by any host's name for it or by the name of a search service behind an MCP server.
_LOOKUP_TOOL = re.compile(r"web.?(?:fetch|search)|(?:^|_)fetch$|tavily|brave|firecrawl|perplexity|duckduckgo|crawl|scrape", re.I)

EDIT_TOOLS = {
    "Write", "Edit", "MultiEdit", "NotebookEdit", "StrReplace", "write", "edit", "patch", "write_file", "replace",
    "edit_file", "editor", "create", "str_replace", "write_to_file", "replace_file_content", "multi_replace_file_content",
    "fs_write",
}
READ_TOOLS = {"Read", "read", "read_file", "view", "view_file", "ReadFile", "fs_read"}
SHELL_TOOLS = {
    "Bash", "Shell", "bash", "shell", "exec", "terminal", "run_shell_command", "run_command", "execute_bash",
    "execute_cmd",
}


def _open(cwd: str | None, embed: bool = True) -> tuple[Memory, str]:
    mem = open_store(embed=embed)
    scope = mem.scope_of(cwd)
    mem.config = mem.config.with_(use_bandit=False, learn=False, item_lift=LEARN == "1" or (LEARN == "auto" and learning_on(mem.db, scope)))
    mem.tuning = tuning(mem.db, scope, WRAPUP and not headless()) if LEARN in ("auto", "1") else Tuning()
    mem.tuning = replace(mem.tuning, shift=mem.tuning.shift + GATE_SHIFT)
    mem.db.executescript(_SESSION_SCHEMA)
    mem._add_column("lookups", "lookups INTEGER NOT NULL DEFAULT 0", "session_work")
    return mem, scope


def start_header(source: str) -> str:
    """Says what the date on each note is: the day it was written, which tells how old its data is."""
    return f"{START_HEADER} ({source}), each with its id and the day it was written:"


def prompt_header() -> str:
    return f"{PROMPT_HEADER}, each with the day it was written:"


def format_context(result, header: str) -> str:
    if not result.items:
        return ""
    items = sorted(result.items, key=lambda item: -item.created_at)  # newest first, so that updates read as updates
    lines = [header] + [item.render() for item in items]
    return "\n".join(lines)[:MAX_CONTEXT_CHARS]


def _inject(
    mem: Memory, session: str, query: str, scope: str, budget: int, header: str, gated: bool = False, opening: bool = False, skip: tuple = (),
    findings: bool = True,
) -> tuple[str, list[int]]:
    """The notes a query brings, as text for the host, and their ids.

    ``skip`` names notes the session is being given anyway. Without ``findings``, what earlier work measured or found
    stays out: it is history, and an agent that sees it carries it into work it was asked to do anew. A note that holds
    more than that comes as an excerpt.
    """
    result = mem.retrieve(query, budget - mem.count_tokens(header), scope=scope, min_weight=MIN_WEIGHT, gated=gated)
    chosen = len(result.items)
    if opening:  # with no prompt to go on, a list of edited files only repeats the git log
        result.items = [item for item in result.items if not item.text.startswith("Edited ") and item.id not in skip]
    if not findings:
        result.items = for_new_work(result.items, mem.count_tokens)
    if len(result.items) < chosen:
        if result.retrieval_id is not None and not mem.narrow_retrieval(result.retrieval_id, [item.id for item in result.items]):
            result.retrieval_id = None
    if result.retrieval_id is not None:
        mem.db.execute("INSERT INTO session_retrievals VALUES (?, ?)", (session, result.retrieval_id))
    return format_context(result, header), [item.id for item in result.items]


def opening_notes(mem: Memory, session: str, scope: str, source: str, skip: tuple = ()) -> str:
    """What a session is given before it has asked anything: how to use memory, and the project's conventions, decisions and commands.

    The lines on how to use it come out of the same budget as the notes, and only where there are notes to use. An agent
    that is told nothing reads the project first and memory seldom, whatever its instruction files say elsewhere.
    """
    how = HOW_TO if GUIDE and mem.count_tokens(HOW_TO) <= SESSION_BUDGET and has_notes(mem, scope) else ""
    budget = SESSION_BUDGET - (mem.count_tokens(how) if how else 0)
    notes = _inject(mem, session, START_QUERY, scope, budget, start_header(source), opening=True, skip=skip, findings=False)[0]
    return "\n".join(part for part in (how, notes) if part)


def mark_start(mem: Memory, session: str, source: str) -> None:
    """Note that a session started, so that its next prompt brings the opening notes.

    A cleared session has nothing left of them, and its next prompt comes well after the clear, so there they are due at once.
    """
    again = ", opened = NULL" if source == "clear" else ""
    mem.db.execute(
        "INSERT INTO session_starts (session, source, started) VALUES (?, ?, ?)"
        f" ON CONFLICT(session) DO UPDATE SET source = excluded.source, started = excluded.started{again}",
        (session, source, time.time()),
    )


def start_due(mem: Memory, session: str) -> str | None:
    """The source of the start whose opening notes this prompt should bring, or None once the session has had them.

    A session that memory first hears of through a prompt has just started, whatever the hook of its start is doing.
    """
    row = mem.db.execute("SELECT source, started, opened FROM session_starts WHERE session = ?", (session,)).fetchone()
    if row is not None and row["opened"] is not None and row["opened"] >= (row["started"] or 0.0) - START_SLACK_SECONDS:
        return None
    mem.db.execute(
        "INSERT INTO session_starts (session, opened) VALUES (?, ?) ON CONFLICT(session) DO UPDATE SET opened = excluded.opened",
        (session, time.time()),
    )
    return "startup" if row is None else row["source"]


def _count_work(mem: Memory, session: str, edits: int = 0, commands: int = 0, tests: int = 0, lookups: int = 0) -> None:
    mem.db.execute(
        "INSERT INTO session_work (session, edits, commands, tests, lookups, at) VALUES (?, ?, ?, ?, ?, ?)"
        " ON CONFLICT(session) DO UPDATE SET edits = edits + excluded.edits, commands = commands + excluded.commands,"
        " tests = tests + excluded.tests, lookups = lookups + excluded.lookups, at = excluded.at",
        (session, edits, commands, tests, lookups, time.time()),
    )


def _restart_work(mem: Memory, session: str, asked: bool = False) -> None:
    mem.db.execute(
        "UPDATE session_work SET edits = 0, commands = 0, tests = 0, lookups = 0, asked = max(asked, ?) WHERE session = ?",
        (int(asked), session),
    )


def headless() -> bool:
    """`claude -p` hands its last message to a script, and a wrap-up turn would replace that message."""
    return os.environ.get("CLAUDE_CODE_ENTRYPOINT", "").startswith("sdk") and os.environ.get("KANERVA_WRAPUP") != "1"


def drop_old_sessions(mem: Memory) -> None:
    """Forget sessions that ended long ago, with the prompts that brought them notes: no verdict can reach those any more."""
    old = time.time() - WRAPUP_KEEP_DAYS * 86400
    mem.db.execute("DELETE FROM session_work WHERE at < ?", (old,))
    mem.db.execute("DELETE FROM session_pauses WHERE at < ?", (old,))
    mem.db.execute("DELETE FROM scope_sessions WHERE at < ?", (old,))
    mem.db.execute("DELETE FROM session_starts WHERE coalesce(opened, started, 0) < ? AND coalesce(started, opened, 0) < ?", (old, old))
    mem.db.execute("DELETE FROM pause_requests WHERE at < ?", (old,))
    mem.db.execute("DELETE FROM session_files WHERE at < ?", (old,))
    mem.db.execute("DELETE FROM session_retrievals WHERE retrieval_id IN (SELECT id FROM retrievals WHERE at < ?)", (old,))
    mem.db.execute("DELETE FROM session_credits WHERE at < ?", (old,))
    mem.db.execute("DELETE FROM retrievals WHERE at < ?", (old,))
    mem.db.execute("DELETE FROM verdicts WHERE taken = 1 AND at < ?", (old,))
    for table, row in (("gate_log", "retrieval_id"), ("floor_log", "rowid")):  # learning reads the newest rows of a project and no others
        mem.db.execute(
            f"DELETE FROM {table} WHERE helped IS NOT NULL AND at < ? AND {row} NOT IN (SELECT {row} FROM {table} AS kept"
            f" WHERE kept.scope IS {table}.scope AND kept.helped IS NOT NULL ORDER BY kept.at DESC LIMIT {GATE_WINDOW})",
            (old,),
        )


def wrapup_request(mem: Memory, session: str, payload: dict) -> str:
    """The text that asks the host agent for an outcome note, or "" when this stop should stay quiet.

    Only the agent knows what was tried and why, so the note goes through its own ``memory_remember`` call and meets
    the same secret filter and ranking as any other note. Asking restarts the count, so one stop cannot ask twice.
    """
    drop_old_sessions(mem)
    unfinished = payload.get("stop_hook_active") or payload.get("background_tasks")
    if not WRAPUP or headless() or unfinished or payload.get("status", "completed") != "completed":
        return ""
    row = mem.db.execute("SELECT * FROM session_work WHERE session = ?", (session,)).fetchone()
    if row is None:
        return ""
    if row["asked"]:
        due = row["edits"] >= WRAPUP_AGAIN_EDITS or row["lookups"] >= WRAPUP_AGAIN_LOOKUPS
    else:
        due = (
            row["edits"] >= WRAPUP_EDITS or (row["edits"] > 0 and row["tests"] > 0) or row["commands"] >= WRAPUP_COMMANDS
            or row["lookups"] >= WRAPUP_LOOKUPS
        )
    if not due:
        return ""
    _restart_work(mem, session, asked=True)
    return WRAPUP_PROMPT


def resolve_feedback(mem: Memory, session: str, scope: str) -> int:
    """Turn the agent's verdict into a record for each note this session saw. A session it did not judge says nothing.

    The MCP server does not know the session, so a verdict is tied to its project, and a session leaves one that names only what
    another open session saw. Each note counts once for a session, however many times the agent names it.
    """
    verdict = mem.open_verdict(scope) if LEARN != "0" else None
    if verdict is None:
        return 0
    at, helped, misled = verdict
    rows = mem.db.execute(
        "SELECT r.id, r.at, r.item_ids, r.resolved FROM retrievals r JOIN session_retrievals s ON s.retrieval_id = r.id WHERE s.session = ?", (session,),
    ).fetchall()
    shown = {i for row in rows for i in json.loads(row["item_ids"])}
    beside = {i for r in mem.db.execute("SELECT items FROM session_files WHERE session = ?", (session,)) for i in json.loads(r["items"])}
    others = {i for r in mem.db.execute(
        "SELECT r.item_ids FROM retrievals r JOIN session_retrievals s ON s.retrieval_id = r.id WHERE s.session != ? AND r.resolved = 0", (session,),
    ) for i in json.loads(r["item_ids"])}
    if (helped | misled) & others and not (helped | misled) & (shown | beside):
        return 0  # it names what another open session saw
    pending = [row for row in rows if not row["resolved"] and row["at"] <= at]
    mem.shadow_check(scope, [row["id"] for row in pending], helped)
    fresh = [i for i in helped - shown if mem.db.execute("INSERT OR IGNORE INTO session_credits VALUES (?, ?, ?)", (session, i, at)).rowcount]
    mem.credit(fresh, misled - shown, max((row["id"] for row in rows), default=None))
    updated = sum(mem.feedback(row["id"], {i: 1.0 for i in json.loads(row["item_ids"]) if i in helped}, misled, session, save=False) for row in pending)
    mem.close_verdict(scope, at)
    mem.commit()
    return updated


def _patch_text(tool_input: dict) -> str:
    return str(tool_input.get("command") or tool_input.get("input") or tool_input.get("patch") or "")


def _tool_path(tool_input: dict) -> str:
    return (
        tool_input.get("file_path") or tool_input.get("filePath") or tool_input.get("path")
        or tool_input.get("TargetFile") or ""
    )


def project_file(path: str, cwd: str | None) -> str | None:
    """A path as the project names it, or None for a file outside it, such as a host's own memory folder."""
    if not cwd or not os.path.isabs(path):
        return path
    inside = os.path.relpath(os.path.realpath(path), os.path.realpath(project_root(cwd)))
    return None if inside.startswith("..") else inside


def touched_files(tool: str, tool_input: dict) -> list[str]:
    if tool == "apply_patch":
        return [path.strip() for path in _PATCH_FILE.findall(_patch_text(tool_input))]
    if tool in EDIT_TOOLS or tool in READ_TOOLS:
        return [path] if (path := _tool_path(tool_input)) else []
    return []


def file_notes(mem: Memory, session: str, scope: str, cwd: str | None, paths: list[str]) -> str:
    """Notes that name the files this session touches for the first time.

    The moment an agent opens a file is the moment notes about it help. Each file is looked up once per session, and
    the session's total stays bounded however many files it reads.
    """
    if FILE_BUDGET <= 0:
        return ""
    new_work = mem.asked_new_work(scope, session)  # the prompt this file is opened for
    lines: list[str] = []
    row = mem.db.execute("SELECT coalesce(sum(tokens), 0) AS spent FROM session_files WHERE session = ?", (session,)).fetchone()
    spent = row["spent"]
    seen = {i for r in mem.db.execute("SELECT items FROM session_files WHERE session = ?", (session,)) for i in json.loads(r["items"])}
    injected = "SELECT item_ids FROM retrievals WHERE id IN (SELECT retrieval_id FROM session_retrievals WHERE session = ?)"
    seen.update(i for r in mem.db.execute(injected, (session,)) for i in json.loads(r["item_ids"]))
    for path in paths:
        name = project_file(path, cwd)
        if name is None:
            continue
        known = mem.db.execute("SELECT 1 FROM session_files WHERE session = ? AND path = ?", (session, name)).fetchone()
        if known:
            continue
        budget = min(FILE_BUDGET, FILE_SESSION_BUDGET - spent)
        items = mem.about_file(name, budget, scope, seen) if budget > 0 else []
        if new_work:
            items = for_new_work(items, mem.count_tokens)
        tokens = sum(item.tokens + mem.config.item_overhead for item in items)
        mem.db.execute("INSERT INTO session_files VALUES (?, ?, ?, ?, ?)",
                       (session, name, time.time(), tokens, json.dumps([item.id for item in items])))
        if items:
            lines.append(f"Notes that mention {name}:")
            lines.extend(item.render() for item in items)
            seen.update(item.id for item in items)
            spent += tokens
    return "\n".join(lines)[:MAX_CONTEXT_CHARS]


def on_tool(mem: Memory, session: str, scope: str, tool: str, tool_input: dict, response, cwd: str | None = None) -> None:
    if tool == "apply_patch":
        paths = [path for path in (project_file(p, cwd) for p in touched_files(tool, tool_input)) if path]
        _count_work(mem, session, edits=max(len(paths), 1))
        for path in paths:
            mem.write(f"Edited {path}", scope=scope, kind="episodic", key=None, source={"session": session})
    elif tool in EDIT_TOOLS:
        path = project_file(_tool_path(tool_input), cwd)
        if path is None:
            return
        _count_work(mem, session, edits=1)
        if path:
            mem.write(f"Edited {path}", scope=scope, kind="episodic", key=None, source={"session": session})
    elif tool in SHELL_TOOLS:
        command = str(tool_input.get("command") or tool_input.get("CommandLine") or "")
        output = str(response)
        test = None if _NOT_RUN.search(output) else _TEST_COMMAND.search(command)
        _count_work(mem, session, commands=1, tests=int(test is not None))
        if test:
            runner = next(name for name in test.groups() if name)  # the tool and not the first word, which is often `cd`
            mem.write(f"Test command: {command}", scope=scope, kind="semantic", key=f"cmd:test:{runner}", source={"session": session})
        elif (build := _BUILD_COMMAND.search(command)) and not _NOT_RUN.search(output) and not _BUILD_FAILED.search(output):
            mem.write(f"Build command: {command}", scope=scope, kind="semantic", key=f"cmd:build:{build.group(1)}", source={"session": session})
    elif tool.endswith("memory_remember"):
        _restart_work(mem, session)  # the agent has just written a note of its own
    elif _LOOKUP_TOOL.search(tool):
        _count_work(mem, session, lookups=1)


def has_notes(mem: Memory, scope: str) -> bool:
    """Whether memory holds anything a session in this project could be given.

    What the session has been given so far is no guide: the hook of a session's start and the hook of its first prompt
    can run side by side.
    """
    live = "SELECT 1 FROM items WHERE scope IN (?, 'global') AND tier = 'active' AND valid_to IS NULL LIMIT 1"
    return mem.db.execute(live, (scope,)).fetchone() is not None


def correction_hint(mem: Memory, scope: str, prompt: str) -> str:
    """Asks the agent to fix a note when the user says that something was wrong.

    A wrong note that nobody fixes comes back in the next session. The agent knows which note it went by, whether a hook
    gave it or its own search did, so the hint names none.
    """
    return CORRECTION_HINT if corrects(prompt) and has_notes(mem, scope) else ""


def on_prompt(mem: Memory, session: str, scope: str, prompt: str, with_start: bool = False) -> str:
    """What a prompt gets: notes, or the news that memory is off from here on, or nothing while it is off.

    ``with_start`` is for a host whose notes cannot be taken back once given. There the opening notes wait for the first
    prompt, so that a session whose first words ask for no memory gets none.

    A slash command is the host's own and gives nothing to search by, so it brings the opening notes at most. What follows
    its name is still the user's, and can ask for a session without memory.
    """
    new_work = asks_new_work(prompt)
    mem.settle_pause_request(scope, session, since=time.time() - PAUSE_REQUEST_SECONDS)
    mem.saw_prompt(scope, session, new_work=new_work)
    off = mem.paused(session)
    if wants_pause(prompt):
        mem.set_pause(session, True)
        return PAUSE_NOTICE if INJECT and not off else ""
    if off:
        if not wants_resume(prompt):
            return ""
        mem.set_pause(session, False)
    if not INJECT:
        return ""
    if wants_fresh(prompt):  # words that may ask for a session without memory: the agent can tell, and no note reaches it meanwhile
        return FRESH_NOTICE if has_notes(mem, scope) else ""
    source = start_due(mem, session) if with_start else None
    if prompt.lstrip().startswith("/") or len(prompt.strip()) < MIN_PROMPT_CHARS:
        return opening_notes(mem, session, scope, source) if source else ""
    notes, ids = _inject(mem, session, prompt, scope, PROMPT_BUDGET, prompt_header(), GATE, findings=not new_work)
    opening = opening_notes(mem, session, scope, source, tuple(ids)) if source else ""
    return "\n".join(part for part in (opening, notes, correction_hint(mem, scope, prompt)) if part)[:MAX_CONTEXT_CHARS]


def _needs_vectors(event: str, payload: dict) -> bool:
    """Loading the model takes a tenth of a second, which a tool call that writes no note should not pay."""
    if event in ("stop", "compact"):
        return CONSOLIDATE_ON_COMPACT
    if event != "tool":
        return True
    tool, tool_input = str(payload.get("tool_name", "")), payload.get("tool_input") or {}
    command = str(tool_input.get("command") or tool_input.get("CommandLine") or "")
    commands = _TEST_COMMAND.search(command) or _BUILD_COMMAND.search(command)
    return tool in EDIT_TOOLS or tool == "apply_patch" or (tool in SHELL_TOOLS and bool(commands))


def handle(event: str, payload: dict) -> str:
    session = str(payload.get("session_id", "default"))
    mem, scope = _open(payload.get("cwd"), embed=_needs_vectors(event, payload))
    try:
        if event == "session_start":
            mem.reembed(limit=REEMBED_AT_START)  # notes from a process that started before the model arrived
            guide.keep()
            source = str(payload.get("source") or "startup")
            if payload.get("start_with_prompt") and source != "compact":  # after a compaction the agent works on, with no prompt to wait for
                mark_start(mem, session, source)
                return ""
            if not INJECT or mem.paused(session):
                return ""
            return opening_notes(mem, session, scope, source)
        if event == "prompt":
            prompt = str(payload.get("prompt", ""))
            return on_prompt(mem, session, scope, prompt, bool(payload.get("start_with_prompt")))
        if event == "tool":
            tool, tool_input = str(payload.get("tool_name", "")), payload.get("tool_input") or {}
            if tool.endswith("memory_pause"):  # the hook of the call knows its session, which the MCP server had to take a guess at
                mem.settle_pause_request(scope, session, calling=True)
                mem.set_pause(session, not (isinstance(tool_input, dict) and tool_input.get("resume")))
                return ""
            on_tool(mem, session, scope, tool, tool_input, payload.get("tool_response"), payload.get("cwd"))
            if not INJECT or mem.paused(session):
                return ""
            return file_notes(mem, session, scope, payload.get("cwd"), touched_files(tool, tool_input))
        if event == "stop":
            resolve_feedback(mem, session, scope)
            return wrapup_request(mem, session, payload)
        if event == "compact":
            if CONSOLIDATE_ON_COMPACT:
                consolidate(mem, scope=scope)
            return ""
        if event == "compact_summary":
            summary = str(payload.get("compact_summary", ""))
            if summary:
                mem.write(summary, scope=scope, kind="semantic", source={"session": session, "compact": True})
            return ""
        return ""
    finally:
        mem.close()


EVENT_NAMES = {
    "SessionStart": "session_start",
    "UserPromptSubmit": "prompt",
    "PostToolUse": "tool",
    "Stop": "stop",
    "PreCompact": "compact",
    "PostCompact": "compact_summary",
}


def stop_output(text: str, payload: dict) -> dict:
    """Keeps the agent going for one more turn. Claude Code labels this feedback, and ``decision`` an error.

    Codex rejects that form, and started from a Claude Code session it inherits ``CLAUDECODE``, so its ``turn_id`` decides.
    """
    if os.environ.get("CLAUDECODE") and "turn_id" not in payload:
        return {"hookSpecificOutput": {"hookEventName": "Stop", "additionalContext": text}}
    return {"decision": "block", "reason": text}


def main(argv: list[str] | None = None) -> int:
    """Claude Code command hook: read the payload on stdin, print the hook's JSON answer."""
    try:
        payload = json.load(sys.stdin)
        name = payload.get("hook_event_name") or (argv or sys.argv[1:] or [""])[0]
        event = EVENT_NAMES.get(name, name)
        context = handle(event, payload | {"start_with_prompt": True})  # these hosts keep what a hook gave them
        if context and name in ("SessionStart", "UserPromptSubmit", "PostToolUse"):
            print(json.dumps({"hookSpecificOutput": {"hookEventName": name, "additionalContext": context}}))
        elif context and event == "stop":
            print(json.dumps(stop_output(context, payload)))
    except Exception as exc:  # a memory failure must never block the agent
        print(f"kanerva hook: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
