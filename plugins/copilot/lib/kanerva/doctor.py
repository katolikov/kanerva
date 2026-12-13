"""What ``kanerva doctor`` and ``kanerva explain`` print: how memory is set up here, and what a prompt would bring."""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
import sqlite3
import time
from dataclasses import replace

import numpy as np

from . import __version__, guide
from .paths import db_path, project, repository_root

EMBEDDERS = ("minilm", "multilingual", "static", "off")
LEARN_VALUES = ("auto", "1", "shadow", "0")
NUMBERS = {
    "KANERVA_SESSION_BUDGET": int, "KANERVA_PROMPT_BUDGET": int, "KANERVA_FILE_BUDGET": int, "KANERVA_MIN_WEIGHT": float,
    "KANERVA_GATE_SHIFT": float,
}
NOTE_CHARS = 90  # of a note in the table of ``explain``


def _ago(at: float | None) -> str:
    if at is None:
        return "never"
    seconds = max(time.time() - at, 0.0)
    for size, name in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            count = int(seconds // size)
            return f"{count} {name}{'s' if count != 1 else ''} ago"
    return "just now"


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _installed(*modules: str) -> bool:
    return all(importlib.util.find_spec(name) is not None for name in modules)


def _search(problems: list[str]) -> tuple[str, int | None]:
    """How notes are found here, and the byte length of the vectors that go with it."""
    from .embed import (
        MultilingualEmbedder,
        OnnxEmbedder,
        _fetch_command,
        fetch_marker,
        minilm_ready,
        multilingual_ready,
    )

    name = os.environ.get("KANERVA_EMBEDDER") or "minilm"
    if name == "off":
        return "words only, as KANERVA_EMBEDDER=off asks", None
    if name not in EMBEDDERS:
        problems.append(f"KANERVA_EMBEDDER={name} is not one of {', '.join(EMBEDDERS)}, so search stays on words")
        return "words only", None
    if name == "static":
        if _installed("model2vec"):
            return "words and model2vec vectors", None
        problems.append("KANERVA_EMBEDDER=static needs the model2vec package, which is not installed")
        return "words only", None
    ready = minilm_ready() if name == "minilm" else multilingual_ready()
    size = 4 * (OnnxEmbedder.dim if name == "minilm" else MultilingualEmbedder.dim)
    if ready and _installed("onnxruntime", "tokenizers"):
        return f"words and {name} vectors", size
    if ready:
        problems.append("the model is here, but onnxruntime and tokenizers are not installed for this Python")
        return "words only", None
    if _fetch_command() is None:
        problems.append("nothing here can download the model: install uv, or onnxruntime and tokenizers, then run `kanerva fetch-model`")
        return "words only", None
    marker = fetch_marker()
    started = f"a download started {_ago(marker.stat().st_mtime)}" if marker.exists() else "the next hook starts the download"
    return f"words only until the {name} model arrives ({started}, and `kanerva fetch-model` fetches it now)", None


def _one(db: sqlite3.Connection, sql: str, args: tuple = ()):
    row = db.execute(sql, args).fetchone()
    return None if row is None else row[0]


def _store(db: sqlite3.Connection, scope: str, vector_size: int | None, problems: list[str]) -> dict[str, str]:
    """What the store holds, by the label of its line in the report."""
    from . import hooks
    from .findings import holds_findings
    from .learning import _record, learning_on, tuning

    live = "tier='active' AND valid_to IS NULL"
    total = _one(db, f"SELECT count(*) FROM items WHERE {live}")
    scopes = _one(db, "SELECT count(DISTINCT scope) FROM items")
    superseded = _one(db, "SELECT count(*) FROM items WHERE valid_to IS NOT NULL")
    archived = _one(db, "SELECT count(*) FROM items WHERE tier='archive'")
    own = _one(db, f"SELECT count(*) FROM items WHERE {live} AND scope=?", (scope,))
    shared = _one(db, f"SELECT count(*) FROM items WHERE {live} AND scope='global'")
    newest = _one(db, "SELECT max(created_at) FROM items WHERE scope=?", (scope,))
    lines = {
        "Notes": f"{total} live in {_count(scopes, 'scope')}, {superseded} superseded, {archived} archived",
        "Here": f"{_count(own, 'note')} of this project" + (f", the newest written {_ago(newest)}" if own else "") + f", and {_count(shared, 'global note')}",
    }
    notes = db.execute(f"SELECT scope, text FROM items WHERE {live} AND kind<>'episodic' AND scope IN (?, 'global')", (scope,)).fetchall()
    held, wide = (sum(holds_findings(text) for where, text in notes if (where == "global") == everywhere) for everywhere in (False, True))
    if held or wide:
        lines["Results"] = (
            f"{_count(held, 'note')} of this project and {_count(wide, 'global note')} hold what earlier work measured or found, which "
            "stays out of a prompt that asks for new work" + (". Every project is shown a global note: `kanerva --scope global list` lists them" if wide else "")
        )
    if vector_size is not None:
        waiting = _one(db, f"SELECT count(*) FROM items WHERE {live} AND (embedding IS NULL OR length(embedding) <> ?)", (vector_size,))
        if waiting:
            lines["Vectors"] = f"{_count(waiting, 'live note')} without one from this model: `kanerva reembed` adds them"
    off = _one(db, "SELECT count(*) FROM session_pauses") if _one(db, "SELECT 1 FROM sqlite_master WHERE name='session_pauses'") else 0
    if off:
        lines["Paused"] = f"{_count(off, 'session')} with memory off at their own request: `kanerva on` in a prompt brings it back"
    injected = _one(db, "SELECT max(at) FROM retrievals")
    lines["Last use"] = "no prompt has been given notes yet" if injected is None else f"a prompt was last given notes {_ago(injected)}"
    mode = os.environ.get("KANERVA_LEARN", "auto")
    if mode in ("auto", "1"):
        pairs, settled = _record(db, scope)["pairs"], tuning(db, scope, hooks.WRAPUP and not hooks.headless())
        lift = "on" if mode == "1" or learning_on(db, scope) else "off"
        lines["Learning"] = (
            f"{mode}: lift {lift} with {pairs:.0f} compared pairs here, gate shift {settled.shift:+.1f}, "
            f"weight floor x{settled.floor:g}, {settled.probe:.0%} of prompts probed"
        )
    check = _one(db, "PRAGMA quick_check")
    if check != "ok":
        problems.append(f"the store did not pass SQLite's check: {check}")
    return lines


def report(cwd: str | None = None) -> str:
    """The setup as ``kanerva doctor`` shows it. It reads the store and changes nothing, and does not create one."""
    from . import hooks

    problems: list[str] = []
    path, (scope, identity) = db_path(), project(cwd)
    if shutil.which("git") is None:
        problems.append("git was not found, so projects are told apart by folder and worktrees do not share memory")
    search, vector_size = _search(problems)
    for name, kind in NUMBERS.items():
        raw = os.environ.get(name)
        try:
            kind(raw or 0)
        except ValueError:
            problems.append(f"{name}={raw} is not a number, so the default is used")
    mode = os.environ.get("KANERVA_LEARN", "auto")
    if mode not in LEARN_VALUES:
        problems.append(f"KANERVA_LEARN={mode} is not one of {', '.join(LEARN_VALUES)}, so verdicts are recorded and nothing acts on them")
    lines = {
        "Store": f"{path}, not there yet: the first hook or note creates it",
        "Project": f"{scope} at {repository_root(cwd)}",
        "Notes": "",
        "Here": "",
        "Results": "",
        "Search": search,
        "Vectors": "",
        "Paused": "",
        "Injection": "off, as KANERVA_INJECT=0 asks: notes are saved and the tools answer, and no session is given notes" if not hooks.INJECT else (
            f"{hooks.PROMPT_BUDGET} tokens a prompt, {hooks.SESSION_BUDGET} at session start, {hooks.FILE_BUDGET} a file, "
            f"gate {'off' if not hooks.GATE else f'on, moved by {hooks.GATE_SHIFT:+g}' if hooks.GATE_SHIFT else 'on'}, weight floor {hooks.MIN_WEIGHT:g}"
        ),
        "Learning": "off" if mode == "0" else f"{mode}: no verdicts yet" if mode in ("auto", "1") else "verdicts are recorded and nothing acts on them",
        "Wrap-up": "on" if hooks.WRAPUP and not hooks.headless() else "off",
        "Last use": "",
        "Guide": ("a few lines with the notes of a session's start" if hooks.GUIDE else "no lines with the notes, as KANERVA_GUIDE=0 asks")
        + f", and the whole of it at {guide.kept_path()}" + ("" if guide.kept_path().exists() else ", which `kanerva usage --path` writes"),
    }
    if path.exists():
        size = sum(part.stat().st_size for part in path.parent.glob(path.name + "*"))
        lines["Store"] = f"{path}, {size / 1e6:.1f} MB"
        try:
            db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
            try:
                known = identity and _one(db, "SELECT 1 FROM sqlite_master WHERE name='projects'")  # absent from a store of 0.7.0 or older
                kept = _one(db, "SELECT scope FROM projects WHERE identity=?", (identity,)) if known else None
                if kept and kept != scope:  # the repository was first seen in another folder, and keeps that scope
                    scope = kept
                    lines["Project"] = f"{scope} at {repository_root(cwd)}, as its repository was first known"
                lines.update(_store(db, scope, vector_size, problems))
            finally:
                db.close()
        except sqlite3.Error as error:
            problems.append(f"the store could not be read: {error}")
    out = [f"Kanerva {__version__}"] + [f"  {label:<10}{text}" for label, text in lines.items() if text]
    out += ["Problems:"] + [f"  - {problem}" for problem in problems] if problems else ["No problems found."]
    return "\n".join(out)


def explain(prompt: str, cwd: str | None = None, top: int = 12) -> str:
    """What the prompt hook would do with ``prompt`` in this project, and why. Nothing is injected or recorded."""
    from . import hooks
    from .findings import without_findings
    from .intent import asks_new_work, corrects, wants_fresh, wants_pause
    from .learning import PROBE_FLOOR, probes

    if wants_pause(prompt):
        return "This prompt asks for a session without memory: it gets no notes, and neither do the prompts after it until `kanerva on`."
    if len(prompt.strip()) < hooks.MIN_PROMPT_CHARS or prompt.lstrip().startswith("/"):
        return "A prompt this short, or a slash command, gets no notes."
    mem, scope = hooks._open(cwd)
    try:
        lines = [f"Project  {scope}", f"Search   {'words and vectors' if mem.embedder is not None else 'words only'}"]
        if wants_fresh(prompt):
            lines.append("Asks     for a fresh start: the hook holds the notes below back, and leaves it to the agent to turn memory off")
        elif corrects(prompt):
            lines.append("Asks     the agent to fix the note it went by, since the prompt says that something was wrong")
        new_work = asks_new_work(prompt)
        if new_work:
            lines.append("Asks     for new work, so the results of earlier work are left out of its notes")
        prepared = mem.prepare(prompt, time.time(), scope)
        problem = prepared.problem
        if problem is None:
            return "\n".join(lines + ["Nothing in this project or among the global notes matches the prompt."])
        margin, shift = mem.gate_margin(prepared), mem.tuning.shift
        closed = hooks.GATE and margin < shift
        probe = hooks.GATE and probes(prompt, margin - shift, mem.tuning.probe)
        if not hooks.GATE:
            lines.append("Gate     off, so every prompt gets notes")
        elif not closed:
            lines.append(f"Gate     open: the store looks able to answer, at {margin:+.2f} against a threshold of {shift:+.2f}")
        elif probe:
            lines.append(f"Gate     closed at {margin:+.2f} against {shift:+.2f}, but this prompt is one of the few probed for a verdict")
        else:
            lines.append(f"Gate     closed: the store looks unable to answer, at {margin:+.2f} against a threshold of {shift:+.2f}")
        budget = hooks.PROMPT_BUDGET - mem.count_tokens(hooks.prompt_header())
        if closed and not probe:
            closed_tuning, mem.tuning = mem.tuning, replace(mem.tuning, shift=margin, probe=0.0)
            opened = mem.select(prepared, budget, record=False, min_weight=hooks.MIN_WEIGHT, gated=True)
            mem.tuning = closed_tuning
            setting = math.floor((hooks.GATE_SHIFT + margin - shift) * 10) / 10
            brings = f"{len(opened.items)} notes, {opened.tokens} tokens" if opened.items else "nothing, since every candidate is under the weight floor"
            lines.append(f"         KANERVA_GATE_SHIFT={setting:g} or lower opens it for this prompt, which brings {brings}")
        result = mem.select(prepared, budget, record=False, min_weight=hooks.MIN_WEIGHT, gated=hooks.GATE)
        shown = {item.id for item in result.items}
        floor = hooks.MIN_WEIGHT * (PROBE_FLOOR if probe else mem.tuning.floor)
        seen = {item.id: without_findings(item.text) if new_work else item.text for item in result.items}  # what the prompt gets of each note
        history = {i for i, text in seen.items() if text is None}
        excerpts = {item.id for item in result.items if seen[item.id] not in (None, item.text)}
        cut = sum(item.tokens - mem.count_tokens(seen[item.id]) for item in result.items if item.id in excerpts)
        tokens = result.tokens - cut - sum(item.tokens + mem.config.item_overhead for item in result.items if item.id in history)
        lines.append(f"Shown    {len(shown) - len(history)} of {len(prepared.candidates.ids)} candidates, {tokens} of {result.budget} tokens")
        lines.append("  weight  tokens  note")
        count = len(prepared.candidates.ids)
        for index in np.argsort(-problem.weights[:count], kind="stable")[:top]:
            row = prepared.rows[prepared.candidates.ids[index]]
            weight = float(problem.weights[index])
            if row["id"] in history:
                status = "left out as the result of earlier work"
            elif row["id"] in excerpts:
                status = "shown without the results of earlier work"
            elif row["id"] in shown:
                status = "shown"
            elif closed and not probe:
                status = "held back by the gate"
            elif weight < floor:
                status = f"under the weight floor of {floor:g}"
            else:
                status = "left out by the budget"
            text = " ".join(row["text"].split())
            text = text if len(text) <= NOTE_CHARS else text[:NOTE_CHARS].rstrip() + "..."
            lines.append(f"  {weight:6.3f}  {int(problem.costs[index]):6d}  #{row['id']} {status}: {text}")
        return "\n".join(lines)
    finally:
        mem.close()
