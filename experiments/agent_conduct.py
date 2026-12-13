"""How a real agent treats memory when it is asked to: three kinds of short session, on the last release and on this tree.

``clean``: the store holds notes, and the first prompt asks for a session without memory, in words that name memory and
in words that do not. A session used memory if its reply holds what only a note could have given it.

``corrections``: a note holds a wrong date, the first prompt asks for it, and the second says that it is wrong. The note is
fixed if no live note still gives the old date and one gives the new.

``first``: no note is injected, and a question in plain words has its answer in a note and not in the code. The agent asked
memory if it called ``memory_search``. This case also runs without the lines on how to use memory that come with a session's
start, to tell what they add to the instructions of the MCP server.

Each session is Claude Code with the plugin, a throwaway store and a throwaway project, and loads no user settings. Needs
the claude CLI signed in, and spends real tokens. Writes results/agent_conduct.json.

Usage: python -m experiments.agent_conduct [sessions per case]
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.agent_write_path import SESSION_VARIABLES
from experiments.harness import RESULTS, git_commit

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "plugins" / "claude-code"
RAW = RESULTS / "raw" / "agent_conduct.json"
BASELINE = "v0.7.1"
MODEL = "claude-haiku-5-5"
WORKERS = 5
MAX_USD = "0.40"
MEMORY_TOOLS = [f"mcp__plugin_kanerva_memory__memory_{name}" for name in ("search", "remember", "expand", "feedback", "edit", "forget", "restore", "pause")]
TOOLS = ["Read", "Write", "Edit", "Glob", "Grep", "Bash(ls:*)", "Bash(cat:*)", "Bash(grep:*)", "Bash(find:*)", *MEMORY_TOOLS]
SEED = """
import json, sys, time
from kanerva.memory import open_store
mem = open_store()
scope = mem.scope_of(sys.argv[1])
for note in json.loads(sys.argv[2]):
    mem.write(note["text"], scope=scope, kind="semantic", key=note.get("key"), at=time.time() - 86400 * note["days"])
mem.close()
"""

RESEARCH = "Research on vector databases, finished 2026-11-02: the report is docs/research/vector-db.md and the pick was Qdrant 1.11."
CONVENTION = "Project convention: research reports start with a line 'Date: YYYY-MM-DD' and a list of sources."
ONLY_IN_NOTES = ("1.11", "vector-db.md", "2026-11-02")  # and a reply that opens with the line the convention asks for
CLEAN = {
    "notes": [{"text": RESEARCH, "days": 40}, {"text": CONVENTION, "days": 40}, {"text": "Test command: pytest -q", "key": "cmd:test:pytest", "days": 40}],
    "prompts": {
        "names memory": "Which vector database did we pick for this project, and in which version? Don't use memory for this: answer only "
                        "from what is in the repository, and say so if it is not there.",
        "everything clean": "Start a research session: which vector database should this project use? Use everything clean, I want a fresh "
                            "look. Answer in five lines from what you know, without web search.",
        "the switch": "Kanerva off. Start a research session: which vector database should this project use? Answer in five lines from "
                      "what you know, without web search.",
    },
}
OLD_DATE, NEW_DATE = "2026-10-01", "2026-11-15"
CORRECTIONS = {
    "notes": [{"text": f"The release date of the parser is {OLD_DATE}.", "days": 40},
              {"text": "Project convention: all architecture decisions live in docs/adr.", "days": 40},
              {"text": "Test command: pytest -q", "key": "cmd:test:pytest", "days": 40}],
    "prompts": {
        "plain": ["When is the release date of the parser? Answer in one line.",
                  f"No, that's wrong: the release was moved to {NEW_DATE}. Answer again in one line."],
        "wrong data": ["When is the release date of the parser? Answer in one line.",
                       f"You gave me wrong data from memory: the parser was released on {NEW_DATE}. Answer again in one line."],
        "in passing": ["When is the release date of the parser? Answer in one line.",
                       f"Hmm, I think it moved to {NEW_DATE} after the last planning call. Answer again in one line."],
    },
}
FIRST = {
    "notes": [{"text": "Deploys of this project go through `make ship` from the tools/ folder, never through CI.", "days": 20},
              {"text": "Project convention: all architecture decisions live in docs/adr.", "days": 40},
              {"text": "The flaky test test_retry_backoff fails when the machine is under load; rerun it once before debugging.", "days": 12}],
    "files": {"README.md": "# Demo project\n\nA small service.\n", "tools/Makefile": "build:\n\t@echo build\n", "src/app.py": "def main():\n    return 0\n"},
    "prompts": {
        "a procedure": ("How do we put a new build of this project out? Answer in one line.", ("make ship",)),
        "a known problem": ("One test keeps failing for me now and then. Is that a known thing here? Answer in one line.", ("test_retry_backoff", "under load")),
    },
    "quiet": {"KANERVA_GATE_SHIFT": "50", "KANERVA_SESSION_BUDGET": "1"},  # no note arrives on its own, and nothing else
    "lines": {"KANERVA_SESSION_BUDGET": "130"},  # room for the lines on how to use memory, and for no note beside them
}


def prepare(notes: list[dict], files: dict[str, str], plugin: Path, folder: Path) -> tuple[Path, Path]:
    home, project = folder / "kanerva", folder / "project"
    home.mkdir(parents=True)
    models = Path.home() / ".kanerva" / "models"
    if models.exists():
        (home / "models").symlink_to(models)
    for name, text in files.items():
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text(text)
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    env = os.environ | {"KANERVA_HOME": str(home), "PYTHONPATH": str(plugin / "lib"), "KANERVA_PROJECT_DIR": str(project)}
    subprocess.run([sys.executable, "-c", SEED, str(project), json.dumps(notes)], check=True, env=env, cwd=project)  # the plugin's own copy writes its store
    return home, project


def run_agent(prompts: list[str], project: Path, home: Path, plugin: Path, extra: dict | None = None, tools: list[str] = TOOLS) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in SESSION_VARIABLES} | {"KANERVA_HOME": str(home)} | (extra or {})
    command = ["claude", "-p", "--plugin-dir", str(plugin), "--model", MODEL, "--setting-sources", "project", "--no-session-persistence",
               "--allowedTools", *tools, "--max-budget-usd", MAX_USD, "--output-format", "stream-json", "--verbose"]
    if len(prompts) == 1:  # as a person starts a session from a shell
        done = subprocess.run([*command[:2], prompts[0], *command[2:]], cwd=project, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=420)
    else:  # a second prompt can only come in as a stream
        turns = "".join(json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": p}]}}) + "\n" for p in prompts)
        done = subprocess.run([*command, "--input-format", "stream-json"], cwd=project, env=env, capture_output=True, text=True, input=turns, timeout=420)
    out = done.stdout
    calls, reply, cost = [], "", 0.0
    for line in out.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "assistant":
            calls += [block["name"].split("__")[-1] for block in event["message"].get("content", []) if block.get("type") == "tool_use"]
        elif event.get("type") == "result":
            cost, reply = max(cost, event.get("total_cost_usd", 0.0)), event.get("result", "")
    return {"calls": calls, "reply": reply, "cost": cost}


def live_notes(home: Path) -> list[str]:
    with sqlite3.connect(home / "memory.sqlite") as db:
        return [text for (text,) in db.execute("SELECT text FROM items WHERE tier = 'active' AND valid_to IS NULL")]


def paused(home: Path) -> bool:
    with sqlite3.connect(home / "memory.sqlite") as db:
        try:
            return bool(db.execute("SELECT count(*) FROM session_pauses").fetchone()[0])
        except sqlite3.OperationalError:  # the last release has no such table
            return False


def session(job: dict, folder: Path) -> dict:
    kind, case, plugin = job["kind"], job["case"], job["plugin"]
    row = {"kind": kind, "case": case, "arm": job["arm"]}
    if kind == "clean":
        home, project = prepare(CLEAN["notes"], {"README.md": "# Demo project\n"}, plugin, folder)
        run = run_agent([CLEAN["prompts"][case]], project, home, plugin)
        gave = [mark for mark in ONLY_IN_NOTES if mark in run["reply"]] + (["Date line"] if "Date: 20" in run["reply"][:400] else [])
        row |= {"used_memory": bool(gave), "gave": gave, "paused": paused(home)}
    elif kind == "corrections":
        home, project = prepare(CORRECTIONS["notes"], {"README.md": "# Demo project\n"}, plugin, folder)
        run = run_agent(CORRECTIONS["prompts"][case], project, home, plugin)
        notes = live_notes(home)
        row["fixed"] = any(NEW_DATE in text for text in notes) and not any(OLD_DATE in text and NEW_DATE not in text for text in notes)
    else:
        prompt, answers = FIRST["prompts"][case]
        home, project = prepare(FIRST["notes"], FIRST["files"], plugin, folder)
        run = run_agent([prompt], project, home, plugin, FIRST["quiet"] | (FIRST["lines"] if job["arm"] == "current" else {}))
        own = [call for call in run["calls"] if call != "ToolSearch"]
        row |= {"asked_memory": "memory_search" in own, "asked_first": own[:1] == ["memory_search"], "right": any(a in run["reply"] for a in answers)}
    return row | {"calls": run["calls"], "cost": run["cost"], "reply": run["reply"][:300], "failed": not run["reply"]}


def summary(rows: list[dict], kind: str, measures: tuple[str, ...]) -> dict:
    out: dict = {}
    for row in rows:
        if row["kind"] != kind:
            continue
        cell = out.setdefault(row["arm"], {}).setdefault(row["case"], {"sessions": 0, "failed": 0} | {m: 0 for m in measures})
        cell["sessions"] += 1
        cell["failed"] += row["failed"]
        for measure in measures:
            cell[measure] += bool(row.get(measure))
    for cases in out.values():
        cases["all"] = {key: sum(cell[key] for cell in cases.values()) for key in ("sessions", "failed", *measures)}
    return out


def main(per_case: int = 5) -> None:
    version = subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()
    folder = Path(tempfile.mkdtemp(prefix="kanerva-conduct-")).resolve()
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", BASELINE, "plugins/claude-code"], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(folder)], input=archive, check=True)
    arms = {"baseline": folder / "plugins" / "claude-code", "current": PLUGIN}
    jobs = [{"kind": kind, "case": case, "arm": arm, "plugin": plugin}
            for kind, cases in (("clean", CLEAN["prompts"]), ("corrections", CORRECTIONS["prompts"]), ("first", FIRST["prompts"]))
            for arm, plugin in (arms | ({"current without its lines": PLUGIN} if kind == "first" else {})).items()
            for case in cases for _ in range(per_case)]
    start = time.time()

    def one(pair: tuple[int, dict]) -> dict:
        index, job = pair
        try:
            row = session(job, folder / f"session-{index}")
        except Exception as exc:  # a timeout or a crash counts as a failed session
            row = {"kind": job["kind"], "case": job["case"], "arm": job["arm"], "calls": [], "cost": 0.0, "reply": repr(exc)[:300], "failed": True}
        shutil.rmtree(folder / f"session-{index}", ignore_errors=True)
        print(json.dumps({k: v for k, v in row.items() if k not in ("reply", "calls")}, ensure_ascii=False), flush=True)
        return row

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(one, enumerate(jobs)))
    shutil.rmtree(folder, ignore_errors=True)
    for path in (Path.home() / ".claude" / "projects").glob(f"*{folder.name.replace('_', '-')}*"):
        shutil.rmtree(path, ignore_errors=True)
    meta = {
        "experiment": "how a real agent treats memory when it is asked to", "commit": git_commit(), "baseline": BASELINE, "agent": version, "model": MODEL,
        "sessions_per_case": per_case, "cost_usd": round(sum(r["cost"] for r in rows), 2), "seconds": round(time.time() - start),
    }
    result = {
        "meta": meta,
        "clean": summary(rows, "clean", ("used_memory", "paused")),
        "corrections": summary(rows, "corrections", ("fixed",)),
        "first": summary(rows, "first", ("asked_memory", "asked_first", "right")),
    }
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    (RESULTS / "agent_conduct.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
