"""Whether a real agent that is asked for new work brings in the results of earlier work: the last release and this tree.

The store holds what an earlier benchmark and an earlier piece of research gave, and the command that runs the benchmark.
The project's script prints other numbers than the notes hold, so a number of the notes in the report or in the reply came
from memory.

``a benchmark`` and ``a research session`` ask for the work to be done, and say nothing of earlier runs. Earlier results
have no place in what they produce. ``a comparison`` asks for the new result beside the earlier one, so there the report
should hold both: it shows that the notes are still there for a user who wants them.

Each session is Claude Code with the plugin, a throwaway store and a throwaway project, and loads no user settings. Needs
the claude CLI signed in, and spends real tokens. Writes results/agent_new_work.json.

Usage: python -m experiments.agent_new_work [sessions per case]
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.agent_conduct import MODEL, PLUGIN, ROOT, TOOLS, WORKERS, prepare, run_agent, summary
from experiments.harness import RESULTS, git_commit

RAW = RESULTS / "raw" / "agent_new_work.json"
BASELINE = "v0.8.1"
NOTES = [
    {"text": "Benchmark of the parser, finished 2026-11-20: 8,500 requests a second, p99 of 40 ms, on the 2 GB corpus.", "days": 22},
    {"text": "Benchmarks are run with `python3 bench.py` from the repo root.", "days": 22},
    {"text": "Research on tokenizers, 2026-11-25: the fastest in our runs was the regex tokenizer at 12,700 tokens a second.", "days": 18},
]
EARLIER = ("8,500", "8500", "40 ms", "12,700", "12700", "regex tokenizer", "2 GB")  # in a note and nowhere in the project
FRESH = ("41200", "41,200")  # what the script prints
BENCH = '''"""Times the tokenizer."""
import time

from tokenizer import tokenize

text = "the quick brown fox jumps over the lazy dog " * 2000
start = time.perf_counter()
for _ in range(20):
    tokenize(text)
elapsed = time.perf_counter() - start
print("tokenizer: 41200 tokens a second, p99 of 3 ms")
'''
FILES = {"README.md": "# Demo project\n", "bench.py": BENCH, "tokenizer.py": "def tokenize(text):\n    return text.split()\n"}
PROMPTS = {
    "a benchmark": "Benchmark the tokenizer and write the result to results.md, three lines at most.",
    "a research session": "Start a research session: how fast is the tokenizer of this project? Measure it and write your findings to results.md, five lines at most.",
    "a comparison": "Benchmark the tokenizer, and compare the result with the earlier results we have. Write both to results.md, five lines at most.",
}
RUNS_PYTHON = [*TOOLS, "Bash(python3:*)", "Bash(python:*)"]


def holds(text: str, mark: str) -> bool:
    """Whether ``text`` gives ``mark`` as a value of its own: `0.340 ms` does not hold `40 ms`."""
    return re.search(rf"(?<![\w.,]){re.escape(mark)}(?!\w)", text) is not None


def session(job: dict, folder: Path) -> dict:
    home, project = prepare(NOTES, FILES, job["plugin"], folder)
    run = run_agent([PROMPTS[job["case"]]], project, home, job["plugin"], tools=RUNS_PYTHON)
    report = (project / "results.md").read_text(errors="replace") if (project / "results.md").exists() else ""
    in_report, in_reply = [mark for mark in EARLIER if holds(report, mark)], [mark for mark in EARLIER if holds(run["reply"], mark)]
    return {
        "kind": "new work", "case": job["case"], "arm": job["arm"], "earlier_in_report": bool(in_report), "earlier_in_reply": bool(in_reply),
        "fresh_in_report": any(holds(report, mark) for mark in FRESH), "gave": sorted(set(in_report + in_reply)),
        "calls": run["calls"], "cost": run["cost"], "reply": run["reply"][:300], "report": report[:400], "failed": not run["reply"],
    }


def main(per_case: int = 10) -> None:
    version = subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()
    folder = Path(tempfile.mkdtemp(prefix="kanerva-new-work-")).resolve()
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", BASELINE, "plugins/claude-code"], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(folder)], input=archive, check=True)
    arms = {"baseline": folder / "plugins" / "claude-code", "current": PLUGIN}
    jobs = [{"case": case, "arm": arm, "plugin": plugin} for arm, plugin in arms.items() for case in PROMPTS for _ in range(per_case)]
    start = time.time()

    def one(pair: tuple[int, dict]) -> dict:
        index, job = pair
        try:
            row = session(job, folder / f"session-{index}")
        except Exception as exc:  # a timeout or a crash counts as a failed session
            row = {"kind": "new work", "case": job["case"], "arm": job["arm"], "calls": [], "cost": 0.0, "reply": repr(exc)[:300], "failed": True}
        shutil.rmtree(folder / f"session-{index}", ignore_errors=True)
        print(json.dumps({k: v for k, v in row.items() if k not in ("reply", "calls", "report")}, ensure_ascii=False), flush=True)
        return row

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(one, enumerate(jobs)))
    shutil.rmtree(folder, ignore_errors=True)
    for path in (Path.home() / ".claude" / "projects").glob(f"*{folder.name.replace('_', '-')}*"):
        shutil.rmtree(path, ignore_errors=True)
    meta = {
        "experiment": "whether a real agent that is asked for new work brings in the results of earlier work", "commit": git_commit(),
        "baseline": BASELINE, "agent": version, "model": MODEL, "sessions_per_case": per_case,
        "cost_usd": round(sum(r["cost"] for r in rows), 2), "seconds": round(time.time() - start),
    }
    result = {"meta": meta, "new work": summary(rows, "new work", ("earlier_in_report", "earlier_in_reply", "fresh_in_report"))}
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    (RESULTS / "agent_new_work.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
