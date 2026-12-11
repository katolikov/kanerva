"""Command line: inspect, edit and maintain the memory store."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from .consolidate import consolidate, expand, forget
from .memory import Memory, day, open_store


def _scope(args, mem: Memory) -> str | None:
    if args.all:
        return None
    return "global" if args.scope == "global" else mem.scope_of()


def export_markdown(mem: Memory, scope: str | None) -> str:
    lines = ["# Memory export", ""]
    for item in mem.list_items(scope, limit=100000):
        key = f" key={item.key}" if item.key else ""
        mark = " superseded" if item.superseded else ""
        lines.append(f"- [#{item.id} {item.scope} {item.kind}{key}{mark}] {item.text}")
    return "\n".join(lines) + "\n"


def export_json(mem: Memory, scope: str | None) -> str:
    """The same notes with their dates, for ``import`` on another machine or as a backup."""
    sql = "SELECT id, scope, kind, key, text, created_at, pinned, valid_to FROM items WHERE tier='active'"
    rows = mem.db.execute(sql + (" AND scope=?" if scope else "") + " ORDER BY created_at, id", (scope,) if scope else ())
    notes = [
        {"id": r["id"], "scope": r["scope"], "kind": r["kind"], "key": r["key"], "text": r["text"], "created_at": r["created_at"],
         "pinned": bool(r["pinned"]), "superseded": r["valid_to"] is not None}
        for r in rows
    ]
    return json.dumps(notes, ensure_ascii=False, indent=1) + "\n"


_BULLET = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+(.*)")
_EXPORTED = re.compile(r"\[#\d+ (?P<scope>\S+) (?P<kind>\w+)(?: key=(?P<key>\S+))?(?P<old> superseded)?\] (?P<text>.*)", re.S)


def read_notes(source: str) -> list[dict]:
    """Notes from either export, or from any Markdown list, oldest first. A list item may go on over indented lines."""
    try:
        notes = json.loads(source)
    except ValueError:
        notes = None
    if isinstance(notes, list):
        return sorted((n for n in notes if isinstance(n, dict) and n.get("text")), key=lambda n: n.get("created_at") or 0.0)
    notes = []
    for line in source.splitlines():
        bullet = _BULLET.fullmatch(line)
        if bullet:
            notes.append({"text": bullet.group(1).strip()})
        elif notes and line[:1].isspace() and line.strip():
            notes[-1]["text"] += " " + line.strip()
    exported = False
    for note in notes:
        header = _EXPORTED.fullmatch(note["text"])
        if header:
            exported = True
            note.update(header.groupdict(), superseded=bool(header["old"]))
    return notes[::-1] if exported else notes  # an export lists the newest note first


_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n?(.*)\Z", re.S)
LONG_NOTE_WORDS = 120  # a file longer than this is read paragraph by paragraph, since a note that fills the budget is never shown
INDEX_FILE = "MEMORY.md"  # the list of links that Claude Code keeps beside its notes


def read_folder(folder: Path) -> list[dict]:
    """Notes from a folder of Markdown files, such as the one where an agent keeps its own, oldest first.

    A file with a front matter block is one note, kept under the name that block gives it, so reading the folder again
    replaces a note that changed and does not repeat one that did not. Any other file is read as a list.
    """
    notes: list[dict] = []
    for path in sorted(folder.glob("*.md"), key=lambda p: p.stat().st_mtime):
        if path.name == INDEX_FILE:
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        front = _FRONT_MATTER.match(source)
        if front is None:
            notes.extend(read_notes(source))
            continue
        named = re.search(r"^name:\s*(.+)$", front.group(1), re.M)
        name = named.group(1).strip().strip("\"'") if named else path.stem
        whole = " ".join(front.group(2).split())
        parts = [whole] if len(whole.split()) <= LONG_NOTE_WORDS else [" ".join(p.split()) for p in re.split(r"\n\s*\n", front.group(2))]
        parts = [part for part in parts if len(part.split()) > 3]
        for index, part in enumerate(parts):
            key = f"memory:{name}" if len(parts) == 1 else f"memory:{name}:{index + 1}"
            notes.append({"text": part, "key": key, "created_at": path.stat().st_mtime})
    return notes


def import_notes(mem: Memory, notes: list[dict], scope: str) -> dict:
    """Write notes into ``scope``, and those that were global into the global scope. Superseded versions are history, and stay out."""
    count = "SELECT count(*) FROM items"
    before, read = mem.db.execute(count).fetchone()[0], 0
    for note in notes:
        if note.get("superseded") or not str(note.get("text") or "").strip():
            continue
        read += 1
        at = note.get("created_at")
        mem.write(
            str(note["text"]), scope="global" if note.get("scope") == "global" else scope, kind=note.get("kind") or "semantic",
            key=note.get("key") or None, at=float(at) if isinstance(at, (int, float)) else None, pinned=bool(note.get("pinned")),
        )
    added = mem.db.execute(count).fetchone()[0] - before
    return {"imported": added, "already_there": read - added}


def _project_file(path: str) -> Path:
    return Path(os.environ.get("KANERVA_PROJECT_DIR", ".")) / path


def fetch_model() -> int:
    from .embed import fetch_marker, fetch_minilm

    print(fetch_minilm())
    fetch_marker().unlink(missing_ok=True)
    memory = open_store()
    memory.reembed()  # notes written while the model was on its way have no vectors
    memory.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kanerva", description=__doc__)
    parser.add_argument("--scope", choices=["project", "global"], default="project")
    parser.add_argument("--all", action="store_true", help="all scopes")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")
    sub.add_parser("stats", help="count the notes in the store")
    p = sub.add_parser("add", help="save a note")
    p.add_argument("text")
    p.add_argument("--key")
    p.add_argument("--pin", action="store_true")
    p = sub.add_parser("search", help="show the notes a query brings within a token budget")
    p.add_argument("query")
    p.add_argument("--budget", type=int, default=800)
    p = sub.add_parser("explain", help="show what a prompt would bring in this project, and why")
    p.add_argument("prompt")
    p.add_argument("--top", type=int, default=12, help="candidates to list")
    p = sub.add_parser("list", help="list notes, newest first")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--archived", action="store_true")
    p = sub.add_parser("show", help="show a note with its history and sources")
    p.add_argument("id", type=int)
    p = sub.add_parser("edit", help="replace the text of a note and keep the old text as history")
    p.add_argument("id", type=int)
    p.add_argument("text")
    p = sub.add_parser("forget", help="archive a note")
    p.add_argument("id", type=int)
    p.add_argument("--hard", action="store_true", help="delete permanently, with its history")
    p = sub.add_parser("restore", help="bring an archived note back")
    p.add_argument("id", type=int)
    p = sub.add_parser("maintain", help="merge near-duplicate events and archive idle notes")
    p.add_argument("--idle-days", type=float)
    p.add_argument("--capacity", type=int)
    p = sub.add_parser("export", help="write the notes as Markdown, or as JSON with their dates")
    p.add_argument("path", nargs="?")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("import", help="read notes from an export, from any Markdown list, or from a folder of notes")
    p.add_argument("path", help="a file, a folder, or - for standard input")
    sub.add_parser("scopes", help="list the projects that have notes")
    p = sub.add_parser("adopt", help="move the notes of another scope into this project")
    p.add_argument("scope", help="as `kanerva scopes` lists it")
    sub.add_parser("doctor", help="check the setup and report what is wrong")
    p = sub.add_parser("usage", help="print the guide that tells an agent how to use memory")
    p.add_argument("--path", action="store_true", help="print where a copy of it is kept, for an instruction file to name")
    sub.add_parser("mcp", help="run the MCP server on stdio")
    sub.add_parser("fetch-model", help="download the MiniLM model for KANERVA_EMBEDDER=minilm")
    sub.add_parser("reembed", help="add vectors from the current embedder to notes that lack them")
    args = parser.parse_args(argv)

    if args.command == "mcp":
        from .mcp_server import serve

        serve()
        return 0
    if args.command == "fetch-model":
        return fetch_model()
    if args.command == "doctor":
        from .doctor import report

        print(report())
        return 0
    if args.command == "explain":
        from .doctor import explain

        print(explain(args.prompt, top=args.top))
        return 0
    if args.command == "usage":
        from . import guide

        if not args.path:
            sys.stdout.write(guide.text())
            return 0
        kept = guide.keep()
        if kept is None:
            print(f"kanerva: {guide.kept_path()} could not be written", file=sys.stderr)
            return 1
        print(kept)
        return 0

    mem = open_store()
    try:
        scope = _scope(args, mem)
        if args.command == "stats":
            print(json.dumps(mem.stats(), indent=1))
        elif args.command == "add":
            print(mem.write(args.text, scope=scope or "global", kind="semantic", key=args.key, pinned=args.pin))
        elif args.command == "search":
            print(mem.retrieve(args.query, args.budget, scope=scope, record=False).render())
        elif args.command == "list":
            tier = "archive" if args.archived else "active"
            for item in mem.list_items(scope, tier=tier, limit=args.limit):
                print(item.render())
        elif args.command == "show":
            print(json.dumps(expand(mem, args.id), indent=1, ensure_ascii=False))
        elif args.command == "edit":
            print(mem.edit(args.id, args.text))
        elif args.command == "forget":
            print(mem.delete([args.id]) if args.hard else mem.archive([args.id]))
        elif args.command == "restore":
            print(mem.restore([args.id]))
        elif args.command == "maintain":
            report = consolidate(mem, scope=scope)
            archived = forget(mem, time.time(), args.idle_days, args.capacity, scope)
            print(json.dumps(report.__dict__ | {"archived": archived}, indent=1))
        elif args.command == "reembed":
            print(mem.reembed())
        elif args.command == "export":
            text = export_json(mem, scope) if args.json else export_markdown(mem, scope)
            if args.path:
                _project_file(args.path).write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
        elif args.command == "import":
            target = None if args.path == "-" else _project_file(args.path)
            if target is not None and target.is_dir():
                notes = read_folder(target)
            else:
                notes = read_notes(sys.stdin.read() if target is None else target.read_text(encoding="utf-8"))
            print(json.dumps(import_notes(mem, notes, scope or mem.scope_of())))
        elif args.command == "scopes":
            here, listed = mem.scope_of(), mem.scopes()
            for name, count, newest in listed:
                print(f"{name}  {count} live notes, newest {day(newest)}{'  (this project)' if name == here else ''}")
            if here not in {name for name, _, _ in listed}:
                print(f"{here}  no notes yet  (this project)")
        elif args.command == "adopt":
            if args.scope == "global" or args.scope not in {name for name, _, _ in mem.scopes()}:
                print(f"kanerva: {args.scope} is not a project with notes, see `kanerva scopes`", file=sys.stderr)
                return 1
            moved, stayed = mem.adopt(args.scope, scope or mem.scope_of())
            print(json.dumps({"adopted": moved, "already_there": stayed}))
        mem.commit()
    finally:
        mem.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
