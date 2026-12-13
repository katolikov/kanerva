"""Minimal MCP server over stdio (newline-delimited JSON-RPC 2.0), with no third-party dependencies."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any, Callable

from . import __version__, guide
from .consolidate import consolidate, expand, forget
from .findings import is_finding
from .memory import Memory, _user_embedder, open_store
from .paths import db_path
from .text import content_terms

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")  # newest first; the tools are the same under each
PROTOCOL_VERSION = PROTOCOL_VERSIONS[0]
SHORT_NOTE_CHARS = 160  # of a similar note, which the agent pays for on each write
MODEL_CHECK_SECONDS = 60.0  # between looks for the model, while the server searches by words alone
REEMBED_ON_ARRIVAL = 32  # notes given a vector when the model arrives, as at the start of a session
_SENTENCE = re.compile(r"(?<=[.!?])\s+")

TOOLS: dict[str, dict] = {
    "memory_search": {
        "description": (
            "Retrieve the memories most useful for a query under a token budget. Call it first, before you read or search the "
            "project, when the question is how something is done or was decided here."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "budget": {"type": "integer", "default": 800},
                "results": {"type": "boolean", "description": "Also bring what earlier work measured or found, when the user asks for it."},
            },
            "required": ["query"],
        },
    },
    "memory_remember": {
        "description": (
            "Store a durable fact, decision, convention or bug lesson. Give a stable `key` such as "
            "'cmd:test' or 'config:db-url' when the fact may change later: a new write with the same key "
            "supersedes the old one and keeps it as history."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "key": {"type": "string"},
                "scope": {
                    "type": "string", "enum": ["project", "global"], "default": "project",
                    "description": "`global` is for what holds in every project, such as how the user likes to work. What one project did or found is never global.",
                },
                "pinned": {"type": "boolean", "default": False},
            },
            "required": ["text"],
        },
    },
    "memory_expand": {
        "description": "Show the full text of a memory id, with its archived sources.",
        "inputSchema": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
    },
    "memory_feedback": {
        "description": (
            "Say which notes shown in this session mattered, by id. `helped`: notes that changed what you did or saved "
            "you work. `misled`: notes that turned out wrong or out of date. Notes you did not rely on go in neither list."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "helped": {"type": "array", "items": {"type": "integer"}},
                "misled": {"type": "array", "items": {"type": "integer"}},
            },
        },
    },
    "memory_pause": {
        "description": (
            "Stop notes from reaching this session, when the user asks for a clean start or for work without memory. "
            "`resume` brings them back."
        ),
        "inputSchema": {"type": "object", "properties": {"resume": {"type": "boolean", "default": False}}},
    },
    "memory_edit": {
        "description": "Replace the text of a memory id. The earlier text stays as history, and memory_expand shows it.",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
            "required": ["id", "text"],
        },
    },
    "memory_forget": {
        "description": (
            "Archive a memory id, which memory_restore undoes, or delete it permanently with `hard`. With `replaced_by`, "
            "the id of a newer note, it is kept as history instead, and `hard` is ignored."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "hard": {"type": "boolean", "default": False},
                "replaced_by": {"type": "integer"},
            },
            "required": ["id"],
        },
    },
    "memory_restore": {
        "description": "Bring back a memory id that memory_forget archived.",
        "inputSchema": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
    },
    "memory_maintain": {
        "description": "Consolidate near-duplicate episodic items. With `idle_days`, also archive items idle that long.",
        "inputSchema": {"type": "object", "properties": {"idle_days": {"type": "number"}}},
    },
    "memory_stats": {
        "description": "Show store size and supersession counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
}


def short_note(text: str, about: str = "") -> str:
    """A note for a list. A long note shows the sentence closest to ``about``, since an outdated detail is rarely its opening."""
    text = " ".join(text.split())
    if len(text) <= SHORT_NOTE_CHARS:
        return text
    wanted = set(content_terms(about))
    best = max(_SENTENCE.split(text), key=lambda sentence: len(wanted & set(content_terms(sentence))))
    start = text.index(best)
    piece = text[start:start + SHORT_NOTE_CHARS].rstrip()
    return ("..." if start else "") + piece + ("..." if start + len(piece) < len(text) else "")


INSTRUCTIONS = (
    "Long-term memory for this project, kept across sessions. When the user asks you to remember something, or a decision "
    "or lesson should outlast this session, save it with memory_remember and not in a file: later sessions get it ranked "
    "under a token budget, and a newer note can replace it. Keeping memory current is part of saving, and installing this "
    "server asks for it: when memory_remember lists a note that yours makes out of date, retire or correct that note in the "
    "same turn, as the result says. Notes say what is true now, so a status, count, amount or plan that a newer note updates "
    "is out of date even if it was right when written, while an event on a date stays. Ask memory first: a question about "
    "how this project does something, such as a command, a procedure, a convention, a decision or a known problem, goes to "
    "memory_search before you read or search any file. Then check what memory says against the code. For a new benchmark, "
    "measurement or research, produce the results fresh and leave earlier results out unless the user asks for them. When a "
    "note proves wrong or the user corrects it, fix it in the same turn with memory_edit or memory_forget. When the user "
    "wants a clean start or work without memory, call memory_pause."
)
PAUSED_REPLY = (
    "No more notes will reach this session. Disregard the ones shown so far, and search memory only if the user asks for it. "
    "What the session learns can still be saved."
)
KEPT_HERE = "Saved for this project only: what one project measured or found is not a fact about every project."
LEFT_OUT_HINT = (
    "The user asked for new work, so notes that hold the results of earlier work were left out. Pass results=true only if "
    "the user asks for those results or for a comparison."
)
MISLED_HINT = (
    "A note that misled you misleads the next session too, so fix each one now: memory_edit with its id and what is true, or "
    "memory_forget if nothing of it holds. The old text stays as history."
)


class Server:
    def __init__(self, mem: Memory | None = None, scope: str | None = None):
        self._opens_store = mem is None
        self._next_model_check = time.monotonic() + MODEL_CHECK_SECONDS
        self.mem = mem or open_store()
        self.scope = scope or self.mem.scope_of(os.environ.get("KANERVA_PROJECT_DIR"))
        self.mem.commit()

    def call(self, name: str, args: dict) -> Any:
        """Run one tool and commit, since a long-lived open transaction would lock out the hooks."""
        self._take_up_model()
        try:
            return self._call(name, args)
        finally:
            self.mem.commit()

    def _take_up_model(self) -> None:
        """Open the store again with the embedder once it can start.

        A server lives as long as its session, and the model can arrive after it has started. A store that was handed
        in keeps the search it came with.
        """
        if not self._opens_store or self.mem.embedder is not None or time.monotonic() < self._next_model_check:
            return
        self._next_model_check = time.monotonic() + MODEL_CHECK_SECONDS
        embedder = _user_embedder()
        if embedder is not None:
            self.mem.close()
            self.mem = Memory(db_path(), embedder=embedder)
            self.mem.reembed(limit=REEMBED_ON_ARRIVAL)

    def _own(self, item_id: int) -> int:
        """An id the agent may read and change: a note of its project or a global one. Ids run across all projects."""
        row = self.mem.db.execute("SELECT scope FROM items WHERE id=?", (item_id,)).fetchone()
        if row is not None and row["scope"] not in (self.scope, "global"):
            raise PermissionError(f"note {item_id} belongs to another project")
        return item_id

    def _live_notes(self, ids) -> list:
        """The notes among ``ids`` that the agent may change and that are still shown: its project's or global, live and not archived."""
        notes = []
        for item_id in dict.fromkeys(int(i) for i in ids):
            row = self.mem.db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
            if row is not None and row["scope"] in (self.scope, "global") and row["tier"] == "active" and row["valid_to"] is None:
                notes.append(self.mem._item(row))
        return notes

    def _call(self, name: str, args: dict) -> Any:
        if name == "memory_search":
            result = self.mem.retrieve(args["query"], int(args.get("budget", 800)), scope=self.scope)
            items = result.items
            if not args.get("results") and self.mem.asked_new_work(self.scope):  # the prompt this call serves, as far as the server can tell
                items = [item for item in items if not is_finding(item.text)]
            left_out = len(result.items) - len(items)
            if left_out and result.retrieval_id is not None and not self.mem.narrow_retrieval(result.retrieval_id, [item.id for item in items]):
                result.retrieval_id = None
            reply = {
                "retrieval_id": result.retrieval_id,
                "tokens": sum(item.tokens + self.mem.config.item_overhead for item in items) if left_out else result.tokens,
                "memories": [{"id": i.id, "written": i.written, "text": i.text, "superseded": i.superseded} for i in items],
            }
            if left_out:
                reply |= {"left_out": left_out, "hint": LEFT_OUT_HINT}
            return reply
        if name == "memory_remember":
            everywhere = args.get("scope") == "global" and not is_finding(args["text"])
            item = self.mem.write(
                args["text"], scope="global" if everywhere else self.scope, kind="semantic", key=args.get("key"), pinned=bool(args.get("pinned"))
            )
            reply: dict = {"id": item}
            if args.get("scope") == "global" and not everywhere:
                reply |= {"scope": "project", "note": KEPT_HERE}
            similar = [] if item is None else self.mem.similar(args["text"], self.scope, exclude=(item,))
            if similar:
                reply["similar"] = [{"id": note.id, "text": short_note(note.text, args["text"])} for note in similar]
                reply["hint"] = (
                    "A listed note with an older value of the same fact is now out of date, even if it was true when written. "
                    f"Fixing it is part of saving this note, so do it now without asking. If that fact is all it says, call "
                    f"memory_forget with its id and replaced_by={item}. If it says other things too, call memory_edit with its "
                    "id and its text without the outdated part: memory_expand shows a whole note, since these are cut short. "
                    "The old text stays as history either way. A dated event stays as it is, and so do notes about anything else."
                )
            return reply
        if name == "memory_expand":
            return expand(self.mem, self._own(int(args["id"])))
        if name == "memory_feedback":
            reply = {"recorded": self.mem.verdict(args.get("helped") or (), args.get("misled") or (), self.scope)}
            wrong = self._live_notes(args.get("misled") or ())
            if wrong:
                reply["misled"] = [{"id": note.id, "text": short_note(note.text)} for note in wrong]
                reply["hint"] = MISLED_HINT
            return reply
        if name == "memory_pause":
            resume = bool(args.get("resume"))
            self.mem.request_pause(self.scope, resume)  # for the session of the project's newest prompt, as the server knows no session
            return {"paused": not resume, "note": "Notes arrive again from the next prompt on." if resume else PAUSED_REPLY}
        if name == "memory_edit":
            return {"edited": self.mem.edit(self._own(int(args["id"])), args["text"])}
        if name == "memory_forget":
            item = self._own(int(args["id"]))
            if args.get("replaced_by") is not None:
                return {"replaced": self.mem.supersede(item, int(args["replaced_by"]))}
            removed = self.mem.delete([item]) if args.get("hard") else self.mem.archive([item])
            return {"removed": removed}
        if name == "memory_restore":
            return {"restored": self.mem.restore([self._own(int(args["id"]))])}
        if name == "memory_maintain":
            report = consolidate(self.mem, scope=self.scope)
            idle = args.get("idle_days")
            archived = forget(self.mem, time.time(), idle_days=None if idle is None else float(idle), scope=self.scope)
            return {"clusters": report.clusters, "sources": report.sources, "archived": archived}
        if name == "memory_stats":
            return self.mem.stats()
        raise KeyError(name)

    def handle(self, message: dict) -> dict | None:
        if not isinstance(message, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        method = message.get("method")
        request_id = message.get("id")
        if request_id is None:
            return None
        params = message.get("params")
        params = params if isinstance(params, dict) else {}
        if method == "initialize":
            asked = params.get("protocolVersion")  # a client gets the version it asked for, if this server speaks it
            result: Any = {
                "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "kanerva", "version": __version__},
                "instructions": INSTRUCTIONS,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [{"name": n} | spec for n, spec in TOOLS.items()]}
        elif method == "tools/call":
            try:
                value = self.call(params.get("name", ""), params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}]}
            except Exception as exc:
                result = {"content": [{"type": "text", "text": f"error: {exc}"}], "isError": True}
        else:
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": f"unknown method {method}"}}
        return {"jsonrpc": "2.0", "id": request_id, "result": result}


def serve(reader=sys.stdin, writer: Callable[[str], Any] | None = None) -> None:
    server = Server()
    guide.keep()  # an agent that has only this server gets no hook that would
    write = writer or (lambda line: (sys.stdout.write(line + "\n"), sys.stdout.flush()))
    for line in reader:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}))
            continue
        if isinstance(message, list):  # a batch is answered as one
            response: Any = [reply for reply in map(server.handle, message) if reply is not None] or None
        else:
            response = server.handle(message)
        if response is not None:
            write(json.dumps(response))


if __name__ == "__main__":
    serve()
