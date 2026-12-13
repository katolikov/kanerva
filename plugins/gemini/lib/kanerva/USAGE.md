# Using Kanerva memory

Kanerva keeps notes from earlier sessions on this machine: one set for each project, and a `global` set for what holds everywhere. This page tells an agent how to work with it. The tools are named `memory_*`, and your host may put its own prefix before the name.

## Read memory first

1. Before anything else, read the notes that arrive on their own: at the start of a session, with a prompt, and when a file is first opened.
2. Before you search the project or the web for how something is done here, call `memory_search` with the names involved. That covers a command, a convention, a decision, where something lives and what caused a bug. Asking memory costs less than reading the tree.
3. Then go to the project. A note is a lead and the code is the truth, so check what a note says against the file or the command it names before you act on it.

## Old data

Every note shows the day it was written, and what it says may have changed since. Before you use data from a note, such as a figure, a version, a status, a price or anything "latest", check it against the code or a fresh source. When you save a note, say where its data came from, and write a day in full, such as 2026-12-12, and never "today" or "last week".

## New work

A note about earlier work is history, and it is not material for new work. When the user asks for a new benchmark, a measurement or research, produce every result in this session, and keep the results of earlier runs out of it. Bring them in only when the user asks for them or for a comparison. For a prompt that asks for new work Kanerva leaves the results of earlier work out of the notes it gives, and `memory_search` does the same and says so. A note marked `excerpt` has had them cut. They are given again when the user asks for earlier results or for a comparison.

## Keep it true

- When a note proves wrong or out of date, fix it in the same turn: `memory_edit` with its id and what is true, or `memory_forget` when nothing of it holds. A note that stays wrong comes back in the next session.
- When the user corrects something that came from a note, fix the note as well as your answer.
- When `memory_remember` lists a note that yours replaces, do what its hint says.
- When you are asked which notes mattered, answer with `memory_feedback`: `helped` for notes that changed what you did, `misled` for notes that were wrong. Then fix the ones that misled you.

## Save what a later session needs

Save a decision and its reason, a convention, a command that worked, the cause of a bug, and what the user prefers. Keep one fact to a note, under 60 words, with names in full. Give a `key`, such as `cmd:test` or `config:db-url`, to a fact that may change, so that its next value replaces it. Use `scope: "global"` for what holds in every project, such as how the user likes to work. What one project measured or found stays in that project. Leave out secrets, what the code or the git log already says, and the story of the session.

## When the user wants a clean session

If the user asks for a clean start, fresh research or work without memory, in any words, call `memory_pause` at once. Notes stop arriving for this session. Disregard the ones already shown, and call `memory_search` only if the user asks for memory. What the session learns can still be saved, unless the user says otherwise. `memory_pause` with `resume` brings the notes back. The user can do the same from a prompt, with `kanerva off` and `kanerva on`.

## Tools

| Tool | Use it to |
|---|---|
| `memory_search` | find notes for a question |
| `memory_remember` | save a note |
| `memory_expand` | read a whole note and its history |
| `memory_edit` | correct a note |
| `memory_forget` | retire a note, or name the note that replaces it |
| `memory_restore` | bring a retired note back |
| `memory_feedback` | say which notes helped and which misled |
| `memory_pause` | keep memory out of this session, or bring it back |
| `memory_maintain`, `memory_stats` | tidy the store and count its notes, when the user asks |
