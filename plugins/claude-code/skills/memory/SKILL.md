---
description: Inspect the local memory store. Use when the user asks what is remembered, wants to search memories or store statistics, or asks why memory brought nothing or does not work.
---

Inspect memory with the CLI and report what you find.

- Statistics: `"${CLAUDE_PLUGIN_ROOT}/scripts/run.sh" stats`
- Recent items for this project: `"${CLAUDE_PLUGIN_ROOT}/scripts/run.sh" list --limit 30`
- Search: `"${CLAUDE_PLUGIN_ROOT}/scripts/run.sh" search "$ARGUMENTS"`
- Full text and sources of one item: `"${CLAUDE_PLUGIN_ROOT}/scripts/run.sh" show <id>`
- Readable export: `"${CLAUDE_PLUGIN_ROOT}/scripts/run.sh" export memory-export.md`
- Why a prompt got the notes it did, or none: `"${CLAUDE_PLUGIN_ROOT}/scripts/run.sh" explain "the prompt"`
- Whether the setup is sound: `"${CLAUDE_PLUGIN_ROOT}/scripts/run.sh" doctor`
- Which projects have notes: `"${CLAUDE_PLUGIN_ROOT}/scripts/run.sh" scopes`. Notes left under an older name of this project come over with `adopt <scope>`, after the user agrees.

Lines read `[#id date] text`, where the date is the day the note was written. A `superseded` mark means a newer version of the fact exists.

When the user asks for a session without memory, call `memory_pause`. With `resume` it brings memory back.
